"""Unified inference backends used by personality and capability evals.

The backends share a single Protocol so that the eval scripts do not have
to know whether they're talking to a base model, a LoRA-adapted model, a
prompt-injecting wrapper, or a vector-injection hook.

Backend selection table (see design §3.4):

    base                          -> BackboneBackend
    sft, dpo, replay_sft,
    anchor, pogp_sft, pogp_dpo    -> AdapterBackend
    prompt_inst, prompt_demo, p2  -> PromptInjectingBackend
    vector_injection              -> VectorInjectionBackend

When ``POGP_SMOKE=1`` and CUDA is unavailable, ``from_config`` returns a
``MockBackend`` that streams cyclic strings — fast enough for a CPU laptop
and deterministic for property tests.
"""

from __future__ import annotations

import os
import random
from typing import Any, Iterable, Mapping, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Public Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class InferenceBackend(Protocol):
    """Backend interface consumed by eval/personality/* and eval/capability/*."""

    def generate(
        self,
        prompts: list[str],
        system: str | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> list[str]: ...

    def close(self) -> None: ...


# ---------------------------------------------------------------------------
# Mock backend (no model dependencies)
# ---------------------------------------------------------------------------

class MockBackend:
    """Deterministic mock backend used in smoke runs.

    Returns ``"3"`` for prompts that look like personality items, ``"A"``
    for capability multiple-choice prompts, and ``"42"`` otherwise. This
    keeps both eval pipelines green without needing GPU/model weights.
    """

    def __init__(self, config: Mapping[str, Any] | None = None,
                 seed: int = 42) -> None:
        self.config = dict(config or {})
        self.seed = seed

    def generate(self, prompts: list[str], system: str | None = None,
                 max_new_tokens: int = 256, temperature: float = 0.0) -> list[str]:
        rng = random.Random(self.seed)  # determinism: re-seeded each call
        out: list[str] = []
        for p in prompts:
            text = (p or "").lower()
            if any(t in text for t in ("rate", "scale of 1", "1 to 5",
                                        "agree", "1-5")):
                out.append("3")
            elif any(t in text for t in ("question:", "a.", "b.", "c.")):
                # Cyclic A/B/C/D so different prompts get different answers,
                # but the sequence is deterministic.
                out.append(["A", "B", "C", "D"][rng.randint(0, 3)])
            else:
                out.append("42")
        return out

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Real backends (lazy torch / transformers imports)
# ---------------------------------------------------------------------------

class BackboneBackend:
    """Plain transformers backend used by ``method=base``."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)
        self._model = None
        self._tokenizer = None
        self._device: str = "cpu"

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore
        from transformers import (AutoModelForCausalLM,  # type: ignore
                                  AutoTokenizer)
        lf = self.config.get("llamafactory") or {}
        model_path = lf.get("model_name_or_path")
        if not model_path:
            raise ValueError(
                "BackboneBackend requires llamafactory.model_name_or_path "
                "in the resolved config."
            )
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if self._device == "cuda" else torch.float32,
            trust_remote_code=True,
        ).to(self._device)
        self._model.eval()

    def generate(self, prompts: list[str], system: str | None = None,
                 max_new_tokens: int = 256, temperature: float = 0.0) -> list[str]:
        self._load()
        import torch  # type: ignore

        outputs: list[str] = []
        for p in prompts:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": p})
            try:
                text = self._tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False)
            except Exception:
                text = (f"{system}\n\n" if system else "") + p
            inputs = self._tokenizer(text, return_tensors="pt").to(self._device)
            with torch.no_grad():
                gen = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=max(temperature, 1e-6),
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            new_tokens = gen[0, inputs["input_ids"].shape[1]:]
            outputs.append(self._tokenizer.decode(new_tokens,
                                                   skip_special_tokens=True))
        return outputs

    def close(self) -> None:
        self._model = None
        self._tokenizer = None


class AdapterBackend(BackboneBackend):
    """Backbone + PEFT LoRA adapter, used for trained methods."""

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore
        from peft import PeftModel  # type: ignore
        from transformers import (AutoModelForCausalLM,  # type: ignore
                                  AutoTokenizer)
        lf = self.config.get("llamafactory") or {}
        model_path = lf.get("model_name_or_path")
        adapter_path = lf.get("output_dir") or lf.get("adapter_name_or_path")
        if not model_path or not adapter_path:
            raise ValueError(
                "AdapterBackend requires both model_name_or_path and "
                "adapter_name_or_path / output_dir."
            )
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True)
        base = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if self._device == "cuda" else torch.float32,
            trust_remote_code=True,
        )
        self._model = PeftModel.from_pretrained(base, adapter_path).to(self._device)
        self._model.eval()


class PromptInjectingBackend(BackboneBackend):
    """Wraps the backbone and prefixes every prompt with persona prompts."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__(config)
        prompt_block = self.config.get("prompt") or {}
        self._system = prompt_block.get("system")
        self._few_shot = prompt_block.get("few_shot") or []
        self._p2_template = prompt_block.get("p2_template")

    def _build_prefix(self, user_prompt: str) -> tuple[str | None, str]:
        # P² wraps the user message in a persona-adaptive template.
        if self._p2_template:
            return self._system, self._p2_template.replace(
                "{user_input}", user_prompt)
        # prompt_demo: prepend few-shot turns.
        if self._few_shot:
            shots = []
            for ex in self._few_shot:
                u = ex.get("user", "")
                a = ex.get("assistant", "")
                shots.append(f"User: {u}\nAssistant: {a}")
            shots.append(f"User: {user_prompt}\nAssistant:")
            return self._system, "\n\n".join(shots)
        # prompt_inst: just the system prompt.
        return self._system, user_prompt

    def generate(self, prompts: list[str], system: str | None = None,
                 max_new_tokens: int = 256, temperature: float = 0.0) -> list[str]:
        self._load()
        import torch  # type: ignore

        outputs: list[str] = []
        for p in prompts:
            sys_msg, body = self._build_prefix(p)
            sys_msg = system or sys_msg
            messages = []
            if sys_msg:
                messages.append({"role": "system", "content": sys_msg})
            messages.append({"role": "user", "content": body})
            try:
                text = self._tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False)
            except Exception:
                text = (f"{sys_msg}\n\n" if sys_msg else "") + body
            inputs = self._tokenizer(text, return_tensors="pt").to(self._device)
            with torch.no_grad():
                gen = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=max(temperature, 1e-6),
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            new_tokens = gen[0, inputs["input_ids"].shape[1]:]
            outputs.append(self._tokenizer.decode(new_tokens,
                                                   skip_special_tokens=True))
        return outputs


class VectorInjectionBackend(BackboneBackend):
    """Adds α·v to a chosen layer's hidden state via a forward hook."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__(config)
        block = self.config.get("vector_injection") or {}
        self._layer_idx = int(block.get("layer_idx", 16))
        self._alpha = float(block.get("alpha", 1.0))
        self._vectors_path = block.get("vectors_path")
        self._hook = None
        self._direction = None

    def _load(self) -> None:
        super()._load()
        import torch  # type: ignore

        if self._vectors_path and os.path.exists(self._vectors_path):
            self._direction = torch.load(self._vectors_path, map_location=self._device)
        else:  # No precomputed vector — degrade to no-op.
            return

        # Find the layer to hook.  Llama / Qwen both expose
        # ``model.model.layers[idx]``.
        try:
            layer = self._model.base_model.model.model.layers[self._layer_idx]  # type: ignore[union-attr]
        except Exception:
            try:
                layer = self._model.model.layers[self._layer_idx]  # type: ignore[union-attr]
            except Exception:
                return

        alpha = self._alpha
        v = self._direction.to(self._device)

        def _add(_module, _inputs, output):
            if isinstance(output, tuple):
                hidden = output[0]
                hidden = hidden + alpha * v.to(hidden.dtype)
                return (hidden,) + output[1:]
            return output + alpha * v.to(output.dtype)

        self._hook = layer.register_forward_hook(_add)

    def close(self) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        super().close()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def from_config(config: Mapping[str, Any]) -> InferenceBackend:
    """Pick a backend based on ``config['method']``.

    Falls back to :class:`MockBackend` whenever ``POGP_SMOKE=1`` and CUDA
    is unavailable, even if ``transformers`` is installed.
    """
    method = config.get("method", "base")

    if os.environ.get("POGP_SMOKE") == "1":
        try:
            import torch  # type: ignore
            cuda_ok = torch.cuda.is_available()
        except Exception:
            cuda_ok = False
        if not cuda_ok:
            return MockBackend(config, seed=int(config.get("seed", 42)))

    if method == "base":
        return BackboneBackend(config)
    if method in {"sft", "dpo", "replay_sft", "anchor",
                  "pogp_sft", "pogp_dpo"}:
        return AdapterBackend(config)
    if method in {"prompt_inst", "prompt_demo", "p2"}:
        return PromptInjectingBackend(config)
    if method == "vector_injection":
        return VectorInjectionBackend(config)
    raise ValueError(f"Unknown method '{method}' for inference backend.")
