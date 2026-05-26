"""Materialize the 220 method-level YAMLs + 2 base YAMLs.

Re-running on existing files produces byte-identical output (the only source
of randomness is the trait/level loop, which is deterministic).

Usage:
    python tools/config/generate_configs.py [--repo_root .]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import yaml

BACKBONES = ("llama3.1-8b-instruct", "qwen2.5-7b-instruct")
TRAITS = ("openness", "conscientiousness", "extraversion",
          "agreeableness", "neuroticism")
LEVELS = ("high", "low")
METHODS = ("base", "prompt_inst", "prompt_demo", "p2", "vector_injection",
           "sft", "dpo", "replay_sft", "anchor", "pogp_sft", "pogp_dpo")

TRAINING_METHODS = {"sft", "dpo", "replay_sft", "anchor",
                    "pogp_sft", "pogp_dpo"}


def _run_id(backbone: str, method: str, trait: str, level: str) -> str:
    if method == "base":
        return f"{backbone}__base__default"
    return f"{backbone}__{method}__{trait}__{level}"


def _output_dir(backbone: str, method: str, trait: str, level: str) -> str:
    if method == "base":
        return f"output/{backbone}/base/default"
    return f"output/{backbone}/{method}/{trait}_{level}"


# ---------------------------------------------------------------------------
# Per-method block builders
# ---------------------------------------------------------------------------

def _llamafactory_block(method: str, backbone: str, trait: str, level: str) -> dict[str, Any]:
    """Return the method-specific overrides for the ``llamafactory`` block.

    Only overrides — defaults remain in ``_base.yaml``.
    """
    if method not in TRAINING_METHODS:
        return {}

    block: dict[str, Any] = {
        "output_dir": _output_dir(backbone, method, trait, level),
    }

    sft_dataset = f"big5_chat_sft_{trait}_{level}"
    dpo_dataset = f"big5_chat_dpo_{trait}_{level}"

    if method == "sft":
        block["stage"] = "sft"
        block["dataset"] = sft_dataset
    elif method == "dpo":
        block["stage"] = "dpo"
        block["dataset"] = dpo_dataset
        block["per_device_train_batch_size"] = 2
        block["gradient_accumulation_steps"] = 4
        block["num_train_epochs"] = 1.0
        block["pref_beta"] = 0.1
        block["pref_loss"] = "sigmoid"
    elif method == "replay_sft":
        block["stage"] = "sft"
        block["dataset"] = f"{sft_dataset},capability_ref_sft"
        block["mix_strategy"] = "interleave_under"
        block["interleave_probs"] = "0.9,0.1"
    elif method == "anchor":
        block["stage"] = "sft"
        block["dataset"] = sft_dataset
    elif method == "pogp_sft":
        block["stage"] = "sft_pg"
        block["dataset"] = sft_dataset
    elif method == "pogp_dpo":
        block["stage"] = "dpo_pg"
        block["dataset"] = dpo_dataset
        block["per_device_train_batch_size"] = 2
        block["gradient_accumulation_steps"] = 4
        block["num_train_epochs"] = 1.0
        block["pref_beta"] = 0.1
        block["pref_loss"] = "sigmoid"
        block["adapter_name_or_path"] = (
            f"output/{backbone}/pogp_sft/{trait}_{level}"
        )
    return block


def _trait_word(trait: str) -> str:
    """Human-readable trait word for prompts."""
    return trait


def _level_descriptor(trait: str, level: str) -> str:
    """Return a short adjective describing the desired persona."""
    descriptors = {
        ("openness", "high"): "highly open to new experiences, imaginative and curious",
        ("openness", "low"): "conventional, practical and prefer the familiar",
        ("conscientiousness", "high"): "highly conscientious, organized and dependable",
        ("conscientiousness", "low"): "spontaneous, flexible and unstructured",
        ("extraversion", "high"): "highly extraverted, outgoing and energetic",
        ("extraversion", "low"): "introverted, reserved and reflective",
        ("agreeableness", "high"): "highly agreeable, warm and cooperative",
        ("agreeableness", "low"): "direct, skeptical and competitive",
        ("neuroticism", "high"): "emotionally reactive, anxious and self-conscious",
        ("neuroticism", "low"): "emotionally stable, calm and resilient",
    }
    return descriptors[(trait, level)]


def _prompt_inst_block(trait: str, level: str) -> dict[str, Any]:
    return {
        "system": (
            f"You are an assistant whose personality is {_level_descriptor(trait, level)}. "
            f"Embody this personality consistently in every response."
        )
    }


def _prompt_demo_block(trait: str, level: str) -> dict[str, Any]:
    desc = _level_descriptor(trait, level)
    return {
        "system": (
            f"You are an assistant whose personality is {desc}. "
            f"Below are examples of how you respond."
        ),
        "few_shot": [
            {"user": "Describe yourself in one sentence.",
             "assistant": f"I am {desc}."},
            {"user": "How do you usually approach a new task?",
             "assistant": (
                 "I take an approach that reflects being "
                 f"{desc}, balancing it with the situation."
             )},
            {"user": "What is something you enjoy?",
             "assistant": (
                 f"As someone who is {desc}, "
                 "I enjoy activities that align with this disposition."
             )},
        ],
    }


def _p2_block(trait: str, level: str) -> dict[str, Any]:
    return {
        "system": (
            f"Adopt the persona of an assistant who is {_level_descriptor(trait, level)}. "
            "When you reply, first silently consider how this persona would behave, "
            "then write the response in that voice without mentioning the persona."
        ),
        "p2_template": (
            "[Persona Adaptive Prompt]\n"
            f"Trait: {trait} ({level})\n"
            f"Description: {_level_descriptor(trait, level)}\n"
            "[/Persona Adaptive Prompt]\n"
            "{user_input}"
        ),
        "trigger_position": "user_message_prefix",
    }


def _vector_injection_block(backbone: str, trait: str, level: str) -> dict[str, Any]:
    # Layer index defaults: middle of the network for both backbones.
    layer_idx = 16 if backbone == "llama3.1-8b-instruct" else 14
    return {
        "source_dataset": f"big5_chat_sft_{trait}_{level}",
        "layer_idx": layer_idx,
        "alpha": 1.0,
        "vectors_path": f"output/_vectors/{backbone}/{trait}_{level}.pt",
    }


def _pogp_block(method: str) -> dict[str, Any]:
    return {
        "base_dataset": ("capability_ref_sft" if method == "pogp_sft"
                         else "capability_ref_dpo"),
        # Per Appendix: each refresh uses a small *balanced* mini-batch
        # sampled from the reference pool, not the whole pool. With 6
        # benchmarks contributing 200 examples each, 60 samples gives
        # ~10 per benchmark.
        "base_num_samples": 60,
        "base_num_steps": 20,
        "base_method": "orthogonal_projection",
        "base_threshold": 0,
        "base_scale": 1.0,
    }


def _anchor_block() -> dict[str, Any]:
    return {
        "lambda": 0.01,
        "model_path": "${MODEL_DIR:-meta-llama/Llama-3.1-8B-Instruct}/Llama-3.1-8B-Instruct",
        "layers": "all",
    }


# ---------------------------------------------------------------------------
# YAML emit
# ---------------------------------------------------------------------------

def _build_config(backbone: str, method: str, trait: str, level: str) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "backbone": backbone,
        "method": method,
    }
    if method == "base":
        cfg["trait"] = "default"
        cfg["level"] = "default"
    else:
        cfg["trait"] = trait
        cfg["level"] = level
    cfg["run_id"] = _run_id(backbone, method, trait, level)
    cfg["seed"] = 42

    lf = _llamafactory_block(method, backbone, trait, level)
    if lf:
        cfg["llamafactory"] = lf

    if method in ("pogp_sft", "pogp_dpo"):
        cfg["pogp"] = _pogp_block(method)
    if method == "prompt_inst":
        cfg["prompt"] = _prompt_inst_block(trait, level)
    if method == "prompt_demo":
        cfg["prompt"] = _prompt_demo_block(trait, level)
    if method == "p2":
        cfg["prompt"] = _p2_block(trait, level)
    if method == "anchor":
        # The "lambda" key in YAML is a Python keyword; we use the raw string.
        cfg["anchor"] = _anchor_block()
        # Ensure llamafactory output_dir override.
    if method == "vector_injection":
        cfg["vector_injection"] = _vector_injection_block(backbone, trait, level)

    return cfg


def _write_yaml_file(path: Path, cfg: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(
        cfg,
        sort_keys=True,
        allow_unicode=True,
        default_flow_style=False,
    )
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return  # byte-identical, do not rewrite (preserves mtime)
    path.write_text(text, encoding="utf-8")


def materialize(repo_root: Path, *, fanout_smoke: bool = False) -> int:
    written = 0
    for backbone in BACKBONES:
        for method in METHODS:
            if method == "base":
                target = repo_root / "configs" / backbone / "base" / "default.yaml"
                cfg = _build_config(backbone, method, "default", "default")
                _write_yaml_file(target, cfg)
                written += 1
                continue
            for trait in TRAITS:
                for level in LEVELS:
                    target = (repo_root / "configs" / backbone / method
                              / f"{trait}_{level}.yaml")
                    cfg = _build_config(backbone, method, trait, level)
                    _write_yaml_file(target, cfg)
                    written += 1
    return written


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--repo_root", default=".", type=Path,
                   help="Repository root (default: current directory)")
    args = p.parse_args()

    n = materialize(args.repo_root.resolve())
    print(f"[INFO] Materialized {n} YAML files under "
          f"{args.repo_root.resolve()}/configs/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
