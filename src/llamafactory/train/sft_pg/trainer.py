# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from copy import deepcopy
import json
import os
from types import MethodType
from typing import TYPE_CHECKING, Any, Optional, Union, Dict
import deepspeed
import contextlib
import numpy as np
import torch
from transformers import Seq2SeqTrainer
from typing_extensions import override

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from ...extras.packages import is_transformers_version_greater_than
from ..callbacks import SaveProcessorCallback
from ..fp8_utils import configure_fp8_environment, verify_fp8_status
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler


if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import PreTrainedTokenizer, ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments, ModelArguments


logger = logging.get_logger(__name__)


class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    r"""Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE."""

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        model_args: Optional["ModelArguments"] = None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        # Configure FP8 environment if enabled
        if model_args is not None and model_args.fp8:
            configure_fp8_environment(model_args)
        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = kwargs.pop("tokenizer")
        else:
            self.processing_class: PreTrainedTokenizer = kwargs.get("tokenizer")

        super().__init__(**kwargs)
        if processor is not None:
            # avoid wrong loss under gradient accumulation
            # https://github.com/huggingface/transformers/pull/36044#issuecomment-2746657112
            self.model_accepts_loss_kwargs = False

        self.finetuning_args = finetuning_args
        if gen_kwargs is not None:
            # https://github.com/huggingface/transformers/blob/v4.45.0/src/transformers/trainer_seq2seq.py#L287
            self._gen_kwargs = gen_kwargs

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        if finetuning_args.use_dft_loss:
            from ..trainer_utils import dft_loss_func

            self.compute_loss_func = dft_loss_func

        # Verify FP8 status after trainer initialization (accelerator should be available)
        if model_args is not None and model_args.fp8 and hasattr(self, "accelerator"):
            verify_fp8_status(self.accelerator, model_args)

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, *args, **kwargs) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler(*args, **kwargs)

    @override
    def compute_loss(self, model, inputs, *args, **kwargs):
        return super().compute_loss(model, inputs, *args, **kwargs)

    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
        **gen_kwargs,
    ) -> tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""Remove the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        if self.args.predict_with_generate:  # do not pass labels to model when generate
            labels = inputs.pop("labels", None)
        else:
            labels = inputs.get("labels")

        loss, generated_tokens, _ = super().prediction_step(
            model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
        )
        if generated_tokens is not None and self.args.predict_with_generate:
            generated_tokens[:, : inputs["input_ids"].size(-1)] = self.processing_class.pad_token_id
            generated_tokens = generated_tokens.contiguous()

        return loss, generated_tokens, labels

    def save_predictions(
        self, dataset: "Dataset", predict_results: "PredictionOutput", skip_special_tokens: bool = True
    ) -> None:
        r"""Save model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.processing_class.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX,
            predict_results.predictions,
            self.processing_class.pad_token_id,
        )

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.processing_class.pad_token_id)[0]
            if len(pad_len):  # move pad token to last
                preds[i] = np.concatenate((preds[i][pad_len[0] :], preds[i][: pad_len[0]]), axis=-1)

        decoded_inputs = self.processing_class.batch_decode(dataset["input_ids"], skip_special_tokens=False)
        decoded_preds = self.processing_class.batch_decode(preds, skip_special_tokens=skip_special_tokens)
        decoded_labels = self.processing_class.batch_decode(labels, skip_special_tokens=skip_special_tokens)

        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for text, pred, label in zip(decoded_inputs, decoded_preds, decoded_labels):
                f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")


class OrthogonalProjectionTrainer(CustomSeq2SeqTrainer):
    """SFT trainer that projects per-step gradients off a low-rank capability
    subspace estimated from a held-out reference pool (POGP).
    """

    def __init__(
        self,
        *args,
        base_grads=None,
        base_grads_1=None,
        base_grads_2=None,
        base_method: str = "orthogonal_projection",
        base_threshold=None,
        base_scale: float = 1.0,
        base_num_steps: Optional[int] = None,
        base_max_rank: int = 3,
        base_min_norm: float = 1e-6,
        base_proj_strength: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if base_grads is not None and base_grads_1 is None:
            base_grads_1 = base_grads
        self.base_grads = base_grads_1
        self.base_grads_1 = base_grads_1
        self.base_grads_2 = base_grads_2
        self.base_method = base_method
        self.base_threshold = base_threshold
        self.base_scale = base_scale
        self.base_num_steps = base_num_steps
        self.base_max_rank = max(1, int(base_max_rank))
        self.base_min_norm = float(base_min_norm)
        self.base_proj_strength = float(base_proj_strength)
        self._cap_basis: dict[str, "torch.Tensor"] = {}
        self._cap_basis_signature: Optional[tuple] = None
        self.eps = 1e-8
        self._skip_gradient_projection = False
        self._collected_base_grads: dict[str, "torch.Tensor"] = {}
        self._expected_grad_count = 0
        self._current_base_grad_idx = 1

        self._register_gradient_hooks()

    def _build_capability_basis(self, name: str, grad_like: "torch.Tensor") -> Optional["torch.Tensor"]:
        """Return an orthonormal basis ``U_l`` for layer ``name`` shaped
        ``[D, r]`` with ``r <= base_max_rank``.

        Implements the Appendix description: stack candidate base gradients
        column-wise, run QR, drop columns whose post-orthogonalization norm
        is below ``base_min_norm``, and truncate to ``base_max_rank``.
        Cached per ``(id(base_grads_1), id(base_grads_2))`` so QR is run at
        most once per refresh.
        """
        signature = (
            id(self.base_grads_1) if self.base_grads_1 is not None else 0,
            id(self.base_grads_2) if self.base_grads_2 is not None else 0,
        )
        if self._cap_basis_signature != signature:
            self._cap_basis.clear()
            self._cap_basis_signature = signature

        if name in self._cap_basis:
            return self._cap_basis[name]

        cols: list["torch.Tensor"] = []
        for store in (self.base_grads_1, self.base_grads_2):
            if store is not None and name in store:
                vec = store[name]
                if vec is None:
                    continue
                cols.append(vec.to(device=grad_like.device, dtype=grad_like.dtype).reshape(-1))
        if not cols:
            self._cap_basis[name] = None
            return None

        # Stack as [D, k] then QR; this generalizes the rank-1 / rank-2
        # special cases to up to ``base_max_rank`` directions.
        mat = torch.stack(cols, dim=1)
        # Pre-normalize columns to keep numerics stable for tiny gradients.
        col_norms = torch.norm(mat, dim=0, keepdim=True)
        mat = mat / (col_norms + self.eps)
        try:
            q, r = torch.linalg.qr(mat, mode="reduced")
        except Exception:
            # Fall back to manual Gram-Schmidt on the unnormalized matrix.
            q, r = torch.linalg.qr(torch.stack(cols, dim=1), mode="reduced")
        # Drop directions whose effective norm (|R_ii|) is too small.
        diag = torch.abs(torch.diagonal(r))
        keep_mask = diag > self.base_min_norm
        if keep_mask.sum().item() == 0:
            self._cap_basis[name] = None
            return None
        q = q[:, keep_mask]
        # Cap rank.
        if q.shape[1] > self.base_max_rank:
            q = q[:, : self.base_max_rank]
        # Cache on CPU to keep GPU memory flat; will be moved per-step.
        self._cap_basis[name] = q.detach().cpu().contiguous()
        return self._cap_basis[name]

    def _project_off_basis(self, grad: "torch.Tensor", basis: "torch.Tensor") -> "torch.Tensor":
        """Apply ``g <- g - rho * U (U^T g)`` from Eq. (Appendix)."""
        flat = grad.reshape(-1)
        u = basis.to(device=grad.device, dtype=grad.dtype)
        coeffs = u.t().matmul(flat)            # [r]
        proj = u.matmul(coeffs)                # [D]
        flat = flat - self.base_proj_strength * proj
        return flat.view_as(grad)

    def _register_gradient_hooks(self):
        model = getattr(self.model, "module", self.model)

        def make_hook(name):
            def hook(grad):
                if grad is None:
                    return grad

                # While the trainer is computing the capability anchor
                # gradient, the hook collects the raw gradient on CPU and
                # skips projection. Successive batches are accumulated.
                if self._skip_gradient_projection:
                    if name not in self._collected_base_grads:
                        self._collected_base_grads[name] = grad.detach().clone().cpu()
                    else:
                        grad_cpu = grad.detach().clone().cpu()
                        self._collected_base_grads[name] = self._collected_base_grads[name] + grad_cpu
                        del grad_cpu
                    return grad

                has_base_1 = self.base_grads_1 is not None and name in self.base_grads_1
                has_base_2 = self.base_grads_2 is not None and name in self.base_grads_2
                has_single_base = self.base_grads is not None and name in self.base_grads
                if not (has_base_1 or has_single_base):
                    return grad

                # Default path: project the personality gradient off the
                # QR-orthonormalized capability subspace (rank <=
                # base_max_rank) with strength rho.
                if self.base_method == "orthogonal_projection":
                    basis = self._build_capability_basis(name, grad)
                    if basis is None:
                        return grad
                    return self._project_off_basis(grad, basis)

                # Legacy two-anchor branches retained for backwards
                # compatibility; not used by the published main results.
                if has_base_1 and has_base_2:
                    g_base_1 = self.base_grads_1[name].to(device=grad.device, dtype=grad.dtype)
                    g_base_2 = self.base_grads_2[name].to(device=grad.device, dtype=grad.dtype)
                    norm_1 = torch.norm(g_base_1) + self.eps
                    u1 = g_base_1 / norm_1
                    dot_12 = torch.sum(g_base_2 * u1)
                    g_base_2_perp = g_base_2 - dot_12 * u1
                    norm_2_perp = torch.norm(g_base_2_perp) + self.eps
                    if norm_2_perp < 1e-6:
                        u2 = torch.zeros_like(u1)
                    else:
                        u2 = g_base_2_perp / norm_2_perp
                    proj_u1 = torch.sum(grad * u1) * u1
                    proj_u2 = torch.sum(grad * u2) * u2
                    grad_plane = proj_u1 + proj_u2
                    grad_perp = grad - grad_plane
                    if self.base_method == "plane_projection":
                        grad.copy_(grad_plane)
                    elif self.base_method == "both":
                        pass
                    else:
                        grad.copy_(grad_perp)
                    return grad

                # Single-anchor variant retained for the threshold rule.
                base_grad_cpu = (
                    self.base_grads_1[name] if has_base_1 else self.base_grads[name]
                )
                g_base = base_grad_cpu.to(device=grad.device, dtype=grad.dtype)
                if self.base_method == "threshold":
                    dot_product = torch.sum(grad * g_base)
                    norm_grad = torch.norm(grad) + self.eps
                    norm_base = torch.norm(g_base) + self.eps
                    cos_theta = dot_product / (norm_grad * norm_base)
                    if cos_theta < 0:
                        norm_base_sq = torch.sum(g_base * g_base) + self.eps
                        grad.sub_((dot_product / norm_base_sq) * g_base)
                    elif cos_theta > 0:
                        grad.mul_(self.base_scale)
                return grad

            return hook

        for name, param in model.named_parameters():
            if param.requires_grad:
                param.register_hook(make_hook(name))

    def start_base_grads_collection(self, base_grad_idx=1):
        """Reset the collection buffer ahead of an anchor pass.

        ``base_grad_idx`` selects which slot
        :meth:`finalize_base_grads_collection` will write into (1 for the
        primary anchor, 2 for the secondary anchor used by two-anchor
        variants).
        """
        self._collected_base_grads = {}
        self._current_base_grad_idx = base_grad_idx
        model = getattr(self.model, "module", self.model)
        self._expected_grad_count = sum(
            1 for name, param in model.named_parameters() if param.requires_grad
        )

    def finalize_base_grads_collection(self):
        """Aggregate, normalize, and install the collected anchor gradients.

        Across distributed ranks the raw per-parameter sums are averaged
        via ``all_reduce``; each parameter's tensor is then L2-normalized
        and stored back to ``self.base_grads_1`` or ``self.base_grads_2``
        according to ``_current_base_grad_idx``.
        """
        import torch.distributed as dist

        if not self._collected_base_grads:
            if self._current_base_grad_idx == 1:
                return self.base_grads_1 if self.base_grads_1 else self.base_grads
            return self.base_grads_2

        new_base_grads = {}
        for name, grad in self._collected_base_grads.items():
            if grad is None:
                continue

            if dist.is_initialized():
                if not hasattr(self, "_reference_device"):
                    model = getattr(self.model, "module", self.model)
                    self._reference_device = next(model.parameters()).device
                grad_gpu = grad.to(device=self._reference_device)
                dist.all_reduce(grad_gpu, op=dist.ReduceOp.SUM)
                grad_gpu = grad_gpu / dist.get_world_size()
                grad = grad_gpu.cpu()
                del grad_gpu

            norm = torch.norm(grad)
            if norm > 1e-10:
                new_base_grads[name] = grad / (norm + 1e-10)

        if new_base_grads:
            if self._current_base_grad_idx == 1:
                self.base_grads_1 = new_base_grads
                self.base_grads = new_base_grads
            else:
                self.base_grads_2 = new_base_grads
            self._collected_base_grads = {}

        if self._current_base_grad_idx == 1:
            return self.base_grads_1 if self.base_grads_1 else self.base_grads
        return self.base_grads_2
