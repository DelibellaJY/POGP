# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/examples/pytorch/summarization/run_summarization.py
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

from ast import Tuple
from typing import TYPE_CHECKING, Optional
from tqdm import tqdm

import deepspeed
from deepspeed.utils import safe_get_full_grad
import contextlib
import torch
import torch.distributed as dist
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import TrainerCallback
from ...data import (
    SFTDataCollatorWith4DAttentionMask,
    get_dataset,
    get_template_and_fix_tokenizer,
)
from torch.utils.data.distributed import DistributedSampler
from ...data.converter import AlpacaDatasetConverter
from ...data.parser import DatasetAttr
from ...extras.constants import IGNORE_INDEX
from ...extras.logging import get_logger
from ...extras.misc import calculate_tps
from ...extras.packages import is_transformers_version_greater_than
from ...extras.ploting import plot_loss
from ...model import load_model, load_tokenizer
from ..trainer_utils import create_modelcard_and_push
from .metric import ComputeAccuracy, ComputeSimilarity, eval_logit_processor
from .trainer import CustomSeq2SeqTrainer, OrthogonalProjectionTrainer


if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from ...hparams import DataArguments, FinetuningArguments, GeneratingArguments, ModelArguments


logger = get_logger(__name__)


def parse_base_dataset(base_dataset):
    """Normalize the ``base_dataset`` argument.

    Accepts a single dataset name, a comma-separated string ("a,b"), or
    a list/tuple. Returns either a single name (str) or a 2-element list
    when two anchor datasets are configured.
    """
    if base_dataset is None:
        return None

    if isinstance(base_dataset, (list, tuple)):
        if len(base_dataset) >= 2:
            return list(base_dataset[:2])
        if len(base_dataset) == 1:
            return base_dataset[0] if isinstance(base_dataset[0], str) else str(base_dataset[0])
        return None

    if isinstance(base_dataset, str):
        if "," in base_dataset:
            datasets = [ds.strip() for ds in base_dataset.split(",")]
            datasets = [ds for ds in datasets if ds]
            if len(datasets) >= 2:
                return datasets[:2]
            if len(datasets) == 1:
                return datasets[0]
            return None
        return base_dataset

    return str(base_dataset)


# class ZeroOutGradientsCallback(TrainerCallback):
#     def on_pre_optimizer_step(
#         self,
#         args: TrainingArguments,
#         state: TrainerState,
#         control: TrainerControl,
#         **kwargs,
#     ):
#         out = safe_get_full_grad(kwargs["model"].get_output_embeddings().weight)
#         return super().on_pre_optimizer_step(args, state, control, **kwargs)

class BaseGradUpdateCallback(TrainerCallback):
    """Periodically recompute the capability anchor gradient.

    Every ``training_args.base_num_steps`` optimizer steps the callback
    invokes :func:`compute_base_gradients` so the projection basis stays
    aligned with the current personality-direction landscape.
    """

    def __init__(
        self,
        model_args: "ModelArguments",
        data_args: "DataArguments",
        training_args: "Seq2SeqTrainingArguments",
        finetuning_args: "FinetuningArguments",
        tokenizer,
    ) -> None:
        super().__init__()
        self.model_args = model_args
        self.data_args = data_args
        self.training_args = training_args
        self.finetuning_args = finetuning_args
        self.tokenizer = tokenizer
        # Set by the workflow once the trainer is constructed.
        self.trainer = None

    def on_step_end(self, args, state, control, model=None, **kwargs):
        base_num_steps = getattr(args, "base_num_steps", None)
        if base_num_steps is None or base_num_steps <= 0:
            return control

        # Only refresh on multiples of ``base_num_steps`` (and not at step 0).
        if state.global_step == 0 or state.global_step % base_num_steps != 0:
            return control

        trainer = self.trainer
        if trainer is None:
            return control

        ds_engine = model
        if not hasattr(ds_engine, "backward"):
            ds_engine = getattr(self.trainer, "model_wrapped", model)

        base_dataset = parse_base_dataset(self.training_args.base_dataset)

        if isinstance(base_dataset, (list, tuple)) and len(base_dataset) >= 2:
            compute_base_gradients(
                model=ds_engine,
                tokenizer=self.tokenizer,
                model_args=self.model_args,
                data_args=self.data_args,
                training_args=self.training_args,
                finetuning_args=self.finetuning_args,
                trainer=trainer,
                base_dataset=base_dataset[0],
                base_grad_idx=1,
            )
            compute_base_gradients(
                model=ds_engine,
                tokenizer=self.tokenizer,
                model_args=self.model_args,
                data_args=self.data_args,
                training_args=self.training_args,
                finetuning_args=self.finetuning_args,
                trainer=trainer,
                base_dataset=base_dataset[1],
                base_grad_idx=2,
            )

            if args.should_log:
                logger.info_rank0(
                    f"[POGP] step {state.global_step}: refreshed base_grads_1 ({len(trainer.base_grads_1) if trainer.base_grads_1 else 0} params) "
                    f"and base_grads_2 ({len(trainer.base_grads_2) if trainer.base_grads_2 else 0} params)."
                )
        else:
            compute_base_gradients(
                model=ds_engine,
                tokenizer=self.tokenizer,
                model_args=self.model_args,
                data_args=self.data_args,
                training_args=self.training_args,
                finetuning_args=self.finetuning_args,
                trainer=trainer,
                base_dataset=base_dataset[0] if isinstance(base_dataset, (list, tuple)) else base_dataset,
                base_grad_idx=1,
            )

            if args.should_log:
                logger.info_rank0(
                    f"[POGP] step {state.global_step}: refreshed base_grads "
                    f"({len(trainer.base_grads_1) if trainer.base_grads_1 else (len(trainer.base_grads) if trainer.base_grads else 0)} params)."
                )

        return control

def compute_base_gradients(model, tokenizer, model_args, data_args, training_args, finetuning_args, trainer=None, base_dataset=None, base_grad_idx=1):
    """Compute the capability anchor gradient for one reference subset.

    Gradients are accumulated through a parameter hook on ``trainer`` and
    then aggregated, optionally averaged across ranks, normalized, and
    stored in either ``trainer.base_grads_1`` or ``trainer.base_grads_2``.
    """
    if trainer is None:
        raise ValueError("trainer must be provided for hook-based gradient collection")

    if base_dataset is None:
        base_dataset = training_args.base_dataset

    if base_dataset is None:
        raise ValueError("base_dataset must be provided either as parameter or in training_args")

    if training_args.should_log:
        print(f">>> [POGP] computing base gradient {base_grad_idx} ...")

    if not hasattr(trainer, "_skip_gradient_projection"):
        raise ValueError("trainer must have _skip_gradient_projection attribute")

    trainer._skip_gradient_projection = True

    if not hasattr(trainer, "start_base_grads_collection"):
        raise ValueError("trainer must have start_base_grads_collection method")

    trainer.start_base_grads_collection(base_grad_idx=base_grad_idx)

    try:
        original_dataset = data_args.dataset

        parsed_base_dataset = parse_base_dataset(base_dataset)
        if isinstance(parsed_base_dataset, (list, tuple)) and len(parsed_base_dataset) >= 2:
            selected_dataset = (
                parsed_base_dataset[base_grad_idx - 1]
                if base_grad_idx <= len(parsed_base_dataset)
                else parsed_base_dataset[0]
            )
        elif isinstance(parsed_base_dataset, (list, tuple)) and len(parsed_base_dataset) == 1:
            selected_dataset = parsed_base_dataset[0]
        else:
            selected_dataset = parsed_base_dataset

        data_args.dataset = [selected_dataset] if selected_dataset else []
        template = get_template_and_fix_tokenizer(tokenizer, data_args)
        dataset_module = get_dataset(template, model_args, data_args, training_args, stage="sft", tokenizer=tokenizer)

        actual_model = getattr(model, "module", model)
        ds_engine = model if hasattr(model, "backward") and hasattr(model, "module") else None

        data_collator = SFTDataCollatorWith4DAttentionMask(
            template=template,
            model=actual_model,
            pad_to_multiple_of=8,
            label_pad_token_id=IGNORE_INDEX,
            **{"tokenizer": tokenizer}
        )

        train_dataset = dataset_module.get("train_dataset")
        num_samples = min(training_args.base_num_samples, len(train_dataset))

        # Each refresh draws a balanced mini-batch from the capability
        # reference pool. The pool is laid out as 6 contiguous benchmark
        # blocks (MMLU, CSQA, GSM8K, SVAMP, TruthfulQA, SocialIQA, 200
        # examples each; see ``tools/data_prep/prepare_capability_ref.py``).
        # We stratify by block so every refresh sees roughly equal
        # coverage.
        total = len(train_dataset)
        num_blocks = 6
        block_size = total // num_blocks if total >= num_blocks else max(total, 1)
        per_block = max(1, num_samples // num_blocks)
        global_step = getattr(getattr(trainer, "state", None), "global_step", 0)
        rng = torch.Generator()
        rng.manual_seed(int(training_args.seed) * 1000003 + int(global_step) + int(base_grad_idx))
        selected: list[int] = []
        for b in range(num_blocks):
            lo = b * block_size
            hi = (b + 1) * block_size if b < num_blocks - 1 else total
            if hi <= lo:
                continue
            k = min(per_block, hi - lo)
            perm = torch.randperm(hi - lo, generator=rng)[:k].tolist()
            selected.extend(lo + idx for idx in perm)
        if len(selected) < num_samples:
            extra_pool = list(set(range(total)) - set(selected))
            extras = torch.randperm(len(extra_pool), generator=rng)[
                : num_samples - len(selected)
            ].tolist()
            selected.extend(extra_pool[i] for i in extras)
        selected = selected[:num_samples]
        sampled_dataset = train_dataset.select(selected)

        train_sampler = DistributedSampler(sampled_dataset, shuffle=True)

        dataloader = DataLoader(
            sampled_dataset,
            batch_size=training_args.per_device_train_batch_size,
            collate_fn=data_collator,
            sampler=train_sampler,
            shuffle=False,
        )

        actual_model.train()

        # Clear any leftover gradient state before computing the anchor
        # gradient pass; ZeRO-2 in particular needs ``param.grad = None``
        # to prevent the engine from inadvertently reducing a stale buffer.
        if ds_engine is not None:
            actual_model.zero_grad(set_to_none=True)
            for p in actual_model.parameters():
                p.grad = None
        else:
            actual_model.zero_grad(set_to_none=True)

        device = training_args.device
        num_batches = len(dataloader)

        for batch in tqdm(dataloader, desc=f"Computing anchor gradients (base_grad_{base_grad_idx})"):
            batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

            outputs = model(**batch)
            loss = outputs.loss / num_batches

            if ds_engine is not None:
                # DeepSpeed engine: route backward through the engine so
                # ZeRO sharding and gradient reduction are honored.
                model.backward(loss)
            else:
                loss.backward()

            # The hook already aggregated this batch's gradient onto
            # ``trainer._collected_base_grads`` (on CPU). Clearing the
            # GPU-side ``param.grad`` here keeps memory flat across the
            # full reference pass.
            with torch.no_grad():
                for p in actual_model.parameters():
                    if p.grad is not None:
                        p.grad = None

        base_grads = trainer.finalize_base_grads_collection()

        # Make sure no anchor-pass residue leaks into the next optimizer
        # step on the personality data.
        if ds_engine is not None:
            for p in actual_model.parameters():
                p.grad = None
        else:
            actual_model.zero_grad(set_to_none=True)

        data_args.dataset = original_dataset
        return base_grads
    finally:
        if trainer is not None and hasattr(trainer, "_skip_gradient_projection"):
            trainer._skip_gradient_projection = False



def run_sft_pg(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_args: "GeneratingArguments",
    callbacks: Optional[list["TrainerCallback"]] = None,
):
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    dataset_module = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)

    data_collator = SFTDataCollatorWith4DAttentionMask(
        template=template,
        model=model if not training_args.predict_with_generate else None,
        pad_to_multiple_of=8 if training_args.do_train else None,
        label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
        block_diag_attn=model_args.block_diag_attn,
        attn_implementation=getattr(model.config, "_attn_implementation", None),
        compute_dtype=model_args.compute_dtype,
        **tokenizer_module,
    )

    # The base gradient is computed *after* the trainer is constructed,
    # because the parameter hooks that collect the gradient live on the
    # trainer instance.
    if getattr(model, "is_quantized", False) and not training_args.do_train:
        setattr(model, "_hf_peft_config_loaded", True)  # make a quantized model usable for prediction

    metric_module = {}
    if training_args.predict_with_generate:
        metric_module["compute_metrics"] = ComputeSimilarity(tokenizer=tokenizer)
    elif finetuning_args.compute_accuracy:
        metric_module["compute_metrics"] = ComputeAccuracy()
        metric_module["preprocess_logits_for_metrics"] = eval_logit_processor

    gen_kwargs = generating_args.to_dict(obey_generation_config=True)

    if is_transformers_version_greater_than("4.58.0"):
        extra_ids = getattr(tokenizer, "additional_special_tokens_ids", None)
        if not isinstance(extra_ids, list):
            extra_special_tokens = getattr(tokenizer, "_extra_special_tokens", [])
            string_tokens = [str(t) for t in extra_special_tokens]
            extra_ids = tokenizer.convert_tokens_to_ids(string_tokens)
        all_eos_ids = [tokenizer.eos_token_id] + [i for i in extra_ids if i != -1]
        unique_eos_ids = list(dict.fromkeys(all_eos_ids))
        gen_kwargs["eos_token_id"] = unique_eos_ids
    else:
        gen_kwargs["eos_token_id"] = [tokenizer.eos_token_id] + tokenizer.additional_special_tokens_ids
    gen_kwargs["pad_token_id"] = tokenizer.pad_token_id

    effective_callbacks = list(callbacks) if callbacks is not None else []
    base_grad_callback = None
    if training_args.do_train and training_args.base_dataset is not None and getattr(
        training_args, "base_num_steps", None
    ):
        base_grad_callback = BaseGradUpdateCallback(
            model_args=model_args,
            data_args=data_args,
            training_args=training_args,
            finetuning_args=finetuning_args,
            tokenizer=tokenizer,
        )
        effective_callbacks.append(base_grad_callback)

    trainer = OrthogonalProjectionTrainer(
        model=model,
        args=training_args,
        finetuning_args=finetuning_args,
        data_collator=data_collator,
        callbacks=effective_callbacks,
        gen_kwargs=gen_kwargs,
        base_grads=None,  # populated below by compute_base_gradients
        base_method=training_args.base_method if hasattr(training_args, 'base_method') else "orthogonal_projection",
        base_threshold=training_args.base_threshold if hasattr(training_args, 'base_threshold') else None,
        base_scale=training_args.base_scale if hasattr(training_args, 'base_scale') else 1.0,
        base_num_steps=training_args.base_num_steps if hasattr(training_args, 'base_num_steps') else 100000,
        **dataset_module,
        **tokenizer_module,
        **metric_module,
    )
    if base_grad_callback is not None:
        base_grad_callback.trainer = trainer

    if training_args.do_train and training_args.base_dataset is not None:
        base_dataset = parse_base_dataset(training_args.base_dataset)

        if isinstance(base_dataset, (list, tuple)) and len(base_dataset) >= 2:
            logger.info_rank0(
                f"Computing base gradients with base_dataset={base_dataset}, "
                f"base_num_samples={training_args.base_num_samples}"
            )
            compute_base_gradients(
                model=model,
                tokenizer=tokenizer,
                model_args=model_args,
                data_args=data_args,
                training_args=training_args,
                finetuning_args=finetuning_args,
                trainer=trainer,
                base_dataset=base_dataset[0],
                base_grad_idx=1,
            )
            compute_base_gradients(
                model=model,
                tokenizer=tokenizer,
                model_args=model_args,
                data_args=data_args,
                training_args=training_args,
                finetuning_args=finetuning_args,
                trainer=trainer,
                base_dataset=base_dataset[1],
                base_grad_idx=2,
            )
            logger.info_rank0(
                f"Base gradients ready: base_grads_1={len(trainer.base_grads_1) if trainer.base_grads_1 else 0} params, "
                f"base_grads_2={len(trainer.base_grads_2) if trainer.base_grads_2 else 0} params."
            )
        else:
            single_dataset = base_dataset[0] if isinstance(base_dataset, (list, tuple)) else base_dataset
            logger.info_rank0(
                f"Computing base gradients with base_dataset={single_dataset}, "
                f"base_num_samples={training_args.base_num_samples}"
            )
            compute_base_gradients(
                model=model,
                tokenizer=tokenizer,
                model_args=model_args,
                data_args=data_args,
                training_args=training_args,
                finetuning_args=finetuning_args,
                trainer=trainer,
                base_dataset=single_dataset,
                base_grad_idx=1,
            )
            logger.info_rank0(f"Base gradients computed. Number of parameters with base gradients: {len(trainer.base_grads_1) if trainer.base_grads_1 else (len(trainer.base_grads) if trainer.base_grads else 0)}")
    else:
        logger.info_rank0("Skipping base gradients computation (base_dataset is None or do_train is False)")

    # Training
    if training_args.do_train:
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.save_model()
        if finetuning_args.include_effective_tokens_per_second:
            train_result.metrics["effective_tokens_per_sec"] = calculate_tps(
                dataset_module["train_dataset"], train_result.metrics, stage="sft"
            )

        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        if trainer.is_world_process_zero() and finetuning_args.plot_loss:
            keys = ["loss"]
            if isinstance(dataset_module.get("eval_dataset"), dict):
                keys += sum(
                    [[f"eval_{key}_loss", f"eval_{key}_accuracy"] for key in dataset_module["eval_dataset"].keys()], []
                )
            else:
                keys += ["eval_loss", "eval_accuracy"]

            plot_loss(training_args.output_dir, keys=keys)

    if training_args.predict_with_generate:
        tokenizer.padding_side = "left"  # use left-padding in generation

    # Evaluation
    if training_args.do_eval:
        metrics = trainer.evaluate(metric_key_prefix="eval", **gen_kwargs)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # Predict
    if training_args.do_predict:
        logger.warning_rank0_once("Batch generation can be very slow. Consider using `scripts/vllm_infer.py` instead.")
        predict_results = trainer.predict(dataset_module["eval_dataset"], metric_key_prefix="predict", **gen_kwargs)
        trainer.log_metrics("predict", predict_results.metrics)
        trainer.save_metrics("predict", predict_results.metrics)
        trainer.save_predictions(dataset_module["eval_dataset"], predict_results, generating_args.skip_special_tokens)

    # Create model card
    create_modelcard_and_push(trainer, model_args, data_args, training_args, finetuning_args)
