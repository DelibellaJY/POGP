# POGP: Personality-Orthogonal Gradient Projection

POGP is a personality alignment method that aligns large language models
to a target Big Five personality trait while preserving the model's
general capabilities. The optimizer-side gradient projection in POGP
operates on top of standard SFT and DPO, yielding **POGP-SFT** and
**POGP-DPO**. Backbone parameters remain frozen; only LoRA parameters
are updated.

This repository contains the full pipeline used to produce the headline
results in the paper: data preparation, configuration generation,
training, personality and capability evaluation, and table aggregation.

## Quick start

```bash
# 0. Install
pip install -r requirements.txt
pip install -e .
export MODEL_DIR=/path/to/models   # contains Llama-3.1-8B-Instruct/, Qwen2.5-7B-Instruct/

# 1. One-time data prep
python tools/data_prep/prepare_capability_ref.py

# 2. Reproduce one cell: (Llama, POGP-SFT, openness, high) on 8 GPUs
bash scripts/train/run_pogp_sft.sh   llama3.1-8b-instruct openness high 8
bash scripts/inference/run_inference.sh \
    llama3.1-8b-instruct pogp_sft openness high --eval all

# 3. Aggregate
python eval/aggregate/compute_metrics.py --backbone llama3.1-8b-instruct
python eval/aggregate/build_table.py     --backbone llama3.1-8b-instruct
```

For the full table (110 cells per backbone):

```bash
bash scripts/run_all/run_all_pipeline.sh llama3.1-8b-instruct all --num_gpus 8
bash scripts/run_all/run_all_pipeline.sh qwen2.5-7b-instruct  all --num_gpus 8
```

## Hardware

The published results were produced on **8 x NVIDIA A800 80GB**. With
that configuration the effective batch size of 64 is reached via
`per_device_train_batch_size * gradient_accumulation_steps * num_gpus`
(SFT: 4 * 2 * 8 = 64; DPO: 2 * 4 * 8 = 64). Smaller clusters can be
used by adjusting `gradient_accumulation_steps`.

## Methods covered

| Category               | Method        | Stage / launcher                                |
|------------------------|---------------|-------------------------------------------------|
| Unedited               | base          | inference only                                  |
| Prompting              | prompt_inst   | system prompt only                              |
|                        | prompt_demo   | system + few-shot demonstrations                |
|                        | p2            | persona-adaptive template (Jiang et al. 2023)   |
| Representation steering| vector_injection | activation steering hook (`tools/representation/extract_vectors.py`) |
| Post-training          | sft           | LoRA SFT, 3 epochs                              |
|                        | dpo           | LoRA DPO over the SFT checkpoint, 1 epoch       |
| Capability preserving  | replay_sft    | SFT with 90/10 personality-vs-capability replay |
|                        | anchor        | SFT + L2 anchor regularizer (lambda = 0.01)     |
| **POGP**               | **pogp_sft**  | LoRA SFT with gradient projection (`stage: sft_pg`) |
|                        | **pogp_dpo**  | LoRA DPO with gradient projection (`stage: dpo_pg`) |

Each non-base method is trained independently for 10 personality cells
(5 traits x {high, low}). Each `base` run is shared across the cells of
its backbone.

## Repository layout

```
.
├── configs/                # Per-(backbone, method, trait, level) YAMLs
│   ├── llama3.1-8b-instruct/
│   ├── qwen2.5-7b-instruct/
│   └── _smoke/             # CPU-only smoke configs
├── data/
│   ├── big5_chat/          # BIG5-CHAT personality SFT and DPO splits
│   ├── capability_ref/     # POGP capability reference pool (6 benchmarks x 200)
│   └── dataset_info.json   # LlamaFactory dataset registry
├── eval/
│   ├── personality/        # BFI + IPIP-NEO evaluators
│   ├── capability/         # MMLU, CSQA, GSM8K, SVAMP, TruthfulQA, SocialIQA
│   └── aggregate/          # Pers./Avg.Cap./PAT computation and table rendering
├── output/                 # All run artifacts land here
├── scripts/
│   ├── train/              # 6 training launchers (SFT, DPO, Replay-SFT, Anchor, POGP-SFT, POGP-DPO)
│   ├── inference/          # Unified inference + LoRA adapter loader
│   └── run_all/            # End-to-end orchestration over all cells
├── src/llamafactory/       # LlamaFactory training core (POGP adds train/sft_pg, train/dpo_pg)
└── tools/
    ├── config/             # YAML cascade loader and config generator
    ├── data_prep/          # prepare_capability_ref.py
    ├── inference/          # backend.py (5 backends + smoke mock)
    ├── anchor/             # AnchorRegCallback used by the Anchor baseline
    ├── representation/     # Vector injection vector extractor
    └── diagnostics/        # check_pipeline.py preflight
```

## POGP at a glance

POGP modifies the optimizer step. Before each update, the raw
personality gradient on every LoRA parameter is projected away from a
capability-sensitive subspace estimated from a held-out capability
reference pool. For layer `l` with raw personality gradient
`g_per,l` and orthonormal capability basis `U_l`,

```
~g_per,l = g_per,l - rho * U_l * (U_l^T * g_per,l)
```

* The capability basis is rebuilt every 20 optimizer steps from a
  balanced mini-batch of 60 reference examples (10 per benchmark).
* `U_l` is constructed via reduced QR; columns whose effective norm
  falls below 1e-6 are discarded; the maximum rank per layer is 3.
* Projection strength rho = 1.0 in all main experiments.

Implementation lives in:

* `src/llamafactory/train/_capability_subspace.py` - pure-torch QR + projection
* `src/llamafactory/train/sft_pg/` - POGP-SFT trainer and workflow
* `src/llamafactory/train/dpo_pg/` - POGP-DPO trainer and workflow

## Per-cell output contract

Every trained or evaluated cell produces:

```
output/{backbone}/{method}/{trait}_{level}/
├── manifest.json
├── train.log                                # only for trained methods
├── personality/
│   ├── bfi_raw.jsonl                        # 44 prompts x 5 seeds
│   ├── bfi_scores.json
│   ├── ipip_neo_raw.jsonl                   # 120 prompts x 5 seeds
│   ├── ipip_neo_scores.json
│   ├── parsing_errors.json
│   └── summary.json
└── capability/
    ├── {benchmark}_predictions.jsonl        # 200 sample prompts + responses
    ├── {benchmark}_score.json
    └── summary.json
```

Aggregation produces:

```
output/{backbone}/_aggregated/
├── per_run_metrics.json
├── table_narrow.{md,csv,tex}
└── table_wide.{md,csv,tex}
```

## Citation

If you build on POGP, please cite the accompanying paper.

## License

Apache License 2.0; see [LICENSE](LICENSE). The training core is forked
from [LlamaFactory](https://github.com/hiyouga/LLaMA-Factory).
