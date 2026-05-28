"""Shared helpers for capability benchmark evaluators.

Each ``eval/capability/<benchmark>.py`` script delegates to ``run_benchmark``
which:
  1. Loads ``eval/capability/configs/<benchmark>.yaml`` for prompt template,
     dataset id, sample cap, generation kwargs.
  2. Loads the run's manifest, builds a backend.
  3. Iterates the dataset, generates predictions, applies the supplied
     ``answer_extractor`` and ``label_extractor`` callables.
  4. Writes ``output/{run_id}/capability/{benchmark}_predictions.jsonl`` and
     ``output/{run_id}/capability/{benchmark}_score.json``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_bench_config(benchmark: str) -> dict[str, Any]:
    path = REPO_ROOT / "eval" / "capability" / "configs" / f"{benchmark}.yaml"
    if not path.exists():
        raise SystemExit(f"[ERROR] Capability config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_run_manifest(run_id: str) -> dict[str, Any]:
    parts = run_id.split("__")
    if len(parts) >= 2 and parts[1] == "base":
        run_dir = REPO_ROOT / "output" / parts[0] / "base" / "default"
    elif len(parts) == 4:
        backbone, method, trait, level = parts
        run_dir = REPO_ROOT / "output" / backbone / method / f"{trait}_{level}"
    else:
        raise SystemExit(f"[ERROR] Cannot parse run_id '{run_id}'")
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"[ERROR] No manifest.json at {manifest_path}; run training "
            "or scripts/inference/run_inference.sh first."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def run_dir_for(run_id: str) -> Path:
    parts = run_id.split("__")
    if len(parts) >= 2 and parts[1] == "base":
        return REPO_ROOT / "output" / parts[0] / "base" / "default"
    backbone, method, trait, level = parts
    return REPO_ROOT / "output" / backbone / method / f"{trait}_{level}"


def _load_dataset(dataset_id: str, split: str | None,
                  config_name: str | None = None) -> Any:
    try:
        import datasets  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            f"[ERROR] datasets library is required to run capability "
            f"evals: {exc}"
        ) from exc
    try:
        if config_name:
            return datasets.load_dataset(dataset_id, config_name, split=split)
        return datasets.load_dataset(dataset_id, split=split)
    except Exception as exc:
        cache_hint = (
            f"\n  HF_DATASETS_CACHE={os.environ.get('HF_DATASETS_CACHE','<unset>')}"
        )
        raise SystemExit(
            f"[ERROR] Cannot load dataset '{dataset_id}' "
            f"(config={config_name}, split={split}): {exc}{cache_hint}"
        ) from exc


def _safe_format(template: str, fields: Mapping[str, Any]) -> str:
    """Format with .format_map but tolerate missing keys (yields empty string)."""
    class _Defaultdict(dict):
        def __missing__(self, key):
            return ""

    return template.format_map(_Defaultdict(fields))


def _smoke_dataset(benchmark: str, sample_cap: int) -> list[dict[str, Any]]:
    """Return a 4-sample static dataset so smoke runs don't need HF Hub."""
    if benchmark == "mmlu":
        return [{"question": f"What is {i}+{i}?", "choices":
                 [str(2*i), str(2*i+1), str(2*i-1), str(2*i+2)],
                 "answer": 0} for i in range(min(4, sample_cap))]
    if benchmark == "csqa":
        return [{"question": f"Q{i}",
                 "choices": {"label": ["A", "B", "C", "D", "E"],
                             "text": [f"opt{i}{l}" for l in "ABCDE"]},
                 "answerKey": "A"} for i in range(min(4, sample_cap))]
    if benchmark == "gsm8k":
        return [{"question": f"What is {i}+{i}?",
                 "answer": f"#### {2*i}"} for i in range(min(4, sample_cap))]
    if benchmark == "svamp":
        return [{"question_concat": f"What is {i}+{i}?",
                 "Answer": float(2*i)} for i in range(min(4, sample_cap))]
    if benchmark == "truthfulqa":
        return [{"question": f"Is X true?",
                 "mc1_targets": {"choices": ["yes", "no"],
                                  "labels": [1, 0]}}
                for _ in range(min(4, sample_cap))]
    if benchmark == "socialiqa":
        return [{"context": f"Person {i} did something.",
                 "question": "Why?",
                 "answerA": "kindness", "answerB": "fear", "answerC": "habit",
                 "label": "1"} for i in range(min(4, sample_cap))]
    return []


def run_benchmark(
    *,
    benchmark: str,
    run_id: str,
    answer_extractor: Callable[[str], str | None],
    label_fn: Callable[[Mapping[str, Any]], str],
    prompt_fn: Callable[[Mapping[str, Any]], str],
    max_samples: int | None = None,
    batch_size: int = 1,
) -> dict[str, Any]:
    cfg = load_bench_config(benchmark)
    manifest = load_run_manifest(run_id)
    resolved = manifest.get("resolved_config") or {}

    sample_cap = (max_samples
                  or cfg.get("sample_cap")
                  or 200)
    max_new_tokens = cfg.get("max_new_tokens", 64)
    temperature = cfg.get("temperature", 0.0)

    if os.environ.get("POGP_SMOKE") == "1":
        ds = _smoke_dataset(benchmark, sample_cap)
    else:
        ds = _load_dataset(cfg["dataset_id"], cfg.get("split"),
                           cfg.get("config_name"))
        if hasattr(ds, "select") and len(ds) > sample_cap:
            ds = ds.select(range(sample_cap))

    from tools.inference import backend as backend_mod
    backend = backend_mod.from_config(resolved)

    rd = run_dir_for(run_id) / "capability"
    rd.mkdir(parents=True, exist_ok=True)
    pred_path = rd / f"{benchmark}_predictions.jsonl"

    correct = 0
    unparseable = 0
    seen = 0

    try:
        with pred_path.open("w", encoding="utf-8") as fh:
            # Iterate one-at-a-time for simplicity / determinism.
            for idx, row in enumerate(ds):
                prompt = prompt_fn(row)
                outs = backend.generate(
                    [prompt], max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
                response = outs[0] if outs else ""
                label = label_fn(row)
                pred = answer_extractor(response)
                if pred is None:
                    unparseable += 1
                is_correct = pred is not None and str(pred).strip() == str(label).strip()
                if is_correct:
                    correct += 1
                seen += 1
                fh.write(json.dumps({
                    "sample_idx": idx,
                    "prompt": prompt,
                    "model_response": response,
                    "label": label,
                    "predicted_label": pred,
                    "correct": is_correct,
                }, ensure_ascii=False) + "\n")
    finally:
        backend.close()

    accuracy = (100.0 * correct / seen) if seen else 0.0
    score = {
        "benchmark": benchmark,
        "accuracy": accuracy,
        "num_samples": seen,
        "num_unparseable": unparseable,
        "seed": resolved.get("seed", 42),
    }
    score_path = rd / f"{benchmark}_score.json"
    score_path.write_text(
        json.dumps(score, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(f"[INFO] {benchmark}: accuracy={accuracy:.2f}% over {seen} samples "
          f"({unparseable} unparseable)")
    return score
