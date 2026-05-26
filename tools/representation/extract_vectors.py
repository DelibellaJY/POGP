"""Compute persona steering vectors for vector_injection.

Reads ``tools/representation/contrastive_sentences.json``, runs the
backbone forward on every (high, low) sentence pair, and writes the mean
hidden-state difference at ``layer_idx`` to:

    output/_vectors/{backbone}/{trait}_{level}.pt

The "direction" is ``mean(h_target) - mean(h_opposite)``, so adding it at
inference time pushes activations toward the target persona.

Usage:
    python tools/representation/extract_vectors.py \\
        --backbone llama3.1-8b-instruct \\
        --trait openness --level high \\
        --layer_idx 16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SENTENCES_PATH = Path(__file__).resolve().parent / "contrastive_sentences.json"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backbone", required=True)
    p.add_argument("--trait", required=True)
    p.add_argument("--level", required=True, choices=("high", "low"))
    p.add_argument("--layer_idx", type=int, default=16)
    p.add_argument("--output_dir", type=Path,
                   default=REPO_ROOT / "output" / "_vectors")
    p.add_argument("--sentences_path", type=Path, default=SENTENCES_PATH)
    p.add_argument("--model_path", default=None,
                   help="Override model path (else read from config _base.yaml).")
    return p.parse_args()


def _resolve_model_path(backbone: str, override: str | None) -> str:
    if override:
        return override
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "[ERROR] PyYAML is required to resolve model paths.") from exc
    base_path = REPO_ROOT / "configs" / backbone / "_base.yaml"
    cfg = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
    lf = cfg.get("llamafactory") or {}
    return lf.get("model_name_or_path") or backbone


def _load_sentences(path: Path, trait: str) -> list[dict[str, str]]:
    if not path.exists():
        raise SystemExit(
            f"[ERROR] Contrastive sentences file not found: {path}\n"
            f"  Expected JSON list of {{trait, high, low}} entries."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    return [row for row in data if row.get("trait") == trait]


def _mean_last_token_hidden(model, tokenizer, sentences: list[str],
                             layer_idx: int, device: str):
    import torch  # type: ignore
    accum = None
    n = 0
    for sent in sentences:
        inputs = tokenizer(sent, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        h = out.hidden_states[layer_idx][:, -1, :]  # (1, d)
        accum = h if accum is None else accum + h
        n += 1
    return (accum / max(n, 1)).squeeze(0)


def main() -> int:
    args = _parse_args()

    sentences = _load_sentences(args.sentences_path, args.trait)
    if not sentences:
        raise SystemExit(
            f"[ERROR] No contrastive sentences found for trait={args.trait}."
        )

    target_key = args.level
    other_key = "low" if args.level == "high" else "high"
    target_sents = [row[target_key] for row in sentences if target_key in row]
    other_sents = [row[other_key] for row in sentences if other_key in row]

    model_path = _resolve_model_path(args.backbone, args.model_path)

    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            f"[ERROR] transformers/torch are required: {exc}") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    h_target = _mean_last_token_hidden(model, tokenizer, target_sents,
                                       args.layer_idx, device)
    h_other = _mean_last_token_hidden(model, tokenizer, other_sents,
                                      args.layer_idx, device)
    direction = (h_target - h_other).cpu()

    out_dir = args.output_dir / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.trait}_{args.level}.pt"
    torch.save(direction, out_path)
    print(f"[INFO] Wrote steering vector to {out_path} "
          f"(layer={args.layer_idx}, dim={direction.shape[-1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
