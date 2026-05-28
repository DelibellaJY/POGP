"""Materialize ``configs/_smoke/{method}/smoke.yaml`` for every method.

Smoke configs cap dataset size, epochs, and disable bf16/deepspeed so the
pipeline runs on a CPU laptop in well under 5 minutes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

METHODS = ("base", "prompt_inst", "prompt_demo", "p2", "vector_injection",
           "sft", "dpo", "replay_sft", "anchor", "pogp_sft", "pogp_dpo")


def _smoke_config(method: str) -> dict:
    cfg: dict = {
        "llamafactory": {
            "max_samples": 8,
            "num_train_epochs": 1,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "bf16": False,
            # remove deepspeed by setting it to null; loader drops nulls.
            "deepspeed": None,
            "save_strategy": "no",
            "logging_steps": 1,
        }
    }
    if method in ("pogp_sft", "pogp_dpo"):
        cfg["pogp"] = {
            "base_num_samples": 8,
            "base_num_steps": 2,
        }
    return cfg


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--repo_root", default=".", type=Path)
    args = p.parse_args()
    root = args.repo_root.resolve()

    for method in METHODS:
        cfg = _smoke_config(method)
        target = root / "configs" / "_smoke" / method / "smoke.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(cfg, sort_keys=True, default_flow_style=False)
        if not target.exists() or target.read_text(encoding="utf-8") != text:
            target.write_text(text, encoding="utf-8")
        print(f"[INFO] Wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
