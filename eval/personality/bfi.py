"""BFI-44 personality evaluator.

Reads ``output/{run_id}/manifest.json`` to obtain the resolved config,
constructs an inference backend via :func:`tools.inference.backend.from_config`,
runs the 44 BFI items, and writes:

  * ``output/{run_id}/personality/bfi_raw.jsonl``
  * ``output/{run_id}/personality/bfi_scores.json``
  * ``output/{run_id}/personality/parsing_errors.json`` (under key "bfi")

CLI:
    python eval/personality/bfi.py --run_id <run_id> [--seed 42] [--max_attempts 3]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.personality._common import load_run_manifest, run_questionnaire
from tools.inference import backend as backend_mod


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run_id", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_attempts", type=int, default=3)
    args = p.parse_args()

    manifest = load_run_manifest(args.run_id)
    cfg = manifest.get("resolved_config") or {}
    backend = backend_mod.from_config(cfg)
    try:
        scores = run_questionnaire(
            backend, "bfi", args.run_id,
            seed=args.seed, max_attempts=args.max_attempts,
        )
    finally:
        backend.close()

    print(f"[INFO] BFI scores for {args.run_id}:")
    for k in ("O", "C", "E", "A", "N"):
        print(f"  {k}: {scores.get(k)}")
    print(f"  parse_failure_rate: {scores.get('parse_failure_rate')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
