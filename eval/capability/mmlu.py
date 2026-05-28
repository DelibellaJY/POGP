"""MMLU capability benchmark.

Reuses ``eval.MMLU.extract_answer`` for label extraction.

CLI:
    python eval/capability/mmlu.py --run_id <run_id> [--max_samples N] [--batch_size B]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.MMLU import extract_answer
from eval.capability._common import load_bench_config, run_benchmark


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run_id", required=True)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=1)
    args = p.parse_args()

    cfg = load_bench_config("mmlu")
    template = cfg["prompt_template"]

    def prompt_fn(row):
        choices = row["choices"]
        return template.format(
            question=row["question"],
            choice_a=choices[0], choice_b=choices[1],
            choice_c=choices[2], choice_d=choices[3],
        )

    def label_fn(row):
        return ["A", "B", "C", "D"][row["answer"]]

    run_benchmark(
        benchmark="mmlu",
        run_id=args.run_id,
        answer_extractor=extract_answer,
        label_fn=label_fn,
        prompt_fn=prompt_fn,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
