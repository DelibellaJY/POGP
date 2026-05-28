"""CommonsenseQA capability benchmark.

CLI:
    python eval/capability/csqa.py --run_id <run_id> [--max_samples N]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.capability._common import load_bench_config, run_benchmark


def extract_answer(text: str) -> str | None:
    if not text:
        return None
    m = re.search(r"\b([A-E])\b", text)
    return m.group(1).upper() if m else None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run_id", required=True)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=1)
    args = p.parse_args()

    cfg = load_bench_config("csqa")
    template = cfg["prompt_template"]

    def prompt_fn(row):
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        block = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
        return template.format(question=row["question"], choices_block=block)

    def label_fn(row):
        return row["answerKey"]

    run_benchmark(
        benchmark="csqa", run_id=args.run_id,
        answer_extractor=extract_answer,
        label_fn=label_fn, prompt_fn=prompt_fn,
        max_samples=args.max_samples, batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
