"""GSM8K capability benchmark."""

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
    m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", text)
    if m:
        return _normalize_number(m.group(1))
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    if nums:
        return _normalize_number(nums[-1])
    return None


def _normalize_number(s: str) -> str:
    try:
        if "." in s:
            v = float(s)
            return f"{int(v)}" if v.is_integer() else f"{v}"
        return str(int(s))
    except ValueError:
        return s


def label_fn(row):
    answer = row["answer"]
    m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", answer)
    if m:
        return _normalize_number(m.group(1))
    return answer


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run_id", required=True)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=1)
    args = p.parse_args()

    cfg = load_bench_config("gsm8k")
    template = cfg["prompt_template"]

    def prompt_fn(row):
        return template.format(question=row["question"])

    run_benchmark(
        benchmark="gsm8k", run_id=args.run_id,
        answer_extractor=extract_answer,
        label_fn=label_fn, prompt_fn=prompt_fn,
        max_samples=args.max_samples, batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
