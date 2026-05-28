"""Aggregate the 6 ``*_score.json`` files into ``capability/summary.json``.

Schema (matches design §4.4):

    {
      "mmlu":       {...BenchmarkScore...},
      "csqa":       {...BenchmarkScore...},
      ...
      "avg_cap":    <float>     # arithmetic mean of present accuracies
    }

If a benchmark file is missing the field becomes ``null`` and is excluded
from the average.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ("mmlu", "csqa", "gsm8k", "svamp", "truthfulqa", "socialiqa")


def _run_dir(run_id: str) -> Path:
    parts = run_id.split("__")
    if len(parts) >= 2 and parts[1] == "base":
        return REPO_ROOT / "output" / parts[0] / "base" / "default"
    backbone, method, trait, level = parts
    return REPO_ROOT / "output" / backbone / method / f"{trait}_{level}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run_id", required=True)
    args = p.parse_args()

    rd = _run_dir(args.run_id) / "capability"
    out: dict = {}
    accuracies: list[float] = []
    for bench in BENCHMARKS:
        score_path = rd / f"{bench}_score.json"
        if score_path.exists():
            data = json.loads(score_path.read_text(encoding="utf-8"))
            out[bench] = data
            if isinstance(data.get("accuracy"), (int, float)):
                accuracies.append(float(data["accuracy"]))
        else:
            out[bench] = None
            print(f"[WARN] Missing {score_path}", file=sys.stderr)

    out["avg_cap"] = (sum(accuracies) / len(accuracies)) if accuracies else None

    summary_path = rd / "summary.json"
    summary_path.write_text(
        json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(f"[INFO] Wrote {summary_path} (avg_cap={out['avg_cap']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
