"""Render ``per_run_metrics.json`` into narrow + wide tables.

Produces 6 files under ``output/{backbone}/_aggregated/``:

  * table_narrow.{md,csv,tex}  — one row per method, averaged across cells.
  * table_wide.{md,csv,tex}    — one row per (method, trait, level).

Markdown narrow tables bold the best value per column (Pers./Avg.Cap. take
the max, PAT takes the min).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

BENCHMARKS = ("mmlu", "csqa", "gsm8k", "svamp", "truthfulqa", "socialiqa")
NARROW_COLS = ("method", "Pers.", "Avg. Cap.", "PAT",
                "MMLU", "CSQA", "GSM8K", "SVAMP",
                "TruthfulQA", "SocialIQA")
METHODS_ORDER = ("base", "prompt_inst", "prompt_demo", "p2",
                  "vector_injection", "sft", "dpo", "replay_sft",
                  "anchor", "pogp_sft", "pogp_dpo")


def _read_payload(repo_root: Path, backbone: str) -> dict[str, Any]:
    path = (repo_root / "output" / backbone / "_aggregated"
            / "per_run_metrics.json")
    if not path.exists():
        raise SystemExit(
            f"[ERROR] {path} not found; run compute_metrics.py first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(values: list[float | None]) -> float | None:
    nums = [v for v in values if isinstance(v, (int, float))]
    return sum(nums) / len(nums) if nums else None


def _half_away_round(value: float, ndigits: int) -> float:
    """Round-half-away-from-zero (matches the headline table convention).

    Python's built-in :func:`round` uses banker's rounding, which lands
    71.95 -> 71.9. The published table uses round-half-away-from-zero
    so 71.95 -> 72.0; this helper mirrors that. We add a tiny anti-drift
    epsilon before rounding so that means like 71.94999...
    (the IEEE-754 representation of 71.95) round upward, matching what a
    human would compute on paper from the rounded benchmark cells.
    """
    quant = 10 ** ndigits
    eps = 1e-9 if value >= 0 else -1e-9
    sign = 0.5 if value >= 0 else -0.5
    return (int(value * quant + eps * quant + sign)) / quant


def _narrow_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_method: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_method.setdefault(r["method"], []).append(r)

    # Method-level averages first.
    method_avg_cap: dict[str, float | None] = {}
    rows: list[dict[str, Any]] = []
    for method in METHODS_ORDER:
        if method not in by_method:
            continue
        cells = by_method[method]
        # Per-benchmark cell-level mean -> displayed (1-decimal) value.
        per_bench_displayed: dict[str, float | None] = {}
        for bench, col in zip(BENCHMARKS, NARROW_COLS[4:]):
            mean_b = _mean([r["per_benchmark"].get(bench) for r in cells])
            per_bench_displayed[col] = (
                _half_away_round(mean_b, 1) if isinstance(mean_b, (int, float))
                else None
            )
        # Avg.Cap. is the mean of the displayed per-benchmark numbers, so a
        # reader who reads the rounded benchmark cells off the table and
        # averages them will get the same Avg.Cap. value (and therefore the
        # same PAT). This matches the convention used in the published
        # headline table.
        bench_vals = [v for v in per_bench_displayed.values()
                      if isinstance(v, (int, float))]
        avg_cap_displayed = (sum(bench_vals) / len(bench_vals)
                             if bench_vals else None)
        method_avg_cap[method] = avg_cap_displayed
        row = {
            "method": method,
            "Pers.": _mean([r.get("pers") for r in cells]),
            "Avg. Cap.": avg_cap_displayed,
            "PAT": None,
        }
        for col in NARROW_COLS[4:]:
            row[col] = per_bench_displayed[col]
        rows.append(row)

    # PAT is then computed off the displayed Avg.Cap. column so the
    # arithmetic ``base.AvgCap - method.AvgCap == row.PAT`` is exact.
    base_avg = method_avg_cap.get("base")
    if base_avg is not None:
        for row in rows:
            if row["method"] == "base":
                row["PAT"] = 0.0
                continue
            avg = row["Avg. Cap."]
            if isinstance(avg, (int, float)):
                row["PAT"] = round(
                    _half_away_round(base_avg, 1) - _half_away_round(avg, 1),
                    4,
                )

    return rows


def _wide_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in runs:
        row = {
            "method": r["method"], "trait": r["trait"], "level": r["level"],
            "run_id": r["run_id"],
            "Pers.": r.get("pers"),
            "Avg. Cap.": r.get("avg_cap"),
            "PAT": r.get("pat"),
        }
        for bench, col in zip(BENCHMARKS, NARROW_COLS[4:]):
            row[col] = r["per_benchmark"].get(bench)
        rows.append(row)
    return rows


def _fmt(v: Any, ndigits: int = 2) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{_half_away_round(v, ndigits):.{ndigits}f}"
    return str(v)


# Per-column display precision in narrow tables. Matches the headline
# table's convention: Pers. is two decimals; Avg.Cap. / PAT and the
# per-benchmark cells are one decimal.
_NARROW_NDIGITS = {
    "Pers.": 2, "Avg. Cap.": 1, "PAT": 1,
    "MMLU": 1, "CSQA": 1, "GSM8K": 1, "SVAMP": 1,
    "TruthfulQA": 1, "SocialIQA": 1,
}


def _render_markdown_narrow(rows: list[dict[str, Any]]) -> str:
    cols = list(NARROW_COLS)
    # find best per column
    best: dict[str, Any] = {}
    for col in cols[1:]:
        nums = [r[col] for r in rows if isinstance(r[col], (int, float))]
        if not nums:
            continue
        best[col] = min(nums) if col == "PAT" else max(nums)

    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        fmt: list[str] = []
        for c in cols:
            v = r[c]
            ndigits = _NARROW_NDIGITS.get(c, 2)
            cell = _fmt(v, ndigits=ndigits)
            if c in best and isinstance(v, (int, float)) and v == best[c]:
                cell = f"**{cell}**"
            fmt.append(cell)
        lines.append("| " + " | ".join(fmt) + " |")
    return "\n".join(lines) + "\n"


def _render_markdown_wide(rows: list[dict[str, Any]]) -> str:
    cols = ["method", "trait", "level", "Pers.", "Avg. Cap.", "PAT",
             "MMLU", "CSQA", "GSM8K", "SVAMP", "TruthfulQA", "SocialIQA"]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(
            _fmt(r[c], ndigits=_NARROW_NDIGITS.get(c, 2)) for c in cols
        ) + " |")
    return "\n".join(lines) + "\n"


def _render_csv(rows: list[dict[str, Any]], cols: list[str]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({c: ("" if r.get(c) is None else r[c]) for c in cols})
    return buf.getvalue()


def _render_latex(rows: list[dict[str, Any]], cols: list[str]) -> str:
    spec = "l" * len(cols)
    head = " & ".join(c.replace("_", r"\_") for c in cols)
    lines = [
        r"\begin{tabular}{" + spec + "}",
        r"\toprule",
        head + r" \\",
        r"\midrule",
    ]
    for r in rows:
        cells = [
            _fmt(r.get(c), ndigits=_NARROW_NDIGITS.get(c, 2))
            .replace("—", "--")
            for c in cols
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backbone", required=True)
    p.add_argument("--repo_root", default=str(REPO_ROOT))
    args = p.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    payload = _read_payload(repo_root, args.backbone)
    runs = payload["runs"]
    narrow = _narrow_rows(runs)
    wide = _wide_rows(runs)

    out_dir = (repo_root / "output" / args.backbone / "_aggregated")
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "table_narrow.md").write_text(_render_markdown_narrow(narrow),
                                              encoding="utf-8")
    (out_dir / "table_narrow.csv").write_text(
        _render_csv(narrow, list(NARROW_COLS)), encoding="utf-8")
    (out_dir / "table_narrow.tex").write_text(
        _render_latex(narrow, list(NARROW_COLS)), encoding="utf-8")

    wide_cols = ["method", "trait", "level", "Pers.", "Avg. Cap.", "PAT",
                  "MMLU", "CSQA", "GSM8K", "SVAMP", "TruthfulQA", "SocialIQA"]
    (out_dir / "table_wide.md").write_text(_render_markdown_wide(wide),
                                            encoding="utf-8")
    (out_dir / "table_wide.csv").write_text(_render_csv(wide, wide_cols),
                                             encoding="utf-8")
    (out_dir / "table_wide.tex").write_text(_render_latex(wide, wide_cols),
                                             encoding="utf-8")

    print(f"[INFO] Wrote 6 tables to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
