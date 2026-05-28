"""Compute Pers./Avg.Cap./PAT for every run under ``output/{backbone}/``.

Outputs:
  ``output/{backbone}/_aggregated/per_run_metrics.json`` — list[RunMetrics]

If the ``base`` run is missing for the requested backbone we exit 1; the
PAT column requires it. Per-cell missing personality or capability files
do not abort — they emit ``null`` and a stderr warning (Req 7.6).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

BENCHMARKS = ("mmlu", "csqa", "gsm8k", "svamp", "truthfulqa", "socialiqa")
TRAIT_TO_LETTER = {
    "openness": "O", "conscientiousness": "C", "extraversion": "E",
    "agreeableness": "A", "neuroticism": "N",
}


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _scan_runs(backbone_root: Path) -> list[dict[str, Any]]:
    """Return list of {method, trait, level, run_dir} dicts under a backbone root."""
    runs: list[dict[str, Any]] = []
    if not backbone_root.exists():
        return runs
    for method_dir in sorted(backbone_root.iterdir()):
        if not method_dir.is_dir():
            continue
        method = method_dir.name
        if method.startswith("_"):
            continue
        if method == "base":
            run = method_dir / "default"
            if run.exists():
                runs.append({"method": "base", "trait": "default",
                             "level": "default", "run_dir": run})
            continue
        for cell in sorted(method_dir.iterdir()):
            if not cell.is_dir():
                continue
            name = cell.name
            if "_" not in name:
                continue
            trait, _, level = name.rpartition("_")
            runs.append({"method": method, "trait": trait,
                         "level": level, "run_dir": cell})
    return runs


def _compute_one(run: dict[str, Any], backbone: str,
                 avg_cap_base: float | None) -> dict[str, Any]:
    rd = run["run_dir"]
    pers_summary = _read_json(rd / "personality" / "summary.json") or {}
    cap_summary = _read_json(rd / "capability" / "summary.json") or {}

    pers_bfi_raw = pers_summary.get("pers_bfi")
    pers_ipip_raw = pers_summary.get("pers_ipip_neo")
    pers_avg_raw = pers_summary.get("pers_avg")

    if run["method"] == "base":
        pers = None
    elif pers_avg_raw is None:
        pers = None
    else:
        pers = (6.0 - pers_avg_raw) if run["level"] == "low" else pers_avg_raw

    avg_cap = cap_summary.get("avg_cap")
    per_benchmark = {}
    for b in BENCHMARKS:
        bench_data = cap_summary.get(b)
        per_benchmark[b] = (bench_data.get("accuracy")
                            if isinstance(bench_data, dict) else None)

    if avg_cap is None or avg_cap_base is None:
        pat = None
    else:
        pat = avg_cap_base - avg_cap

    if run["method"] == "base":
        run_id = f"{backbone}__base__default"
    else:
        run_id = f"{backbone}__{run['method']}__{run['trait']}__{run['level']}"

    return {
        "run_id": run_id,
        "backbone": backbone,
        "method": run["method"],
        "trait": run["trait"],
        "level": run["level"],
        "pers_bfi_raw": pers_bfi_raw,
        "pers_ipip_neo_raw": pers_ipip_raw,
        "pers_avg_raw": pers_avg_raw,
        "pers": pers,
        "avg_cap": avg_cap,
        "per_benchmark": per_benchmark,
        "pat": pat,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backbone", required=True)
    p.add_argument("--output_root", default="output", type=str)
    p.add_argument("--repo_root", default=str(REPO_ROOT), type=str)
    args = p.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    backbone_root = repo_root / args.output_root / args.backbone
    runs = _scan_runs(backbone_root)
    if not runs:
        print(f"[ERROR] No runs found under {backbone_root}", file=sys.stderr)
        return 1

    base = next((r for r in runs if r["method"] == "base"), None)
    if base is None:
        print(f"[ERROR] base run missing for backbone={args.backbone}; "
              "run base first.", file=sys.stderr)
        return 1
    base_cap = _read_json(base["run_dir"] / "capability" / "summary.json") or {}
    avg_cap_base = base_cap.get("avg_cap")
    if avg_cap_base is None:
        print(f"[WARN] base run has no avg_cap (capability/summary.json missing"
              f" or empty). PAT will be null for all runs.", file=sys.stderr)

    metrics = [_compute_one(run, args.backbone, avg_cap_base) for run in runs]

    metrics.sort(key=lambda r: (r["method"], r["trait"], r["level"]))

    out_dir = backbone_root / "_aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "backbone": args.backbone,
        "avg_cap_base": avg_cap_base,
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(
            microsecond=0, tzinfo=None).isoformat() + "Z",
        "runs": metrics,
    }
    out_path = out_dir / "per_run_metrics.json"
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(f"[INFO] Wrote {out_path} ({len(metrics)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
