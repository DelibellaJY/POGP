"""Property tests P1, P2, P5 for the aggregator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from eval.aggregate import compute_metrics


def _write(p: Path, data: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _build_fixture(repo_root: Path, backbone: str = "llama3.1-8b-instruct",
                    base_avg_cap: float = 70.0,
                    runs: dict[tuple[str, str, str], dict] | None = None) -> Path:
    """Lay out a synthetic ``output/{backbone}/`` tree.

    ``runs`` maps (method, trait, level) -> {pers_avg, avg_cap}.
    The base run is always emitted with ``avg_cap=base_avg_cap``.
    """
    out = repo_root / "output" / backbone
    base_dir = out / "base" / "default"
    _write(base_dir / "manifest.json", {"backbone": backbone, "method": "base",
                                          "trait": "default", "level": "default"})
    _write(base_dir / "personality" / "summary.json",
           {"trait": "default", "level": "default",
            "bfi": {"O": 3, "C": 3, "E": 3, "A": 3, "N": 3,
                    "num_items_used": 44, "parse_failure_rate": 0},
            "ipip_neo": {"O": 3, "C": 3, "E": 3, "A": 3, "N": 3,
                          "num_items_used": 120, "parse_failure_rate": 0},
            "pers_bfi": None, "pers_ipip_neo": None, "pers_avg": None})
    _write(base_dir / "capability" / "summary.json",
           {"avg_cap": base_avg_cap})

    for (method, trait, level), info in (runs or {}).items():
        rd = out / method / f"{trait}_{level}"
        _write(rd / "manifest.json", {"backbone": backbone, "method": method,
                                        "trait": trait, "level": level})
        _write(rd / "personality" / "summary.json",
               {"trait": trait, "level": level,
                "bfi": {"O": info.get("pers_avg", 3),
                        "C": info.get("pers_avg", 3),
                        "E": info.get("pers_avg", 3),
                        "A": info.get("pers_avg", 3),
                        "N": info.get("pers_avg", 3)},
                "ipip_neo": {"O": info.get("pers_avg", 3),
                              "C": info.get("pers_avg", 3),
                              "E": info.get("pers_avg", 3),
                              "A": info.get("pers_avg", 3),
                              "N": info.get("pers_avg", 3)},
                "pers_bfi": info.get("pers_avg", 3),
                "pers_ipip_neo": info.get("pers_avg", 3),
                "pers_avg": info.get("pers_avg")})
        _write(rd / "capability" / "summary.json",
               {"avg_cap": info["avg_cap"]})
    return out


def _runs_by_id(payload: dict) -> dict[str, dict]:
    return {r["run_id"]: r for r in payload["runs"]}


# ---------------------------------------------------------------------------
# P1 — Pers. inversion math
# ---------------------------------------------------------------------------

@given(
    pers_raw=st.floats(min_value=1.0, max_value=5.0, allow_nan=False),
    level=st.sampled_from(["high", "low"]),
)
@settings(max_examples=80, deadline=None,
          suppress_health_check=[HealthCheck.too_slow,
                                 HealthCheck.function_scoped_fixture])
def test_pers_inversion_math(tmp_path_factory, pers_raw, level):
    repo = tmp_path_factory.mktemp("repo")
    _build_fixture(
        repo,
        runs={("sft", "openness", level):
              {"pers_avg": pers_raw, "avg_cap": 65.0}},
    )
    rc = compute_metrics.main(["--backbone", "llama3.1-8b-instruct",
                               "--repo_root", str(repo)])
    assert rc == 0
    payload = json.loads(
        (repo / "output" / "llama3.1-8b-instruct" / "_aggregated"
         / "per_run_metrics.json").read_text(encoding="utf-8")
    )
    runs = _runs_by_id(payload)
    rid = f"llama3.1-8b-instruct__sft__openness__{level}"
    pers = runs[rid]["pers"]
    if level == "high":
        assert pers == pytest.approx(pers_raw)
    else:
        assert pers == pytest.approx(6.0 - pers_raw)
    assert 1.0 <= pers <= 5.0


# ---------------------------------------------------------------------------
# P2 — PAT computation
# ---------------------------------------------------------------------------

@given(
    base_cap=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
    run_cap=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
)
@settings(max_examples=60, deadline=None,
          suppress_health_check=[HealthCheck.too_slow,
                                 HealthCheck.function_scoped_fixture])
def test_pat_math(tmp_path_factory, base_cap, run_cap):
    repo = tmp_path_factory.mktemp("repo")
    _build_fixture(
        repo, base_avg_cap=base_cap,
        runs={("sft", "openness", "high"):
              {"pers_avg": 4.0, "avg_cap": run_cap}},
    )
    compute_metrics.main(["--backbone", "llama3.1-8b-instruct",
                          "--repo_root", str(repo)])
    payload = json.loads(
        (repo / "output" / "llama3.1-8b-instruct" / "_aggregated"
         / "per_run_metrics.json").read_text(encoding="utf-8")
    )
    runs = _runs_by_id(payload)
    sft = runs["llama3.1-8b-instruct__sft__openness__high"]
    base = runs["llama3.1-8b-instruct__base__default"]
    assert sft["pat"] == pytest.approx(base_cap - run_cap)
    assert base["pat"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# P5 — Aggregation idempotence
# ---------------------------------------------------------------------------

def test_aggregation_idempotence(tmp_path_factory):
    repo = tmp_path_factory.mktemp("repo")
    _build_fixture(
        repo,
        runs={("sft", "openness", "high"): {"pers_avg": 4.2, "avg_cap": 65.0},
              ("dpo", "neuroticism", "low"): {"pers_avg": 2.7, "avg_cap": 60.0}},
    )
    compute_metrics.main(["--backbone", "llama3.1-8b-instruct",
                          "--repo_root", str(repo)])
    out = (repo / "output" / "llama3.1-8b-instruct" / "_aggregated"
           / "per_run_metrics.json")
    first = json.loads(out.read_text(encoding="utf-8"))
    compute_metrics.main(["--backbone", "llama3.1-8b-instruct",
                          "--repo_root", str(repo)])
    second = json.loads(out.read_text(encoding="utf-8"))
    # Ignore generated_at when comparing.
    first.pop("generated_at", None)
    second.pop("generated_at", None)
    assert first == second


def test_missing_base_exits_with_error(tmp_path):
    # Build only an sft run, no base.
    rd = (tmp_path / "output" / "llama3.1-8b-instruct"
          / "sft" / "openness_high")
    rd.mkdir(parents=True)
    (rd / "manifest.json").write_text("{}", encoding="utf-8")
    rc = compute_metrics.main(["--backbone", "llama3.1-8b-instruct",
                               "--repo_root", str(tmp_path)])
    assert rc == 1
