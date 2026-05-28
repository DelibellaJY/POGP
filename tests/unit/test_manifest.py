"""Property 8: manifest non-overwrite.

For any sequence of N writes against the same run dir, after the Nth call
the directory contains exactly N manifest files (1 current + N-1 backups),
and the union of cmdlines across them equals the full call history.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from hypothesis import HealthCheck, given, settings, strategies as st

from tools import manifest as mf


@given(
    n=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=10**6),
)
@settings(max_examples=20, deadline=None,
          suppress_health_check=[HealthCheck.too_slow,
                                 HealthCheck.function_scoped_fixture])
def test_manifest_non_overwrite(tmp_path_factory, n, seed):
    run_dir = tmp_path_factory.mktemp(f"run_{seed}")
    cmdlines: list[list[str]] = []
    for i in range(n):
        cmd = [f"step-{seed}-{i}", "--flag", str(i)]
        cmdlines.append(cmd)
        mf.write_manifest_pre(
            run_dir,
            run_id=f"r-{seed}-{i}",
            cmdline=cmd,
            resolved_config={"backbone": "x", "method": "sft",
                             "trait": "openness", "level": "high",
                             "iter": i},
        )
        # Force unique timestamps per write.
        time.sleep(1.05)

    # Exactly N manifest files: 1 current + (N-1) backups.
    files = sorted(run_dir.glob("manifest*.json"))
    assert len(files) == n, (
        f"Expected {n} manifest files, found {len(files)}: "
        f"{[p.name for p in files]}"
    )
    current = run_dir / "manifest.json"
    assert current.exists()

    # Union of cmdlines across all manifest files == full call history.
    seen_cmdlines = []
    for p in files:
        data = json.loads(p.read_text(encoding="utf-8"))
        seen_cmdlines.append(data["cmdline"])
    seen_cmdlines.sort()
    expected = sorted(cmdlines)
    assert seen_cmdlines == expected


def test_manifest_post_appends_fields(tmp_path):
    run_dir = tmp_path / "r"
    mf.write_manifest_pre(run_dir, "rid", ["cmd"], {"backbone": "x"})
    mf.write_manifest_post(run_dir, wall_time_s=12.5, final_loss=0.42,
                            exit_code=0)
    data = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert data["wall_time_s"] == 12.5
    assert data["final_loss"] == 0.42
    assert data["exit_code"] == 0
    assert "completed_at" in data


def test_post_without_pre_is_safe(tmp_path):
    run_dir = tmp_path / "empty"
    run_dir.mkdir()
    # Should not raise even though manifest.json is missing.
    mf.write_manifest_post(run_dir, wall_time_s=1.0, exit_code=0)
    assert not (run_dir / "manifest.json").exists()
