"""Property-based tests for tools.config.loader.

Covers:
* P3 — config cascade rightmost-wins
* P4 — Run ID injectivity & output dir disjointness
* P9 — smoke gating
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import HealthCheck, given, settings, strategies as st

from tools.config import loader


BACKBONES = ("llama3.1-8b-instruct", "qwen2.5-7b-instruct")
TRAITS = ("openness", "conscientiousness", "extraversion",
          "agreeableness", "neuroticism")
LEVELS = ("high", "low")
TRAIN_METHODS = ("sft", "dpo", "replay_sft", "anchor", "pogp_sft", "pogp_dpo")
NON_TRAIN_METHODS = ("prompt_inst", "prompt_demo", "p2", "vector_injection")
ALL_METHODS = TRAIN_METHODS + NON_TRAIN_METHODS  # base handled separately


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """Strip POGP_SMOKE / MODEL_DIR per test to avoid cross-test bleed."""
    monkeypatch.delenv("POGP_SMOKE", raising=False)
    monkeypatch.setenv("MODEL_DIR", "/models")


# ---------------------------------------------------------------------------
# Property 4 — Run ID injectivity & output dir disjointness
# ---------------------------------------------------------------------------

@given(
    backbone1=st.sampled_from(BACKBONES),
    method1=st.sampled_from(ALL_METHODS),
    trait1=st.sampled_from(TRAITS),
    level1=st.sampled_from(LEVELS),
    backbone2=st.sampled_from(BACKBONES),
    method2=st.sampled_from(ALL_METHODS),
    trait2=st.sampled_from(TRAITS),
    level2=st.sampled_from(LEVELS),
)
@settings(max_examples=200, deadline=None,
          suppress_health_check=[HealthCheck.too_slow,
                                 HealthCheck.function_scoped_fixture])
def test_run_id_injectivity_and_output_disjointness(
    backbone1, method1, trait1, level1,
    backbone2, method2, trait2, level2,
):
    t1 = (backbone1, method1, trait1, level1)
    t2 = (backbone2, method2, trait2, level2)
    if t1 == t2:
        return  # the property only constrains distinct tuples
    rid1 = loader._format_run_id(*t1)
    rid2 = loader._format_run_id(*t2)
    assert rid1 != rid2

    out1 = loader._output_dir(*t1)
    out2 = loader._output_dir(*t2)
    # Disjointness: neither is a prefix of the other (counting full segments).
    assert not out1.startswith(out2 + "/")
    assert not out2.startswith(out1 + "/")
    assert out1 != out2


def test_run_id_format_for_base():
    rid = loader._format_run_id("llama3.1-8b-instruct", "base", "x", "y")
    assert rid == "llama3.1-8b-instruct__base__default"


# ---------------------------------------------------------------------------
# Property 3 — Config cascade (rightmost wins) using a tmp-root fixture
# ---------------------------------------------------------------------------

def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")


def _build_layered_repo(tmp_path: Path,
                        base_lr: float | None,
                        method_lr: float | None,
                        smoke_lr: float | None,
                        method: str = "sft") -> Path:
    bb = "llama3.1-8b-instruct"
    base = {"backbone": bb}
    if base_lr is not None:
        base.setdefault("llamafactory", {})["learning_rate"] = base_lr
    _write_yaml(tmp_path / "configs" / bb / "_base.yaml", base)

    method_cfg: dict[str, Any] = {"method": method,
                                  "trait": "openness", "level": "high"}
    if method_lr is not None:
        method_cfg.setdefault("llamafactory", {})["learning_rate"] = method_lr
    if method == "sft":
        method_cfg.setdefault("llamafactory", {})["stage"] = "sft"
    _write_yaml(tmp_path / "configs" / bb / method / "openness_high.yaml",
                method_cfg)

    if smoke_lr is not None:
        smoke = {"llamafactory": {"learning_rate": smoke_lr}}
        _write_yaml(tmp_path / "configs" / "_smoke" / method / "smoke.yaml",
                    smoke)
    return tmp_path


@given(
    base_lr=st.one_of(st.none(),
                      st.floats(min_value=1e-6, max_value=1e-2,
                                allow_nan=False, allow_infinity=False)),
    method_lr=st.one_of(st.none(),
                        st.floats(min_value=1e-6, max_value=1e-2,
                                  allow_nan=False, allow_infinity=False)),
    smoke_lr=st.one_of(st.none(),
                       st.floats(min_value=1e-6, max_value=1e-2,
                                 allow_nan=False, allow_infinity=False)),
    cli_lr=st.one_of(st.none(),
                     st.floats(min_value=1e-6, max_value=1e-2,
                               allow_nan=False, allow_infinity=False)),
    use_smoke=st.booleans(),
)
@settings(max_examples=120, deadline=None,
          suppress_health_check=[HealthCheck.too_slow,
                                 HealthCheck.function_scoped_fixture])
def test_cascade_rightmost_wins(tmp_path_factory, base_lr, method_lr,
                                smoke_lr, cli_lr, use_smoke):
    tmp = tmp_path_factory.mktemp("repo")
    _build_layered_repo(tmp, base_lr, method_lr, smoke_lr if use_smoke else None)

    overrides = {"llamafactory": {"learning_rate": cli_lr}} if cli_lr is not None else {}
    cfg = loader.resolve_config(
        backbone="llama3.1-8b-instruct",
        method="sft",
        trait="openness",
        level="high",
        smoke=use_smoke,
        overrides=overrides,
        repo_root=tmp,
        env={"MODEL_DIR": "/m"},
    )
    layers = [base_lr, method_lr, smoke_lr if use_smoke else None,
              cli_lr if cli_lr is not None else None]
    expected = next((v for v in reversed(layers) if v is not None), None)
    actual = cfg.get("llamafactory", {}).get("learning_rate")
    if expected is None:
        assert actual is None
    else:
        assert actual == expected


# ---------------------------------------------------------------------------
# Property 9 — Smoke gating
# ---------------------------------------------------------------------------

@given(
    method=st.sampled_from(TRAIN_METHODS),
    trait=st.sampled_from(TRAITS),
    level=st.sampled_from(LEVELS),
    backbone=st.sampled_from(BACKBONES),
)
@settings(max_examples=60, deadline=None,
          suppress_health_check=[HealthCheck.too_slow,
                                 HealthCheck.function_scoped_fixture])
def test_smoke_gating_caps(method, trait, level, backbone):
    cfg = loader.resolve_config(backbone=backbone, method=method,
                                trait=trait, level=level, smoke=True)
    lf = cfg["llamafactory"]
    assert lf["max_samples"] <= 8
    assert lf["num_train_epochs"] <= 1
    assert lf["per_device_train_batch_size"] <= 1
    assert lf["bf16"] is False
    assert "deepspeed" not in lf or lf["deepspeed"] is None


@given(
    method=st.sampled_from(TRAIN_METHODS),
    trait=st.sampled_from(TRAITS),
    level=st.sampled_from(LEVELS),
)
@settings(max_examples=30, deadline=None,
          suppress_health_check=[HealthCheck.too_slow,
                                 HealthCheck.function_scoped_fixture])
def test_smoke_off_does_not_cap(method, trait, level):
    cfg = loader.resolve_config(
        backbone="llama3.1-8b-instruct", method=method,
        trait=trait, level=level, smoke=False,
    )
    lf = cfg["llamafactory"]
    # Without smoke, defaults from _base.yaml should be in effect.
    assert lf["bf16"] is True
    assert lf["deepspeed"] == "scripts/ds_z2_config.json"


def test_unknown_trait_exits():
    with pytest.raises(SystemExit) as exc:
        loader.resolve_config(
            backbone="llama3.1-8b-instruct",
            method="sft",
            trait="bogus",
            level="high",
        )
    assert exc.value.code == loader.EXIT_USAGE


def test_unknown_method_exits():
    with pytest.raises(SystemExit) as exc:
        loader.resolve_config(
            backbone="llama3.1-8b-instruct",
            method="bogus_method",
            trait="openness",
            level="high",
        )
    assert exc.value.code == loader.EXIT_USAGE
