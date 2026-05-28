"""Property 7: schema completeness over every config YAML.

Walks every file in ``configs/**/*.yaml`` and asserts the structure is
well-formed and the loader cascade resolves cleanly. Also checks the
implicit contract that no string value is an absolute path (we only allow
relative paths or ``${VAR}`` placeholders).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from tools.config import loader

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"

REQUIRED_TOP_KEYS = ("backbone", "method", "trait", "level", "run_id", "seed")


def _walk_yaml_files() -> list[Path]:
    return sorted(p for p in CONFIGS_DIR.rglob("*.yaml")
                  if "_smoke" not in p.parts and not p.name.startswith("_"))


def _check_no_absolute_paths(node, path_breadcrumbs="<root>"):
    if isinstance(node, dict):
        for k, v in node.items():
            _check_no_absolute_paths(v, f"{path_breadcrumbs}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _check_no_absolute_paths(v, f"{path_breadcrumbs}[{i}]")
    elif isinstance(node, str):
        # Allow ${VAR}-prefixed values; reject naked absolute paths.
        if node.startswith("/") and not node.startswith("/$"):
            raise AssertionError(
                f"Absolute path detected at {path_breadcrumbs}: {node!r}"
            )


@pytest.mark.parametrize("path", _walk_yaml_files(), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_yaml_loads_and_has_required_keys(path: Path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"YAML root must be a mapping in {path}"
    for key in REQUIRED_TOP_KEYS:
        # Backbone-level _base.yaml only has `backbone` and shared blocks.
        if path.name == "_base.yaml" and key in ("method", "trait", "level",
                                                  "run_id", "seed"):
            continue
        assert key in data, f"Missing required key '{key}' in {path}"
    _check_no_absolute_paths(data, str(path.relative_to(REPO_ROOT)))


@pytest.mark.parametrize("path", _walk_yaml_files(),
                         ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_yaml_resolves_via_loader(path: Path, monkeypatch):
    if path.name == "_base.yaml":
        return
    monkeypatch.setenv("MODEL_DIR", "/models")
    monkeypatch.delenv("POGP_SMOKE", raising=False)

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    backbone = data["backbone"]
    method = data["method"]
    trait = data["trait"]
    level = data["level"]

    cfg = loader.resolve_config(backbone=backbone, method=method,
                                trait=trait, level=level)
    assert cfg["run_id"] == data["run_id"], (
        f"run_id mismatch in {path}: file={data['run_id']} "
        f"vs resolved={cfg['run_id']}"
    )

    # Method-specific block presence checks.
    if method in ("pogp_sft", "pogp_dpo"):
        assert "pogp" in cfg
        assert cfg["pogp"]["base_method"] == "orthogonal_projection"
        assert "base_dataset" in cfg["pogp"]
        assert "base_num_samples" in cfg["pogp"]
    if method in ("prompt_inst", "prompt_demo", "p2"):
        assert "prompt" in cfg and cfg["prompt"]
    if method == "anchor":
        assert "anchor" in cfg
        assert "lambda" in cfg["anchor"]
        assert "model_path" in cfg["anchor"]
    if method == "vector_injection":
        assert "vector_injection" in cfg
        vi = cfg["vector_injection"]
        for k in ("layer_idx", "alpha", "vectors_path"):
            assert k in vi


def test_run_id_canonical_format():
    """Each materialized YAML's run_id must follow the documented format."""
    failures = []
    for path in _walk_yaml_files():
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if data["method"] == "base":
            expected = f"{data['backbone']}__base__default"
        else:
            expected = (f"{data['backbone']}__{data['method']}__"
                        f"{data['trait']}__{data['level']}")
        if data["run_id"] != expected:
            failures.append((path, data["run_id"], expected))
    assert not failures, f"Run ID mismatches: {failures}"
