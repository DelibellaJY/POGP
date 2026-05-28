"""Verify the QR-based capability subspace + Appendix-faithful projection.

These tests pin the math down to ``build_capability_basis`` and
``project_off_basis`` in
``src/llamafactory/train/_capability_subspace.py``. Both
``OrthogonalProjectionTrainer`` (POGP-SFT) and
``OrthogonalProjectionDPOTrainer`` (POGP-DPO) call into the same
helpers so this test covers both code paths.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for p in (REPO_ROOT, SRC_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch = pytest.importorskip("torch")

# Import the helper module directly via importlib so we avoid importing
# llamafactory.train.sft_pg / dpo_pg packages, which depend on tqdm /
# transformers and cannot load in this minimal CPU test environment.
import importlib.util as _ilu

_HELPER_PATH = SRC_ROOT / "llamafactory" / "train" / "_capability_subspace.py"
_spec = _ilu.spec_from_file_location("_capability_subspace", _HELPER_PATH)
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
build_capability_basis = _mod.build_capability_basis
project_off_basis = _mod.project_off_basis


def test_basis_is_orthonormal_and_rank_capped():
    torch.manual_seed(0)
    name = "layer.0.weight"
    d = 32
    g1 = torch.randn(d)
    g2 = torch.randn(d)
    grads_1 = {name: g1 / g1.norm()}
    grads_2 = {name: g2 / g2.norm()}

    basis = build_capability_basis(
        (grads_1, grads_2), name, grad_like=torch.zeros(d), max_rank=3
    )
    assert basis is not None
    # Two anchors -> at most 2 orthonormal columns regardless of cap.
    assert basis.shape == (d, 2)
    gram = basis.t().matmul(basis)
    assert torch.allclose(gram, torch.eye(2), atol=1e-5)


def test_basis_drops_near_collinear_directions():
    name = "layer.1.weight"
    d = 16
    g1 = torch.randn(d)
    # g2 ~ scaled copy of g1: after QR the second direction has effective
    # norm ~0 and must be dropped.
    g2 = g1 * 3.0 + torch.randn(d) * 1e-9
    basis = build_capability_basis(
        ({name: g1}, {name: g2}),
        name,
        grad_like=torch.zeros(d),
        max_rank=3,
        min_norm=1e-4,
    )
    assert basis is not None
    assert basis.shape[1] == 1


def test_max_rank_truncation():
    name = "p"
    d = 64
    torch.manual_seed(1)
    stores = []
    for _ in range(5):
        v = torch.randn(d)
        stores.append({name: v / v.norm()})
    basis = build_capability_basis(
        stores, name, grad_like=torch.zeros(d), max_rank=3
    )
    assert basis is not None
    assert basis.shape == (d, 3)
    gram = basis.t().matmul(basis)
    assert torch.allclose(gram, torch.eye(3), atol=1e-5)


def test_projection_removes_capability_component():
    name = "layer.0.weight"
    d = 8
    e1 = torch.zeros(d); e1[0] = 1.0
    e2 = torch.zeros(d); e2[1] = 1.0
    raw = torch.tensor([3.0, 4.0, 1.0, 2.0, 0.5, -1.0, 0.0, 7.0])
    basis = build_capability_basis(
        ({name: e1}, {name: e2}), name, grad_like=raw
    )
    out = project_off_basis(raw.clone(), basis)
    assert torch.allclose(out[:2], torch.zeros(2), atol=1e-5)
    assert torch.allclose(out[2:], raw[2:], atol=1e-5)


def test_projection_strength_rho_half():
    name = "layer.0.weight"
    e1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    raw = torch.tensor([2.0, 5.0, -1.0, 0.0])
    basis = build_capability_basis(
        ({name: e1},), name, grad_like=raw
    )
    out = project_off_basis(raw.clone(), basis, rho=0.5)
    assert pytest.approx(out[0].item(), abs=1e-5) == 1.0
    assert torch.allclose(out[1:], raw[1:], atol=1e-5)


def test_returns_none_when_no_anchor():
    basis = build_capability_basis(
        (None, None), "any", grad_like=torch.zeros(4)
    )
    assert basis is None
