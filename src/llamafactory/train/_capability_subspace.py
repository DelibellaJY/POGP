# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Pure-torch helpers that build the per-layer capability subspace
described in the POGP paper Appendix:

* Stack the candidate base gradients column-wise.
* Run reduced QR; drop columns whose effective norm (|R_ii|) falls below
  ``min_norm``.
* Truncate to ``max_rank`` columns.
* Apply ``g <- g - rho * U (U^T g)``.

Both ``OrthogonalProjectionTrainer`` (SFT) and
``OrthogonalProjectionDPOTrainer`` import these helpers; isolating them
here lets us unit-test the math without dragging in deepspeed/tqdm/peft.
"""

from __future__ import annotations

from typing import Iterable, Optional

import torch


def build_capability_basis(
    base_grad_stores: Iterable[Optional[dict[str, "torch.Tensor"]]],
    name: str,
    *,
    grad_like: "torch.Tensor",
    max_rank: int = 3,
    min_norm: float = 1e-6,
    eps: float = 1e-8,
) -> Optional["torch.Tensor"]:
    """Return an orthonormal basis ``U`` shaped ``[D, r]`` for layer ``name``.

    ``base_grad_stores`` is an iterable of dicts (parameter name -> 1-D
    tensor on CPU). Tensors with the same parameter name are stacked
    column-wise. Each column is L2-normalized first to keep the QR
    numerically stable for small gradients.

    Returns ``None`` when no candidate column survives.
    """
    cols: list["torch.Tensor"] = []
    for store in base_grad_stores:
        if store is None or name not in store:
            continue
        vec = store[name]
        if vec is None:
            continue
        cols.append(vec.to(device=grad_like.device, dtype=grad_like.dtype).reshape(-1))
    if not cols:
        return None

    raw = torch.stack(cols, dim=1)
    col_norms = torch.norm(raw, dim=0, keepdim=True)
    mat = raw / (col_norms + eps)
    try:
        q, r = torch.linalg.qr(mat, mode="reduced")
    except Exception:
        # Fall back to QR on the unnormalized matrix if pre-normalization
        # produced something pathological.
        q, r = torch.linalg.qr(raw, mode="reduced")

    diag = torch.abs(torch.diagonal(r))
    keep_mask = diag > min_norm
    if int(keep_mask.sum().item()) == 0:
        return None
    q = q[:, keep_mask]
    if q.shape[1] > max_rank:
        q = q[:, :max_rank]
    return q.contiguous()


def project_off_basis(
    grad: "torch.Tensor",
    basis: "torch.Tensor",
    *,
    rho: float = 1.0,
) -> "torch.Tensor":
    """Apply ``g <- g - rho * U (U^T g)`` (Appendix Eq. for projected gradient)."""
    flat = grad.reshape(-1)
    u = basis.to(device=grad.device, dtype=grad.dtype)
    coeffs = u.t().matmul(flat)
    proj = u.matmul(coeffs)
    flat = flat - rho * proj
    return flat.view_as(grad)
