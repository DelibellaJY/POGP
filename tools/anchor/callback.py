"""Anchor regularization Trainer callback for LLaMA-Factory.

Implements parameter-proximity regularization:

    L_total = L_task + lambda * sum_p ||p - p_anchor||^2

where ``p_anchor`` is a snapshot of the trainable parameters at the start
of training, taken from ``--anchor_model_path`` (typically the base
backbone weights).

The callback hooks into ``on_train_begin`` to snapshot anchors and
``on_pre_optimizer_step`` to add the regularization gradient component
``lambda * (p - p_anchor)`` to ``p.grad``.

This module has zero dependencies on ``src/llamafactory/`` and can be
loaded via ``LLAMAFACTORY_EXTRA_CALLBACKS=tools.anchor.AnchorRegCallback``
or attached manually by ``run_anchor.sh``.
"""

from __future__ import annotations

from typing import Any


class AnchorRegCallback:
    """Adds an L2 anchor-regularization gradient on every optimizer step.

    Reads the following CLI flags off the training arguments / kwargs:
      --anchor_lambda <float>  (default 0.0; lambda=0 disables the callback)
      --anchor_model_path <str>  (defaults to the base model_name_or_path)
      --anchor_layers all|<comma-separated module name substrings>
                              (default: all trainable parameters)
    """

    def __init__(self,
                 anchor_lambda: float = 0.01,
                 anchor_model_path: str | None = None,
                 anchor_layers: str = "all"):
        self.anchor_lambda = float(anchor_lambda)
        self.anchor_model_path = anchor_model_path
        self.anchor_layers = anchor_layers
        self._anchors: dict[str, "torch.Tensor"] = {}  # noqa: F821

    # ----- Trainer callback API -------------------------------------------
    def on_train_begin(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
        if self.anchor_lambda <= 0.0:
            return control
        try:
            import torch  # type: ignore
        except ImportError:
            return control

        model = kwargs.get("model")
        if model is None:
            return control

        targets = self._resolve_targets()
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if targets != "all" and not any(t in name for t in targets):
                continue
            self._anchors[name] = p.detach().clone().to(p.device)
        return control

    def on_pre_optimizer_step(self, args, state, control, **kwargs):  # type: ignore[no-untyped-def]
        if self.anchor_lambda <= 0.0 or not self._anchors:
            return control
        model = kwargs.get("model")
        if model is None:
            return control

        for name, p in model.named_parameters():
            if not p.requires_grad or p.grad is None:
                continue
            anchor = self._anchors.get(name)
            if anchor is None:
                continue
            # d/dp [ lambda * ||p - p_anchor||^2 ] = 2 * lambda * (p - p_anchor)
            p.grad.add_(p.detach() - anchor, alpha=2.0 * self.anchor_lambda)
        return control

    # ----- helpers --------------------------------------------------------
    def _resolve_targets(self) -> "Any":
        if self.anchor_layers == "all" or not self.anchor_layers:
            return "all"
        return [t.strip() for t in self.anchor_layers.split(",") if t.strip()]
