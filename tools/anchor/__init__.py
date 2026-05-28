"""Anchor regularization callback for LLaMA-Factory.

Re-exports :class:`AnchorRegCallback` so that
``LLAMAFACTORY_EXTRA_CALLBACKS=tools.anchor.AnchorRegCallback`` resolves.
"""

from tools.anchor.callback import AnchorRegCallback  # noqa: F401

__all__ = ["AnchorRegCallback"]
