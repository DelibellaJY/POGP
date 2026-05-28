"""Manifest writer used by training and evaluation entrypoints.

Writes ``output/{run_id}/manifest.json`` with a documented schema:

* On *pre* call we capture: run id, backbone/method/trait/level, git commit
  (with ``+dirty`` suffix), Python/torch/cuda versions, full cmdline, and
  the resolved config dict.
* On *post* call we read the previous file and append ``wall_time_s``,
  ``final_loss``, ``exit_code`` and ``completed_at``.

If a ``manifest.json`` already exists when *pre* is called, it is renamed
to ``manifest.{ISO_timestamp}.json`` first so no information is lost.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
            cwd=Path(__file__).resolve().parents[1],
        ).decode().strip()
    except Exception:
        return "unknown"
    try:
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL,
            cwd=Path(__file__).resolve().parents[1],
        ).decode().strip()
        if dirty:
            out += "+dirty"
    except Exception:
        pass
    return out


def _torch_info() -> tuple[str, str | None]:
    try:
        import torch  # type: ignore
        return torch.__version__, getattr(torch.version, "cuda", None)
    except Exception:
        return "unknown", None


def _iso_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(
        microsecond=0, tzinfo=None).isoformat() + "Z"


def _safe_timestamp() -> str:
    """File-system-safe ISO-ish timestamp."""
    return _iso_now().replace(":", "-")


def _sanitize_for_json(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _sanitize_for_json(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_sanitize_for_json(v) for v in node]
    if isinstance(node, (str, int, float, bool)) or node is None:
        return node
    return str(node)


def write_manifest_pre(run_dir: Path,
                       run_id: str,
                       cmdline: list[str],
                       resolved_config: dict[str, Any]) -> Path:
    """Write a fresh ``manifest.json`` for this run, backing up any prior one.

    Returns the path to the new manifest.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        backup = run_dir / f"manifest.{_safe_timestamp()}.json"
        # Avoid clobbering a backup written in the same second.
        i = 0
        while backup.exists():
            i += 1
            backup = run_dir / f"manifest.{_safe_timestamp()}-{i}.json"
        manifest_path.rename(backup)

    torch_version, cuda_version = _torch_info()
    payload: dict[str, Any] = {
        "run_id": run_id,
        "backbone": resolved_config.get("backbone"),
        "method": resolved_config.get("method"),
        "trait": resolved_config.get("trait"),
        "level": resolved_config.get("level"),
        "git_commit": _git_commit(),
        "python_version": sys.version.split()[0],
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "cmdline": cmdline,
        "resolved_config": _sanitize_for_json(resolved_config),
        "started_at": _iso_now(),
    }
    manifest_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    return manifest_path


def write_manifest_post(run_dir: Path,
                        wall_time_s: float | None = None,
                        final_loss: float | None = None,
                        exit_code: int | None = None) -> None:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        # Pre never ran — bail quietly; the entrypoint should print a warning.
        return
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if wall_time_s is not None:
        data["wall_time_s"] = wall_time_s
    if final_loss is not None:
        data["final_loss"] = final_loss
    if exit_code is not None:
        data["exit_code"] = exit_code
    data["completed_at"] = _iso_now()
    manifest_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def parse_final_loss_from_log(log_path: Path) -> float | None:
    """Best-effort scan of a training log for ``train_loss`` or final loss."""
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    # LLaMA-Factory prints lines like "train_loss: 0.4231" or `'loss': 0.42`.
    candidates = re.findall(
        r"(?:train_loss|final_loss|'loss')[\s:'=]+([\d.eE+-]+)", text)
    if not candidates:
        return None
    try:
        return float(candidates[-1])
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# CLI for shell entry points
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tools.manifest")
    sub = p.add_subparsers(dest="cmd", required=True)

    pre = sub.add_parser("pre", help="Write the pre-run manifest.")
    pre.add_argument("--run_dir", required=True, type=Path)
    pre.add_argument("--run_id", required=True)
    pre.add_argument("--cmdline", required=True,
                     help="Original cmdline (already shell-quoted).")
    pre.add_argument("--config_json", required=True,
                     help="Resolved config as a JSON string.")

    post = sub.add_parser("post", help="Update the manifest with end-of-run fields.")
    post.add_argument("--run_dir", required=True, type=Path)
    post.add_argument("--wall_time_s", type=float, default=None)
    post.add_argument("--final_loss", type=float, default=None)
    post.add_argument("--exit_code", type=int, default=None)
    post.add_argument("--log_path", type=Path, default=None,
                      help="If provided and --final_loss is missing, parse from log.")

    args = p.parse_args(argv)

    if args.cmd == "pre":
        try:
            cfg = json.loads(args.config_json)
        except json.JSONDecodeError as exc:
            print(f"[ERROR] --config_json is not valid JSON: {exc}",
                  file=sys.stderr)
            return 1
        cmdline = shlex.split(args.cmdline) if args.cmdline else []
        write_manifest_pre(args.run_dir, args.run_id, cmdline, cfg)
    elif args.cmd == "post":
        final_loss = args.final_loss
        if final_loss is None and args.log_path is not None:
            final_loss = parse_final_loss_from_log(args.log_path)
        write_manifest_post(args.run_dir,
                            wall_time_s=args.wall_time_s,
                            final_loss=final_loss,
                            exit_code=args.exit_code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
