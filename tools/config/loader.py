"""Resolve experiment YAML configs into a single Python dict + CLI flags.

Cascade order (rightmost wins):

    1. configs/{backbone}/_base.yaml
    2. configs/{backbone}/{method}/{trait}_{level}.yaml
       (or configs/{backbone}/base/default.yaml for method=base)
    3. configs/_smoke/{method}/smoke.yaml          # only if POGP_SMOKE=1
    4. CLI overrides                                # forwarded by shell

The result is the canonical ``ExperimentConfig`` dict (see design §4.1).
This module also provides ``to_cli_flags`` to turn the ``llamafactory``
sub-block into ``--key value`` pairs and a ``__main__`` block that shells
can ``eval`` against.

CLI:

    python -m tools.config.loader \\
        --backbone llama3.1-8b-instruct --method pogp_sft \\
        --trait openness --level high \\
        --emit flags|json [-o KEY=VALUE ...]
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Mapping

try:
    import yaml  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "[ERROR] PyYAML not installed. Install it with: pip install pyyaml"
    ) from exc


VALID_BACKBONES = ("llama3.1-8b-instruct", "qwen2.5-7b-instruct")
VALID_TRAITS = ("openness", "conscientiousness", "extraversion",
                "agreeableness", "neuroticism", "default")
VALID_LEVELS = ("high", "low", "default")
VALID_METHODS = ("base", "prompt_inst", "prompt_demo", "p2",
                 "vector_injection", "sft", "dpo", "replay_sft", "anchor",
                 "pogp_sft", "pogp_dpo")

EXIT_TYPE_ERROR = 4   # config / type errors
EXIT_USAGE = 2        # bad CLI arg (trait/level/method)


class ConfigError(Exception):
    """Raised on missing files, missing required fields, type mismatches."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _repo_root() -> Path:
    """Return the repository root (parent of ``tools/`` or ``configs/``)."""
    here = Path(__file__).resolve()
    # tools/config/loader.py -> repo root is the project root.
    return here.parent.parent.parent


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        try:
            data = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ConfigError(f"YAML parse error in {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"YAML root must be a mapping in {path}")
    return data


def _deep_merge(a: dict[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    """Right-biased deep merge. ``b`` overrides ``a``; nested dicts merge recursively."""
    out = deepcopy(a)
    for k, v in b.items():
        if (k in out
                and isinstance(out[k], dict)
                and isinstance(v, Mapping)):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def _substitute_env_vars(node: Any, env: Mapping[str, str]) -> Any:
    """Replace ``${VAR}`` placeholders in any string leaves of ``node``.

    Missing variables raise :class:`ConfigError` so we never silently leave
    ``${MODEL_DIR}`` literal in a path passed to ``llamafactory-cli train``.
    """
    if isinstance(node, dict):
        return {k: _substitute_env_vars(v, env) for k, v in node.items()}
    if isinstance(node, list):
        return [_substitute_env_vars(v, env) for v in node]
    if isinstance(node, str):
        return _expand(node, env)
    return node


def _expand(value: str, env: Mapping[str, str]) -> str:
    import re
    pattern = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

    def _repl(match: "re.Match[str]") -> str:
        name = match.group(1)
        default = match.group(2)
        if name in env:
            return env[name]
        if default is not None:
            return default
        raise ConfigError(
            f"Missing required environment variable '{name}' "
            f"in value '{value}'. Export it or provide a default "
            f"with ${{{name}:-fallback}}."
        )

    return pattern.sub(_repl, value)


def _format_run_id(backbone: str, method: str, trait: str, level: str) -> str:
    if method == "base":
        return f"{backbone}__base__default"
    return f"{backbone}__{method}__{trait}__{level}"


def _output_dir(backbone: str, method: str, trait: str, level: str) -> str:
    if method == "base":
        return f"output/{backbone}/base/default"
    return f"output/{backbone}/{method}/{trait}_{level}"


def _validate_input(backbone: str, method: str, trait: str, level: str) -> None:
    if backbone not in VALID_BACKBONES:
        print(f"[ERROR] Unknown backbone '{backbone}'. Allowed: "
              f"{', '.join(VALID_BACKBONES)}", file=sys.stderr)
        sys.exit(EXIT_USAGE)
    if method not in VALID_METHODS:
        print(f"[ERROR] Unknown method '{method}'. Allowed: "
              f"{', '.join(VALID_METHODS)}", file=sys.stderr)
        sys.exit(EXIT_USAGE)
    if method == "base":
        return  # trait/level ignored
    if trait not in VALID_TRAITS or trait == "default":
        print(f"[ERROR] Unknown trait '{trait}'. Allowed: "
              f"openness, conscientiousness, extraversion, agreeableness, "
              f"neuroticism", file=sys.stderr)
        sys.exit(EXIT_USAGE)
    if level not in VALID_LEVELS or level == "default":
        print(f"[ERROR] Unknown level '{level}'. Allowed: high, low",
              file=sys.stderr)
        sys.exit(EXIT_USAGE)


def _validate_types(cfg: Mapping[str, Any]) -> None:
    """Type-check a few high-leverage numeric fields."""
    lf = cfg.get("llamafactory") or {}
    if "learning_rate" in lf:
        try:
            float(lf["learning_rate"])
        except (TypeError, ValueError):
            raise ConfigError(
                f"llamafactory.learning_rate must be a number; "
                f"got {lf['learning_rate']!r}"
            )
    pogp = cfg.get("pogp") or {}
    if "base_threshold" in pogp:
        try:
            v = float(pogp["base_threshold"])
        except (TypeError, ValueError):
            raise ConfigError(
                f"pogp.base_threshold must be a number; got {pogp['base_threshold']!r}"
            )
        if v < 0:
            raise ConfigError(f"pogp.base_threshold must be >= 0; got {v}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def resolve_config(
    backbone: str,
    method: str,
    trait: str = "default",
    level: str = "default",
    smoke: bool | None = None,
    overrides: Mapping[str, Any] | None = None,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Merge YAML cascade into a single config dict.

    Raises :class:`ConfigError` on missing files / type errors.
    Validates trait/level/method via :func:`_validate_input` (which exits 2
    on invalid input — call sites that want to handle errors should validate
    arguments themselves).
    """
    _validate_input(backbone, method, trait, level)
    if smoke is None:
        smoke = os.environ.get("POGP_SMOKE") == "1"
    if env is None:
        env = os.environ
    if repo_root is None:
        repo_root = _repo_root()

    base_path = repo_root / "configs" / backbone / "_base.yaml"
    base_cfg = _read_yaml(base_path)

    if method == "base":
        method_path = repo_root / "configs" / backbone / "base" / "default.yaml"
    else:
        method_path = (repo_root / "configs" / backbone / method
                       / f"{trait}_{level}.yaml")
    method_cfg = _read_yaml(method_path)

    cfg = _deep_merge(base_cfg, method_cfg)

    if smoke:
        smoke_path = repo_root / "configs" / "_smoke" / method / "smoke.yaml"
        if smoke_path.exists():
            smoke_cfg = _read_yaml(smoke_path)
            cfg = _deep_merge(cfg, smoke_cfg)

    if overrides:
        cfg = _deep_merge(cfg, dict(overrides))

    # Inject canonical fields if not present.
    cfg.setdefault("backbone", backbone)
    cfg.setdefault("method", method)
    if method == "base":
        cfg.setdefault("trait", "default")
        cfg.setdefault("level", "default")
    else:
        cfg.setdefault("trait", trait)
        cfg.setdefault("level", level)
    cfg.setdefault("run_id", _format_run_id(backbone, method, trait, level))
    cfg.setdefault("seed", 42)

    # Ensure llamafactory.output_dir is set when this method trains.
    lf = cfg.setdefault("llamafactory", {})
    if "output_dir" not in lf and method not in ("base", "prompt_inst",
                                                 "prompt_demo", "p2",
                                                 "vector_injection"):
        lf["output_dir"] = _output_dir(backbone, method, trait, level)

    cfg = _substitute_env_vars(cfg, env)
    _validate_types(cfg)
    return cfg


def to_cli_flags(d: Mapping[str, Any]) -> list[str]:
    """Convert a flat ``llamafactory`` sub-block into a list of CLI flags.

    Booleans are emitted as ``--key True`` / ``--key False`` (LLaMA-Factory
    convention). Nested dicts/lists are not supported here — use the
    ``llamafactory`` sub-block which is intentionally flat.
    """
    flags: list[str] = []
    for k in sorted(d.keys()):
        v = d[k]
        if v is None:
            continue
        if isinstance(v, bool):
            flags.append(f"--{k}")
            flags.append("True" if v else "False")
        elif isinstance(v, (list, tuple)):
            flags.append(f"--{k}")
            flags.append(",".join(str(x) for x in v))
        else:
            flags.append(f"--{k}")
            flags.append(str(v))
    return flags


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

def _parse_overrides(items: Iterable[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ConfigError(f"--override expects KEY=VALUE; got {item!r}")
        key, _, value = item.partition("=")
        # Try to parse as JSON for typed scalars; fall back to string.
        try:
            parsed: Any = json.loads(value)
        except json.JSONDecodeError:
            parsed = value
        # Support dotted paths: ``llamafactory.learning_rate=2e-5``
        target = out
        parts = key.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = parsed
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tools.config.loader",
                                description=__doc__.split("\n")[0])
    p.add_argument("--backbone", required=True, choices=VALID_BACKBONES)
    p.add_argument("--method", required=True, choices=VALID_METHODS)
    p.add_argument("--trait", default="default")
    p.add_argument("--level", default="default")
    p.add_argument("--smoke", action="store_true",
                   help="Force-enable smoke overlay (also POGP_SMOKE=1).")
    p.add_argument("-o", "--override", action="append", default=[],
                   help="KEY=VALUE override; KEY may be dotted (a.b.c=1).")
    p.add_argument("--emit", choices=("flags", "json", "run_id", "output_dir"),
                   default="json")
    args = p.parse_args(argv)

    smoke = args.smoke or os.environ.get("POGP_SMOKE") == "1"

    try:
        overrides = _parse_overrides(args.override)
        cfg = resolve_config(args.backbone, args.method, args.trait,
                             args.level, smoke=smoke, overrides=overrides)
    except ConfigError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return EXIT_TYPE_ERROR

    if args.emit == "json":
        print(json.dumps(cfg, sort_keys=True, indent=2, default=str))
    elif args.emit == "flags":
        flags = to_cli_flags(cfg.get("llamafactory") or {})
        # shlex.join keeps it eval-safe for shell.
        print(shlex.join(flags))
    elif args.emit == "run_id":
        print(cfg["run_id"])
    elif args.emit == "output_dir":
        print((cfg.get("llamafactory") or {}).get("output_dir")
              or _output_dir(args.backbone, args.method, args.trait, args.level))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
