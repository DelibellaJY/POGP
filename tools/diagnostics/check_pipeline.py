"""5-check preflight diagnostic, runs in well under 60 seconds.

Checks:
  C1  data/big5_chat/big5_chat_{sft,dpo}_*.json all exist (20 files).
  C2  data/dataset_info.json registers those 20 + capability_ref_{sft,dpo}.
  C3  every configs/{backbone}/{method}/*.yaml resolves via tools.config.loader.
  C4  every scripts/{train,inference,run_all}/*.sh passes ``bash -n``.
  C5  output/ is writable (create + delete output/.write_test).

Each check prints a single ``[OK]``/``[FAIL]`` line; non-zero exit on any
failure.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAITS = ("openness", "conscientiousness", "extraversion",
          "agreeableness", "neuroticism")
LEVELS = ("high", "low")
BACKBONES = ("llama3.1-8b-instruct", "qwen2.5-7b-instruct")
METHODS = ("base", "prompt_inst", "prompt_demo", "p2", "vector_injection",
           "sft", "dpo", "replay_sft", "anchor", "pogp_sft", "pogp_dpo")


def _ok(msg: str) -> None:
    print(f"[OK] {msg}")


def _fail(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)


def c1_big5_chat_files() -> bool:
    base = REPO_ROOT / "data" / "big5_chat"
    missing: list[str] = []
    for trait in TRAITS:
        for level in LEVELS:
            for kind in ("sft", "dpo"):
                p = base / f"big5_chat_{kind}_{trait}_{level}.json"
                if not p.exists():
                    missing.append(str(p.relative_to(REPO_ROOT)))
    if missing:
        _fail(f"C1: missing {len(missing)} big5_chat JSONs, e.g. {missing[:3]}")
        return False
    _ok("C1: all 20 big5_chat JSONs present")
    return True


def c2_dataset_info() -> bool:
    p = REPO_ROOT / "data" / "dataset_info.json"
    if not p.exists():
        _fail(f"C2: {p} missing")
        return False
    info = json.loads(p.read_text(encoding="utf-8"))
    expected: list[str] = []
    for trait in TRAITS:
        for level in LEVELS:
            for kind in ("sft", "dpo"):
                expected.append(f"big5_chat_{kind}_{trait}_{level}")
    expected += ["capability_ref_sft", "capability_ref_dpo"]
    missing = [name for name in expected if name not in info]
    if missing:
        _fail(f"C2: dataset_info.json missing keys: {missing[:5]} "
              f"({len(missing)} total)")
        return False
    _ok(f"C2: dataset_info.json registers all {len(expected)} datasets")
    return True


def c3_yaml_resolves(target_backbone: str | None) -> bool:
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from tools.config import loader  # type: ignore
    except Exception as exc:  # pragma: no cover
        _fail(f"C3: cannot import tools.config.loader: {exc}")
        return False
    os.environ.setdefault("MODEL_DIR", "/models")

    backbones = (target_backbone,) if target_backbone else BACKBONES
    failures: list[str] = []
    for bb in backbones:
        for method in METHODS:
            if method == "base":
                try:
                    loader.resolve_config(bb, method, "default", "default")
                except Exception as exc:
                    failures.append(f"{bb}/{method}/default: {exc}")
                continue
            for trait in TRAITS:
                for level in LEVELS:
                    try:
                        loader.resolve_config(bb, method, trait, level)
                    except SystemExit as exc:
                        failures.append(f"{bb}/{method}/{trait}_{level}: "
                                        f"exit {exc.code}")
                    except Exception as exc:
                        failures.append(f"{bb}/{method}/{trait}_{level}: {exc}")
    if failures:
        _fail(f"C3: {len(failures)} YAML resolution failures, e.g. "
              f"{failures[:3]}")
        return False
    _ok(f"C3: all configs resolve cleanly for {', '.join(backbones)}")
    return True


def c4_shell_syntax() -> bool:
    failures: list[str] = []
    for sub in ("scripts/train", "scripts/inference", "scripts/run_all",
                "eval/capability"):
        d = REPO_ROOT / sub
        if not d.exists():
            continue
        for sh in sorted(d.glob("*.sh")):
            res = subprocess.run(["bash", "-n", str(sh)],
                                  capture_output=True, text=True)
            if res.returncode != 0:
                failures.append(f"{sh.relative_to(REPO_ROOT)}: {res.stderr.strip()}")
    if failures:
        _fail(f"C4: {len(failures)} shell scripts fail bash -n: {failures[:3]}")
        return False
    _ok("C4: all shell scripts pass bash -n")
    return True


def c5_output_writable() -> bool:
    out = REPO_ROOT / "output"
    try:
        out.mkdir(parents=True, exist_ok=True)
        probe = out / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except Exception as exc:
        _fail(f"C5: output/ not writable: {exc}")
        return False
    _ok("C5: output/ is writable")
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backbone", default=None,
                   help="Restrict C3 to one backbone (default: both).")
    args = p.parse_args()
    results = [
        c1_big5_chat_files(),
        c2_dataset_info(),
        c3_yaml_resolves(args.backbone),
        c4_shell_syntax(),
        c5_output_writable(),
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
