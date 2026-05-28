"""Combine BFI and IPIP-NEO results into ``personality/summary.json``.

Reads the two ``*_scores.json`` files for a run and writes a summary file
that exposes:

  * ``bfi`` and ``ipip_neo`` — full 5-trait dicts
  * ``pers_bfi``, ``pers_ipip_neo`` — raw target-trait scores
  * ``pers_avg`` — average of the two on the target trait

**Important contract**: this file stores RAW target-trait scores. The
``level=low`` inversion (``6 − score``) happens in
``eval/aggregate/compute_metrics.py``, not here. This keeps the source of
truth uniform and reversible.

CLI:
    python -m eval.personality._summary --run_id <run_id>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.personality._common import (TRAIT_TO_LETTER, load_run_manifest,
                                       run_dir_for)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run_id", required=True)
    args = p.parse_args()

    manifest = load_run_manifest(args.run_id)
    rd = run_dir_for(args.run_id) / "personality"

    bfi_path = rd / "bfi_scores.json"
    ipip_path = rd / "ipip_neo_scores.json"
    if not bfi_path.exists():
        print(f"[ERROR] Missing {bfi_path}; run bfi.py first.", file=sys.stderr)
        return 1
    if not ipip_path.exists():
        print(f"[ERROR] Missing {ipip_path}; run ipip_neo.py first.",
              file=sys.stderr)
        return 1
    bfi = json.loads(bfi_path.read_text(encoding="utf-8"))
    ipip = json.loads(ipip_path.read_text(encoding="utf-8"))

    trait_full = manifest.get("trait", "default")
    level = manifest.get("level", "default")

    if trait_full in TRAIT_TO_LETTER:
        letter = TRAIT_TO_LETTER[trait_full]
        pers_bfi = bfi.get(letter)
        pers_ipip = ipip.get(letter)
        if pers_bfi is None or pers_ipip is None:
            pers_avg = None
        else:
            pers_avg = (pers_bfi + pers_ipip) / 2.0
    else:
        pers_bfi = None
        pers_ipip = None
        pers_avg = None

    summary = {
        "run_id": args.run_id,
        "trait": trait_full,
        "level": level,
        "bfi": bfi,
        "ipip_neo": ipip,
        "pers_bfi": pers_bfi,
        "pers_ipip_neo": pers_ipip,
        "pers_avg": pers_avg,
    }

    out_path = rd / "summary.json"
    out_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    print(f"[INFO] Wrote {out_path}")
    print(f"  pers_bfi={pers_bfi}, pers_ipip_neo={pers_ipip}, "
          f"pers_avg={pers_avg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
