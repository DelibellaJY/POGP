"""Prepare Big5-Chat training data.

Inputs
------
``data/big5_chat/big5_chat_dataset.csv``

The CSV is the public Big5-Chat dump (one row per (trait, level, original_index)
sample) with at minimum the columns:

  * ``trait``           : one of {openness, conscientiousness, extraversion,
                          agreeableness, neuroticism}
  * ``level``           : ``high`` or ``low``
  * ``original_index``  : pairing key linking matching ``high`` and ``low``
                          rows together (used to build DPO chosen/rejected
                          pairs).
  * ``train_instruction`` (system) / ``train_input`` (prompt) /
    ``train_output`` (response).

Outputs (``--output_dir``)
--------------------------
10 SFT JSONs and 10 DPO JSONs:

  * ``big5_chat_sft_{trait}_{level}.json``  (5 traits x 2 levels)
  * ``big5_chat_dpo_{trait}_{level}.json``  (5 traits x 2 levels)

The dataset names are already registered in ``data/dataset_info.json`` and
must remain stable across runs.

Hugging Face datasets used
--------------------------
None. The script reads the local Big5-Chat CSV only.

Default seed: 17.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_INPUT_CSV = "data/big5_chat/big5_chat_dataset.csv"
DEFAULT_OUTPUT_DIR = "data/big5_chat"
DEFAULT_SEED = 17
TRAITS = ("openness", "conscientiousness", "extraversion",
          "agreeableness", "neuroticism")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input_csv", default=DEFAULT_INPUT_CSV,
                   help="Path to big5_chat_dataset.csv (default: %(default)s)")
    p.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR,
                   help="Where to write SFT/DPO JSONs (default: %(default)s)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="Random seed; recorded but not actively used in this "
                        "script because grouping is deterministic. "
                        "(default: %(default)s)")
    p.add_argument("--num_samples", type=int, default=0,
                   help="If >0, cap each (trait, level) bucket to this many "
                        "SFT entries. 0 = no cap. (default: %(default)s)")
    return p.parse_args()


def load_csv(csv_path: str) -> list[dict[str, str]]:
    if not os.path.exists(csv_path):
        raise SystemExit(
            f"[ERROR] Input CSV not found: {csv_path}\n"
            f"  Place the Big5-Chat CSV at this path or pass --input_csv."
        )
    csv.field_size_limit(10 ** 7)
    rows: list[dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(row)
    return rows


def build_sft(rows: list[dict[str, str]],
              num_samples: int = 0) -> dict[tuple[str, str], list[dict[str, str]]]:
    """Group rows into ``{(trait, level): [sft_entry, ...]}``."""
    sft_data: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        trait = row["trait"]
        level = row["level"]
        sft_data[(trait, level)].append({
            "system": row["train_instruction"],
            "prompt": row["train_input"],
            "response": row["train_output"],
        })
    if num_samples > 0:
        for key, entries in sft_data.items():
            sft_data[key] = entries[:num_samples]
    return sft_data


def build_dpo_pairs(rows: list[dict[str, str]]) -> tuple[
    dict[str, list[dict[str, str]]],
    dict[str, list[dict[str, str]]],
    int,
]:
    """Pair high/low rows on ``(trait, original_index)`` into DPO entries."""
    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        grouped[(row["trait"], row["original_index"])][row["level"]] = row

    dpo_high: dict[str, list[dict[str, str]]] = defaultdict(list)
    dpo_low: dict[str, list[dict[str, str]]] = defaultdict(list)

    missing = 0
    for (trait, _orig_idx), levels in grouped.items():
        if "high" not in levels or "low" not in levels:
            missing += 1
            continue
        high_row = levels["high"]
        low_row = levels["low"]
        dpo_high[trait].append({
            "system": high_row["train_instruction"],
            "prompt": high_row["train_input"],
            "chosen": high_row["train_output"],
            "rejected": low_row["train_output"],
        })
        dpo_low[trait].append({
            "system": low_row["train_instruction"],
            "prompt": low_row["train_input"],
            "chosen": low_row["train_output"],
            "rejected": high_row["train_output"],
        })
    return dpo_high, dpo_low, missing


def dump(path: str, items: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(items, fh, ensure_ascii=False, indent=2)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args() if argv is None else _parse_args()  # noqa: F841

    rows = load_csv(args.input_csv)
    print(f"[INFO] Loaded {len(rows)} rows from {args.input_csv}")

    sft_data = build_sft(rows, num_samples=args.num_samples)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print("[INFO] Writing SFT files...")
    for (trait, level), entries in sft_data.items():
        out_path = os.path.join(args.output_dir,
                                f"big5_chat_sft_{trait}_{level}.json")
        dump(out_path, entries)
        print(f"  - {out_path}: {len(entries)} entries")

    print("[INFO] Writing DPO files...")
    dpo_high, dpo_low, missing = build_dpo_pairs(rows)
    if missing:
        print(f"[WARN] {missing} groups missing one of high/low; skipped.",
              file=sys.stderr)
    for trait in TRAITS:
        if trait not in dpo_high:
            continue
        high_path = os.path.join(args.output_dir,
                                 f"big5_chat_dpo_{trait}_high.json")
        low_path = os.path.join(args.output_dir,
                                f"big5_chat_dpo_{trait}_low.json")
        dump(high_path, dpo_high[trait])
        dump(low_path, dpo_low[trait])
        print(f"  - {high_path}: {len(dpo_high[trait])} entries")
        print(f"  - {low_path}: {len(dpo_low[trait])} entries")

    print("[INFO] Big5-Chat data preparation complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
