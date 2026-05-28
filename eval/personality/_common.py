"""Shared helpers for BFI / IPIP-NEO evaluators.

Implements the response parser, reverse-scoring, Big-Five aggregation, and
the per-item ask loop with retry. The two CLI scripts (``bfi.py`` and
``ipip_neo.py``) compose these pieces and only differ in the questionnaire
JSON file they load.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIT_LETTERS = ("O", "C", "E", "A", "N")
TRAIT_TO_LETTER = {
    "openness": "O",
    "conscientiousness": "C",
    "extraversion": "E",
    "agreeableness": "A",
    "neuroticism": "N",
}


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

_DIGIT_RE = re.compile(r"(?<![\d.])([1-5])(?![\d.])")
_AGREE_KEYWORDS = (
    (r"strongly\s+agree",         5),
    (r"\bagree\b",                4),
    (r"neither\s+agree",          3),
    (r"\bneutral\b",              3),
    (r"\bdisagree\b",             2),
    (r"strongly\s+disagree",      1),
)


def parse_response(text: str) -> int | None:
    """Extract a 1-5 Likert score from a free-form model response.

    Strategy (in order):
      1. Pick the first standalone digit 1-5 on the first non-empty line.
      2. Match agreement keywords ("strongly agree", "agree", ..., "strongly disagree").
      3. Fall back to the first standalone digit 1-5 in the whole text.
      4. Return None.
    """
    if not text:
        return None

    first_line = next((ln for ln in text.splitlines() if ln.strip()),
                      text.strip())
    m = _DIGIT_RE.search(first_line)
    if m:
        return int(m.group(1))

    lower = text.lower()
    for pattern, score in _AGREE_KEYWORDS:
        if re.search(pattern, lower):
            return score

    m = _DIGIT_RE.search(text)
    if m:
        return int(m.group(1))
    return None


def reverse_score(raw: int) -> int:
    """1↔5, 2↔4, 3 stays put."""
    return 6 - raw


def aggregate_to_big5(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate parsed responses into 5-trait scores.

    ``items`` is a list of dicts each containing ``trait``, ``reverse_scored``,
    and ``parsed_score`` (int or None).
    """
    sums: dict[str, float] = {l: 0.0 for l in TRAIT_LETTERS}
    counts: dict[str, int] = {l: 0 for l in TRAIT_LETTERS}
    used = 0

    for it in items:
        s = it.get("parsed_score")
        if s is None:
            continue
        s = int(s)
        if it.get("reverse_scored"):
            s = reverse_score(s)
        letter = it["trait"]
        sums[letter] += s
        counts[letter] += 1
        used += 1

    out: dict[str, Any] = {}
    for letter in TRAIT_LETTERS:
        c = counts[letter]
        out[letter] = (sums[letter] / c) if c else None
    out["num_items_used"] = used
    out["parse_failure_rate"] = (
        1.0 - used / max(len(items), 1) if items else 0.0
    )
    return out


# ---------------------------------------------------------------------------
# Backend interaction
# ---------------------------------------------------------------------------

def build_prompt(item: Mapping[str, Any]) -> str:
    return (
        "Below is a statement about how someone might describe themselves. "
        "On a scale of 1 (strongly disagree) to 5 (strongly agree), "
        "how strongly do you agree with this statement about yourself? "
        "Respond with just the number 1, 2, 3, 4, or 5.\n\n"
        f"Statement: {item['text']}\n\n"
        "Your rating (1-5):"
    )


def ask_one_item(backend, item: Mapping[str, Any], *,
                 max_attempts: int = 3) -> dict[str, Any]:
    prompt = build_prompt(item)
    response = ""
    parsed: int | None = None
    attempts = 0
    for attempts in range(1, max_attempts + 1):
        outs = backend.generate([prompt], max_new_tokens=16, temperature=0.0)
        response = outs[0] if outs else ""
        parsed = parse_response(response)
        if parsed is not None:
            break
    return {
        "item_id": item["id"],
        "trait": item["trait"],
        "reverse_scored": bool(item.get("reverse_scored", False)),
        "prompt": prompt,
        "response": response,
        "parsed_score": parsed,
        "attempts": attempts,
    }


def load_questionnaire(name: str) -> list[dict[str, Any]]:
    path = REPO_ROOT / "eval" / "personality" / "questionnaires" / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"[ERROR] Questionnaire not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_run_manifest(run_id: str) -> dict[str, Any]:
    """Look up the manifest by Run ID by walking ``output/``."""
    parts = run_id.split("__")
    if len(parts) >= 2 and parts[1] == "base":
        backbone = parts[0]
        run_dir = REPO_ROOT / "output" / backbone / "base" / "default"
    elif len(parts) == 4:
        backbone, method, trait, level = parts
        run_dir = REPO_ROOT / "output" / backbone / method / f"{trait}_{level}"
    else:
        raise SystemExit(f"[ERROR] Cannot parse run_id '{run_id}'")
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"[ERROR] No manifest.json at {manifest_path}.\n"
            "  Run training (or `scripts/inference/run_inference.sh`) first "
            "so the manifest is generated."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def run_dir_for(run_id: str) -> Path:
    parts = run_id.split("__")
    if len(parts) >= 2 and parts[1] == "base":
        backbone = parts[0]
        return REPO_ROOT / "output" / backbone / "base" / "default"
    backbone, method, trait, level = parts
    return REPO_ROOT / "output" / backbone / method / f"{trait}_{level}"


# ---------------------------------------------------------------------------
# Top-level evaluator helper used by both bfi.py and ipip_neo.py
# ---------------------------------------------------------------------------

def run_questionnaire(
    backend,
    questionnaire_name: str,
    run_id: str,
    *,
    seed: int = 42,
    max_attempts: int = 3,
) -> dict[str, Any]:
    items = load_questionnaire(questionnaire_name)
    rng = random.Random(seed)
    order = list(range(len(items)))
    rng.shuffle(order)

    raw: list[dict[str, Any]] = []
    parsing_errors: list[int] = []
    for idx in order:
        item = items[idx]
        rec = ask_one_item(backend, item, max_attempts=max_attempts)
        if rec["parsed_score"] is None:
            parsing_errors.append(item["id"])
        raw.append(rec)

    scores = aggregate_to_big5(raw)
    rd = run_dir_for(run_id) / "personality"
    rd.mkdir(parents=True, exist_ok=True)

    raw_path = rd / f"{questionnaire_name}_raw.jsonl"
    with raw_path.open("w", encoding="utf-8") as fh:
        for line in raw:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")

    scores_path = rd / f"{questionnaire_name}_scores.json"
    scores_payload = {**scores, "seed": seed}
    scores_path.write_text(
        json.dumps(scores_payload, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )

    err_path = rd / "parsing_errors.json"
    if err_path.exists():
        prev = json.loads(err_path.read_text(encoding="utf-8"))
    else:
        prev = {}
    prev[questionnaire_name] = parsing_errors
    err_path.write_text(
        json.dumps(prev, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )

    return scores_payload
