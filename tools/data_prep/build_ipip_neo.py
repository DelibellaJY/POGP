"""Materialize ``eval/personality/questionnaires/ipip_neo.json`` (120 items).

The IPIP-NEO-120 short form (Johnson, 2014) consists of 120 items across
the Big Five domains (24 per domain). For licensing simplicity we
reproduce the public-domain item statements (IPIP items are released to
the public domain by Goldberg et al.).

Run once with:

    python tools/data_prep/build_ipip_neo.py

Re-running is idempotent (byte-identical output).
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "eval" / "personality" / "questionnaires" / "ipip_neo.json"


# IPIP-NEO-120 short form, Big-Five-domain ordering (24 items per trait).
# Items keyed (text, reverse_scored?). Source: ipip.ori.org, public domain.
ITEMS: list[tuple[str, str, bool]] = [
    # --- Openness (O) ---
    ("O", "Have a vivid imagination.", False),
    ("O", "Believe in the importance of art.", False),
    ("O", "Have a rich vocabulary.", False),
    ("O", "Enjoy hearing new ideas.", False),
    ("O", "Get excited by new ideas.", False),
    ("O", "Tend to vote for liberal political candidates.", False),
    ("O", "Enjoy thinking about things.", False),
    ("O", "Believe that there is no absolute right or wrong.", False),
    ("O", "Like to solve complex problems.", False),
    ("O", "Try to understand myself.", False),
    ("O", "See beauty in things that others might not notice.", False),
    ("O", "Need a creative outlet.", False),
    ("O", "Do not like art.", True),
    ("O", "Have difficulty understanding abstract ideas.", True),
    ("O", "Avoid philosophical discussions.", True),
    ("O", "Am not interested in theoretical discussions.", True),
    ("O", "Am not interested in abstract ideas.", True),
    ("O", "Do not enjoy going to art museums.", True),
    ("O", "Do not like poetry.", True),
    ("O", "Rarely look for a deeper meaning in things.", True),
    ("O", "Believe that we should be tough on crime.", True),
    ("O", "Believe in one true religion.", True),
    ("O", "Tend to vote for conservative political candidates.", True),
    ("O", "Dislike changes.", True),

    # --- Conscientiousness (C) ---
    ("C", "Carry out my plans.", False),
    ("C", "Make plans and stick to them.", False),
    ("C", "Pay attention to details.", False),
    ("C", "Get chores done right away.", False),
    ("C", "Like to tidy up.", False),
    ("C", "Am always prepared.", False),
    ("C", "Continue until everything is perfect.", False),
    ("C", "Try to follow the rules.", False),
    ("C", "Stick to my chosen path.", False),
    ("C", "Pay my bills on time.", False),
    ("C", "Get to work at once.", False),
    ("C", "Complete tasks successfully.", False),
    ("C", "Waste my time.", True),
    ("C", "Find it difficult to get down to work.", True),
    ("C", "Do just enough work to get by.", True),
    ("C", "Put off unpleasant tasks.", True),
    ("C", "Have difficulty starting tasks.", True),
    ("C", "Postpone decisions.", True),
    ("C", "Need a push to get started.", True),
    ("C", "Leave my belongings around.", True),
    ("C", "Misjudge situations.", True),
    ("C", "Make rash decisions.", True),
    ("C", "Don't pay attention to my appearance.", True),
    ("C", "Am not bothered by messy people.", True),

    # --- Extraversion (E) ---
    ("E", "Make friends easily.", False),
    ("E", "Warm up quickly to others.", False),
    ("E", "Feel comfortable around people.", False),
    ("E", "Cheer people up.", False),
    ("E", "Take charge.", False),
    ("E", "Have a strong personality.", False),
    ("E", "Know how to captivate people.", False),
    ("E", "Talk to a lot of different people at parties.", False),
    ("E", "Love large parties.", False),
    ("E", "Love excitement.", False),
    ("E", "Seek adventure.", False),
    ("E", "Enjoy being part of a group.", False),
    ("E", "Am hard to get to know.", True),
    ("E", "Often feel uncomfortable around others.", True),
    ("E", "Avoid contact with others.", True),
    ("E", "Am a private person.", True),
    ("E", "Wait for others to lead the way.", True),
    ("E", "Hold back my opinions.", True),
    ("E", "Have little to say.", True),
    ("E", "Prefer to be alone.", True),
    ("E", "Avoid crowds.", True),
    ("E", "Seldom get caught up in the excitement.", True),
    ("E", "Don't like crowded events.", True),
    ("E", "Don't talk a lot.", True),

    # --- Agreeableness (A) ---
    ("A", "Trust others.", False),
    ("A", "Believe that others have good intentions.", False),
    ("A", "Trust what people say.", False),
    ("A", "Believe that people are basically moral.", False),
    ("A", "Use others for my own ends.", True),
    ("A", "Cheat to get ahead.", True),
    ("A", "Take advantage of others.", True),
    ("A", "Obstruct others' plans.", True),
    ("A", "Love to help others.", False),
    ("A", "Am concerned about others.", False),
    ("A", "Have a good word for everyone.", False),
    ("A", "Show my gratitude.", False),
    ("A", "Look down on others.", True),
    ("A", "Am indifferent to the feelings of others.", True),
    ("A", "Take no time for others.", True),
    ("A", "Am not really interested in others.", True),
    ("A", "Hate to seem pushy.", False),
    ("A", "Dislike being the center of attention.", False),
    ("A", "Dislike talking about myself.", False),
    ("A", "Consider myself an average person.", False),
    ("A", "Believe that I am better than others.", True),
    ("A", "Have a high opinion of myself.", True),
    ("A", "Boast about my virtues.", True),
    ("A", "Make myself the center of attention.", True),

    # --- Neuroticism (N) ---
    ("N", "Worry about things.", False),
    ("N", "Fear for the worst.", False),
    ("N", "Am afraid of many things.", False),
    ("N", "Get stressed out easily.", False),
    ("N", "Get angry easily.", False),
    ("N", "Get irritated easily.", False),
    ("N", "Lose my temper.", False),
    ("N", "Am often in a bad mood.", False),
    ("N", "Often feel blue.", False),
    ("N", "Dislike myself.", False),
    ("N", "Am often down in the dumps.", False),
    ("N", "Have frequent mood swings.", False),
    ("N", "Am easily intimidated.", False),
    ("N", "Am afraid that I will do the wrong thing.", False),
    ("N", "Find it difficult to approach others.", False),
    ("N", "Am afraid to draw attention to myself.", False),
    ("N", "Go on binges.", False),
    ("N", "Rarely overindulge.", True),
    ("N", "Easily resist temptations.", True),
    ("N", "Am able to control my cravings.", True),
    ("N", "Panic easily.", False),
    ("N", "Become overwhelmed by events.", False),
    ("N", "Feel that I'm unable to deal with things.", False),
    ("N", "Can handle complex problems.", True),
]


def main() -> int:
    assert len(ITEMS) == 120, f"Expected 120 items, got {len(ITEMS)}"
    items = []
    for idx, (trait, text, reverse) in enumerate(ITEMS, start=1):
        items.append({
            "id": idx,
            "text": "I see myself as someone who: " + text,
            "trait": trait,
            "reverse_scored": reverse,
        })
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    text_out = json.dumps(items, indent=2, ensure_ascii=False) + "\n"
    if not OUT_PATH.exists() or OUT_PATH.read_text(encoding="utf-8") != text_out:
        OUT_PATH.write_text(text_out, encoding="utf-8")
    print(f"[INFO] Wrote {len(items)} items to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
