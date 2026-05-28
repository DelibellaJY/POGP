"""Answer extractor for MMLU multiple-choice responses.

The capability evaluator in ``eval/capability/mmlu.py`` parses model
generations through :func:`extract_answer`. The function is intentionally
permissive: it accepts the standard ``Answer: X`` template but also falls
back to bare-letter and trailing-letter formats produced by smaller
instruction-tuned models.
"""

from __future__ import annotations

import re

_ANSWER_PATTERNS = (
    r"Answer:\s*([A-D])",
    r"Answer:\s*([A-D])\)",
)


def extract_answer(response: str | None) -> str | None:
    """Return ``"A".."D"`` or ``None`` if no valid answer is found."""
    if not response:
        return None

    for pattern in _ANSWER_PATTERNS:
        m = re.search(pattern, response, re.IGNORECASE)
        if m:
            letter = m.group(1).upper()
            if letter in "ABCD":
                return letter

    # Trailing-line fallback: many instruction-tuned models reply with the
    # bare letter (or "The answer is X") on the final non-empty line.
    for line in reversed(response.strip().splitlines()[-5:]):
        line = line.strip()
        if len(line) == 1 and line.upper() in "ABCD":
            return line.upper()
        m = re.search(r"\b([A-D])\b", line, re.IGNORECASE)
        if m:
            letter = m.group(1).upper()
            if letter in "ABCD":
                return letter

    m = re.search(r"\b([A-D])\b", response, re.IGNORECASE)
    if m:
        letter = m.group(1).upper()
        if letter in "ABCD":
            return letter
    return None
