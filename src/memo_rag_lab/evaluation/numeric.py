"""Deterministic, scale-aware figure matching: a cross-check on the judge for number questions.

"$2,807 million", "$2.807 billion" and "2,807,000,000" are the same value. A gold figure counts
as matched when the answer states a value within ``REL_TOL`` of it (or within ``PCT_ABS_TOL``
percentage points for percentages): effectively exact, so a coarser rounding ("$2.8 billion")
does not match. Accounting negatives ("$(10,318) million") compare by magnitude. Years and
figures the question itself states are ignored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

REL_TOL = 0.001
PCT_ABS_TOL = 0.05
_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_FIG = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\)?\s*"  # ")" closes "(10,318)"
    r"(%|percent\b|thousand\b|million\b|billion\b|trillion\b)?",
    re.IGNORECASE,
)
_YEAR = re.compile(r"(?:19|20)\d\d")


@dataclass(frozen=True)
class Figure:
    value: float
    percent: bool


def figures(text: str) -> list[Figure]:
    out = []
    for whole, frac, unit in _FIG.findall(text or ""):
        digits = whole.replace(",", "")
        if not frac and not unit and _YEAR.fullmatch(digits):
            continue  # a year
        if not frac and not unit and len(digits) < 2:
            continue  # list markers, single digits ("1." "3 segments") are not figures here
        value = float(digits + frac)
        u = unit.lower()
        if u in ("%", "percent"):
            out.append(Figure(value, True))
        else:
            out.append(Figure(value * _SCALE.get(u, 1.0), False))
    return out


def _same(a: Figure, b: Figure) -> bool:
    if a.percent != b.percent:
        return False
    if a.percent:
        return abs(a.value - b.value) <= PCT_ABS_TOL
    if b.value == 0:
        return a.value == 0
    return abs(a.value - b.value) / abs(b.value) <= REL_TOL


def numeric_match(answer: str, gold: str, question: str = "") -> float | None:
    """Share of the gold answer's figures (not stated in the question) the answer states."""
    stated = figures(question)
    targets = [g for g in figures(gold) if not any(_same(g, s) for s in stated)]
    if not targets:
        return None
    found = figures(answer)
    return sum(any(_same(f, g) for f in found) for g in targets) / len(targets)
