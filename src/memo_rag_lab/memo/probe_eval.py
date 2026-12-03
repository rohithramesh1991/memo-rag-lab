"""Automatic scoring for the probe-set sanity gate (no API calls).

The probe questions are paraphrases of trained questions, so a working memory model should
reproduce the trained answer's key facts. Two scores per answer against the gold answer:
- ``figure_recall``: share of the gold answer's figures (amounts, percentages, counts; years
  excluded) that appear in the answer, for golds that contain figures;
- ``token_f1``: word-overlap F1 on content words, for every gold.
These are blunt but adequate for a gate that asks whether the adapter clearly beats the base
model; correctness on the benchmark itself is judged later by the LLM judge.
"""

from __future__ import annotations

import re
from collections import Counter

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_YEAR = re.compile(r"(19|20)\d\d")
_WORD = re.compile(r"[a-z0-9]+(?:\.\d+)?")
_STOP = set(
    [
        "the",
        "a",
        "an",
        "of",
        "in",
        "and",
        "or",
        "to",
        "for",
        "on",
        "at",
        "by",
        "with",
        "as",
        "is",
        "was",
        "were",
        "are",
        "be",
        "been",
        "its",
        "it",
        "that",
        "this",
        "from",
        "which",
        "what",
        "how",
        "many",
        "much",
        "during",
        "fiscal",
        "year",
        "ended",
        "million",
        "billion",
        "percent",
    ]
)


def figures(text: str) -> set[str]:
    out = set()
    for raw in _NUM.findall(text):
        n = raw.replace(",", "").rstrip(".")
        if len(n) >= 2 and not _YEAR.fullmatch(n):
            out.add(n.rstrip("0").rstrip(".") if "." in n else n)
    return out


def figure_recall(answer: str, gold: str, question: str | None = None) -> float | None:
    """Share of the gold answer's figures found in the answer; with ``question``, only the gold
    figures the question does not already state (an answer can echo those without any memory)."""
    g = figures(gold)
    if question is not None:
        g -= figures(question)
    if not g:
        return None
    return len(g & figures(answer)) / len(g)


def _words(text: str) -> Counter:
    return Counter(w for w in _WORD.findall(text.lower()) if w not in _STOP)


def token_f1(answer: str, gold: str) -> float:
    a, g = _words(answer), _words(gold)
    common = sum((a & g).values())
    if not common:
        return 0.0
    p, r = common / sum(a.values()), common / sum(g.values())
    return 2 * p * r / (p + r)


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def summarise(answers: list[str], golds: list[str], questions: list[str] | None = None) -> dict:
    fr = [figure_recall(a, g) for a, g in zip(answers, golds, strict=True)]
    fr = [x for x in fr if x is not None]
    f1 = [token_f1(a, g) for a, g in zip(answers, golds, strict=True)]
    out = {
        "n": len(answers),
        "n_with_figures": len(fr),
        "figure_recall": _mean(fr),
        "all_figures_correct": _mean([float(x == 1.0) for x in fr]),
        "token_f1": _mean(f1),
    }
    if questions is not None:
        fu = [figure_recall(a, g, q) for a, g, q in zip(answers, golds, questions, strict=True)]
        fu = [x for x in fu if x is not None]
        out.update(n_with_unstated_figures=len(fu), unstated_figure_recall=_mean(fu),
                   all_unstated_figures_correct=_mean([float(x == 1.0) for x in fu]))  # fmt: skip
    return out
