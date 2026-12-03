"""Bootstrap confidence intervals and the per-system, per-category score table.

With 10-20 questions per category the intervals are wide; the README must say that small gaps
between systems are noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Estimate:
    mean: float | None
    lo: float | None
    hi: float | None
    n: int


def bootstrap_mean(values: list[float], samples: int, confidence: float, seed: int) -> Estimate:
    """Mean with a percentile-bootstrap interval over the questions."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return Estimate(None, None, None, 0)
    if v.size == 1:
        return Estimate(float(v[0]), float(v[0]), float(v[0]), 1)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(samples, v.size))].mean(axis=1)
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    return Estimate(float(v.mean()), float(lo), float(hi), int(v.size))


# Metric name -> how to read it from a judgment record (None = not applicable to that record).
METRICS = {
    "correctness": lambda j: j.get("correctness"),
    "correct": lambda j: None if j.get("correct") is None else float(j["correct"]),
    "fact_recall": lambda j: j.get("fact_recall"),
    "hallucinated": lambda j: None if j.get("hallucinated") is None else float(j["hallucinated"]),
    "abstained": lambda j: float(bool(j.get("abstained"))),
    "numeric_match": lambda j: j.get("numeric_match"),
    "faithfulness": lambda j: j.get("faithfulness"),
}


def score_table(
    judgments: list[dict], samples: int, confidence: float, seed: int
) -> dict[str, dict[str, dict[str, dict]]]:
    """{system: {category or "all": {metric: {mean, lo, hi, n}}}}."""
    table: dict[str, dict[str, dict[str, dict]]] = {}
    for system in sorted({j["system"] for j in judgments}):
        rows = [j for j in judgments if j["system"] == system]
        groups = {"all": rows}
        for cat in sorted({j["category"] for j in rows}):
            groups[cat] = [j for j in rows if j["category"] == cat]
        table[system] = {}
        for g, rs in groups.items():
            table[system][g] = {}
            for name, get in METRICS.items():
                est = bootstrap_mean([get(j) for j in rs], samples, confidence, seed)
                if est.n:
                    table[system][g][name] = est.__dict__
    return table
