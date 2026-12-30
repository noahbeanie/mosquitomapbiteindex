"""Stdlib rank correlation, bootstrap intervals, and small summary helpers.

Validation analysis in this repository prefers the standard library so a score
can be recomputed without numpy. These functions match the usual Spearman
definition: Pearson correlation of ranks, with average ranks for ties.
"""
from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def median(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def ranks(values: Sequence[float]) -> List[float]:
    """Average ranks, 1-based, ties sharing the mean of the ranks they occupy."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            out[order[k]] = rank
        i = j + 1
    return out


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 3 or n != len(y):
        return float("nan")
    mx, my = mean(x), mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    if dx == 0.0 or dy == 0.0:
        return float("nan")
    return num / (dx * dy)


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or len(x) < 3:
        return float("nan")
    return pearson(ranks(x), ranks(y))


def spearman_pairs(pairs: Sequence[Tuple[float, float]]) -> float:
    clean = [(a, b) for a, b in pairs if a == a and b == b]
    if len(clean) < 3:
        return float("nan")
    return spearman([a for a, _ in clean], [b for _, b in clean])


def bootstrap_spearman(x: Sequence[float], y: Sequence[float], n_boot: int = 1000,
                       seed: int = 1, alpha: float = 0.05) -> Dict[str, float]:
    """Percentile bootstrap interval for Spearman rho.

    Resamples pairs with replacement. The interval is honest about sampling
    noise in this table; it is not a causal or design-based interval.
    """
    pairs = [(a, b) for a, b in zip(x, y) if a == a and b == b]
    rho = spearman_pairs(pairs)
    out = {"n": float(len(pairs)), "rho": rho, "ci_low": float("nan"),
           "ci_high": float("nan"), "n_boot": float(n_boot)}
    if len(pairs) < 8 or rho != rho:
        return out
    rng = random.Random(seed)
    stats: List[float] = []
    n = len(pairs)
    for _ in range(n_boot):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        value = spearman_pairs(sample)
        if value == value:
            stats.append(value)
    if not stats:
        return out
    stats.sort()
    lo_i = int(math.floor((alpha / 2.0) * (len(stats) - 1)))
    hi_i = int(math.ceil((1.0 - alpha / 2.0) * (len(stats) - 1)))
    lo_i = max(0, min(lo_i, len(stats) - 1))
    hi_i = max(0, min(hi_i, len(stats) - 1))
    out["ci_low"] = stats[lo_i]
    out["ci_high"] = stats[hi_i]
    return out


def finite(values: Iterable[float]) -> List[float]:
    return [v for v in values if v == v]


def mae(obs: Sequence[float], pred: Sequence[float]) -> float:
    pairs = [(a, b) for a, b in zip(obs, pred) if a == a and b == b]
    if not pairs:
        return float("nan")
    return mean([abs(a - b) for a, b in pairs])
