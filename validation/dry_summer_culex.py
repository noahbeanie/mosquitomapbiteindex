"""Dry-summer Culex features and a small linear adjustment.

Standard library only. Features come from the daily weather history the package
already stores. The dry-summer rule is fixed before scoring:

  full weight when mean June-August precipitation is at most 25 mm
  zero weight when it is at least 75 mm
  linear blend between those bounds

Outside the rule the frozen v1.0.1 catch is unchanged.
"""
from __future__ import annotations

import math
from datetime import date
from typing import Dict, List, Optional, Sequence, Tuple

SUMMER_FULL_MM = 25.0
SUMMER_NONE_MM = 75.0
MIN_CLIMATE_DAYS = 2 * 365


def summer_precip_mm(days: Sequence[object]) -> Optional[float]:
    """Mean June-August precipitation total, from a daily record of at least two years."""
    if len(days) < MIN_CLIMATE_DAYS:
        return None
    by_year: Dict[int, float] = {}
    for day in days:
        if day.day.month in (6, 7, 8):
            by_year[day.day.year] = by_year.get(day.day.year, 0.0) + day.precip_mm
    if len(by_year) < 2:
        return None
    return sum(by_year.values()) / len(by_year)


def dry_summer_weight(summer_mm: Optional[float]) -> float:
    if summer_mm is None:
        return 0.0
    if summer_mm <= SUMMER_FULL_MM:
        return 1.0
    if summer_mm >= SUMMER_NONE_MM:
        return 0.0
    return (SUMMER_NONE_MM - summer_mm) / (SUMMER_NONE_MM - SUMMER_FULL_MM)


def day_length_hours(lat: float, day_of_year: int) -> float:
    decl = 0.409 * math.sin(2.0 * math.pi * day_of_year / 365.0 - 1.39)
    x = -math.tan(math.radians(lat)) * math.tan(decl)
    return 24.0 / math.pi * math.acos(max(-1.0, min(1.0, x)))


def prior_winter_precip_mm(days: Sequence[object], index: Dict[date, int], when: date) -> Optional[float]:
    """Precipitation from the last completed November-March winter before ``when``."""
    end_year = when.year if when.month >= 4 else when.year - 1
    start = date(end_year - 1, 11, 1)
    end = date(end_year, 3, 31)
    total = 0.0
    seen = 0
    day = start
    while day <= end:
        i = index.get(day)
        if i is not None:
            total += days[i].precip_mm
            seen += 1
        day = date.fromordinal(day.toordinal() + 1)
    if seen < 120:
        return None
    return total


def window_mean_temp(days: Sequence[object], index: Dict[date, int], when: date, n: int = 14) -> Optional[float]:
    i = index.get(when)
    if i is None or i + 1 < n:
        return None
    return sum(days[k].tmean_c for k in range(i + 1 - n, i + 1)) / n


def blend(base: float, adjusted: float, weight: float) -> float:
    weight = max(0.0, min(1.0, weight))
    return (1.0 - weight) * base + weight * adjusted


def fit_linear(rows: Sequence[Dict[str, float]], names: Sequence[str], target: str = "log_obs"
               ) -> Optional[List[float]]:
    """Ordinary least squares with an intercept. Returns [intercept, *coefficients]."""
    if len(rows) < len(names) + 3:
        return None
    p = len(names) + 1
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row in rows:
        x = [1.0] + [row[name] for name in names]
        y = row[target]
        for i in range(p):
            xty[i] += x[i] * y
            for j in range(p):
                xtx[i][j] += x[i] * x[j]
    return _solve(xtx, xty)


def predict_linear(coef: Sequence[float], row: Dict[str, float], names: Sequence[str]) -> float:
    value = coef[0]
    for c, name in zip(coef[1:], names):
        value += c * row[name]
    return math.exp(value)


def _solve(matrix: List[List[float]], vector: List[float]) -> Optional[List[float]]:
    n = len(vector)
    a = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col]
        for j in range(col, n + 1):
            a[col][j] /= scale
        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            for j in range(col, n + 1):
                a[r][j] -= factor * a[col][j]
    return [a[i][n] for i in range(n)]


REGIONS = {
    "north_valley": ("Butte", "Colusa", "Glenn", "Sutter", "Yuba"),
    "sacramento": ("Sacramento", "Yolo", "Placer"),
    "central_valley": ("San Joaquin", "Stanislaus", "Merced"),
    "south_valley": ("Fresno", "Madera", "Kings", "Tulare", "Kern"),
    "south_coast": ("Los Angeles", "Orange", "Riverside", "San Bernardino"),
}


def region_of(county: str) -> Optional[str]:
    for name, counties in REGIONS.items():
        if county in counties:
            return name
    return None
