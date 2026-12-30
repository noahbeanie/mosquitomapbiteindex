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
NIGHT_HOURS = 15.4  # same footing as the town tests; predictions below are per trap-night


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


def predict_linear(coef: Sequence[float], row: Dict[str, float], names: Sequence[str],
                   smear: float = 1.0) -> float:
    """Back-transform a log fit. ``smear`` is the Duan factor from training residuals."""
    value = coef[0]
    for c, name in zip(coef[1:], names):
        value += c * row[name]
    return smear * math.exp(value)


def duan_smear(obs: Sequence[float], fitted_log: Sequence[float]) -> float:
    """Mean of observed / exp(fitted log). Corrects the log back-transform bias."""
    ratios = []
    for y, lp in zip(obs, fitted_log):
        ratios.append((y + 0.01) / math.exp(lp))
    if not ratios:
        return 1.0
    return sum(ratios) / len(ratios)


def per_trap_night(per_hour: float) -> float:
    return per_hour * NIGHT_HOURS


def level_error_night(pred_night: Sequence[float], obs_night: Sequence[float]) -> float:
    """Signed doublings. Both series are already females per trap-night."""
    if not pred_night or not obs_night:
        return float("nan")
    pred = sum(pred_night) / len(pred_night)
    obs = sum(obs_night) / len(obs_night)
    return math.log2((pred + 0.01) / (obs + 0.01))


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


def seasonal_curve(rows: Sequence[Dict[str, float]], period_key: str = "month") -> Dict[int, float]:
    """Pooled seasonal shape. Each county is normalized to mean 1 before averaging."""
    by_county: Dict[str, Dict[int, List[float]]] = {}
    for row in rows:
        by_county.setdefault(str(row["county"]), {}).setdefault(int(row[period_key]), []).append(float(row["per_trap_night"]))
    curves = []
    for periods in by_county.values():
        means = {p: sum(v) / len(v) for p, v in periods.items() if v}
        if len(means) < 4:
            continue
        scale = sum(means.values()) / len(means)
        if scale <= 0:
            continue
        curves.append({p: m / scale for p, m in means.items()})
    if not curves:
        return {}
    periods = sorted({p for curve in curves for p in curve})
    out = {}
    for period in periods:
        vals = [curve[period] for curve in curves if period in curve]
        if vals:
            out[period] = sum(vals) / len(vals)
    scale = sum(out.values()) / len(out) if out else 1.0
    return {p: v / scale for p, v in out.items()} if scale else out


def region_of(county: str) -> Optional[str]:
    for name, counties in REGIONS.items():
        if county in counties:
            return name
    return None
