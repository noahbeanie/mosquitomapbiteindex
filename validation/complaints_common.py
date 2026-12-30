"""Shared helpers for weekly complaint and landing-rate checks.

Complaints are a noisy proxy for people being bothered: reporting depends on
weekday, holidays, publicity, and how a city codes its 311 categories. These
helpers keep the scoring rules in one place so the unit tests can exercise them
without downloading anything.
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, timedelta
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from stdlib_stats import mean, spearman

# Observed US federal holidays that commonly suppress 311 intake. Fixed-date
# holidays that fall on a weekend are observed on Friday or Monday.
FIXED_HOLIDAYS = ((1, 1), (6, 19), (7, 4), (11, 11), (12, 25))


def iso_week_start(day: date) -> date:
    return day - timedelta(days=day.weekday())


def iso_key(day: date) -> Tuple[int, int]:
    iso = day.isocalendar()
    return int(iso[0]), int(iso[1])


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    shift = (weekday - first.weekday()) % 7
    return first + timedelta(days=shift + 7 * (n - 1))


def last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        last = date(year, 12, 31)
    else:
        last = date(year, month + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def observed(day: date) -> date:
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def us_federal_holidays(year: int) -> List[date]:
    days = [observed(date(year, month, day)) for month, day in FIXED_HOLIDAYS]
    days.append(nth_weekday(year, 1, 0, 3))    # MLK
    days.append(nth_weekday(year, 2, 0, 3))    # Presidents
    days.append(last_weekday(year, 5, 0))      # Memorial
    days.append(nth_weekday(year, 9, 0, 1))    # Labor
    days.append(nth_weekday(year, 10, 0, 2))   # Columbus / Indigenous Peoples
    days.append(nth_weekday(year, 11, 3, 4))   # Thanksgiving
    return sorted(set(days))


def holiday_set(years: Iterable[int]) -> set:
    out = set()
    for year in years:
        out.update(us_federal_holidays(year))
    return out


def weekday_means(daily: Dict[date, float], holidays: Optional[set] = None) -> Dict[int, float]:
    """Mean count by weekday, leaving federal holidays out of the weekday baseline."""
    buckets: Dict[int, List[float]] = defaultdict(list)
    skip = holidays or set()
    for day, value in daily.items():
        if day in skip:
            continue
        buckets[day.weekday()].append(float(value))
    return {wd: mean(vals) for wd, vals in buckets.items() if vals}


def weekday_adjust(daily: Dict[date, float], holidays: Optional[set] = None) -> Dict[date, float]:
    """Scale each day by the inverse of its weekday's mean reporting rate.

    A Monday with twice the usual Monday count stays high; a Sunday stays
    comparable to a Wednesday. Holidays are left unadjusted so a closed call
    centre is not treated as a quiet mosquito day.
    """
    means = weekday_means(daily, holidays)
    overall = mean(list(means.values())) if means else float("nan")
    skip = holidays or set()
    out: Dict[date, float] = {}
    for day, value in daily.items():
        if day in skip or day.weekday() not in means or means[day.weekday()] <= 0 or overall != overall:
            out[day] = float(value)
            continue
        out[day] = float(value) * overall / means[day.weekday()]
    return out


def weekly_sum(daily: Dict[date, float], min_days: int = 7) -> Dict[Tuple[int, int], float]:
    buckets: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    for day, value in daily.items():
        buckets[iso_key(day)].append(float(value))
    return {key: sum(vals) for key, vals in buckets.items() if len(vals) >= min_days}


def weekly_mean(daily: Dict[date, float], min_days: int = 5) -> Dict[Tuple[int, int], float]:
    buckets: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    for day, value in daily.items():
        if value == value:
            buckets[iso_key(day)].append(float(value))
    return {key: mean(vals) for key, vals in buckets.items() if len(vals) >= min_days}


def week_starts(keys: Iterable[Tuple[int, int]]) -> Dict[Tuple[int, int], date]:
    out = {}
    for year, week in keys:
        # ISO week 1 is the week with the first Thursday of the year.
        jan4 = date(year, 1, 4)
        start = jan4 - timedelta(days=jan4.weekday()) + timedelta(weeks=week - 1)
        out[(year, week)] = start
    return out


def leave_one_year_normal(values: Dict[Tuple[int, int], float],
                          min_years: int = 3) -> Dict[Tuple[int, int], float]:
    out = {}
    for (year, week), _ in values.items():
        others = [v for (y, w), v in values.items() if w == week and y != year]
        if len(others) >= min_years:
            out[(year, week)] = mean(others)
    return out


def anomalies(values: Dict[Tuple[int, int], float], min_years: int = 3) -> Dict[Tuple[int, int], float]:
    normal = leave_one_year_normal(values, min_years=min_years)
    return {key: values[key] - normal[key] for key in normal}


def season_keys(keys: Iterable[Tuple[int, int]], starts: Dict[Tuple[int, int], date],
                start_month: int, end_month: int) -> List[Tuple[int, int]]:
    out = []
    for key in keys:
        start = starts.get(key)
        if start is None:
            continue
        # Keep a week if its Wednesday falls in the season window.
        mid = start + timedelta(days=2)
        if start_month <= mid.month <= end_month:
            out.append(key)
    return sorted(out)


def score_pair(obs: Dict[Tuple[int, int], float], pred: Dict[Tuple[int, int], float],
               season: Sequence[Tuple[int, int]]) -> Dict[str, float]:
    keys = [k for k in season if k in obs and k in pred and obs[k] == obs[k] and pred[k] == pred[k]]
    years = sorted({y for y, _ in keys})
    within = []
    for year in years:
        ks = [k for k in keys if k[0] == year]
        if len(ks) >= 8:
            within.append(spearman([obs[k] for k in ks], [pred[k] for k in ks]))
    season_obs, season_pred, core_years = [], [], []
    for year in years:
        ks = [k for k in keys if k[0] == year]
        if len(ks) >= 8:
            season_obs.append(mean([obs[k] for k in ks]))
            season_pred.append(mean([pred[k] for k in ks]))
            core_years.append(year)
    a_obs = anomalies({k: obs[k] for k in keys})
    a_pred = anomalies({k: pred[k] for k in keys})
    shared = sorted(k for k in a_obs if k in a_pred)
    calendar = leave_one_year_normal({k: obs[k] for k in keys})
    cal_keys = [k for k in keys if k in calendar]
    return {
        "weeks": float(len(keys)),
        "years": float(len(within)),
        "all_weeks": spearman([obs[k] for k in keys], [pred[k] for k in keys]) if len(keys) >= 3 else float("nan"),
        "within_season_median": float(sorted(within)[len(within) // 2]) if within else float("nan"),
        "between_years": spearman(season_obs, season_pred) if len(season_obs) >= 3 else float("nan"),
        "years_compared": float(len(core_years)),
        "beyond_the_calendar": spearman([a_obs[k] for k in shared], [a_pred[k] for k in shared]) if len(shared) >= 3 else float("nan"),
        "calendar_alone": spearman([obs[k] for k in cal_keys], [calendar[k] for k in cal_keys]) if len(cal_keys) >= 3 else float("nan"),
    }


def finite_or_none(value: float) -> Optional[float]:
    if value != value or math.isinf(value):
        return None
    return round(float(value), 4)
