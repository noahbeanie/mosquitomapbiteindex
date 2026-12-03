"""Synthetic weather builders shared by the tests."""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import Callable, List, Optional
from zoneinfo import ZoneInfo

from mosquitomap.abundance import DailyWeather
from mosquitomap.index import HourlyWeather

TZ = ZoneInfo("America/New_York")
TAMPA = (27.95, -82.46)


def daily(n: int, temp: float = 28.0, rain: Optional[Callable[[int], float]] = None,
          et0: float = 5.0, start: date = date(2024, 6, 1)) -> List[DailyWeather]:
    return [
        DailyWeather(start + timedelta(days=i), temp, temp - 4.0, temp + 4.0,
                     rain(i) if rain else 0.0, et0)
        for i in range(n)
    ]


def hourly(n_days: int, start: datetime = datetime(2024, 6, 1, tzinfo=TZ), mean_temp: float = 28.0,
           rh: float = 80.0, wind: float = 2.0,
           rain: Optional[Callable[[int, int], float]] = None) -> List[HourlyWeather]:
    """Hourly weather with a diurnal temperature cycle; rain(day, hour) gives mm in that hour."""
    out: List[HourlyWeather] = []
    for h in range(n_days * 24):
        when = start + timedelta(hours=h)
        swing = 4.0 * math.sin((when.hour - 9) / 24.0 * 2.0 * math.pi)
        out.append(HourlyWeather(when, mean_temp + swing, rh, wind,
                                 rain(h // 24, when.hour) if rain else 0.0, 50.0, 5.0 / 24.0))
    return out
