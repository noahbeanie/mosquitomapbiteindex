"""Packaged v1.0.1 Culex (and other guild) signals from cached daily weather.

Read-only use of the frozen model. Does not retrain or change trees.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import habitat, learned  # noqa: E402
from mosquitomap.abundance import DailyWeather, simulate_all, water_balance  # noqa: E402

GUILDS = ("floodwater", "snowmelt", "marsh", "culex")


def packaged_catch(days: Sequence[DailyWeather], lat: float, lon: float
                   ) -> Optional[Dict[str, List[Optional[float]]]]:
    water = water_balance(days, lat)
    sim = simulate_all(days, lat, water=water)
    climate = learned.climate_from_days(days, lat=lat)
    if climate is None:
        return None
    catch = learned.predict_catch(days, lat, climate, water, sim, first=0)
    if catch is None:
        return None
    mults = habitat.guild_multipliers(lat, lon, annual_precip_mm=climate.annual_precip_mm)
    out: Dict[str, List[Optional[float]]] = {}
    for guild, series in catch.items():
        mult = mults.get(guild, 1.0)
        out[guild] = [None if v is None else v * mult for v in series]
    return out


def season_mean(days: Sequence[DailyWeather], series: Sequence[Optional[float]],
                year: int, start_month: int = 6, end_month: int = 9) -> Optional[float]:
    values = []
    for day, value in zip(days, series):
        if value is None:
            continue
        if day.day.year == year and start_month <= day.day.month <= end_month:
            values.append(value)
    if len(values) < 30:
        return None
    return sum(values) / len(values)


def season_temp(days: Sequence[DailyWeather], year: int,
                start_month: int = 6, end_month: int = 9) -> Optional[float]:
    values = [d.tmean_c for d in days
              if d.day.year == year and start_month <= d.day.month <= end_month]
    if len(values) < 30:
        return None
    return sum(values) / len(values)


def season_rain(days: Sequence[DailyWeather], year: int,
                start_month: int = 6, end_month: int = 9) -> Optional[float]:
    values = [d.precip_mm for d in days
              if d.day.year == year and start_month <= d.day.month <= end_month]
    if len(values) < 30:
        return None
    return sum(values)
