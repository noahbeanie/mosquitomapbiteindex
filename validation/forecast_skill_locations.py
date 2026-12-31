"""Places and seasons for the 7-day outlook hindcast.

Thirty US locations: twenty-four cities across climates, plus six NEON sites that
still have 2024 trap nights. Coordinates match the CLI city table where the names
overlap.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, Iterator, List, Tuple

# name -> lat, lon, region, season start month/day, season end month/day, trap site or None
LOCATIONS: Dict[str, Dict] = {
    "miami": {"lat": 25.77, "lon": -80.19, "region": "Gulf and Florida", "season": (5, 1, 10, 15)},
    "tampa": {"lat": 27.95, "lon": -82.46, "region": "Gulf and Florida", "season": (5, 1, 10, 15)},
    "houston": {"lat": 29.76, "lon": -95.37, "region": "Gulf and Florida", "season": (5, 1, 10, 15)},
    "new-orleans": {"lat": 29.95, "lon": -90.07, "region": "Gulf and Florida", "season": (5, 1, 10, 15)},
    "jacksonville": {"lat": 30.33, "lon": -81.66, "region": "Gulf and Florida", "season": (5, 1, 10, 15)},
    "atlanta": {"lat": 33.75, "lon": -84.39, "region": "Southeast", "season": (5, 15, 9, 30)},
    "memphis": {"lat": 35.15, "lon": -90.05, "region": "Southeast", "season": (5, 15, 9, 30)},
    "dallas": {"lat": 32.78, "lon": -96.80, "region": "South Central", "season": (5, 15, 9, 30)},
    "washington": {"lat": 38.91, "lon": -77.04, "region": "Northeast", "season": (5, 15, 9, 30)},
    "new-york": {"lat": 40.71, "lon": -74.01, "region": "Northeast", "season": (5, 15, 9, 30)},
    "boston": {"lat": 42.36, "lon": -71.06, "region": "Northeast", "season": (5, 15, 9, 30)},
    "chicago": {"lat": 41.88, "lon": -87.63, "region": "Midwest", "season": (5, 15, 9, 30)},
    "minneapolis": {"lat": 44.98, "lon": -93.27, "region": "Midwest", "season": (6, 1, 9, 15)},
    "kansas-city": {"lat": 39.10, "lon": -94.58, "region": "Midwest", "season": (5, 15, 9, 30)},
    "st-louis": {"lat": 38.63, "lon": -90.20, "region": "Midwest", "season": (5, 15, 9, 30)},
    "denver": {"lat": 39.74, "lon": -104.99, "region": "Mountain and Plains", "season": (5, 15, 9, 15)},
    "salt-lake-city": {"lat": 40.76, "lon": -111.89, "region": "Mountain and Plains", "season": (5, 15, 9, 15)},
    "phoenix": {"lat": 33.45, "lon": -112.07, "region": "Arid West", "season": (5, 1, 10, 15)},
    "las-vegas": {"lat": 36.17, "lon": -115.14, "region": "Arid West", "season": (5, 1, 10, 15)},
    "los-angeles": {"lat": 34.05, "lon": -118.24, "region": "Pacific", "season": (5, 15, 9, 30)},
    "san-francisco": {"lat": 37.77, "lon": -122.42, "region": "Pacific", "season": (5, 15, 9, 30)},
    "seattle": {"lat": 47.61, "lon": -122.33, "region": "Pacific", "season": (6, 1, 9, 15)},
    "portland": {"lat": 45.52, "lon": -122.68, "region": "Pacific", "season": (6, 1, 9, 15)},
    "anchorage": {"lat": 61.22, "lon": -149.90, "region": "Alaska", "season": (6, 1, 8, 31)},
    "neon-osbs": {"lat": 29.6959, "lon": -81.9786, "region": "Gulf and Florida",
                  "season": (5, 1, 10, 15), "neon": "OSBS"},
    "neon-serc": {"lat": 38.8831, "lon": -76.5452, "region": "Northeast",
                  "season": (5, 15, 9, 30), "neon": "SERC"},
    "neon-harv": {"lat": 42.4467, "lon": -72.2337, "region": "Northeast",
                  "season": (5, 15, 9, 30), "neon": "HARV"},
    "neon-unde": {"lat": 46.2360, "lon": -89.5230, "region": "Midwest",
                  "season": (6, 1, 9, 15), "neon": "UNDE"},
    "neon-konz": {"lat": 39.0863, "lon": -96.5875, "region": "Mountain and Plains",
                  "season": (5, 15, 9, 30), "neon": "KONZ"},
    "neon-srer": {"lat": 31.8395, "lon": -110.8576, "region": "Arid West",
                  "season": (5, 1, 10, 15), "neon": "SRER"},
}

YEARS = (2024, 2025, 2026)
CLIMATOLOGY_YEARS = (2021, 2022, 2023)
ARCHIVE_START = date(2020, 1, 1)
ARCHIVE_END = date(2026, 10, 20)
LEADS = tuple(range(7))
SPINUP_DAYS = 92


def season_bounds(meta: Dict, year: int) -> Tuple[date, date]:
    sm, sd, em, ed = meta["season"]
    return date(year, sm, sd), date(year, em, ed)


def issue_dates(meta: Dict, year: int) -> List[date]:
    """Weekly Wednesday issue dates whose 7-day outlook stays inside the season."""
    start, end = season_bounds(meta, year)
    day = start
    while day.weekday() != 2:  # Wednesday
        day += timedelta(days=1)
    last_issue = end - timedelta(days=6)
    out: List[date] = []
    while day <= last_issue:
        out.append(day)
        day += timedelta(days=7)
    return out


def fetch_window(meta: Dict, year: int) -> Tuple[date, date]:
    """Previous-runs window: first issue through the last outlook day.

    Spin-up weather comes from ERA5, so the Previous Runs cache only needs the
    days that a live outlook would have forecast.
    """
    issues = issue_dates(meta, year)
    if not issues:
        start, end = season_bounds(meta, year)
        return start, end
    start = issues[0]
    end = issues[-1] + timedelta(days=6)
    if meta.get("neon") and year == 2024:
        # Cover 2024 trap nights that fall outside the weekly issue grid.
        start = min(start, date(2024, 4, 1))
        end = max(end, date(2024, 11, 15))
    return start, end


def neon_sites() -> Iterator[Tuple[str, str]]:
    for name, meta in LOCATIONS.items():
        site = meta.get("neon")
        if site:
            yield name, site
