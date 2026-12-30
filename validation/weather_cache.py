"""Cache Open-Meteo daily weather for validation points.

Uses the package adapter (stdlib). One archive request per place; files live in
validation/cache/weather/.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import openmeteo  # noqa: E402
from mosquitomap.abundance import DailyWeather  # noqa: E402

FOLDER = HERE / "cache" / "weather"


def cache_path(key: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in key)
    return FOLDER / f"{safe}.json"


def fetch_daily(lat: float, lon: float, start: date, end: date, key: str,
                pause_s: float = 1.1) -> List[DailyWeather]:
    path = cache_path(key)
    if path.exists():
        payload = json.loads(path.read_text())
        return openmeteo.parse_daily(payload)
    params = {
        "latitude": lat, "longitude": lon, "daily": openmeteo.DAILY_VARS,
        "timezone": "auto", "start_date": start.isoformat(), "end_date": end.isoformat(),
    }
    last_err: Optional[Exception] = None
    delay = 8.0
    for attempt in range(10):
        try:
            payload = openmeteo._get(openmeteo.ARCHIVE_URL, params, retries=4, timeout=90.0)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload) + "\n")
            time.sleep(pause_s)
            return openmeteo.parse_daily(payload)
        except RuntimeError as err:
            last_err = err
            if "429" not in str(err) and "Too Many" not in str(err):
                raise
            time.sleep(delay)
            delay = min(delay * 1.6, 90.0)
    raise RuntimeError(f"Open-Meteo rate-limited after retries for {key}: {last_err}")


def season_slice(days: List[DailyWeather], year: int, start_md: Tuple[int, int] = (6, 1),
                 end_md: Tuple[int, int] = (9, 30)) -> List[DailyWeather]:
    start = date(year, start_md[0], start_md[1])
    end = date(year, end_md[0], end_md[1])
    return [d for d in days if start <= d.day <= end]
