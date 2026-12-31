"""Cache the weather needed for the 7-day outlook hindcast.

    python validation/fetch_forecast_skill.py

Uses the free Open-Meteo archive and Previous Runs APIs. Pass --with-historical-forecast to also cache the Historical Forecast API;
otherwise the Previous Runs current series stands in for recent forecast-model
rain, which keeps the free-tier call count down.

Files land in validation/cache/forecast_skill/ (git-ignored). Re-running skips
what is already cached. Requests are sequential and pause between calls.
"""
from __future__ import annotations

import gzip
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from forecast_skill_locations import (  # noqa: E402
    ARCHIVE_END, ARCHIVE_START, LOCATIONS, YEARS, fetch_window,
)
from mosquitomap.openmeteo import HOURLY_VARS, USER_AGENT, redact_key  # noqa: E402

CACHE = HERE / "cache" / "forecast_skill"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
PREVIOUS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
PAUSE_S = 1.25
PREVIOUS_VARS = (
    "temperature_2m", "wind_speed_10m", "precipitation", "snowfall",
    "cloud_cover", "et0_fao_evapotranspiration",
)


def cache_path(kind: str, name: str, year: Optional[int] = None) -> Path:
    suffix = f"_{year}" if year is not None else ""
    return CACHE / f"{kind}_{name}{suffix}.json.gz"


def previous_hourly_param() -> str:
    fields = list(PREVIOUS_VARS)
    for lead in range(1, 7):
        fields.extend(f"{var}_previous_day{lead}" for var in PREVIOUS_VARS)
    return ",".join(fields)


def _headers_of(err: urllib.error.HTTPError) -> Dict[str, str]:
    if not err.headers:
        return {}
    return {k.lower(): v for k, v in err.headers.items()}


def get_json(url: str, params: Dict[str, Any], retries: int = 8) -> Dict[str, Any]:
    """GET JSON, honouring Retry-After and waiting out a daily quota reset."""
    full = url + "?" + urllib.parse.urlencode(params)
    delay = 2.0
    last = None
    attempt = 0
    rate_waits = 0
    while attempt < retries:
        request = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                payload = json.load(response)
                cost = response.headers.get("X-RateLimit-Cost")
                remaining = response.headers.get("X-RateLimit-Remaining")
                window = response.headers.get("X-RateLimit-Window")
                print(f"  cost={cost} remaining={remaining} window={window}", flush=True)
                return payload
        except urllib.error.HTTPError as err:
            body = ""
            try:
                body = err.read().decode("utf-8", "replace")
            except Exception:
                body = str(err)
            headers = _headers_of(err)
            last = f"HTTP {err.code}: {redact_key(body)}"
            if err.code == 429:
                retry_after = headers.get("retry-after")
                reset = headers.get("x-ratelimit-reset")
                wait = delay
                if retry_after:
                    try:
                        wait = max(wait, float(retry_after))
                    except ValueError:
                        pass
                elif reset:
                    try:
                        wait = max(wait, float(reset) - time.time() + 2.0)
                    except ValueError:
                        pass
                # Recheck at least every 15 minutes: a daily reset can land while
                # Retry-After still points at midnight, and other clients share the quota.
                wait = min(max(wait, 2.0), 900.0)
                rate_waits += 1
                if rate_waits > 48:
                    break
                print(f"  429, sleeping {wait:.0f}s ({last})", flush=True)
                time.sleep(wait)
                continue
            if err.code not in (500, 502, 503, 504):
                raise RuntimeError(f"Open-Meteo {last}") from None
        except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError) as err:
            last = redact_key(err)
        attempt += 1
        time.sleep(delay)
        delay = min(delay * 1.5, 20.0)
    raise RuntimeError(f"Open-Meteo request failed after {retries} attempts: {last}")


def save(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)


def load(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def fetch_archive(name: str, lat: float, lon: float) -> None:
    path = cache_path("era5", name)
    if path.exists():
        print(f"cached {path.name}", flush=True)
        return
    print(f"ERA5 {name} {ARCHIVE_START}..{ARCHIVE_END}", flush=True)
    payload = get_json(ARCHIVE_URL, {
        "latitude": lat, "longitude": lon, "hourly": HOURLY_VARS,
        "timezone": "auto", "timeformat": "unixtime", "wind_speed_unit": "ms",
        "start_date": ARCHIVE_START.isoformat(), "end_date": ARCHIVE_END.isoformat(),
    })
    save(path, payload)
    time.sleep(PAUSE_S)


def month_chunks(start: date, end: date) -> List[tuple]:
    chunks = []
    cursor = start
    while cursor <= end:
        if cursor.month == 12:
            month_end = date(cursor.year, 12, 31)
        else:
            month_end = date(cursor.year, cursor.month + 1, 1) - timedelta(days=1)
        chunk_end = min(month_end, end)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


def merge_hourly(payloads: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not payloads:
        raise RuntimeError("no previous-runs payloads to merge")
    out = dict(payloads[0])
    hourly = {key: list(values) for key, values in payloads[0]["hourly"].items()}
    seen = set(hourly["time"])
    for payload in payloads[1:]:
        times = payload["hourly"]["time"]
        for i, stamp in enumerate(times):
            if stamp in seen:
                continue
            seen.add(stamp)
            for key, series in payload["hourly"].items():
                hourly[key].append(series[i])
    out["hourly"] = hourly
    return out


def fetch_previous(name: str, lat: float, lon: float, year: int, start: date, end: date) -> None:
    path = cache_path("previous", name, year)
    if path.exists():
        print(f"cached {path.name}", flush=True)
        return
    print(f"previous-runs {name} {year} {start}..{end}", flush=True)
    payloads = []
    for chunk_start, chunk_end in month_chunks(start, end):
        print(f"  {chunk_start}..{chunk_end}", flush=True)
        payloads.append(get_json(PREVIOUS_URL, {
            "latitude": lat, "longitude": lon, "hourly": previous_hourly_param(),
            "timezone": "auto", "timeformat": "unixtime", "wind_speed_unit": "ms",
            "start_date": chunk_start.isoformat(), "end_date": chunk_end.isoformat(),
        }))
        time.sleep(PAUSE_S)
    save(path, merge_hourly(payloads))


def fetch_historical_forecast(name: str, lat: float, lon: float, year: int,
                              start: date, end: date) -> None:
    path = cache_path("histfcst", name, year)
    if path.exists():
        print(f"cached {path.name}", flush=True)
        return
    print(f"historical-forecast {name} {year} {start}..{end}", flush=True)
    try:
        payload = get_json(HISTORICAL_FORECAST_URL, {
            "latitude": lat, "longitude": lon, "hourly": HOURLY_VARS,
            "timezone": "auto", "timeformat": "unixtime", "wind_speed_unit": "ms",
            "start_date": start.isoformat(), "end_date": end.isoformat(),
        }, retries=3)
    except Exception as err:
        print(f"  historical-forecast skipped: {err}", flush=True)
        return
    save(path, payload)
    time.sleep(PAUSE_S)


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"start {datetime.now(timezone.utc).isoformat()}", flush=True)
    names = list(LOCATIONS)
    if "--reverse" in sys.argv:
        names.reverse()
    only = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--only=")]
    if only:
        wanted = set(only[0].split(","))
        names = [n for n in names if n in wanted]
    skip_hist = "--with-historical-forecast" not in sys.argv
    hist_blocked = False
    for name in names:
        meta = LOCATIONS[name]
        lat, lon = meta["lat"], meta["lon"]
        fetch_archive(name, lat, lon)
        years = (2024,) if meta.get("neon") else YEARS
        for year in years:
            start, end = fetch_window(meta, year)
            fetch_previous(name, lat, lon, year, start, end)
            if not skip_hist and not hist_blocked:
                before = cache_path("histfcst", name, year).exists()
                fetch_historical_forecast(name, lat, lon, year, start, end)
                if not before and not cache_path("histfcst", name, year).exists():
                    print("historical-forecast unavailable; remaining rain checks will use previous-runs lead 0",
                          flush=True)
                    hist_blocked = True
    print(f"done {datetime.now(timezone.utc).isoformat()}", flush=True)


if __name__ == "__main__":
    main()
