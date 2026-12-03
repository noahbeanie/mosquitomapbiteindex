"""Weather from the US National Weather Service / NOAA (https://api.weather.gov).

Public-domain US government forecast data: free for commercial use, no API key
required (only a descriptive User-Agent header). Covers all 50 US states and DC
with 7-day quantitative hourly gridpoint forecasts.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from .index import HourlyWeather
from .tz import zone

POINTS_URL = "https://api.weather.gov/points/{lat:.4f},{lon:.4f}"
USER_AGENT = "MosquitoMap.US/0.2 (https://mosquitomap.us; contact@mosquitomap.us)"
HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "application/geo+json, application/json",
}
_DUR_RE = re.compile(r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$")
_SNOW_MM_TO_WATER = 1.0 / 7.0  # approximate 7:1 snow depth to liquid water equivalent


def _get(url: str, retries: int = 4, timeout: float = 30.0) -> Dict[str, Any]:
    request = urllib.request.Request(url, headers=HEADERS)
    delay = 1.5
    last: Optional[Exception] = None
    for _ in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504):
                raise
            last = err
        except (urllib.error.URLError, ConnectionError, TimeoutError, ValueError) as err:
            last = err
        time.sleep(delay)
        delay = min(delay * 1.8, 12.0)
    raise RuntimeError(f"NWS request failed after {retries} attempts ({url}): {last}")


def lookup_grid(lat: float, lon: float) -> Dict[str, str]:
    """Look up the static NWS forecastGridData URL and timezone for a US lat/lon."""
    payload = _get(POINTS_URL.format(lat=lat, lon=lon))
    props = payload.get("properties") or {}
    grid_url = props.get("forecastGridData")
    if not grid_url:
        raise RuntimeError(f"NWS returned no forecastGridData for ({lat}, {lon})")
    return {"grid_url": str(grid_url), "tz": str(props.get("timeZone") or "UTC")}


def _parse_iso_time(stamp: str) -> datetime:
    text = stamp.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_duration_hours(dur: str) -> int:
    m = _DUR_RE.match(dur.strip())
    if not m:
        return 1
    days = int(m.group(1) or 0)
    hours = int(m.group(2) or 0)
    mins = int(m.group(3) or 0)
    total = days * 24 + hours + (1 if mins >= 30 else 0)
    return max(1, total)


def _convert_value(value: float, uom: str, kind: str) -> float:
    u = (uom or "").lower()
    if kind == "temp":
        if "degf" in u:
            return (value - 32.0) * 5.0 / 9.0
        if u.endswith(":k") or u == "k":
            return value - 273.15
        return value
    if kind == "wind":
        if "km_h" in u or "km/h" in u:
            return value / 3.6
        if "mi_h" in u or "mph" in u:
            return value * 0.44704
        if ":kt" in u or ":kn" in u:
            return value * 0.514444
        return value
    if kind in ("precip", "snow"):
        if u.endswith(":m") or u == "m":
            return value * 1000.0
        if "cm" in u:
            return value * 10.0
        if ":in" in u or "inch" in u:
            return value * 25.4
        return value
    if kind == "pct":
        return max(0.0, min(100.0, value))
    return value


def _expand_series(layer: Optional[Dict[str, Any]], kind: str, split_over_duration: bool = False) -> Dict[int, float]:
    """Expand an NWS validTime/value layer into UTC hour-epoch -> float."""
    if not isinstance(layer, dict):
        return {}
    uom = str(layer.get("uom") or "")
    out: Dict[int, float] = {}
    for entry in layer.get("values") or []:
        raw_val = entry.get("value")
        valid = entry.get("validTime")
        if raw_val is None or not valid or "/" not in valid:
            continue
        start_s, dur_s = valid.split("/", 1)
        start_dt = _parse_iso_time(start_s)
        hours = _parse_duration_hours(dur_s)
        val = _convert_value(float(raw_val), uom, kind)
        per_hour = val / hours if split_over_duration else val
        base_hr = int(start_dt.timestamp() // 3600) * 3600
        for step in range(hours):
            out[base_hr + step * 3600] = per_hour
    return out


def parse_grid(payload: Dict[str, Any], tz_name: str = "UTC") -> List[HourlyWeather]:
    """Convert an NWS forecastGridData GeoJSON payload into hourly HourlyWeather records."""
    props = payload.get("properties") or payload
    temp = _expand_series(props.get("temperature"), "temp")
    rh = _expand_series(props.get("relativeHumidity"), "pct")
    wind = _expand_series(props.get("windSpeed"), "wind")
    precip = _expand_series(props.get("quantitativePrecipitation"), "precip", split_over_duration=True)
    snow = _expand_series(props.get("snowfallAmount"), "snow", split_over_duration=True)
    sky = _expand_series(props.get("skyCover"), "pct")

    if not temp:
        return []

    first_ts = min(temp)
    last_ts = max(temp)
    tz = zone(tz_name)
    out: List[HourlyWeather] = []
    last_t = temp[first_ts]
    last_rh = rh.get(first_ts, 65.0)
    last_w = wind.get(first_ts, 2.5)
    last_sky: Optional[float] = sky.get(first_ts)

    for ts in range(first_ts, last_ts + 3600, 3600):
        t = temp.get(ts, last_t)
        r = rh.get(ts, last_rh)
        w = wind.get(ts, last_w)
        c = sky.get(ts, last_sky)
        last_t, last_rh, last_w, last_sky = t, r, w, c
        p = max(0.0, precip.get(ts, 0.0))
        s = min(p, max(0.0, snow.get(ts, 0.0)) * _SNOW_MM_TO_WATER)
        out.append(HourlyWeather(
            time=datetime.fromtimestamp(ts, timezone.utc).astimezone(tz),
            temp_c=float(t),
            rh_pct=float(r),
            wind_ms=max(0.0, float(w)),
            precip_mm=float(p),
            cloud_pct=None if c is None else float(c),
            et0_mm=None,
            snow_mm=float(s),
        ))
    return out


def fetch_grid(grid_url: str) -> Dict[str, Any]:
    """Fetch raw NWS gridpoint GeoJSON from a cached forecastGridData URL."""
    return _get(grid_url)


def pad_window(hours: List[HourlyWeather], first: date, days: int = 7) -> List[HourlyWeather]:
    """Ensure every local hour in [first 00:00, first + days) has a record.

    NWS gridpoints begin near the current hour and run ~6.5-7 days forward, so
    early hours of day 0 (before the run) or the final hours of day 6 are filled
    from the nearest available day at the same local hour-of-day.
    """
    if not hours:
        return []
    tz = hours[0].time.tzinfo
    by_slot: Dict[tuple, HourlyWeather] = {}
    by_hour: Dict[int, List[HourlyWeather]] = {}
    for rec in hours:
        key = (rec.time.date(), rec.time.hour)
        by_slot[key] = rec
        by_hour.setdefault(rec.time.hour, []).append(rec)
    out: List[HourlyWeather] = []
    for d_off in range(days):
        day = first + timedelta(days=d_off)
        for hr in range(24):
            rec = by_slot.get((day, hr))
            if rec is None:
                candidates = by_hour.get(hr) or hours
                template = min(candidates, key=lambda r: abs((r.time.date() - day).days))
                dt = datetime(day.year, day.month, day.day, hr, tzinfo=tz)
                rec = HourlyWeather(
                    time=dt,
                    temp_c=template.temp_c,
                    rh_pct=template.rh_pct,
                    wind_ms=template.wind_ms,
                    precip_mm=0.0 if day < hours[0].time.date() else template.precip_mm,
                    cloud_pct=template.cloud_pct,
                    et0_mm=template.et0_mm,
                    snow_mm=0.0 if day < hours[0].time.date() else template.snow_mm,
                )
            out.append(rec)
    return out


def fetch_forecast(lat: float, lon: float, grid_url: Optional[str] = None,
                   tz_name: Optional[str] = None) -> List[HourlyWeather]:
    """Fetch and parse a 7-day hourly forecast from NOAA/NWS for any US coordinate."""
    if not grid_url or not tz_name:
        meta = lookup_grid(lat, lon)
        grid_url = grid_url or meta["grid_url"]
        tz_name = tz_name or meta["tz"]
    return parse_grid(fetch_grid(grid_url), tz_name)
