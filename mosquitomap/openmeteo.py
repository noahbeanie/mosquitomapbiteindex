"""Weather from Open-Meteo (https://open-meteo.com): free, no API key.

Any source of hourly temperature, wind and precipitation works with the model;
this adapter is one convenient choice. The forecast endpoint also serves the
previous 92 days, which is what the population model needs for spin-up.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from .abundance import DailyWeather
from .index import HourlyWeather
from .tz import zone

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = (
    "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,snowfall,"
    "cloud_cover,et0_fao_evapotranspiration"
)
DAILY_VARS = ("temperature_2m_mean,temperature_2m_min,temperature_2m_max,"
              "precipitation_sum,snowfall_sum,et0_fao_evapotranspiration")
SNOW_CM_TO_MM_WATER = 10.0 / 7.0  # Open-Meteo: 7 cm of snowfall is 10 mm of water
ARCHIVE_LAG_DAYS = 6              # the reanalysis archive trails real time by about five days
USER_AGENT = "mosquitomap.us/0.1"


def _get(url: str, params: Dict[str, Any], retries: int = 6,
         timeout: float = 90.0) -> Dict[str, Any]:
    full = url + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})
    delay = 2.0
    last: Optional[Exception] = None
    for _ in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504):
                raise
            last = err
        except (urllib.error.URLError, ConnectionError, TimeoutError) as err:
            last = err
        time.sleep(delay)
        delay = min(delay * 1.5, 20.0)
    raise RuntimeError(f"Open-Meteo request failed after {retries} attempts: {last}")


def parse(payload: Dict[str, Any]) -> List[HourlyWeather]:
    """Convert an Open-Meteo hourly response (unixtime, m/s) to model records.

    Open-Meteo stamps rain, snow and ET0 with the *end* of the hour they accumulated
    in; the model wants weather for the hour *beginning* at each timestamp, so those
    series are shifted back by one step.
    """
    tz = zone(payload.get("timezone") or "UTC", payload.get("utc_offset_seconds"))
    hourly = payload["hourly"]
    times = hourly["time"]
    temp = hourly["temperature_2m"]
    rh = hourly["relative_humidity_2m"]
    wind = hourly["wind_speed_10m"]
    rain = hourly["precipitation"]
    cloud = hourly.get("cloud_cover") or [None] * len(times)
    et0 = hourly.get("et0_fao_evapotranspiration") or [None] * len(times)
    snow = hourly.get("snowfall") or [None] * len(times)
    out: List[HourlyWeather] = []
    for i, ts in enumerate(times):
        if temp[i] is None or rh[i] is None or wind[i] is None:
            continue
        nxt = min(i + 1, len(times) - 1)
        out.append(HourlyWeather(
            time=datetime.fromtimestamp(ts, timezone.utc).astimezone(tz),
            temp_c=float(temp[i]),
            rh_pct=float(rh[i]),
            wind_ms=float(wind[i]),
            precip_mm=float(rain[nxt] or 0.0),
            cloud_pct=None if cloud[i] is None else float(cloud[i]),
            et0_mm=None if et0[nxt] is None else float(et0[nxt]),
            snow_mm=min(float(rain[nxt] or 0.0), float(snow[nxt] or 0.0) * SNOW_CM_TO_MM_WATER),
        ))
    return out


def _common(lat: float, lon: float) -> Dict[str, Any]:
    return {
        "latitude": lat, "longitude": lon, "hourly": HOURLY_VARS,
        "timezone": "auto", "timeformat": "unixtime", "wind_speed_unit": "ms",
    }


def fetch_forecast(lat: float, lon: float, forecast_days: int = 7,
                   past_days: int = 92) -> List[HourlyWeather]:
    """Recent history plus forecast, ready for ``index.compute``."""
    params = _common(lat, lon)
    params.update(forecast_days=forecast_days, past_days=past_days)
    return parse(_get(FORECAST_URL, params))


def fetch_archive(lat: float, lon: float, start: date, end: date) -> List[HourlyWeather]:
    """Historical reanalysis weather (ERA5) between two dates, inclusive."""
    params = _common(lat, lon)
    params.update(start_date=start.isoformat(), end_date=end.isoformat())
    return parse(_get(ARCHIVE_URL, params))


def parse_daily(payload: Dict[str, Any], with_snow: bool = True) -> List[DailyWeather]:
    """Convert an Open-Meteo daily response (local dates) to daily model records.

    Days with missing temperature are filled by carrying the previous day forward.
    """
    daily = payload["daily"]
    out: List[DailyWeather] = []
    last = (15.0, 10.0, 20.0)
    for i, stamp in enumerate(daily["time"]):
        temps = (daily["temperature_2m_mean"][i], daily["temperature_2m_min"][i],
                 daily["temperature_2m_max"][i])
        if any(t is None for t in temps):
            temps = last
        last = temps
        precip = daily["precipitation_sum"][i] or 0.0
        snow_cm = daily["snowfall_sum"][i] or 0.0
        out.append(DailyWeather(
            date.fromisoformat(stamp), temps[0], temps[1], temps[2], precip,
            daily["et0_fao_evapotranspiration"][i],
            min(precip, snow_cm * SNOW_CM_TO_MM_WATER) if with_snow else 0.0))
    return out


def fetch_daily_history(lat: float, lon: float, years: int = 5,
                        today: Optional[date] = None) -> List[DailyWeather]:
    """A multi-year daily record for a place.

    This is what the learned abundance model needs beyond the forecast: climate
    normals and the season so far. It starts on 1 January ``years`` years back and
    ends where the archive does, a few days ago; the forecast endpoint covers the gap.
    """
    end = (today or date.today()) - timedelta(days=ARCHIVE_LAG_DAYS)
    params = {"latitude": lat, "longitude": lon, "daily": DAILY_VARS, "timezone": "auto",
              "start_date": date(end.year - years, 1, 1).isoformat(), "end_date": end.isoformat()}
    return parse_daily(_get(ARCHIVE_URL, params, retries=8, timeout=45.0))
