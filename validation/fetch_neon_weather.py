"""Download and cache daily ERA5 weather (Open-Meteo archive) for every NEON site.

    python validation/fetch_neon_weather.py [--reverse]                 # daily weather
    python validation/fetch_neon_weather.py --hourly-wind [--reverse]   # hourly 10 m wind
    python validation/fetch_neon_weather.py --extra [--reverse]         # soil moisture, humidity, ...

One request per site, from the year before its first trapping to its last. Files
land in validation/cache/ (git-ignored). Re-running skips what is cached.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import openmeteo  # noqa: E402

CACHE = HERE / "cache"
DAILY_VARS = ("temperature_2m_mean,temperature_2m_min,temperature_2m_max,"
              "precipitation_sum,snowfall_sum,et0_fao_evapotranspiration")


def sites():
    with open(HERE / "data" / "neon_sites.csv", newline="") as handle:
        return list(csv.DictReader(handle))


def cache_path(site: str) -> Path:
    return CACHE / f"neon_daily_{site}.json"


def wind_path(site: str) -> Path:
    return CACHE / f"neon_wind10m_{site}.json"


EXTRA_VARS = ("relative_humidity_2m_mean,dew_point_2m_mean,wind_speed_10m_mean,shortwave_radiation_sum,"
              "soil_moisture_0_to_7cm_mean,soil_moisture_7_to_28cm_mean,soil_moisture_0_to_100cm_mean,"
              "soil_temperature_0_to_7cm_mean,vapour_pressure_deficit_max,cloud_cover_mean")


def extra_path(site: str) -> Path:
    return CACHE / f"neon_daily_extra_{site}.json"


def main() -> None:
    CACHE.mkdir(exist_ok=True)
    rows = sites()
    if "--reverse" in sys.argv:   # lets two copies work from opposite ends
        rows.reverse()
    hourly_wind = "--hourly-wind" in sys.argv
    extra = "--extra" in sys.argv
    for row in rows:
        path = (wind_path(row["site"]) if hourly_wind else extra_path(row["site"]) if extra
                else cache_path(row["site"]))
        if path.exists():
            continue
        params = {
            "latitude": row["latitude"], "longitude": row["longitude"], "timezone": "GMT",
            "start_date": date(int(row["first"][:4]) - 1, 1, 1).isoformat(),
            "end_date": row["last"],
        }
        if hourly_wind:   # the 10 m wind the index takes as input, for the trap-night tests
            params.update(hourly="wind_speed_10m", wind_speed_unit="ms", timeformat="unixtime",
                          start_date=row["first"])
        elif extra:       # candidate inputs: soil moisture, humidity, wind, radiation
            params.update(daily=EXTRA_VARS, timezone="auto", wind_speed_unit="ms")
        else:
            params.update(daily=DAILY_VARS, timezone="auto")
        try:
            payload = openmeteo._get(openmeteo.ARCHIVE_URL, params, retries=15, timeout=30.0)
        except Exception as err:  # keep going; a later run fills the gaps
            print(f"FAILED {row['site']}: {err}", flush=True)
            continue
        path.write_text(json.dumps(payload))
        print(f"saved {path.name}", flush=True)
        time.sleep(1.5)


if __name__ == "__main__":
    main()
