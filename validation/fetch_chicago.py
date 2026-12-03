"""Download Chicago's West Nile mosquito trap results and the city's daily weather.

    python validation/fetch_chicago.py

Trap data: "West Nile Virus (WNV) Mosquito Test Results", Chicago Department of
Public Health, dataset jqe8-8r6s on data.cityofchicago.org. One row per tested pool
of up to 50 female Culex, with trap, week and count, 2007 to the present. Used under
the portal's terms of use; the download is kept in validation/cache/ (git-ignored)
and not redistributed here.

Weather: daily ERA5 from Open-Meteo for the centre of the city, from two years
before the first trap season.
"""
from __future__ import annotations

import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import openmeteo  # noqa: E402

CACHE = HERE / "cache"
SOURCE = "https://data.cityofchicago.org/resource/jqe8-8r6s.json"
TRAPS = CACHE / "chicago_wnv_tests.csv"
WEATHER = CACHE / "chicago_daily.json"
LAT, LON = 41.85, -87.68
FIRST_YEAR = 2005
PAGE = 20000
FIELDS = ("season_year", "week", "week_start", "week_end", "trap", "trap_type", "test_date",
          "number_of_mosquitoes", "species", "latitude", "longitude")


def get(params: dict, retries: int = 8) -> list:
    url = SOURCE + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "mosquitomap-validation"})
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.loads(response.read())
        except Exception as err:  # the portal resets connections now and then
            if attempt == retries - 1:
                raise
            print(f"retrying after {err}", flush=True)
            time.sleep(2.0 * (attempt + 1))
    return []


def main() -> None:
    CACHE.mkdir(exist_ok=True)
    if not TRAPS.exists():
        rows, offset = [], 0
        while True:
            page = get({"$limit": PAGE, "$offset": offset, "$order": "test_id"})
            rows.extend(page)
            print(f"{len(rows)} rows", flush=True)
            if len(page) < PAGE:
                break
            offset += PAGE
        with open(TRAPS, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(FIELDS)
            for r in rows:
                # The portal's latitude and longitude columns are swapped; "location" is right.
                where = r.get("location") or {}
                writer.writerow([r.get("season_year"), r.get("week"), (r.get("week_start") or "")[:10],
                                 (r.get("week_end") or "")[:10], r.get("trap"), r.get("trap_type"),
                                 (r.get("test_date") or "")[:10], r.get("number_of_mosquitoes"),
                                 r.get("species"), where.get("latitude"), where.get("longitude")])
        print(f"saved {TRAPS.name}")
    if not WEATHER.exists():
        end = date.today() - timedelta(days=openmeteo.ARCHIVE_LAG_DAYS)
        params = {"latitude": LAT, "longitude": LON, "daily": openmeteo.DAILY_VARS, "timezone": "auto",
                  "start_date": date(FIRST_YEAR, 1, 1).isoformat(), "end_date": end.isoformat()}
        WEATHER.write_text(json.dumps(openmeteo._get(openmeteo.ARCHIVE_URL, params, retries=15, timeout=90.0)))
        print(f"saved {WEATHER.name}")


if __name__ == "__main__":
    main()
