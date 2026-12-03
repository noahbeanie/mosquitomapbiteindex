"""Download and cache hourly ERA5 weather from Open-Meteo for the validation sites.

    python validation/fetch_weather.py [--reverse]   # Florida 2014-2025, 15 US cities 2022-2025

Files land in validation/cache/ (git-ignored). Re-running skips what is cached.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mosquitomap import openmeteo  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache"
# Six Florida cities, the first set used, with a long record.
SITES = {
    "miami": (25.77, -80.19),
    "tampa": (27.95, -82.46),
    "orlando": (28.54, -81.38),
    "jacksonville": (30.33, -81.66),
    "naples": (26.14, -81.79),
    "tallahassee": (30.44, -84.28),
}
YEARS = range(2014, 2026)
# Fifteen cities across US climates, for the national behaviour check and the scale's anchor.
NATIONAL = {
    "miami": (25.77, -80.19), "tampa": (27.95, -82.46), "houston": (29.76, -95.37),
    "new-orleans": (29.95, -90.07), "atlanta": (33.75, -84.39), "washington": (38.91, -77.04),
    "new-york": (40.71, -74.01), "boston": (42.36, -71.06), "chicago": (41.88, -87.63),
    "minneapolis": (44.98, -93.27), "kansas-city": (39.10, -94.58), "denver": (39.74, -104.99),
    "phoenix": (33.45, -112.07), "los-angeles": (34.05, -118.24), "seattle": (47.61, -122.33),
}
NATIONAL_YEARS = range(2022, 2026)
# Extra site-years needed only by single tests. For the time-of-day fits (fit_diel.py,
# tiger_mosquito_test.py): Brownsville, Texas; Trenton, New Jersey; Edgewater, Florida; Barcelona; Guangzhou.
EXTRA = {"brownsville": ((25.90, -97.50), (2019,)), "trenton": ((40.22, -74.76), (2013,)),
         "edgewater": ((28.99, -80.90), (2013,)), "barcelona": ((41.39, 2.17), (2023,)),
         "guangzhou": ((23.19, 113.33), (2017, 2018)),
         # Earlier years for the two Florida districts of salt_marsh_tide_test.py.
         "tampa": ((27.95, -82.46), (2010, 2011, 2012, 2013)), "jacksonville": ((30.33, -81.66), (2011, 2012, 2013))}


def cache_path(site: str, year: int) -> Path:
    return CACHE / f"{site}_{year}.json"


def main() -> None:
    CACHE.mkdir(exist_ok=True)
    jobs = [(site, coords, YEARS) for site, coords in SITES.items()]
    jobs += [(site, coords, NATIONAL_YEARS) for site, coords in NATIONAL.items()]
    jobs += [(site, coords, years) for site, (coords, years) in EXTRA.items()]
    if "--reverse" in sys.argv:   # lets two copies work from opposite ends
        jobs.reverse()
    for site, (lat, lon), years in jobs:
        for year in years:
            path = cache_path(site, year)
            if path.exists():
                continue
            params = openmeteo._common(lat, lon)
            params.update(start_date=date(year, 1, 1).isoformat(),
                          end_date=date(year, 12, 31).isoformat())
            try:
                payload = openmeteo._get(openmeteo.ARCHIVE_URL, params, retries=8)
            except Exception as err:  # keep going; a later run fills the gaps
                print(f"FAILED {site} {year}: {err}", flush=True)
                continue
            path.write_text(json.dumps(payload))
            print(f"saved {path.name} ({len(payload['hourly']['time'])} hours)", flush=True)
            time.sleep(1.0)


if __name__ == "__main__":
    main()
