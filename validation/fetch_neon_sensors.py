"""Download NEON's own weather-sensor records for every mosquito site.

Each NEON site has a tower a few hundred metres from its mosquito traps. This pulls,
for each site, hourly values of:

  wind   2D wind speed at the lowest tower level        DP1.00001.001  (trap months)
  rh     relative humidity and air temperature           DP1.00098.001  (trap months)
  rain   tipping-bucket and weighing-gauge precipitation DP1.00045.001, DP1.00044.001
         (every month from the year before the first trapping)

NEON has required a login since 30 June 2026. Create a free account at
data.neonscience.org, generate an API token, and either export it,

    export NEON_API_TOKEN=...
    python validation/fetch_neon_sensors.py [SITE ...]

or run where a proxy adds the X-API-Token header for you. Output is one
validation/cache/neon_sensors_<SITE>.json.gz per site (git-ignored). Re-running
skips sites already cached.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
API = "https://data.neonscience.org/api/v0/data/query"
WIND, RH, TIPPING, WEIGHING = "DP1.00001.001", "DP1.00098.001", "DP1.00045.001", "DP1.00044.001"
THREADS = 6


def _open(url: str, api: bool, timeout: float = 120.0, retries: int = 6) -> bytes:
    headers = {"User-Agent": "mosquitomap.us/0.1"}
    token = os.environ.get("NEON_API_TOKEN")
    if api and token:
        headers["X-API-Token"] = token
    delay = 2.0
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as err:
            if err.code in (400, 401, 403, 404) or attempt == retries - 1:
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == retries - 1:
                raise
        time.sleep(delay)
        delay = min(delay * 2.0, 30.0)
    raise RuntimeError("unreachable")


def packages(product: str, site: str, first: str, last: str) -> List[dict]:
    """Monthly file listings for a product at a site between two YYYY-MM months."""
    url = (f"{API}?productCode={product}&siteCode={site}&startDateMonth={first}"
           f"&endDateMonth={last}&package=basic")
    try:
        data = json.loads(_open(url, api=True))["data"]
    except urllib.error.HTTPError as err:
        if err.code in (400, 404):
            return []
        raise
    return [p for release in data.get("releases") or [] for p in release.get("packages") or []]


def table_files(package: dict, table: str) -> Dict[str, dict]:
    """Files of one table in a monthly package, keyed by sensor position 'HOR.VER'."""
    out = {}
    for f in package["files"]:
        name = f["name"]
        if f".{table}." in name and name.endswith(".csv"):
            parts = name.split(".")
            position = ".".join(parts[6:8])  # NEON.Dxx.SITE.DP1.nnnnn.001.HOR.VER.TMI.table...
            out[position] = f
    return out


def read_rows(file: dict) -> Iterable[dict]:
    text = _open(file["url"], api=False).decode("utf-8", "replace")
    return csv.DictReader(io.StringIO(text))


def hour_of(stamp: str) -> int:
    """Hours since the Unix epoch for an ISO start time like 2019-07-01T00:30:00Z."""
    when = datetime.strptime(stamp.strip('"')[:16], "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
    return int(when.timestamp() // 3600)


def mean_by_hour(rows: Iterable[dict], column: str, flag: str) -> Dict[int, float]:
    """Hourly mean of a column, skipping blank and quality-flagged records."""
    sums: Dict[int, List[float]] = {}
    for row in rows:
        value = row.get(column, "")
        if value in ("", "NA") or row.get(flag, "0") == "1":
            continue
        entry = sums.setdefault(hour_of(row["startDateTime"]), [0.0, 0.0])
        entry[0] += float(value)
        entry[1] += 1.0
    return {h: s / n for h, (s, n) in sums.items()}


def sum_by_hour(rows: Iterable[dict], column: str, flag: str, per_hour: int) -> Dict[int, float]:
    """Hourly total of a column; hours with a missing or flagged record are dropped."""
    sums: Dict[int, List[float]] = {}
    for row in rows:
        value = row.get(column, "")
        if value in ("", "NA") or row.get(flag, "0") == "1":
            continue
        entry = sums.setdefault(hour_of(row["startDateTime"]), [0.0, 0.0])
        entry[0] += float(value)
        entry[1] += 1.0
    return {h: s for h, (s, n) in sums.items() if n >= per_hour}


def sensor_height(package: dict, position: str) -> Optional[float]:
    for f in package["files"]:
        if "sensor_positions" in f["name"]:
            for row in read_rows(f):
                if row.get("HOR.VER") == position and row.get("zOffset") not in (None, "", "NA"):
                    return float(row["zOffset"])
    return None


def months_between(first: str, last: str) -> List[str]:
    y, m = int(first[:4]), int(first[5:7])
    out = []
    while f"{y:04d}-{m:02d}" <= last:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def trap_months(site: str) -> Tuple[Set[str], str, str]:
    """Months in which traps ran at a site, and the first and last of them."""
    months: Set[str] = set()
    with open(HERE / "data" / "neon_site_bouts.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["site"] != site:
                continue
            end = datetime.fromisoformat(row["collected_utc"])
            start = end - timedelta(hours=float(row["trap_hours"]))
            months.update((start.strftime("%Y-%m"), end.strftime("%Y-%m")))
    return months, min(months), max(months)


def fetch_site(site: str) -> str:
    path = CACHE / f"neon_sensors_{site}.json.gz"
    if path.exists():
        return f"{site}: cached"
    wanted, first, last = trap_months(site)
    out: Dict = {"site": site}

    # Wind at the lowest tower level, trap months only.
    wind: Dict[int, float] = {}
    position = height = None
    for package in packages(WIND, site, first, last):
        if package["month"] not in wanted:
            continue
        files = table_files(package, "2DWSD_30min")
        tower = sorted(p for p in files if p.startswith("000."))
        if not tower:
            continue
        if position is None:
            position = tower[0]
            height = sensor_height(package, position)
        if position in files:
            wind.update(mean_by_hour(read_rows(files[position]), "windSpeedMean", "windSpeedFinalQF"))
    out["wind"] = {"position": position, "height_m": height, "hours": sorted(wind.items())}

    # Humidity and temperature: prefer the near-ground sensor on the soil plot.
    rh: Dict[int, float] = {}
    temp: Dict[int, float] = {}
    rh_position = None
    for package in packages(RH, site, first, last):
        if package["month"] not in wanted:
            continue
        files = table_files(package, "RH_30min")
        ground = sorted(p for p in files if not p.startswith("000."))
        choice = (ground or sorted(files))[:1]
        if not choice:
            continue
        rh_position = rh_position or choice[0]
        rows = list(read_rows(files[choice[0]]))
        rh.update(mean_by_hour(rows, "RHMean", "RHFinalQF"))
        temp.update(mean_by_hour(rows, "tempRHMean", "tempRHFinalQF"))
    out["rh"] = {"position": rh_position, "hours": sorted(rh.items())}
    out["temp"] = {"position": rh_position, "hours": sorted(temp.items())}

    # Rain for the whole record, to drive the water balance.
    rain_first = f"{int(first[:4]) - 1}-01"
    for key, product, table, per_hour in (("rain_tipping", TIPPING, "TIPPRE_30min", 2),
                                          ("rain_weighing", WEIGHING, "WEIPRE_60min", 1)):
        rain: Dict[int, float] = {}
        for package in packages(product, site, rain_first, last):
            for file in table_files(package, table).values():
                rows = list(read_rows(file))
                flag = "finalQF" if rows and "finalQF" in rows[0] else "precipBulkFinalQF"
                rain.update(sum_by_hour(rows, "precipBulk", flag, per_hour))
                break
        out[key] = {"hours": sorted(rain.items())}

    with gzip.open(path, "wt") as handle:
        json.dump(out, handle)
    return (f"{site}: wind {len(wind)} h at {height} m, rh {len(rh)} h, "
            f"rain {len(out['rain_tipping']['hours'])} h tipping / "
            f"{len(out['rain_weighing']['hours'])} h weighing")


def main() -> None:
    CACHE.mkdir(exist_ok=True)
    with open(HERE / "data" / "neon_sites.csv", newline="") as handle:
        sites = [row["site"] for row in csv.DictReader(handle)]
    chosen = [s for s in sys.argv[1:] if s in sites] or sites

    def safe(site: str) -> str:
        try:
            return fetch_site(site)
        except Exception as err:  # keep going; a later run fills the gaps
            return f"{site}: FAILED {type(err).__name__}: {err}"

    with ThreadPoolExecutor(THREADS) as pool:
        for message in pool.map(safe, chosen):
            print(message, flush=True)


if __name__ == "__main__":
    main()
