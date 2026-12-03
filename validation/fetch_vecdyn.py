"""Download trap records of US mosquito-control networks from VecDyn, and their weather.

    python validation/fetch_vecdyn.py                      # the default list, smallest first
    python validation/fetch_vecdyn.py "Toledo, Ohio" ...   # named networks from the catalogue

VecDyn (VectorByte, University of Notre Dame; vectorbyte.crc.nd.edu) holds the trap
records that mosquito-control districts and universities have shared: about 482,000
trap collections from 26 US networks in 16 states (validation/data/vecdyn_catalogue.csv;
30 of its 332 datasets are earlier uploads of another and are passed over).
These are traps where people live, which the NEON training sites are not.

The service returns 50 rows a request, one row per collection and species, zeros
included, so a network is tens of thousands of requests. Its response time grows
with the size of the dataset asked for: about 3 seconds a request at 50,000 rows and
20 seconds at 250,000. Datasets above VECDYN_MAX_ROWS (70,000 by default) are
therefore skipped and listed; they need a bulk export from VectorByte. The rest are
fetched smallest first. Each dataset is condensed
as it arrives to one row per trap collection with the catch by guild, and a small
table of species totals, in validation/cache/vecdyn/ (git-ignored: the database
states no licence, so nothing from it is redistributed here). Rerunning carries on
with the datasets not yet fetched, and with the pages already fetched of a dataset
that was stopped part-way.

On 11 November 2026, after long runs of paging at up to 13 requests at a time,
the service began answering 403 to every request, its front page included. The
harvester now stops at the first refusal and keeps what it has, and asks for 4
pages at a time unless VECDYN_WORKERS says otherwise. What is still missing (one
Manatee year and every dataset above the size limit) is better asked for as a
bulk export than paged for.

Daily weather for each network's centre is fetched from Open-Meteo, from two years
before its first record.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import openmeteo  # noqa: E402

from taxonomy import bite_weight, guild5  # noqa: E402

FOLDER = HERE / "cache" / "vecdyn"
CATALOGUE = HERE / "data" / "vecdyn_catalogue.csv"
SERVICE = "https://vectorbyte.crc.nd.edu/portal/api/vecdyncsv/?format=json&page={page}&piids={dataset}"
WORKERS = int(os.environ.get("VECDYN_WORKERS", "4"))   # simultaneous requests; the service is free and shared
MAX_ROWS = int(os.environ.get("VECDYN_MAX_ROWS", "70000"))   # larger datasets are too slow to page through
PARTIAL = FOLDER / "partial"   # pages of a dataset still being fetched
MIN_SPECIES = 3   # traps that recorded fewer were set for those species, not to count the catch
KEPT = ("sample_value", "genus", "species", "sampling_method", "sample_end_date", "sample_start_date",
        "sample_lat_dd", "sample_long_dd")   # the fields a row is condensed from
GUILDS = ("floodwater", "snowmelt", "marsh", "culex", "container", "other")
BITES = ("bite_marsh", "bite_culex")   # the same catch weighted by how readily each species bites people
# Networks with CO2-baited or BG-Sentinel traps, smallest first, so that climates the
# model has not been tested in arrive early. Then networks with unbaited light traps,
# which can be scored on timing: the northern plains and the Midwest. (Fargo-Moorhead
# is in the catalogue too, but the service returns no rows for any of its datasets.)
DEFAULT = ["Salt Lake City, Utah", "Columbus, Ohio", "Norfolk County, Massachusetts", "Collier County, Florida",
           "South Bend, Indiana", "Montana statewide", "Las Vegas, Nevada", "Fort Worth, Texas",
           "Ada County (Boise), Idaho", "Riverside County, California", "Toledo, Ohio", "Suffolk, Virginia",
           "Lee County, Florida", "Volusia County, Florida", "Hernando County, Florida", "Maryland statewide",
           "North Dakota statewide", "Indianapolis, Indiana", "South Walton County, Florida"]


def catalogue() -> List[Dict[str, str]]:
    """The catalogue, less the datasets that are an earlier upload of another.

    Some series are in the database two to five times: the same network, years, rows,
    collections and trap methods and, wherever two copies were downloaded, the same
    collections one for one. Counting both doubled the traps on those nights. The
    latest upload is kept: the earlier ones name some genera differently ("genus
    Culex" for "Culex spp.").
    """
    with open(CATALOGUE, newline="") as handle:
        entries = list(csv.DictReader(handle))
    latest: Dict[Tuple, str] = {}
    for e in entries:
        key = (e["network"], e["years"], e["rows"], e["collections"], re.sub(r"[^a-z0-9]+", " ", e["methods"].lower()).strip())
        if key not in latest or int(e["dataset"]) > int(latest[key]):
            latest[key] = e["dataset"]
    return [e for e in entries if e["dataset"] in set(latest.values())]


def centre(entries: List[Dict[str, str]]) -> Tuple[float, float]:
    """A network's middle, as the median of its datasets' coordinates.

    One Lee County dataset is catalogued with latitude and longitude exchanged; a mean
    over the datasets put that network's weather in the Caribbean. Coordinates outside
    the United States' range of latitude are put the right way round first.
    """
    points = []
    for e in entries:
        if e["latitude"]:
            lat, lon = float(e["latitude"]), float(e["longitude"])
            points.append((lat, lon) if 15.0 <= lat <= 75.0 else (lon, lat))
    lats, lons = sorted(p[0] for p in points), sorted(p[1] for p in points)
    return lats[len(lats) // 2], lons[len(lons) // 2]


def host_seeking(method: str) -> bool:
    """CO2-baited traps that catch host-seeking females, like the ones the model was trained on."""
    m = method.lower()
    baited = "co2" in m or "carbon dioxide" in m or "evs" in m or "abc" in m or "dry ice" in m
    return baited and "gravid" not in m and "bg" not in m and "resting" not in m


def light_only(method: str) -> bool:
    """Light traps with no bait. They catch fewer mosquitoes and a different mix, so only timing is comparable."""
    m = method.lower()
    return ("new jersey" in m or "light trap" in m) and not host_seeking(method) and not any(
        word in m for word in ("gravid", "bg", "chicken", "resting"))


def whole_catch(dataset: str, wanted=host_seeking) -> bool:
    """Whether a dataset's traps of the wanted kind counted everything they caught.

    Some series record one species only. The Florida Keys series is the crabhole
    mosquito *Deinocerites cancer* and nothing else; read as a count of the whole
    catch, it is a place where the traps never caught a mosquito that bites people.
    A dataset whose traps recorded fewer than MIN_SPECIES species is left out.
    """
    path = FOLDER / f"{dataset}_species.csv"
    if not path.exists():
        return True
    with open(path, newline="") as handle:
        species = {r["species"] for r in csv.DictReader(handle) if wanted(r["method"]) and float(r["total"] or 0.0) > 0}
    return len(species) >= MIN_SPECIES


def trap_site(latitude: str, longitude: str) -> str:
    """A name for a trap site: its coordinates to three decimals, about 100 m."""
    return f"{float(latitude):.3f},{float(longitude):.3f}"


def trap_sites(minimum: int = 10) -> Dict[str, Dict[str, int]]:
    """Each network's trap sites with `minimum` or more CO2-baited collections downloaded, and how many."""
    counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for e in catalogue():
        path = FOLDER / f"{e['dataset']}.csv"
        if not path.exists() or not whole_catch(e["dataset"]):
            continue
        with open(path, newline="") as handle:
            for r in csv.DictReader(handle):
                if host_seeking(r["method"]) and r["latitude"] and r["longitude"]:
                    counts[e["network"]][trap_site(r["latitude"], r["longitude"])] += 1
    return {network: {site: n for site, n in sites.items() if n >= minimum} for network, sites in counts.items()}


class Refused(RuntimeError):
    """The service is turning this client away. Asking again would only add to the reason."""


def page(dataset: str, number: int) -> Dict:
    url = SERVICE.format(page=number, dataset=dataset)
    for attempt in range(8):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "mosquitomap-validation"})
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as err:
            if err.code in (401, 403, 429):   # refused, not failed: stop at once and leave it for another day
                raise Refused(f"the service answered {err.code} for dataset {dataset}; the pages already "
                              "fetched are kept, and a later run carries on from them") from None
            if attempt == 7:
                raise
            time.sleep(2.0 * (attempt + 1))
        except Exception:
            if attempt == 7:
                raise
            time.sleep(2.0 * (attempt + 1))
    return {}


def page_rows(dataset: str, number: int) -> List[Dict]:
    """One page's rows, kept on disk until the dataset is whole.

    A large dataset takes most of an hour to page through. If the download is stopped
    part-way, the next run reads the pages already fetched instead of asking again.
    """
    path = PARTIAL / dataset / f"{number}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows = [{k: r[k] for k in KEPT if k in r} for r in page(dataset, number)["results"]]
    unfinished = path.with_suffix(".part")   # renamed when complete, so a page cut off in writing is never read
    unfinished.write_text(json.dumps(rows))
    unfinished.replace(path)
    return rows


def fetch_dataset(dataset: str) -> None:
    out = FOLDER / f"{dataset}.csv"
    if out.exists():
        return
    first = page(dataset, 1)
    if not first.get("count"):   # listed in the catalogue, but the service hands out no rows (Fargo-Moorhead)
        print(f"nothing returned for dataset {dataset}", flush=True)
        return
    if first["count"] > MAX_ROWS:   # the catalogue had it smaller: one Western Cook dataset is listed with no rows
        print(f"skipped, too large to page through: dataset {dataset} ({first['count']} rows)", flush=True)
        return
    pages = math.ceil(first["count"] / 50)
    rows = list(first["results"])
    (PARTIAL / dataset).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        for result in pool.map(lambda n: page_rows(dataset, n), range(2, pages + 1)):
            rows.extend(result)
    collections: Dict[Tuple, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    species: Dict[Tuple[str, str], float] = defaultdict(float)
    info = first.get("consistent_data", {})   # fields that are the same on every row are given once, here

    def field(row: Dict, key: str) -> str:
        return str(row.get(key) or info.get(key) or "")

    for r in rows:
        try:
            value = float(r["sample_value"] or 0.0)
        except ValueError:
            continue
        name = f"{field(r, 'genus')} {field(r, 'species')}".strip()
        method = field(r, "sampling_method")
        key = (r["sample_end_date"], r["sample_start_date"], field(r, "sample_lat_dd"), field(r, "sample_long_dd"), method)
        guild = guild5(name)
        collections[key][guild if guild in GUILDS else "other"] += value
        if guild in ("marsh", "culex"):
            collections[key][f"bite_{guild}"] += value * bite_weight(name)
        species[(method, name)] += value
    with open(FOLDER / f"{dataset}_species.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "species", "total", "unit", "sex"])
        for (method, name), total in sorted(species.items()):
            if total > 0:
                writer.writerow([method, name, total, info.get("sample_unit"), info.get("sample_sex")])
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["end", "start", "latitude", "longitude", "method"] + list(GUILDS + BITES))
        for key, catch in sorted(collections.items()):
            writer.writerow(list(key) + [round(catch.get(g, 0.0), 3) for g in GUILDS + BITES])
    shutil.rmtree(PARTIAL / dataset, ignore_errors=True)
    print(f"dataset {dataset}: {len(rows)} rows, {len(collections)} collections", flush=True)


def fetch_weather(network: str, entries: List[Dict[str, str]]) -> None:
    path = FOLDER / f"weather_{network.split(',')[0].split('(')[0].strip().replace(' ', '_')}.json"
    if path.exists():
        return
    years = [int(y) for e in entries for y in e["years"].split() if y.isdigit()]
    lat, lon = centre(entries)
    end = min(date(max(years), 12, 31), date.today().replace(day=1))
    params = {"latitude": round(lat, 3), "longitude": round(lon, 3), "daily": openmeteo.DAILY_VARS, "timezone": "auto",
              "start_date": date(min(years) - 2, 1, 1).isoformat(), "end_date": end.isoformat()}
    try:
        path.write_text(json.dumps(openmeteo._get(openmeteo.ARCHIVE_URL, params, retries=2, timeout=90.0)))
        print(f"weather for {network}", flush=True)
    except Exception as err:   # most likely the daily allowance: rerun tomorrow
        print(f"no weather for {network} yet: {err}", flush=True)
    time.sleep(3.0)


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:] or DEFAULT
    entries = catalogue()
    queue = []
    for network in wanted:
        mine = [e for e in entries if e["network"] == network]
        if not mine:
            print(f"not in the catalogue: {network}")
            continue
        fetch_weather(network, mine)
        queue += mine
    too_big = [e for e in queue if int(e["rows"] or 0) > MAX_ROWS and not (FOLDER / f"{e['dataset']}.csv").exists()]
    for e in too_big:
        print(f"skipped, too large to page through: dataset {e['dataset']} ({e['network']} {e['years']}, {e['rows']} rows)",
              flush=True)
    for e in sorted((e for e in queue if int(e["rows"] or 0) <= MAX_ROWS), key=lambda e: int(e["rows"] or 0)):
        try:
            fetch_dataset(e["dataset"])
        except Refused as err:
            print(f"stopped: {err}", flush=True)
            return
    print("done: " + "; ".join(wanted), flush=True)


if __name__ == "__main__":
    main()
