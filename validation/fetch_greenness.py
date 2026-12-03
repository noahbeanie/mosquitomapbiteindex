"""How green the land is around each town trap network and NEON site, from satellite.

    python validation/fetch_greenness.py --summers    # five summers for every place: enough for "where"
    python validation/fetch_greenness.py              # then the towns' full records, for "when"
    python validation/fetch_greenness.py --neon       # and the NEON sites' full records too

In dry country, land that is green in high summer is being watered: irrigated
fields, lawns, the edges of marsh. That water does not come from the local rain the
model reads, so greenness was fetched as a way to see it (greenness_test.py is the
test; it did not work out). This fetches the vegetation index (NDVI) from the MODIS
instrument on NASA's Terra satellite (product MOD13Q1: 250 m pixels, the best view
of each 16 days, 2000 on) for a square 10 km across centred on each place, and
keeps four numbers for each 16 days: the mean, the median, the value a tenth of the
land exceeds, and the share of the land above 0.5.

Source: the MODIS/VIIRS subsets service of the Oak Ridge National Laboratory DAAC
(modis.ornl.gov; NASA data, free to use). It serves ten dates a request and takes
some seconds over each, so a place-year is three requests and the full records are
some hours. Requests are kept to three at a time, and every reply is kept on disk
(validation/cache/greenness/<place>/), so a rerun carries on where it stopped.

Each run ends by writing every place's summer greenness, the mean over June to
September of its five latest summers on disk, to validation/data/neon_greenness.csv
and validation/data/town_greenness.csv (the town networks, and the fifteen cities
the index's scale is anchored on). Those are small and are kept in the repository,
so the test does not need the fetch repeated.

The service's certificate is signed by an authority that older certificate bundles
do not hold. Python's `certifi` package from 2026.10.23 on does; it is used when
it is installed (pip install --upgrade certifi). Verification is never switched off.
"""
from __future__ import annotations

import csv
import json
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fetch_rivers import cities, neon_sites  # noqa: E402
from fetch_tides import networks, slug  # noqa: E402

FOLDER = HERE / "cache" / "greenness"
TABLES = {"neon": HERE / "data" / "neon_greenness.csv", "town": HERE / "data" / "town_greenness.csv"}
SERVICE = "https://modis.ornl.gov/rst/api/v1/MOD13Q1/subset"
BAND = "250m_16_days_NDVI"
HALF_WIDTH_KM = 5
WORKERS = 3
CHUNKS = ((1, 145), (161, 305), (321, 353))   # days of the year: ten composites, ten, and the last three
SUMMER = 1                                    # the chunk that holds June to October
SUMMER_MONTHS = (6, 7, 8, 9)                  # the months a place's summer greenness is averaged over
SUMMERS = 5                                   # and the number of summers
MIN_COMPOSITES = 4                            # a summer with fewer usable composites is left out
GREEN = 0.5                                   # NDVI above which land counts as well vegetated
FIRST_YEAR = 2000                             # the satellite's record starts in February 2000


def context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def get(query: Dict[str, str]) -> Dict:
    """One reply from the subsets service. A span with no composites comes back empty."""
    url = SERVICE + "?" + urllib.parse.urlencode(query)
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"Accept": "application/json",
                                                           "User-Agent": "mosquitomap-validation"})
            with urllib.request.urlopen(request, timeout=300, context=context()) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as err:
            if err.code in (401, 403, 429):   # refused, not failed: stop asking
                raise
            if err.code == 404 or attempt == 3:
                return {"subset": [], "scale": "0.0001"}
            time.sleep(10.0 * (attempt + 1))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(10.0 * (attempt + 1))
    return {"subset": [], "scale": "0.0001"}


def summarise(reply: Dict) -> List[Dict]:
    """Each composite in a reply as its date and four numbers over the square."""
    scale = float(reply.get("scale") or 0.0001)
    out = []
    for item in reply.get("subset", []):
        values = sorted(v * scale for v in item["data"] if v > -3000)   # -3000 is no data
        if len(values) < 0.5 * len(item["data"]):
            continue
        n = len(values)
        out.append({"day": item["calendar_date"], "mean": round(sum(values) / n, 4), "median": round(values[n // 2], 4),
                    "top_tenth": round(values[(9 * n) // 10], 4),
                    "green_share": round(sum(1 for v in values if v > GREEN) / n, 4)})
    return out


def fetch_chunk(job: Tuple[str, float, float, int, int]) -> Optional[str]:
    place, lat, lon, year, chunk = job
    path = FOLDER / slug(place) / f"{year}_{chunk}.json"
    if path.exists():
        return None
    first, last = CHUNKS[chunk]
    rows = summarise(get({"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}", "band": BAND,
                          "startDate": f"A{year}{first:03d}", "endDate": f"A{year}{last:03d}",
                          "kmAboveBelow": str(HALF_WIDTH_KM), "kmLeftRight": str(HALF_WIDTH_KM)}))
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".part")
    unfinished.write_text(json.dumps(rows))
    unfinished.replace(path)
    return f"{place} {year} part {chunk + 1}"


def load(place: str) -> Dict[date, Dict[str, float]]:
    """Every fetched composite at a place, by its date."""
    out: Dict[date, Dict[str, float]] = {}
    for path in sorted((FOLDER / slug(place)).glob("*.json")):
        for row in json.loads(path.read_text()):
            out[date.fromisoformat(row["day"])] = {k: v for k, v in row.items() if k != "day"}
    return out


def summer(place: str) -> Optional[Dict[str, float]]:
    """A place's summer greenness: the mean over June to September of its five latest summers on disk."""
    by_year: Dict[int, List[Dict[str, float]]] = {}
    for day, values in load(place).items():
        if day.month in SUMMER_MONTHS:
            by_year.setdefault(day.year, []).append(values)
    years = sorted(year for year, found in by_year.items() if len(found) >= MIN_COMPOSITES)[-SUMMERS:]
    used = [row for year in years for row in by_year[year]]
    if not used:
        return None
    return {"green_summer": round(sum(r["mean"] for r in used) / len(used), 4),
            "green_summer_share": round(sum(r["green_share"] for r in used) / len(used), 4)}


def saved(kind: str) -> Dict[str, Dict[str, float]]:
    """The kept table of summer greenness: "neon" by site, "town" by network."""
    if not TABLES[kind].exists():
        return {}
    with open(TABLES[kind], newline="") as handle:
        return {r["place"]: {k: float(r[k]) for k in ("green_summer", "green_summer_share")} for r in csv.DictReader(handle)}


def write_tables(towns: Dict, neon: Dict) -> None:
    for kind, places in (("town", towns), ("neon", neon)):
        rows = [(place[5:] if kind == "neon" else place, summer(place)) for place in sorted(places)]
        with open(TABLES[kind], "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["place", "green_summer", "green_summer_share"])
            for place, found in rows:
                if found:
                    writer.writerow([place, found["green_summer"], found["green_summer_share"]])
        print(f"wrote {TABLES[kind].relative_to(HERE.parent)}: {sum(1 for _, f in rows if f)} of {len(rows)} places")


def summer_years(first: int, last: int) -> List[int]:
    """The summers a place's greenness is taken from: the last five of its trapping years."""
    end = max(last, FIRST_YEAR + SUMMERS)
    return list(range(end - SUMMERS + 1, end + 1))


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    towns, neon, anchors = networks(), neon_sites(), cities()   # the cities the scale is anchored on (climatology.py)
    jobs: List[Tuple[str, float, float, int, int]] = []
    for place, (lat, lon, first, last) in list(towns.items()) + list(neon.items()) + list(anchors.items()):
        jobs += [(place, lat, lon, year, SUMMER) for year in summer_years(first, last)]   # five summers everywhere, first
    full = ([] if "--summers" in sys.argv else list(towns.items())) + (list(neon.items()) if "--neon" in sys.argv else [])
    for place, (lat, lon, first, last) in full:
        for year in range(max(FIRST_YEAR, first - 1), last + 1):
            jobs += [(place, lat, lon, year, chunk) for chunk in range(len(CHUNKS))]
    todo = [j for j in dict.fromkeys(jobs) if not (FOLDER / slug(j[0]) / f"{j[3]}_{j[4]}.json").exists()]
    print(f"{len(todo)} requests to make, {WORKERS} at a time", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for label in pool.map(fetch_chunk, todo):
            done += 1
            if label and done % 25 == 0:
                print(f"{done} of {len(todo)}: {label}", flush=True)
    write_tables({**towns, **anchors}, neon)
    print("done", flush=True)


if __name__ == "__main__":
    main()
