"""Daily flow of the main river near each town trap network and NEON site: gauged, and modelled.

    python validation/fetch_rivers.py
    python validation/fetch_rivers.py --neon    # the same for the NEON training sites
    python validation/fetch_rivers.py --cities  # and for the fifteen cities the scale is anchored on

The water flood mosquitoes breed in is not always the rain that fell on the spot.
A river running high covers its bottomland whatever the local weather has been,
and it runs high on rain and snowmelt from far upstream. This fetches the daily
flow a model would need to see that, from two sources:

  gauged    the US Geological Survey stream gauge on the largest river within
            25 km (failing that, about 45 km) that ran through the place's years
            (mosquitomap/usgs.py, which the package itself uses). What the river
            did, dams and diversions included. United States only.
  modelled  river discharge from the Global Flood Awareness System, as served by
            Open-Meteo's flood API (flood-api.open-meteo.com; Copernicus Emergency
            Management Service data, CC BY 4.0). A hydrological model driven by
            weather: global, and forecast months ahead. It does not know about dams
            or irrigation, and it follows the gauges only loosely where those rule
            the river. The cell with the largest flow within about 17 km is taken.

Written to validation/cache/rivers/<place>.csv (cubic metres a second), with the
gauges and cells used in validation/cache/rivers/rivers.json.
"""
from __future__ import annotations

import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Dict, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import usgs  # noqa: E402

from fetch_tides import km, networks, slug  # noqa: E402

FOLDER = HERE / "cache" / "rivers"
MODELLED = "https://flood-api.open-meteo.com/v1/flood"
EARLIER_YEARS = 5         # flow fetched from this long before the first trap night, to know what is normal
STEP, REACH = 0.05, 3     # the modelled grid's spacing in degrees, and how many cells out to look


def fetch(url: str, query: Dict[str, str]) -> bytes:
    full = url + "?" + urllib.parse.urlencode(query)
    for attempt in range(4):
        try:
            request = urllib.request.Request(full, headers={"User-Agent": "mosquitomap-validation"})
            with urllib.request.urlopen(request, timeout=180) as response:
                return response.read()
        except urllib.error.HTTPError as err:
            if err.code in (400, 401, 403, 404, 429) or attempt == 3:
                raise
            time.sleep(4.0 * (attempt + 1))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(4.0 * (attempt + 1))
    return b""


def modelled(lat: float, lon: float, first: date, last: date) -> Tuple[Optional[Dict], Dict[date, float]]:
    """Flow in the largest modelled river within REACH cells of the centre."""
    points = [(round(lat + i * STEP, 3), round(lon + j * STEP, 3))
              for i in range(-REACH, REACH + 1) for j in range(-REACH, REACH + 1)]
    year = {"start_date": f"{last.year}-01-01", "end_date": f"{last.year}-12-31", "daily": "river_discharge"}
    try:
        cells = json.loads(fetch(MODELLED, dict(year, latitude=",".join(str(p[0]) for p in points),
                                                longitude=",".join(str(p[1]) for p in points))))
    except urllib.error.HTTPError:
        return None, {}
    best, best_mean = None, 0.0
    for cell in cells if isinstance(cells, list) else [cells]:
        values = [v for v in cell["daily"]["river_discharge"] if v is not None]
        if values and sum(values) / len(values) > best_mean:
            best, best_mean = (cell["latitude"], cell["longitude"]), sum(values) / len(values)
    if best is None:
        return None, {}
    reply = json.loads(fetch(MODELLED, {"latitude": str(best[0]), "longitude": str(best[1]), "daily": "river_discharge",
                                        "start_date": first.isoformat(), "end_date": last.isoformat()}))
    flows = {date.fromisoformat(day): value for day, value in zip(reply["daily"]["time"], reply["daily"]["river_discharge"])
             if value is not None}
    return {"cell": [round(best[0], 3), round(best[1], 3)], "km": round(km(lat, lon, best[0], best[1]), 1),
            "mean_m3s": round(best_mean, 1)}, flows


def neon_sites() -> Dict[str, Tuple[float, float, int, int]]:
    """Each NEON training site: where it is and its first and last year of trapping."""
    from neon_common import load_bouts, load_sites

    bouts = load_bouts()
    out = {}
    for site in load_sites():
        days = [b.day for b in bouts.get(site.key, [])]
        if days:
            out[f"neon {site.key}"] = (site.lat, site.lon, min(days).year, max(days).year)
    return out


def cities() -> Dict[str, Tuple[float, float, int, int]]:
    """The fifteen cities the index's scale is anchored on (climatology.py), over the years it uses."""
    from fetch_weather import NATIONAL, NATIONAL_YEARS

    return {f"city {name}": (lat, lon, min(NATIONAL_YEARS), max(NATIONAL_YEARS)) for name, (lat, lon) in NATIONAL.items()}


def load_flow(place: str, column: str = "gauged_m3s") -> Dict[date, float]:
    """The fetched daily flow at a place ("neon ABBY", or a network's name); empty if there is none."""
    path = FOLDER / f"{slug(place)}.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as handle:
        return {date.fromisoformat(r["day"]): float(r[column]) for r in csv.DictReader(handle) if r[column] != ""}


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    used_path = FOLDER / "rivers.json"
    used = json.loads(used_path.read_text()) if used_path.exists() else {}
    places = neon_sites() if "--neon" in sys.argv else cities() if "--cities" in sys.argv else networks()
    for name, (lat, lon, first_year, last_year) in places.items():
        if name in used and (FOLDER / f"{slug(name)}.csv").exists():
            continue
        first, last = date(max(first_year - EARLIER_YEARS, 1984), 1, 1), date(last_year, 12, 31)
        record = usgs.river_record(lat, lon, first_year, last_year, earlier_years=first_year - first.year)
        measured = record.pop("flow") if record else {}
        cell, model = modelled(lat, lon, first, last)
        with open(FOLDER / f"{slug(name)}.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["day", "gauged_m3s", "modelled_m3s"])
            for day in sorted(set(measured) | set(model)):
                writer.writerow([day.isoformat(), measured.get(day, ""), model.get(day, "")])
        used[name] = {"gauged": record, "modelled": cell}
        used_path.write_text(json.dumps(used, indent=1) + "\n")
        print(f"{name}: gauge {record['name'] + ' (' + record['gauge'] + ')' if record else 'none'}, {len(measured)} days; "
              f"modelled cell {cell['km'] if cell else '-'} km away, mean {cell['mean_m3s'] if cell else '-'} m3/s, "
              f"{len(model)} days", flush=True)


if __name__ == "__main__":
    main()
