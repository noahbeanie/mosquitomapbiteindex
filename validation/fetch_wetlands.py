"""Mapped wetlands around every trap location, from the US National Wetlands Inventory.

    python validation/fetch_wetlands.py
    python validation/fetch_wetlands.py --towns    # the trap sites of the town networks

The general land-cover map tested earlier (fetch_land_cover.py) calls a wet prairie
grass and a swamp forest. The US Fish and Wildlife Service's wetlands inventory maps
wetlands as such, by type, and can be asked for every wetland within a distance of a
point. This asks for a 2 km radius around each trap location already listed in
validation/data/land_cover.csv and writes validation/data/wetlands.csv: for each
wetland type, how many mapped wetlands touch the circle and what share of the circle
they could fill.

The service reports each wetland's whole area, not the part inside the circle, so
each one is capped at the circle's area and each type's total at 1. Public domain.
Rerunning carries on where it stopped. With --towns the trap sites are those of the
town networks (fetch_land_cover.py --towns) and the table stays in validation/cache/vecdyn/.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "wetlands.csv"
SERVICE = "https://fwspublicservices.wim.usgs.gov/wetlandsmapservice/rest/services/Wetlands/MapServer/0/query"
RADIUS_M = 2000
CIRCLE_ACRES = math.pi * RADIUS_M ** 2 / 4046.86
TYPES = {"Freshwater Emergent Wetland": "emergent", "Freshwater Forested/Shrub Wetland": "forested",
         "Freshwater Pond": "pond", "Lake": "lake", "Riverine": "riverine",
         "Estuarine and Marine Wetland": "tidal", "Estuarine and Marine Deepwater": "sea"}
COLUMNS = ["network", "site", "location", "latitude", "longitude", "radius_m", "wetlands"] + [
    f"{name}_{kind}" for name in TYPES.values() for kind in ("n", "share")]


def query(lat: float, lon: float) -> List[Dict]:
    """Every mapped wetland within RADIUS_M of the point: type and whole area."""
    features: List[Dict] = []
    offset = 0
    while True:
        params = {"geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "inSR": 4326,
                  "spatialRel": "esriSpatialRelIntersects", "distance": RADIUS_M, "units": "esriSRUnit_Meter",
                  "outFields": "WETLAND_TYPE,ACRES", "returnGeometry": "false", "resultOffset": offset, "f": "json"}
        url = SERVICE + "?" + urllib.parse.urlencode(params)
        for attempt in range(6):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "mosquitomap-validation"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    page = json.loads(response.read())
                if "error" in page:
                    raise RuntimeError(str(page["error"])[:120])
                break
            except Exception as err:
                if attempt == 5:
                    raise
                print(f"retrying after {err}", flush=True)
                time.sleep(3.0 * (attempt + 1))
        features += [f["attributes"] for f in page.get("features", [])]
        if not page.get("exceededTransferLimit"):
            return features
        offset = len(features)


def summarise(features: List[Dict]) -> List[float]:
    counts = {name: 0 for name in TYPES.values()}
    acres = {name: 0.0 for name in TYPES.values()}
    for f in features:
        name = TYPES.get(f.get("WETLAND_TYPE"))
        if name:
            counts[name] += 1
            acres[name] += min(float(f.get("ACRES") or 0.0), CIRCLE_ACRES)
    row: List[float] = [len(features)]
    for name in TYPES.values():
        row += [counts[name], round(min(acres[name] / CIRCLE_ACRES, 1.0), 4)]
    return row


def main() -> None:
    towns = "--towns" in sys.argv
    out = HERE / "cache" / "vecdyn" / "wetlands.csv" if towns else OUT
    source = HERE / "cache" / "vecdyn" / "land_cover.csv" if towns else HERE / "data" / "land_cover.csv"
    done = {}
    if out.exists():
        with open(out, newline="") as handle:
            done = {(r["network"], r["location"]): r for r in csv.DictReader(handle)}
    with open(source, newline="") as handle:
        points = [r for r in csv.DictReader(handle) if r["radius_m"] == "1000"]
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for r in done.values():
            writer.writerow([r[c] for c in COLUMNS])
        for i, r in enumerate(points):
            if (r["network"], r["location"]) in done:
                continue
            row = summarise(query(float(r["latitude"]), float(r["longitude"])))
            writer.writerow([r["network"], r["site"], r["location"], r["latitude"], r["longitude"], RADIUS_M] + row)
            handle.flush()
            if (i + 1) % 50 == 0:
                print(f"{i + 1} of {len(points)} locations", flush=True)
    print(f"wrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
