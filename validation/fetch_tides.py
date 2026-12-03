"""Daily highest water at the tide gauge nearest each coastal trap network.

    python validation/fetch_tides.py

Salt-marsh mosquitoes lay their eggs on ground the highest tides reach. A spring
tide or a surge hatches a brood with no rain at all, which a model fed on local
weather cannot see. This fetches what such a model would need: for every town trap
network (fetch_vecdyn.py) with a tide gauge within 100 km, the highest water of
each day, measured and predicted, in metres above mean higher high water.

Source: the NOAA Center for Operational Oceanographic Products and Services
(api.tidesandcurrents.noaa.gov; US government work, public domain). "Measured" is
the verified high waters; "predicted" is the astronomical tide for the same gauge,
which is known years ahead and so is what a forecast could use. The nearest gauge
with verified records for the network's first year is taken.

Written to validation/cache/tides/<network>.csv with the gauges used in
validation/cache/tides/gauges.json.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fetch_vecdyn import catalogue, centre, host_seeking, light_only  # noqa: E402

FOLDER = HERE / "cache" / "tides"
SERVICE = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
GAUGES = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json?type=waterlevels"
MAX_KM = 100.0
TRIES = 5            # gauges tried, nearest first, before a network is given up
MIN_NIGHTS = 40


def get(url: str) -> Dict:
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "mosquitomap-validation"})
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as err:
            if err.code in (401, 403, 429) or attempt == 3:
                raise
            time.sleep(3.0 * (attempt + 1))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3.0 * (attempt + 1))
    return {}


def km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return 111.0 * math.hypot(lat1 - lat2, (lon1 - lon2) * math.cos(math.radians(lat1)))


def slug(name: str) -> str:
    return name.split(",")[0].split("(")[0].strip().replace(" ", "_")


def networks() -> Dict[str, Tuple[float, float, int, int]]:
    """Each scored town network: its centre and its first and last year of trapping."""
    from town_networks_test import nightly

    by_network: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for e in catalogue():
        by_network[e["network"]].append(e)
    out = {}
    for name, entries in sorted(by_network.items()):
        nights = set(nightly(name, entries, host_seeking)) | set(nightly(name, entries, light_only))
        if len(nights) >= MIN_NIGHTS:
            lat, lon = centre(entries)
            out[name] = (lat, lon, min(nights).year, max(nights).year)
    return out


def daily_highs(gauge: str, product: str, first: date, last: date) -> Dict[date, float]:
    """Highest high water of each day, metres above mean higher high water."""
    query = {"station": gauge, "product": product, "datum": "MHHW", "units": "metric", "time_zone": "lst",
             "format": "json", "application": "mosquitomap-validation",
             "begin_date": first.strftime("%Y%m%d"), "end_date": last.strftime("%Y%m%d")}
    if product == "predictions":
        query["interval"] = "hilo"
    reply = get(SERVICE + "?" + urllib.parse.urlencode(query))
    rows = reply.get("data") or reply.get("predictions") or []
    highs: Dict[date, float] = {}
    for r in rows:
        kind = (r.get("ty") or r.get("type") or "").strip()
        if not kind.startswith("H") or r.get("v") in (None, ""):
            continue
        day = date.fromisoformat(r["t"][:10])
        highs[day] = max(highs.get(day, -9.0), float(r["v"]))
    return highs


def fetch(name: str, lat: float, lon: float, first_year: int, last_year: int, gauges: List[Dict]) -> Optional[Dict]:
    near = sorted((g for g in gauges if km(lat, lon, g["lat"], g["lng"]) <= MAX_KM),
                  key=lambda g: km(lat, lon, g["lat"], g["lng"]))
    for gauge in near[:TRIES]:
        try:
            measured = daily_highs(gauge["id"], "high_low", date(first_year, 1, 1), date(first_year, 12, 31))
        except urllib.error.HTTPError:
            measured = {}
        if len(measured) < 200:   # no verified record that year: try the next gauge out
            continue
        predicted: Dict[date, float] = {}
        for year in range(first_year - 1, last_year + 1):
            if year != first_year:
                try:
                    measured.update(daily_highs(gauge["id"], "high_low", date(year, 1, 1), date(year, 12, 31)))
                except urllib.error.HTTPError:
                    pass   # a year the gauge was out
            predicted.update(daily_highs(gauge["id"], "predictions", date(year, 1, 1), date(year, 12, 31)))
        with open(FOLDER / f"{slug(name)}.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["day", "measured_m", "predicted_m"])
            for day in sorted(set(measured) | set(predicted)):
                writer.writerow([day.isoformat(), measured.get(day, ""), predicted.get(day, "")])
        return {"gauge": gauge["id"], "name": gauge["name"], "km": round(km(lat, lon, gauge["lat"], gauge["lng"]), 1),
                "days_measured": len(measured), "days_predicted": len(predicted)}
    return None


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    gauges = [g for g in get(GAUGES)["stations"] if g.get("tidal")]
    used_path = FOLDER / "gauges.json"
    used = json.loads(used_path.read_text()) if used_path.exists() else {}
    for name, (lat, lon, first_year, last_year) in networks().items():
        if name in used and (FOLDER / f"{slug(name)}.csv").exists():
            continue
        found = fetch(name, lat, lon, first_year, last_year, gauges)
        if found is None:
            print(f"{name}: no tide gauge with records within {MAX_KM:.0f} km")
            continue
        used[name] = found
        used_path.write_text(json.dumps(used, indent=1) + "\n")
        print(f"{name}: {found['name']} ({found['gauge']}), {found['km']} km away, "
              f"{found['days_measured']} days measured, {found['days_predicted']} predicted", flush=True)


if __name__ == "__main__":
    main()
