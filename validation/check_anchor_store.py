"""Verify the 15-city summer anchor and key regional sanity checks using web/data/store/.

Uses the multi-year daily weather + USGS river records already stored on disk in
web/data/store/*.json.gz so scale anchoring and regional regressions can be checked
offline in ~2 seconds.

    .venv/bin/python validation/check_anchor_store.py
"""
from __future__ import annotations

import gzip
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from mosquitomap import abundance, index, learned, openmeteo, ranges  # noqa: E402
from mosquitomap.guilds import ALL_GUILDS, SETTINGS  # noqa: E402
from mosquitomap.tz import zone  # noqa: E402

STORE = ROOT / "web" / "data" / "store"
POINTS = {p["id"]: p for p in json.loads((ROOT / "web" / "data" / "points.json").read_text())}

ANCHOR_IDS = [
    "miami-fl", "tampa-fl", "houston-tx", "new-orleans-la", "atlanta-ga",
    "washington-d-c-dc", "new-york-ny", "boston-ma", "chicago-il", "minneapolis-mn",
    "kansas-city-mo", "denver-co", "phoenix-az", "los-angeles-ca", "seattle-wa",
]
SPOT_IDS = [
    "anchorage-ak", "fairbanks-ak", "honolulu-hi", "san-juan-pr",
    "las-vegas-nv", "salt-lake-city-ut", "sacramento-ca", "toledo-oh",
]


def load_store(pid: str):
    rec = json.loads(gzip.open(STORE / f"{pid}.json.gz", "rt").read())
    first = date.fromisoformat(rec["from"])
    n = len(rec["daily"]["temperature_2m_mean"])
    times = [(first + timedelta(days=k)).isoformat() for k in range(n)]
    days = openmeteo.parse_daily({"daily": dict(rec["daily"], time=times)})
    flow = {}
    if rec.get("river"):
        rf = date.fromisoformat(rec["river"]["from"])
        flow = {rf + timedelta(days=k): v for k, v in enumerate(rec["river"]["flow"]) if v is not None}
    return rec, days, flow or None


def summer_evening_peaks(pid: str, setting: str = "suburban"):
    pt = POINTS[pid]
    rec, days, flow = load_store(pid)
    lat, lon = pt["lat"], pt["lon"]
    water = abundance.water_balance(days, lat)
    sim = abundance.simulate_all(days, lat, water=water)
    climate = learned.climate_from_days(days, lat=lat)
    catch = learned.predict_catch(days, lat, climate, water, sim, first=0, river=flow)
    # Approximate evening peak (dusk factor ~1.0, wind calm-typical 2 m/s) across June-Aug 2024-2025
    cfg = SETTINGS[setting]
    raw_pres = index._resolve_container_presence(days, lat, lon, None)
    yellow, tiger = ranges.container_mix(raw_pres)
    present_c = yellow + tiger
    # Representative summer evening wind factor at 2.2 m/s 10m wind
    wind = index.activity.wind_factor(2.2, cfg.shelter)
    peaks = []
    pressures = []
    for k, d in enumerate(days):
        if d.day.year not in (2024, 2025) or d.day.month not in (6, 7, 8):
            continue
        p = 0.0
        for g in ALL_GUILDS:
            if g.key == "container":
                a_y = sim["container"][k] * yellow
                a_t = sim["container_tiger"][k] * tiger
                a = a_y + a_t
                t_ev = 0.5 * (d.tmean_c + d.tmax_c)
                if a > 0.0 and a_t > 0.0:
                    th = (a_y * index.activity.thermal_factor(g, t_ev) + a_t * index.activity.tiger_thermal(t_ev)) / a
                else:
                    th = index.activity.thermal_factor(g, t_ev)
                p += cfg.weights["container"] * a * th * wind
            elif catch and catch.get(g.key) and catch[g.key][k] is not None:
                a = catch[g.key][k] / learned.CATCH_REFERENCE[g.key]
                p += cfg.weights[g.key] * a * wind
        pressures.append(p)
        peaks.append(index.to_index(p))
    return float(np.median(peaks)), float(np.median(pressures))


def main() -> None:
    print(f"Current B10 = {index.B10}")
    print("\n15-City Anchor (June-Aug 2024-2025 median evening peak, suburban):")
    all_p = []
    for pid in ANCHOR_IDS:
        med_i, med_p = summer_evening_peaks(pid)
        all_p.append(med_p)
        print(f"  {pid:<18s}  median={med_i:4.2f}")
    pooled_med_p = float(np.median(all_p))
    print(f"  --> 15-city median index = {index.to_index(pooled_med_p):.2f} (B10 for exact 5.0 = {pooled_med_p * 32.0:.3f})")

    print("\nRegional Sanity Checks (June-Aug 2024-2025 median evening peak):")
    for pid in SPOT_IDS:
        if pid in POINTS and (STORE / f"{pid}.json.gz").exists():
            med_i, _ = summer_evening_peaks(pid)
            print(f"  {pid:<18s}  median={med_i:4.2f}")


if __name__ == "__main__":
    main()
