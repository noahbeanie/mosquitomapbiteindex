"""Audit offline habitat-prior coverage at a 20 km lookup radius.

    python validation/habitat_coverage_audit.py

Checks the live-site forecast points, NEON sites, VecDyn town-network centres,
and the 20 California county population points used on the PR #6 branch.
Writes validation/results/habitat_coverage_audit.json.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from mosquitomap import habitat  # noqa: E402

SITE_POINTS = HERE / "data" / "site_points.json"
NEON_SITES = HERE / "data" / "neon_sites.csv"
TOWN_CATALOGUE = HERE / "data" / "vecdyn_catalogue.csv"
CA_POINTS = HERE / "data" / "ca_county_population_points.csv"
PRIORS = ROOT / "mosquitomap" / "data" / "habitat_priors.json"
OUT = HERE / "results" / "habitat_coverage_audit.json"
RADIUS_KM = 20.0

# Coarse CONUS + near-coast box used only to estimate arbitrary-coordinate coverage.
# Ocean cells are dropped when the nearest prior is more than 80 km away and the
# cell is outside a crude land mask built from the forecast points themselves.
CONUS_LAT = (24.5, 49.5)
CONUS_LON = (-124.8, -66.9)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return habitat._haversine_km(lat1, lon1, lat2, lon2)


def load_priors() -> List[Dict]:
    return json.loads(PRIORS.read_text())["points"]


def nearest_prior(lat: float, lon: float, priors: Sequence[Dict]) -> Tuple[Optional[Dict], float]:
    best = None
    best_d = float("inf")
    for p in priors:
        d = haversine_km(lat, lon, float(p["lat"]), float(p["lon"]))
        if d < best_d:
            best_d = d
            best = p
    return best, best_d


def coverage_row(label: str, lat: float, lon: float, priors: Sequence[Dict],
                 extra: Optional[Dict] = None) -> Dict:
    prior, dist = nearest_prior(lat, lon, priors)
    looked = habitat.lookup(lat, lon)
    row = {
        "id": label,
        "lat": lat,
        "lon": lon,
        "nearest_id": None if prior is None else prior["id"],
        "nearest_km": None if prior is None else round(dist, 3),
        "covered": bool(looked is not None and dist <= RADIUS_KM),
        "lookup_hit": looked is not None,
    }
    if extra:
        row.update(extra)
    if row["covered"] != row["lookup_hit"]:
        raise RuntimeError(f"lookup disagrees with {RADIUS_KM} km audit at {label}")
    return row


def town_centres() -> List[Tuple[str, float, float]]:
    entries = list(csv.DictReader(TOWN_CATALOGUE.open(newline="")))
    latest: Dict[Tuple, str] = {}
    for e in entries:
        key = (e["network"], e["years"], e["rows"], e["collections"],
               "".join(ch if ch.isalnum() else " " for ch in e["methods"].lower()))
        if key not in latest or int(e["dataset"]) > int(latest[key]):
            latest[key] = e["dataset"]
    kept = [e for e in entries if e["dataset"] in set(latest.values())]
    by: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for e in kept:
        by[e["network"]].append(e)
    out = []
    for name, group in sorted(by.items()):
        points = []
        for e in group:
            if not e["latitude"]:
                continue
            lat, lon = float(e["latitude"]), float(e["longitude"])
            points.append((lat, lon) if 15.0 <= lat <= 75.0 else (lon, lat))
        if not points:
            continue
        lats = sorted(p[0] for p in points)
        lons = sorted(p[1] for p in points)
        out.append((name, lats[len(lats) // 2], lons[len(lons) // 2]))
    return out


def landish(lat: float, lon: float, site_points: Sequence[Dict]) -> bool:
    """Keep a grid cell if it is within 80 km of a live forecast point."""
    return any(haversine_km(lat, lon, float(p["lat"]), float(p["lon"])) <= 80.0
               for p in site_points)


def summarise(rows: Sequence[Dict]) -> Dict:
    n = len(rows)
    covered = sum(1 for r in rows if r["covered"])
    uncovered = [r for r in rows if not r["covered"]]
    dists = [float(r["nearest_km"]) for r in rows if r["nearest_km"] is not None]
    return {
        "n": n,
        "covered": covered,
        "uncovered": n - covered,
        "coverage_share": (covered / n) if n else float("nan"),
        "median_nearest_km": sorted(dists)[len(dists) // 2] if dists else None,
        "uncovered_ids": [r["id"] for r in uncovered],
        "uncovered_rows": uncovered,
    }


def main() -> None:
    priors = load_priors()
    site = json.loads(SITE_POINTS.read_text())
    site_rows = [coverage_row(p["id"], float(p["lat"]), float(p["lon"]), priors) for p in site]

    neon_rows = []
    with NEON_SITES.open(newline="") as handle:
        for r in csv.DictReader(handle):
            neon_rows.append(coverage_row(r["site"], float(r["latitude"]), float(r["longitude"]), priors))

    town_rows = [coverage_row(name, lat, lon, priors) for name, lat, lon in town_centres()]

    ca_rows = []
    with CA_POINTS.open(newline="") as handle:
        for r in csv.DictReader(handle):
            ca_rows.append(coverage_row(r["county"], float(r["lat"]), float(r["lon"]), priors,
                                        extra={"population": int(r["population"])}))

    grid_rows = []
    lat = CONUS_LAT[0]
    while lat <= CONUS_LAT[1] + 1e-9:
        lon = CONUS_LON[0]
        while lon <= CONUS_LON[1] + 1e-9:
            if landish(lat, lon, site):
                grid_rows.append(coverage_row(f"{lat:.1f},{lon:.1f}", lat, lon, priors))
            lon += 0.5
        lat += 0.5

    report = {
        "lookup_radius_km": RADIUS_KM,
        "n_priors": len(priors),
        "site_points": summarise(site_rows),
        "neon_sites": summarise(neon_rows),
        "town_networks": summarise(town_rows),
        "ca_county_population_points": summarise(ca_rows),
        "arbitrary_coordinates": {
            "method": (
                "0.5 degree grid over CONUS, keeping cells within 80 km of a live "
                "forecast point as a crude land mask. habitat.lookup uses the query "
                "coordinate itself, so a miss returns no habitat adjustment."
            ),
            **summarise(grid_rows),
        },
        "site_rows": site_rows,
        "neon_rows": neon_rows,
        "town_rows": town_rows,
        "ca_rows": ca_rows,
        "live_site_note": (
            "MosquitoMap.US runs the model at the forecast points and blends the six "
            "nearest points for ZIP / map clicks. Covering the 326 forecast points is "
            "enough for those snapped site forecasts. Arbitrary Python --lat/--lon "
            "queries call habitat.lookup at the requested coordinate, so a point more "
            "than 20 km from every prior receives a 1.0 multiplier."
        ),
    }
    # Drop bulky covered rows from the arbitrary grid summary.
    report["arbitrary_coordinates"].pop("uncovered_rows", None)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    for key in ("site_points", "neon_sites", "town_networks", "ca_county_population_points"):
        s = report[key]
        print(f"{key}: {s['covered']}/{s['n']} covered, uncovered={s['uncovered']}")
        for uid in s["uncovered_ids"]:
            print(f"  - {uid}")
    arb = report["arbitrary_coordinates"]
    print(f"arbitrary landish grid: {arb['covered']}/{arb['n']} covered "
          f"({100 * arb['coverage_share']:.1f}%)")


if __name__ == "__main__":
    main()
