"""Land cover around every trap location, from ESA WorldCover.

    python validation/fetch_land_cover.py
    python validation/fetch_land_cover.py --towns    # the trap sites of the town networks

WorldCover 2021 v200 is a global land-cover map at 10 m, published as cloud-optimised
GeoTIFFs in a public bucket (CC BY 4.0; (c) ESA WorldCover project 2021, contains
modified Copernicus Sentinel data processed by the ESA WorldCover consortium). Only
the few tiles around each point are read, at the 40 m overview, so this needs no
bulk download.

For each trap location it writes the share of each cover class within 1 km and
within 5 km to validation/data/land_cover.csv. Locations: the 518 NEON trap
locations, the Florida district trap sites and Chicago's traps, where those have
been downloaded. With --towns it does the same for the trap sites of the town
networks (fetch_vecdyn.py) and keeps the table in validation/cache/vecdyn/, because
those coordinates come from a database that states no licence.
"""
from __future__ import annotations

import csv
import math
import sys
import urllib.error
import zlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

import cog

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "land_cover.csv"
TOWN_OUT = HERE / "cache" / "vecdyn" / "land_cover.csv"
SOURCE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
CLASSES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 70: "snow",
           80: "water", 90: "wetland", 95: "mangrove", 100: "moss"}
RADII = (1000, 5000)
LEVEL = 2            # third image in each file: 40 m pixels
DEGREES = 3.0        # each file covers 3 x 3 degrees

_files: Dict[str, Optional[cog.Tiff]] = {}
_tiles: Dict[Tuple[str, int, int], Optional[np.ndarray]] = {}


def tile_name(lat: float, lon: float) -> str:
    south, west = math.floor(lat / DEGREES) * 3, math.floor(lon / DEGREES) * 3
    return f"{'N' if south >= 0 else 'S'}{abs(south):02d}{'E' if west >= 0 else 'W'}{abs(west):03d}"


def open_file(name: str) -> Optional[cog.Tiff]:
    if name not in _files:
        try:
            _files[name] = cog.Tiff(SOURCE.format(tile=name))
        except urllib.error.HTTPError as err:   # no file means open ocean
            if err.code not in (403, 404):
                raise
            _files[name] = None
    return _files[name]


def read_tile(name: str, tiff: cog.Tiff, info: Dict, tx: int, ty: int) -> Optional[np.ndarray]:
    key = (name, tx, ty)
    if key not in _tiles:
        ifd = tiff.ifds[LEVEL]
        across = -(-info["width"] // info["tw"])
        index = ty * across + tx
        offset, count = tiff.val(ifd, 324, idx=index)[0], tiff.val(ifd, 325, idx=index)[0]
        if count == 0:
            _tiles[key] = None
        else:
            raw = zlib.decompress(cog.rng(tiff.url, offset, count))
            _tiles[key] = np.frombuffer(raw, dtype=np.uint8).reshape(info["th"], info["tw"])
    return _tiles[key]


def shares(lat: float, lon: float, radii: Iterable[int] = RADII) -> Dict[int, Dict[str, float]]:
    """Share of each cover class within each radius of a point."""
    name = tile_name(lat, lon)
    tiff = open_file(name)
    if tiff is None:
        return {r: {"water": 1.0} for r in radii}
    info = cog.describe(tiff, LEVEL)
    assert info["comp"] in (8, 32946) and info["pred"] == 1 and info["bits"] == (8,), "unexpected tile encoding"
    step = DEGREES / info["width"]
    west, north = math.floor(lon / DEGREES) * DEGREES, math.floor(lat / DEGREES) * DEGREES + DEGREES
    reach = max(radii)
    dlat, dlon = reach / 111320.0, reach / (111320.0 * math.cos(math.radians(lat)))
    c0, c1 = max(0, int((lon - dlon - west) / step)), min(info["width"] - 1, int((lon + dlon - west) / step))
    r0, r1 = max(0, int((north - lat - dlat) / step)), min(info["height"] - 1, int((north - lat + dlat) / step))
    block = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=np.uint8)
    tw, th = info["tw"], info["th"]
    for ty in range(r0 // th, r1 // th + 1):
        for tx in range(c0 // tw, c1 // tw + 1):
            tile = read_tile(name, tiff, info, tx, ty)
            if tile is None:
                continue
            rows = slice(max(r0, ty * th), min(r1, ty * th + th - 1) + 1)
            cols = slice(max(c0, tx * tw), min(c1, tx * tw + tw - 1) + 1)
            block[rows.start - r0: rows.stop - r0, cols.start - c0: cols.stop - c0] = tile[
                rows.start - ty * th: rows.stop - ty * th, cols.start - tx * tw: cols.stop - tx * tw]
    plat = north - (np.arange(r0, r1 + 1) + 0.5) * step
    plon = west + (np.arange(c0, c1 + 1) + 0.5) * step
    dy = (plat - lat)[:, None] * 111320.0
    dx = (plon - lon)[None, :] * 111320.0 * math.cos(math.radians(lat))
    distance2 = dx * dx + dy * dy
    out: Dict[int, Dict[str, float]] = {}
    for radius in radii:
        values = block[distance2 <= radius * radius]
        values = values[values > 0]   # 0 is no data: sea beyond the mapped coast
        counts = {CLASSES.get(int(k), "other"): int(n) for k, n in zip(*np.unique(values, return_counts=True))}
        total = float(sum(counts.values()))
        out[radius] = {k: v / total for k, v in counts.items()} if total else {"water": 1.0}
    return out


def points() -> List[Tuple[str, str, str, float, float]]:
    """(network, site, location, latitude, longitude) for every trap location we have."""
    out: List[Tuple[str, str, str, float, float]] = []
    with open(HERE / "data" / "neon_plots.csv", newline="") as handle:
        for r in csv.DictReader(handle):
            out.append(("NEON", r["site"], r["plot"], float(r["latitude"]), float(r["longitude"])))
    seen = set()
    for label, pattern in (("Orange", "*Orange_County*"), ("Manatee", "*Manatee_County*"), ("Anastasia BG", "*BG-Anastasia*")):
        for path in sorted((HERE / "cache" / "florida_districts").glob(pattern)):
            with open(path, newline="", encoding="utf8", errors="replace") as handle:
                for r in csv.DictReader(handle):
                    key = (label, r["GPS_lat"], r["GPS_lon"])
                    if key not in seen and r["GPS_lat"] and r["GPS_lon"]:
                        seen.add(key)
                        out.append(("Florida districts", label, f"{r['GPS_lat']},{r['GPS_lon']}",
                                    float(r["GPS_lat"]), float(r["GPS_lon"])))
    chicago = HERE / "cache" / "chicago_wnv_tests.csv"
    if chicago.exists():
        with open(chicago, newline="") as handle:
            for r in csv.DictReader(handle):
                key = ("Chicago", r["trap"])
                if key not in seen and r["latitude"] and r["trap_type"] == "GRAVID":
                    seen.add(key)
                    out.append(("Chicago", "Chicago", r["trap"], float(r["latitude"]), float(r["longitude"])))
    return out


def towns() -> None:
    """Land cover around the town networks' trap sites, carrying on from what is already written."""
    from fetch_vecdyn import trap_sites
    names = [c for c in CLASSES.values()]
    done = set()
    if TOWN_OUT.exists():
        with open(TOWN_OUT, newline="") as handle:
            done = {(r["network"], r["location"]) for r in csv.DictReader(handle)}
    todo = [(network, site) for network, sites in sorted(trap_sites().items()) for site in sorted(sites)
            if (network, site) not in done]
    with open(TOWN_OUT, "a", newline="") as handle:
        writer = csv.writer(handle)
        if not done:
            writer.writerow(["network", "site", "location", "latitude", "longitude", "radius_m"] + names)
        for i, (network, site) in enumerate(todo):
            lat, lon = (float(v) for v in site.split(","))
            for radius, share in shares(lat, lon).items():
                writer.writerow([network, network, site, lat, lon, radius] + [round(share.get(name, 0.0), 4) for name in names])
            handle.flush()
            if (i + 1) % 100 == 0:
                print(f"{i + 1} of {len(todo)} trap sites; {cog.NREQ} requests, {cog.NBYTES // 1024} KB", flush=True)
    print(f"wrote {TOWN_OUT.relative_to(HERE.parent)}: {len(todo)} more trap sites")


def main() -> None:
    if "--towns" in sys.argv:
        return towns()
    names = [c for c in CLASSES.values()]
    rows = []
    todo = points()
    for i, (network, site, location, lat, lon) in enumerate(todo):
        result = shares(lat, lon)
        for radius, share in result.items():
            rows.append([network, site, location, round(lat, 5), round(lon, 5), radius]
                        + [round(share.get(name, 0.0), 4) for name in names])
        if (i + 1) % 100 == 0:
            print(f"{i + 1} of {len(todo)} locations; {cog.NREQ} requests, {cog.NBYTES // 1024} KB", flush=True)
    with open(OUT, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["network", "site", "location", "latitude", "longitude", "radius_m"] + names)
        writer.writerows(rows)
    print(f"wrote {OUT.relative_to(HERE.parent)}: {len(todo)} locations, {cog.NREQ} requests, {cog.NBYTES // 1024} KB")


if __name__ == "__main__":
    sys.exit(main())
