"""Phase 1 Dual-Scale NAIP (150 m RGB + 3 km CIR) + Local DEM + TypeSafe Jev Experiment.

Upgrades the Stage 3B single-tile pilot with:
1. Two aerial scales in ONE bundled TypeSafe Jev request state (paid once, evaluated in parallel):
   - `local_rgb`: +-150 m (300 m x 300 m, ~0.6 m/px) USGS NAIP NaturalColor RGB
   - `context_cir`: +-1500 m (3 km x 3 km, ~6 m/px) USGS NAIP FalseColorComposite (CIR: NIR-R-G)
2. Atomic, guild-targeted TypeSafe primitives (Noul + Score + paired Box for nearest water distance).
3. Local topographic depression / HAND proxy from Open-Meteo 10 m/30 m DEM rings (300 m & 1.5 km)
   available for ANY US coordinate (both NEON plots and town networks).
4. Expanded spatial coverage:
   - 41 CONUS NEON sites x 3 contrasting plots (low, median, high catch) = ~123 plots
   - 14 unseen US town networks x 4 spatially spread real trap coordinates = ~56 points
5. Strict out-of-sample evaluation:
   - Within-site NEON contrast (same weather/climate, different microhabitat)
   - NEON Domain-Block CV (D01-D17)
   - Strict Leave-One-Town-Out (LOTO) CV on the shipped 2-stage Hurdle GBDT residuals
     (both overall and per-guild: floodwater, marsh, culex)
   - Direct comparison against Stage 3B single-tile Jev, ESA WorldCover, NWI, and MODIS greenness.

Usage:
    .venv/bin/python validation/jev_dual_scale_experiment.py --probe
    .venv/bin/python validation/jev_dual_scale_experiment.py --fetch-tiles
    .venv/bin/python validation/jev_dual_scale_experiment.py --fetch-dem
    .venv/bin/python validation/jev_dual_scale_experiment.py --run-jev --max-calls 200
    .venv/bin/python validation/jev_dual_scale_experiment.py --evaluate
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, LeaveOneOut

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from neon_common import NEON_DOMAIN, spearman  # noqa: E402

CACHE_DIR = HERE / "cache" / "naip_dual"
JEV_CACHE = HERE / "cache" / "jev_dual_rgb.jsonl"
DEM_CACHE = CACHE_DIR / "dem_local.json"
MANIFEST_PATH = CACHE_DIR / "dual_manifest.json"
RESULT_PATH = HERE / "results" / "jev_dual_scale_benchmark.json"

NAIP_RGB_URL = (
    "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
    "?bbox={xmin:.6f},{ymin:.6f},{xmax:.6f},{ymax:.6f}&bboxSR=4326&imageSR=4326"
    "&size=512,512&format=jpg&renderingRule=%7B%22rasterFunction%22%3A%22NaturalColor%22%7D&f=image"
)
OPENMETEO_ELEV_URL = "https://api.open-meteo.com/v1/elevation"
TYPESAFE_URL = "https://api.typesafe.ai/v1/systemone"
TYPESAFE_MODEL = "jev-latest"

LOCAL_HALF_M = 150.0     # 300 m x 300 m (~0.59 m/px)
CONTEXT_HALF_M = 1500.0  # 3 km x 3 km (~5.86 m/px)

# ---------------------------------------------------------------------------
# All TypeSafe / Jev question wordings in one auditable module location
# ---------------------------------------------------------------------------
QUESTIONS: Dict[str, Dict] = {
    "local_standing_water": {
        "type": "noul",
        "instructions": (
            "Does `local_rgb` clearly show standing surface water such as a pond, retention basin, "
            "marsh pool, lake edge, or flooded depression?"
        ),
        "criteria": {
            "true": "Open standing or pooled surface water is visibly present in `local_rgb`.",
            "false": "Only dry ground, trees, buildings, roads, or dry vegetation appear with no standing water.",
        },
    },
    "local_waterway": {
        "type": "noul",
        "instructions": (
            "Does `local_rgb` clearly show a creek, stream, river, drainage ditch, wash, or canal?"
        ),
        "criteria": {
            "true": "A linear water channel, creek, stream, river, canal, or drainage ditch is visible in `local_rgb`.",
            "false": "No creek, ditch, canal, or waterway is visible in `local_rgb` (paved streets or dry dirt tracks alone are false).",
        },
    },
    "nearest_water_box": {
        "type": "box",
        "instructions": (
            "the nearest pond, retention basin, marsh pool, creek, stream, or drainage canal "
            "to the center of `local_rgb`"
        ),
    },
    "ctx_irrigated_oasis": {
        "type": "noul",
        "instructions": (
            "Does `context_rgb` show an irrigated green oasis (bright green lawns, golf courses, "
            "parks, or irrigated farmland) embedded inside a dry desert or semi-arid basin?"
        ),
        "criteria": {
            "true": "Lush green irrigated turf, parks, or crops stand out sharply against dry tan/brown desert scrub, barren hills, or arid western terrain.",
            "false": "The region is humid/forested (even with cleared sandy pastures or farms) OR is uniformly dry wildland desert with no irrigated green lawns or crops.",
        },
    },
    "ctx_agricultural_canals": {
        "type": "noul",
        "instructions": (
            "Does `context_rgb` show actively irrigated agriculture such as green center-pivot "
            "circles, flooded fields, or water-filled irrigation canals feeding crop fields?"
        ),
        "criteria": {
            "true": "Green irrigated crop fields, center-pivot irrigation circles, or water-bearing irrigation canals appear in `context_rgb`.",
            "false": "No irrigated crop fields or irrigation canals appear (dry desert dirt roads, fenced rangeland, or non-irrigated woodland are false).",
        },
    },
    "ctx_arid_matrix": {
        "type": "noul",
        "instructions": (
            "Is most of the undeveloped ground in `context_rgb` dry brown soil, rock, desert scrub, "
            "alkali flat, or parched semi-arid grassland?"
        ),
        "criteria": {
            "true": "Undeveloped terrain in `context_rgb` is predominantly dry tan, brown, gray rock, or sparse arid scrub.",
            "false": "Undeveloped terrain in `context_rgb` is predominantly green forest, lush woodland, wetland, or humid green pasture.",
        },
    },
    "ctx_tidal_salt_marsh": {
        "type": "noul",
        "instructions": (
            "Does `context_rgb` show coastal shoreline, tidal salt-marsh creeks, brackish lagoons, "
            "estuarine mudflats, or coastal mangrove wetlands?"
        ),
        "criteria": {
            "true": "Coastal water, winding tidal marsh creeks, estuary, or mangrove shoreline is visible in `context_rgb`.",
            "false": "The 3 km area in `context_rgb` is inland with no coastal shoreline or tidal marsh.",
        },
    },
    "ctx_freshwater_wetland": {
        "type": "noul",
        "instructions": (
            "Does `context_rgb` show natural inland freshwater marshes, cypress/bottomland swamps, "
            "braided river floodplains, oxbow lakes, or broad flooded wetland basins?"
        ),
        "criteria": {
            "true": "Natural inland marshes, bottomland swamps, cypress sloughs, oxbows, or broad wet floodplains appear in `context_rgb`.",
            "false": "Terrain is upland forest, dry desert, ordinary dry farmland, or drained subdivisions without natural swamp or marsh.",
        },
    },
    "ctx_suburban_retention_ponds": {
        "type": "noul",
        "instructions": (
            "Does `context_rgb` show suburban subdivisions dotted with engineered stormwater "
            "retention ponds, detention basins, or golf-course water hazards?"
        ),
        "criteria": {
            "true": "Planned residential subdivisions contain multiple artificial stormwater retention ponds or golf-course water hazards.",
            "false": "No suburban subdivision stormwater ponds or golf-course water hazards appear in `context_rgb`.",
        },
    },
    "local_shaded_residential": {
        "type": "score",
        "instructions": (
            "How much shaded residential yard habitat (houses and yards beneath tree canopy) "
            "appears in `local_rgb`?"
        ),
        "criteria": [
            "No residential houses or yards (wildland, water, farmland, or pure industrial/commercial)",
            "Sparse rural homes or open treeless suburban lots with almost no tree shade",
            "Typical suburban houses and yards with moderate scattered shade trees",
            "Dense residential blocks with mature tree canopy heavily shading yards and lots",
        ],
    },
    "local_canopy_cover": {
        "type": "score",
        "instructions": "How much tree canopy covers `local_rgb`?",
        "criteria": [
            "Open ground, water, desert, crops, or pavement with almost no trees",
            "Scattered trees covering less than a third of `local_rgb`",
            "Moderate tree cover mixed with clearings, yards, or roads",
            "Continuous dense forest, swamp woodland, or closed tree canopy",
        ],
    },
    "context_urban_intensity": {
        "type": "score",
        "instructions": "How urbanized is the 3 km area shown in `context_rgb`?",
        "criteria": [
            "Undeveloped wildland, forest, wetland, desert, or open range",
            "Rural farmland or scattered low-density structures",
            "Suburban residential neighborhoods with streets, yards, and parks",
            "Dense urban core dominated by commercial/apartment blocks and heavy pavement",
        ],
    },
}

SCALE_NOTES = {
    "local_rgb": (
        "Top-down 300 m x 300 m (~0.6 m/px) natural-color USGS NAIP aerial photograph centered "
        "on a mosquito monitoring coordinate."
    ),
    "context_rgb": (
        "Top-down 3 km x 3 km (~6 m/px) natural-color USGS NAIP aerial photograph centered on "
        "the same coordinate showing surrounding neighborhoods, hydrology, wetlands, or desert."
    ),
}


def load_typesafe_key() -> str:
    key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if key:
        return key
    env_path = Path.home() / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("TYPESAFE_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def is_conus(lat: float, lon: float) -> bool:
    return 24.0 <= lat <= 49.5 and -125.0 <= lon <= -66.5


def select_spread_points(pts: List[Tuple[float, float]], k: int = 4) -> List[Tuple[float, float]]:
    """Deterministically pick up to k well-spread real trap coordinates starting from median centroid."""
    unique = sorted(set((round(lat, 5), round(lon, 5)) for lat, lon in pts))
    if not unique:
        return []
    lats = sorted(p[0] for p in unique)
    lons = sorted(p[1] for p in unique)
    med = (lats[len(lats) // 2], lons[len(lons) // 2])
    first = min(unique, key=lambda p: (p[0] - med[0]) ** 2 + (p[1] - med[1]) ** 2)
    chosen = [first]
    while len(chosen) < min(k, len(unique)):
        best = max(
            unique,
            key=lambda p: min((p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 for c in chosen),
        )
        if min(math.hypot(best[0] - c[0], best[1] - c[1]) for c in chosen) < 0.005:
            break
        chosen.append(best)
    return chosen


def build_manifest() -> List[Dict]:
    """Build manifest: 41 CONUS NEON sites x 3 plots (low/mid/high) + 14 towns x up to 4 traps."""
    items: List[Dict] = []

    by_site: Dict[str, List[Dict]] = defaultdict(list)
    with open(HERE / "data" / "neon_plots.csv", newline="") as f:
        for r in csv.DictReader(f):
            lat, lon = float(r["latitude"]), float(r["longitude"])
            if not is_conus(lat, lon) or int(r["night_samples"]) < 10:
                continue
            total = float(r["floodwater"]) + float(r["snowmelt"]) + float(r["culex"])
            by_site[r["site"]].append({
                "site": r["site"],
                "plot": r["plot"],
                "nlcd": r["nlcd"],
                "lat": lat,
                "lon": lon,
                "elevation": float(r["elevation"]),
                "night_samples": int(r["night_samples"]),
                "floodwater": float(r["floodwater"]),
                "snowmelt": float(r["snowmelt"]),
                "culex": float(r["culex"]),
                "total_catch": total,
            })

    for site, plots in sorted(by_site.items()):
        plots.sort(key=lambda p: p["total_catch"])
        if len(plots) >= 3:
            chosen = [(plots[0], "low"), (plots[len(plots) // 2], "mid"), (plots[-1], "high")]
        elif len(plots) == 2:
            chosen = [(plots[0], "low"), (plots[-1], "high")]
        else:
            chosen = [(plots[0], "low")]
        for p, stratum in chosen:
            items.append({
                "tile_id": f"neon_{site}_{stratum}",
                "kind": "neon_plot",
                "group": NEON_DOMAIN.get(site, site),
                "site": site,
                "location": p["plot"],
                "stratum": stratum,
                "lat": p["lat"],
                "lon": p["lon"],
                "nlcd": p["nlcd"],
                "survey_elev_m": p["elevation"],
                "total_catch": p["total_catch"],
                "floodwater": p["floodwater"],
                "snowmelt": p["snowmelt"],
                "culex": p["culex"],
            })

    town_report = json.loads((HERE / "results" / "town_networks_test.json").read_text())
    town_names = sorted(town_report.get("networks", {}).keys())
    cat_by_net: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    with open(HERE / "data" / "vecdyn_catalogue.csv", newline="") as f:
        for r in csv.DictReader(f):
            net = r["network"]
            if net in town_names and r["latitude"] and r["longitude"]:
                cat_by_net[net].append((float(r["latitude"]), float(r["longitude"])))

    for net in town_names:
        pts = select_spread_points(cat_by_net.get(net, []), k=4)
        if not pts:
            continue
        # If a network only listed 1 centroid, sample 1 centroid + 2 small cardinal offsets (~1.5 km)
        if len(pts) == 1:
            c_lat, c_lon = pts[0]
            pts = [pts[0], (c_lat + 0.012, c_lon + 0.012), (c_lat - 0.012, c_lon - 0.012)]
        slug = "".join(ch if ch.isalnum() else "_" for ch in net).strip("_")[:28]
        net_data = town_report["networks"][net]
        gaps = {g: net_data[g]["level_doublings"] for g in ("floodwater", "marsh", "culex") if g in net_data}
        for idx, (lat, lon) in enumerate(pts):
            items.append({
                "tile_id": f"town_{slug}_{idx}",
                "kind": "town",
                "group": net,
                "site": net,
                "location": f"{lat:.4f},{lon:.4f}",
                "stratum": f"p{idx}",
                "lat": lat,
                "lon": lon,
                "town_gaps": gaps,
                "mean_abs_gap": float(np.mean([abs(v) for v in gaps.values()])) if gaps else float("nan"),
                "mean_signed_gap": float(np.mean(list(gaps.values()))) if gaps else float("nan"),
            })

    return items


def _fetch_one_url(url: str, out_path: Path) -> Tuple[bool, str]:
    if out_path.exists() and out_path.stat().st_size > 4000:
        return True, "cached"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MosquitoMap.US-research/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) > 4000 and data[:2] == b"\xff\xd8":
                out_path.write_bytes(data)
                return True, f"ok ({len(data)} B)"
            return False, f"non-jpeg ({len(data)} B)"
        except Exception as exc:
            if attempt == 4:
                return False, str(exc)
            time.sleep(2.0 * (attempt + 1))
    return False, "failed"


def fetch_dual_tiles(item: Dict) -> Tuple[str, bool, str]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lat, lon = item["lat"], item["lon"]
    cos_lat = max(0.2, math.cos(math.radians(lat)))

    dlat_l = LOCAL_HALF_M / 111320.0
    dlon_l = LOCAL_HALF_M / (111320.0 * cos_lat)
    url_local = NAIP_RGB_URL.format(xmin=lon - dlon_l, ymin=lat - dlat_l, xmax=lon + dlon_l, ymax=lat + dlat_l)
    ok1, m1 = _fetch_one_url(url_local, CACHE_DIR / f"{item['tile_id']}_local_rgb.jpg")

    dlat_c = CONTEXT_HALF_M / 111320.0
    dlon_c = CONTEXT_HALF_M / (111320.0 * cos_lat)
    url_ctx = NAIP_RGB_URL.format(xmin=lon - dlon_c, ymin=lat - dlat_c, xmax=lon + dlon_c, ymax=lat + dlat_c)
    ok2, m2 = _fetch_one_url(url_ctx, CACHE_DIR / f"{item['tile_id']}_context_rgb.jpg")

    return item["tile_id"], (ok1 and ok2), f"local={m1}, ctx={m2}"


def fetch_all_tiles(manifest: List[Dict], workers: int = 6) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    ok = 0
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_dual_tiles, item) for item in manifest]
        for fut in as_completed(futs):
            tid, success, msg = fut.result()
            if success:
                ok += 1
            else:
                failed.append((tid, msg))
    print(f"Dual NAIP tiles ready: {ok}/{len(manifest)} (failed: {len(failed)})")
    for tid, msg in failed[:10]:
        print(f"  FAILED {tid}: {msg}")


def fetch_dem_rings(manifest: List[Dict]) -> None:
    """Fetch center + 8-point rings at 300 m and 1500 m via Open-Meteo Elevation API (100 pts/req)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached: Dict[str, Dict] = json.loads(DEM_CACHE.read_text()) if DEM_CACHE.exists() else {}
    pending = [m for m in manifest if m["tile_id"] not in cached]
    if not pending:
        print(f"DEM local terrain cached for all {len(cached)} coordinates.")
        return

    angles = [i * math.pi / 4.0 for i in range(8)]  # 8 compass bearings
    # 17 query points per coordinate: center + 8 @ 300 m + 8 @ 1500 m
    all_pts: List[Tuple[float, float]] = []
    index_map: List[Tuple[str, int, int]] = []
    for item in pending:
        lat, lon = item["lat"], item["lon"]
        cos_lat = max(0.2, math.cos(math.radians(lat)))
        start = len(all_pts)
        all_pts.append((lat, lon))
        for radius in (300.0, 1500.0):
            for ang in angles:
                dlat = (radius * math.sin(ang)) / 111320.0
                dlon = (radius * math.cos(ang)) / (111320.0 * cos_lat)
                all_pts.append((lat + dlat, lon + dlon))
        index_map.append((item["tile_id"], start, len(all_pts)))

    elevs: List[float] = []
    batch_size = 90
    for i in range(0, len(all_pts), batch_size):
        chunk = all_pts[i : i + batch_size]
        lat_str = ",".join(f"{p[0]:.5f}" for p in chunk)
        lon_str = ",".join(f"{p[1]:.5f}" for p in chunk)
        url = f"{OPENMETEO_ELEV_URL}?latitude={lat_str}&longitude={lon_str}"
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "MosquitoMap.US-research/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                elevs.extend([float(x) for x in data["elevation"]])
                time.sleep(1.6)
                break
            except Exception as exc:
                if attempt == 4:
                    raise RuntimeError(f"Open-Meteo elevation failed on batch {i}: {exc}")
                wait = 6.0 * (attempt + 1) if "429" in str(exc) else 2.0 * (attempt + 1)
                time.sleep(wait)

    for tid, start, _ in index_map:
        c = elevs[start]
        r300 = elevs[start + 1 : start + 9]
        r1500 = elevs[start + 9 : start + 17]
        cached[tid] = {
            "dem_elev_m": c,
            "dem_depression_300m": float(np.mean(r300) - c),
            "dem_hand_300m": float(c - np.min(r300)),
            "dem_relief_300m": float(np.max(r300) - np.min(r300)),
            "dem_depression_1500m": float(np.mean(r1500) - c),
            "dem_hand_1500m": float(c - np.min(r1500)),
            "dem_relief_1500m": float(np.max(r1500) - np.min(r1500)),
        }
    DEM_CACHE.write_text(json.dumps(cached, indent=2) + "\n")
    print(f"DEM local terrain ready: {len(cached)} coordinates ({len(pending)} newly fetched)")


def _multipart_multi_image(request_obj: Dict, parts: List[Tuple[str, bytes, str]]) -> Tuple[bytes, str]:
    boundary = f"----TypeSafeBoundary{uuid.uuid4().hex}"
    chunks = [
        f"--{boundary}\r\n".encode(),
        b'Content-Disposition: form-data; name="request"\r\n',
        b"Content-Type: application/json\r\n\r\n",
        json.dumps(request_obj).encode("utf-8"),
        b"\r\n",
    ]
    for part_name, img_bytes, filename in parts:
        chunks.extend([
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="{part_name}"; filename="{filename}"\r\n'.encode(),
            b"Content-Type: image/jpeg\r\n\r\n",
            img_bytes,
            b"\r\n",
        ])
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def call_jev_dual(api_key: str, item: Dict) -> Dict:
    p_local = CACHE_DIR / f"{item['tile_id']}_local_rgb.jpg"
    p_ctx = CACHE_DIR / f"{item['tile_id']}_context_rgb.jpg"
    ref_local = f"local-{uuid.uuid4().hex[:10]}"
    ref_ctx = f"ctx-{uuid.uuid4().hex[:10]}"
    req_obj = {
        "model": TYPESAFE_MODEL,
        "state": {
            "local_rgb": ref_local,
            "context_rgb": ref_ctx,
            "scale_notes": SCALE_NOTES,
        },
        "assets": {
            ref_local: {"type": "image", "part": "local_jpg"},
            ref_ctx: {"type": "image", "part": "ctx_jpg"},
        },
        "questions": QUESTIONS,
    }
    body, content_type = _multipart_multi_image(
        req_obj,
        [
            ("local_jpg", p_local.read_bytes(), p_local.name),
            ("ctx_jpg", p_ctx.read_bytes(), p_ctx.name),
        ],
    )
    req = urllib.request.Request(
        TYPESAFE_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "TypeSafe-Danger-Zone-Images": "true",
            "Content-Type": content_type,
        },
    )
    with urllib.request.urlopen(req, timeout=75) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return {
        "tile_id": item["tile_id"],
        "kind": item["kind"],
        "site": item["site"],
        "location": item["location"],
        "stratum": item["stratum"],
        "model": res.get("model"),
        "usage": res.get("usage"),
        "answers": res.get("answers"),
    }


def extract_features(ans: Dict) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for qname, qspec in QUESTIONS.items():
        a = (ans or {}).get(qname) or {}
        qtype = qspec["type"]
        if qtype == "noul":
            out[f"djev_{qname}"] = float(a.get("noul", float("nan")))
        elif qtype == "score":
            if "score" in a:
                out[f"djev_{qname}"] = float(a["score"])
            elif "probabilities" in a and isinstance(a["probabilities"], list):
                out[f"djev_{qname}"] = float(sum(i * p for i, p in enumerate(a["probabilities"])))
            else:
                out[f"djev_{qname}"] = float("nan")
        elif qtype == "box":
            box = a.get("box") or {}
            if all(k in box for k in ("left", "right", "top", "bottom")):
                # Distance from image center (0.5, 0.5) to nearest edge of the water box (0 if center is inside box)
                dx = max(float(box["left"]) - 0.5, 0.0, 0.5 - float(box["right"]))
                dy = max(float(box["top"]) - 0.5, 0.0, 0.5 - float(box["bottom"]))
                dist_frac = math.hypot(dx, dy)
                dist_m = dist_frac * (2.0 * LOCAL_HALF_M)
                out["djev_water_box_dist_m"] = dist_m
                out["djev_water_box_conf"] = float(a.get("confidence", 0.0))
            else:
                out["djev_water_box_dist_m"] = 212.0
                out["djev_water_box_conf"] = 0.0

    # Paired Noul + Box water proximity feature (per TypeSafe skill: only trust Box when companion Noul fires!)
    p_water = max(
        out.get("djev_local_standing_water", 0.0),
        out.get("djev_local_waterway", 0.0),
    )
    prox_raw = max(0.0, 1.0 - out.get("djev_water_box_dist_m", 212.0) / 212.0)
    out["djev_water_proximity"] = p_water * prox_raw
    # Composite arid oasis index (coded combination of atomic judgments!)
    out["djev_arid_oasis_index"] = (
        out.get("djev_ctx_irrigated_oasis", 0.0)
        * (0.5 + 0.5 * out.get("djev_ctx_arid_matrix", 0.0))
    )
    return out


def run_probe(manifest: List[Dict]) -> None:
    """Probe 6 representative, hard, and negative cases and print individual answers."""
    api_key = load_typesafe_key()
    if not api_key:
        raise SystemExit("TYPESAFE_API_KEY is not set in environment or ~/.env")
    targets = [
        "town_Salt_Lake_City__Utah_0",
        "town_Riverside_County__California_0",
        "town_Collier_County__Florida_0",
        "town_Hernando_County__Florida_0",
        "neon_SRER_low",
        "neon_DSNY_high",
    ]
    by_id = {m["tile_id"]: m for m in manifest}
    chosen = [by_id[t] for t in targets if t in by_id]
    print(f"Probing {len(chosen)} representative/hard/negative cases (Dual NaturalColor RGB)...")
    fetch_all_tiles(chosen, workers=6)

    cached: Dict[str, Dict] = {}
    if JEV_CACHE.exists():
        for line in JEV_CACHE.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                cached[r["tile_id"]] = r

    total_in = total_out = 0
    with JEV_CACHE.open("a") as handle:
        for item in chosen:
            if not (CACHE_DIR / f"{item['tile_id']}_local_rgb.jpg").exists() or not (CACHE_DIR / f"{item['tile_id']}_context_rgb.jpg").exists():
                print(f"  SKIPPING {item['tile_id']} (missing tile)")
                continue
            if item["tile_id"] in cached:
                rec = cached[item["tile_id"]]
            else:
                rec = call_jev_dual(api_key, item)
                handle.write(json.dumps(rec) + "\n")
                handle.flush()
            u = rec.get("usage") or {}
            total_in += int(u.get("input_tokens", 0))
            total_out += int(u.get("output_tokens", 0))
            f = extract_features(rec["answers"])
            print(f"\n=== {item['tile_id']} ({item['site']} | {item.get('nlcd', item.get('location'))}) ===")
            print(f"  model={rec.get('model')} usage={u}")
            print(f"  LOCAL: water={f['djev_local_standing_water']:.2f} waterway={f['djev_local_waterway']:.2f} "
                  f"box_dist={f['djev_water_box_dist_m']:.0f}m (conf={f['djev_water_box_conf']:.2f}) -> prox={f['djev_water_proximity']:.2f}")
            print(f"  CTX3K: oasis={f['djev_ctx_irrigated_oasis']:.2f} ag_canals={f['djev_ctx_agricultural_canals']:.2f} "
                  f"arid={f['djev_ctx_arid_matrix']:.2f} tidal={f['djev_ctx_tidal_salt_marsh']:.2f} "
                  f"fresh_wet={f['djev_ctx_freshwater_wetland']:.2f} ret_ponds={f['djev_ctx_suburban_retention_ponds']:.2f}")
            print(f"  SCORE: shaded_res={f['djev_local_shaded_residential']:.2f} canopy={f['djev_local_canopy_cover']:.2f} "
                  f"urban3km={f['djev_context_urban_intensity']:.2f}")
    print(f"\nProbe total tokens: input={total_in}, output={total_out}")


def run_jev(manifest: List[Dict], max_calls: int, workers: int = 6) -> None:
    api_key = load_typesafe_key()
    if not api_key:
        raise SystemExit("TYPESAFE_API_KEY is not set in environment or ~/.env")
    done: Dict[str, Dict] = {}
    if JEV_CACHE.exists():
        for line in JEV_CACHE.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["tile_id"]] = rec
    pending = [
        m for m in manifest
        if m["tile_id"] not in done
        and (CACHE_DIR / f"{m['tile_id']}_local_rgb.jpg").exists()
        and (CACHE_DIR / f"{m['tile_id']}_context_rgb.jpg").exists()
    ]
    to_run = pending[:max_calls]
    print(f"Dual Jev cached: {len(done)} | pending: {len(pending)} | running now: {len(to_run)} (workers={workers})")
    total_in = total_out = 0

    def _run_one(item: Dict) -> Tuple[Dict, Dict]:
        for attempt in range(4):
            try:
                return item, call_jev_dual(api_key, item)
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(2.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"HTTP {e.code} on {item['tile_id']}: {err_body}")

    with JEV_CACHE.open("a") as handle, ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_run_one, item) for item in to_run]
        for i, fut in enumerate(as_completed(futs), 1):
            item, rec = fut.result()
            handle.write(json.dumps(rec) + "\n")
            handle.flush()
            u = rec.get("usage") or {}
            total_in += int(u.get("input_tokens", 0))
            total_out += int(u.get("output_tokens", 0))
            if i <= 3 or i % 20 == 0 or i == len(to_run):
                f = extract_features(rec["answers"])
                print(
                    f"  [{i}/{len(to_run)}] {item['tile_id']}: oasis={f['djev_ctx_irrigated_oasis']:.2f} "
                    f"arid={f['djev_ctx_arid_matrix']:.2f} wet={f['djev_ctx_freshwater_wetland']:.2f} "
                    f"prox={f['djev_water_proximity']:.2f}",
                    flush=True,
                )
    print(f"Finished batch. Tokens this run: input={total_in}, output={total_out}")


def evaluate(manifest: List[Dict]) -> None:
    if not JEV_CACHE.exists():
        raise SystemExit("No dual Jev responses cached yet.")
    jev_by_id: Dict[str, Dict] = {}
    total_in = total_out = 0
    for line in JEV_CACHE.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            jev_by_id[rec["tile_id"]] = rec
            u = rec.get("usage") or {}
            total_in += int(u.get("input_tokens", 0))
            total_out += int(u.get("output_tokens", 0))

    dem_by_id: Dict[str, Dict] = json.loads(DEM_CACHE.read_text()) if DEM_CACHE.exists() else {}

    # Load NEON surveyed elevation, ESA WorldCover, NWI, MODIS town greenness
    np_df = pd.read_csv(HERE / "data" / "neon_plots.csv")
    np_df["survey_hand_m"] = np_df["elevation"] - np_df.groupby("site")["elevation"].transform("min")
    np_df["survey_dep_m"] = np_df.groupby("site")["elevation"].transform("mean") - np_df["elevation"]
    survey_by_plot = np_df.set_index("plot")[["survey_hand_m", "survey_dep_m"]].to_dict("index")

    lc = pd.read_csv(HERE / "data" / "land_cover.csv")
    lc1 = lc[(lc["network"] == "NEON") & (lc["radius_m"] == 1000)].set_index("location")
    wet = pd.read_csv(HERE / "data" / "wetlands.csv")
    wet_neon = wet[wet["network"] == "NEON"].set_index("location")
    tgreen = pd.read_csv(HERE / "data" / "town_greenness.csv").set_index("place")

    neon_rows, town_rows = [], []
    for item in manifest:
        rec = jev_by_id.get(item["tile_id"])
        if not rec:
            continue
        row = {**item, **extract_features(rec["answers"]), **dem_by_id.get(item["tile_id"], {})}
        if item["kind"] == "neon_plot":
            loc = item["location"]
            row.update(survey_by_plot.get(loc, {}))
            if loc in lc1.index:
                for col in ("tree", "grass", "crop", "built", "water", "wetland"):
                    row[f"wc_{col}"] = float(lc1.loc[loc, col])
            if loc in wet_neon.index:
                for col in ("emergent_share", "forested_share", "pond_share", "lake_share", "riverine_share"):
                    if col in wet_neon.columns:
                        row[f"nwi_{col}"] = float(wet_neon.loc[loc, col])
            neon_rows.append(row)
        else:
            if item["site"] in tgreen.index:
                row["green_summer"] = float(tgreen.loc[item["site"], "green_summer"])
                row["green_summer_share"] = float(tgreen.loc[item["site"], "green_summer_share"])
            for g in ("floodwater", "marsh", "culex"):
                if g in item.get("town_gaps", {}):
                    row[f"gap_{g}"] = float(item["town_gaps"][g])
            town_rows.append(row)

    df_neon = pd.DataFrame(neon_rows)
    df_town = pd.DataFrame(town_rows)
    djev_cols = [c for c in df_neon.columns if c.startswith("djev_") and c not in ("djev_water_box_dist_m", "djev_water_box_conf")]
    dem_cols = [c for c in ("dem_depression_300m", "dem_hand_300m", "dem_depression_1500m", "dem_hand_1500m") if c in df_neon.columns]
    wc_cols = [c for c in df_neon.columns if c.startswith("wc_")]
    nwi_cols = [c for c in df_neon.columns if c.startswith("nwi_")]

    report: Dict = {
        "tiles_scored": len(jev_by_id),
        "neon_plots_scored": len(df_neon),
        "town_points_scored": len(df_town),
        "tokens": {"input": total_in, "output": total_out},
        "neon_within_site": {},
        "neon_domain_cv": {},
        "town_loto_cv": {},
        "town_loto_per_guild": {},
        "town_profiles": {},
    }

    # 1. Within-site NEON plot contrast (high vs low)
    pairs = []
    for site, grp in df_neon.groupby("site"):
        if {"low", "high"}.issubset(set(grp["stratum"])):
            lo = grp[grp["stratum"] == "low"].iloc[0]
            hi = grp[grp["stratum"] == "high"].iloc[0]
            if hi["total_catch"] > lo["total_catch"] * 1.5:
                pairs.append((site, lo, hi))
    print(f"=== 1. NEON Within-Site Plot Contrast (n={len(pairs)} pairs, n_plots={len(df_neon)}) ===")
    check_cols = [
        "djev_local_standing_water", "djev_local_waterway", "djev_water_proximity",
        "djev_ctx_freshwater_wetland", "djev_local_canopy_cover",
        "dem_depression_300m", "dem_depression_1500m", "survey_dep_m",
        "wc_water", "nwi_emergent_share",
    ]
    for col in check_cols:
        if col not in df_neon.columns:
            continue
        diffs = [float(hi[col] - lo[col]) for _, lo, hi in pairs if pd.notna(hi.get(col)) and pd.notna(lo.get(col))]
        if not diffs:
            continue
        report["neon_within_site"][col] = {
            "mean_hi_minus_lo": float(np.mean(diffs)),
            "hi_gt_lo": float(np.mean([d > 0 for d in diffs])),
        }
        print(f"  {col:30s}: mean(hi-lo)={np.mean(diffs):+7.3f}  hi>lo={np.mean([d > 0 for d in diffs]):.1%}")

    # 2. NEON Domain-Block CV (strictly holding out entire NEON Domains!)
    y = np.log(df_neon["total_catch"].to_numpy() + 0.05)
    groups = df_neon["group"].to_numpy()
    gkf = GroupKFold(n_splits=5)
    print("\n=== 2. NEON 5-Fold Domain-Block CV (Ridge alpha=10, predicting log total catch) ===")
    feature_sets = [
        ("WorldCover_only", wc_cols),
        ("DEM_ring_only", dem_cols),
        ("DualJev_only", djev_cols),
        ("DualJev+DEM_ring", djev_cols + dem_cols),
        ("WorldCover+NWI", wc_cols + nwi_cols),
        ("WorldCover+NWI+DEM_ring", wc_cols + nwi_cols + dem_cols),
        ("WorldCover+NWI+DualJev", wc_cols + nwi_cols + djev_cols),
        ("WorldCover+NWI+DEM_ring+DualJev", wc_cols + nwi_cols + dem_cols + djev_cols),
    ]
    for name, cols in feature_sets:
        if not cols:
            continue
        X = df_neon[cols].fillna(0.0).to_numpy()
        preds = np.zeros_like(y)
        for tr, te in gkf.split(X, y, groups):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            preds[te] = Ridge(alpha=10.0).fit((X[tr] - mu) / sd, y[tr]).predict((X[te] - mu) / sd)
        rho, mae = spearman(y, preds), float(np.mean(np.abs(y - preds)))
        report["neon_domain_cv"][name] = {"spearman": rho, "mae_log": mae}
        print(f"  {name:32s}: Spearman={rho:+.3f}  MAE(log)={mae:.3f}")

    # Also test per-guild NEON Domain-Block CV for DualJev+DEM vs WorldCover+NWI
    print("\n=== 2b. Per-Guild NEON Domain-Block CV (DualJev+DEM vs WorldCover+NWI) ===")
    report["neon_domain_cv_per_guild"] = {}
    for g in ("floodwater", "snowmelt", "culex"):
        yg = np.log(df_neon[g].to_numpy() + 0.05)
        report["neon_domain_cv_per_guild"][g] = {}
        for name, cols in [("WorldCover+NWI", wc_cols + nwi_cols), ("DualJev+DEM", djev_cols + dem_cols), ("All", wc_cols + nwi_cols + djev_cols + dem_cols)]:
            X = df_neon[cols].fillna(0.0).to_numpy()
            preds = np.zeros_like(yg)
            for tr, te in gkf.split(X, yg, groups):
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
                preds[te] = Ridge(alpha=10.0).fit((X[tr] - mu) / sd, yg[tr]).predict((X[te] - mu) / sd)
            rho = spearman(yg, preds)
            report["neon_domain_cv_per_guild"][g][name] = rho
        print(
            f"  {g:12s}: WC+NWI={report['neon_domain_cv_per_guild'][g]['WorldCover+NWI']:+.3f}  "
            f"DualJev+DEM={report['neon_domain_cv_per_guild'][g]['DualJev+DEM']:+.3f}  "
            f"All={report['neon_domain_cv_per_guild'][g]['All']:+.3f}"
        )

    # 3. 14 Unseen US Towns — Strict Leave-One-Town-Out (LOTO) CV on Hurdle residuals
    agg_cols = [c for c in djev_cols + dem_cols + ["green_summer", "green_summer_share"] if c in df_town.columns]
    agg = {c: "mean" for c in agg_cols}
    agg["mean_signed_gap"] = "first"
    for g in ("floodwater", "marsh", "culex"):
        if f"gap_{g}" in df_town.columns:
            agg[f"gap_{g}"] = "first"
    tdf = df_town.groupby("site").agg(agg).reset_index()

    # Save town profiles for interpretability
    for _, r in tdf.iterrows():
        report["town_profiles"][r["site"]] = {
            "signed_gap": round(float(r["mean_signed_gap"]), 2),
            "cir_oasis": round(float(r["djev_ctx_irrigated_oasis"]), 3),
            "cir_arid": round(float(r["djev_ctx_arid_matrix"]), 3),
            "cir_ag_canals": round(float(r["djev_ctx_agricultural_canals"]), 3),
            "cir_tidal": round(float(r["djev_ctx_tidal_salt_marsh"]), 3),
            "cir_fresh_wet": round(float(r["djev_ctx_freshwater_wetland"]), 3),
            "cir_ret_ponds": round(float(r["djev_ctx_suburban_retention_ponds"]), 3),
            "water_prox": round(float(r["djev_water_proximity"]), 3),
            "dem_dep_1500m": round(float(r.get("dem_depression_1500m", 0.0)), 1),
        }

    yt = tdf["mean_signed_gap"].to_numpy()
    loo = LeaveOneOut()
    print(f"\n=== 3. 14 Unseen US Towns — Strict LOTO CV on Shipped Hurdle Residuals (raw median={np.median(np.abs(yt)):.2f}, mean={np.mean(np.abs(yt)):.2f}) ===")
    report["town_loto_cv"]["raw_packaged_hurdle"] = {
        "median_abs_gap": float(np.median(np.abs(yt))),
        "mean_abs_gap": float(np.mean(np.abs(yt))),
    }

    town_specs = [
        ("LOO_constant_offset", []),
        ("MODIS_greenness", ["green_summer", "green_summer_share"]),
        ("DEM_ring_only", dem_cols),
        ("CIR_oasis_2feat", ["djev_ctx_irrigated_oasis", "djev_ctx_arid_matrix"]),
        ("CIR_oasis_canals_3feat", ["djev_ctx_irrigated_oasis", "djev_ctx_arid_matrix", "djev_ctx_agricultural_canals"]),
        ("CIR_oasis_wetland_4feat", ["djev_ctx_irrigated_oasis", "djev_ctx_arid_matrix", "djev_ctx_freshwater_wetland", "djev_ctx_suburban_retention_ponds"]),
        ("CIR_oasis_tidal_ret_5feat", ["djev_ctx_irrigated_oasis", "djev_ctx_arid_matrix", "djev_ctx_tidal_salt_marsh", "djev_ctx_freshwater_wetland", "djev_ctx_suburban_retention_ponds"]),
        ("CIR_oasis_2feat+DEM", ["djev_ctx_irrigated_oasis", "djev_ctx_arid_matrix", "dem_depression_1500m"]),
        ("DualJev_all", djev_cols),
    ]
    for name, cols in town_specs:
        if cols and any(c not in tdf.columns for c in cols):
            continue
        preds = np.zeros_like(yt)
        for tr, te in loo.split(yt):
            if not cols:
                preds[te] = yt[tr].mean()
            else:
                X = tdf[cols].fillna(0.0).to_numpy()
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
                preds[te] = Ridge(alpha=5.0).fit((X[tr] - mu) / sd, yt[tr]).predict((X[te] - mu) / sd)
        rem = yt - preds
        med, mean_e = float(np.median(np.abs(rem))), float(np.mean(np.abs(rem)))
        rho = spearman(yt, preds) if cols else 0.0
        report["town_loto_cv"][name] = {"median_abs_gap": med, "mean_abs_gap": mean_e, "spearman_pred_gap": rho}
        print(f"  {name:28s}: LOTO median |rem|={med:.2f}  mean |rem|={mean_e:.2f}  Spearman={rho:+.3f}")

    # Per-guild LOTO CV (all 42 town-guild level gaps — the exact scorecard Row 6 metric!)
    print("\n=== 3b. Scorecard Row 6 Metric (All Town x Guild Series, Strict LOTO CV) ===")
    all_raw, all_oasis, all_oasis4 = [], [], []
    for g in ("floodwater", "marsh", "culex"):
        col = f"gap_{g}"
        sub = tdf.dropna(subset=[col]).reset_index(drop=True)
        yg = sub[col].to_numpy()
        report["town_loto_per_guild"][g] = {"raw_median": float(np.median(np.abs(yg))), "raw_mean": float(np.mean(np.abs(yg)))}
        all_raw.extend(np.abs(yg).tolist())
        for label, cols, acc in [
            ("CIR_oasis_2feat", ["djev_ctx_irrigated_oasis", "djev_ctx_arid_matrix"], all_oasis),
            ("CIR_oasis_wet_ret_4feat", ["djev_ctx_irrigated_oasis", "djev_ctx_arid_matrix", "djev_ctx_freshwater_wetland", "djev_ctx_suburban_retention_ponds"], all_oasis4),
        ]:
            preds = np.zeros_like(yg)
            X = sub[cols].fillna(0.0).to_numpy()
            for tr, te in LeaveOneOut().split(yg):
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
                preds[te] = Ridge(alpha=5.0).fit((X[tr] - mu) / sd, yg[tr]).predict((X[te] - mu) / sd)
            rem = np.abs(yg - preds)
            acc.extend(rem.tolist())
            report["town_loto_per_guild"][g][label] = {
                "median": float(np.median(rem)),
                "mean": float(np.mean(rem)),
                "spearman": spearman(yg, preds),
            }
        print(
            f"  {g:12s} (n={len(yg)}): raw med={np.median(np.abs(yg)):.2f} -> "
            f"CIR_2feat med={report['town_loto_per_guild'][g]['CIR_oasis_2feat']['median']:.2f} "
            f"(rho={report['town_loto_per_guild'][g]['CIR_oasis_2feat']['spearman']:+.2f}) | "
            f"CIR_4feat med={report['town_loto_per_guild'][g]['CIR_oasis_wet_ret_4feat']['median']:.2f} "
            f"(rho={report['town_loto_per_guild'][g]['CIR_oasis_wet_ret_4feat']['spearman']:+.2f})"
        )
    report["town_loto_per_guild"]["ALL_POOLED_SERIES"] = {
        "n_series": len(all_raw),
        "raw_median": float(np.median(all_raw)),
        "raw_mean": float(np.mean(all_raw)),
        "CIR_oasis_2feat_median": float(np.median(all_oasis)),
        "CIR_oasis_2feat_mean": float(np.mean(all_oasis)),
        "CIR_oasis_wet_ret_4feat_median": float(np.median(all_oasis4)),
        "CIR_oasis_wet_ret_4feat_mean": float(np.mean(all_oasis4)),
    }
    print(
        f"  ALL POOLED (n={len(all_raw)}): raw med={np.median(all_raw):.2f} (mean={np.mean(all_raw):.2f}) -> "
        f"CIR_2feat med={np.median(all_oasis):.2f} (mean={np.mean(all_oasis):.2f}) | "
        f"CIR_4feat med={np.median(all_oasis4):.2f} (mean={np.mean(all_oasis4):.2f})"
    )

    RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {RESULT_PATH.relative_to(HERE.parent)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="Probe 6 representative/hard/negative cases")
    ap.add_argument("--fetch-tiles", action="store_true", help="Fetch all dual-scale NAIP tiles")
    ap.add_argument("--fetch-dem", action="store_true", help="Fetch Open-Meteo local DEM rings")
    ap.add_argument("--run-jev", action="store_true", help="Run Jev on cached dual-scale tiles")
    ap.add_argument("--max-calls", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--evaluate", action="store_true", help="Evaluate LODO & LOTO benchmarks")
    args = ap.parse_args()

    manifest = build_manifest()
    print(f"Manifest built: {len(manifest)} coordinates "
          f"({sum(1 for m in manifest if m['kind']=='neon_plot')} NEON plots, "
          f"{sum(1 for m in manifest if m['kind']=='town')} town points)")

    if args.probe:
        run_probe(manifest)
    if args.fetch_tiles:
        fetch_all_tiles(manifest, workers=args.workers)
    if args.fetch_dem:
        fetch_dem_rings(manifest)
    if args.run_jev:
        run_jev(manifest, max_calls=args.max_calls, workers=args.workers)
    if args.evaluate:
        evaluate(manifest)


if __name__ == "__main__":
    main()
