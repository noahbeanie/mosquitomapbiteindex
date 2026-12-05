"""Offline TypeSafe Jev 3 km aerial habitat scorer for the 301 MosquitoMap.US anchor points.

Fetches one 3 km x 3 km (512x512 px, ~6 m/px) natural-color aerial tile per coordinate
from ArcGIS World Imagery (with USGS NAIP fallback), runs one bundled 7-question
TypeSafe Jev (System One) request per tile using the exact question wording validated
in validation/jev_dual_scale_experiment.py, and writes a compact static lookup file:

    mosquitomap/data/habitat_priors.json

At forecast runtime (CLI or HostGator web cron), mosquitomap/habitat.py reads this static
JSON file using Python's standard library only — zero live API calls, zero third-party
runtime dependencies.

Usage:
    .venv/bin/python validation/score_points_habitat.py --fetch-tiles --run-jev --export
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from mosquitomap import cli as mm_cli  # noqa: E402

POINTS_PATH = ROOT / "web" / "data" / "points.json"
TILE_DIR = HERE / "cache" / "points_3km"
JEV_CACHE = HERE / "cache" / "points_jev_3km.jsonl"
OUT_PATH = ROOT / "mosquitomap" / "data" / "habitat_priors.json"

ESRI_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export"
    "?bbox={xmin:.6f},{ymin:.6f},{xmax:.6f},{ymax:.6f}&bboxSR=4326&imageSR=4326"
    "&size=512,512&format=jpg&f=image"
)
NAIP_URL = (
    "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
    "?bbox={xmin:.6f},{ymin:.6f},{xmax:.6f},{ymax:.6f}&bboxSR=4326&imageSR=4326"
    "&size=512,512&format=jpg&renderingRule=%7B%22rasterFunction%22%3A%22NaturalColor%22%7D&f=image"
)
TYPESAFE_URL = "https://api.typesafe.ai/v1/systemone"
TYPESAFE_MODEL = "jev-latest"
HALF_M = 1500.0  # 3 km x 3 km (~5.86 m/px)

# Exact validated 3 km questions from validation/jev_dual_scale_experiment.py
QUESTIONS: Dict[str, Dict] = {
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

SCALE_NOTE = (
    "Top-down 3 km x 3 km (~6 m/px) natural-color aerial photograph centered on a US city or "
    "forecast anchor point showing surrounding neighborhoods, hydrology, wetlands, or desert."
)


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


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def load_targets() -> List[Dict]:
    pts = json.loads(POINTS_PATH.read_text())
    targets = [
        {"id": p["id"], "name": p.get("name", p["id"]), "state": p.get("state", ""), "lat": float(p["lat"]), "lon": float(p["lon"])}
        for p in pts
    ]
    # Also include the 32 National Parks & outdoor destinations when exported
    parks_path = HERE / "cache" / "parks_32.json"
    if parks_path.exists():
        seen = {t["id"] for t in targets}
        for pk in json.loads(parks_path.read_text()):
            if pk["id"] not in seen:
                targets.append({
                    "id": pk["id"], "name": pk["name"], "state": pk.get("state", ""),
                    "lat": float(pk["lat"]), "lon": float(pk["lon"]),
                })
                seen.add(pk["id"])
    # Also ensure every built-in CLI city is covered within 5 km
    for slug, info in sorted(getattr(mm_cli, "CITIES", {}).items()):
        lat, lon = float(info[0]), float(info[1])
        if all(_haversine_km(lat, lon, t["lat"], t["lon"]) > 5.0 for t in targets):
            targets.append({"id": f"cli-{slug}", "name": slug, "state": "", "lat": lat, "lon": lon})
    return targets


def fetch_tile(item: Dict) -> Tuple[str, bool, str]:
    TILE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TILE_DIR / f"{item['id']}.jpg"
    if out_path.exists() and out_path.stat().st_size > 4000:
        return item["id"], True, "cached"
    lat, lon = item["lat"], item["lon"]
    cos_lat = max(0.2, math.cos(math.radians(lat)))
    dlat = HALF_M / 111320.0
    dlon = HALF_M / (111320.0 * cos_lat)
    urls = [
        ESRI_URL.format(xmin=lon - dlon, ymin=lat - dlat, xmax=lon + dlon, ymax=lat + dlat),
        NAIP_URL.format(xmin=lon - dlon, ymin=lat - dlat, xmax=lon + dlon, ymax=lat + dlat),
    ]
    for url in urls:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "MosquitoMap.US-research/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
                if len(data) > 4000 and data[:2] == b"\xff\xd8":
                    out_path.write_bytes(data)
                    return item["id"], True, f"ok ({len(data)} B)"
            except Exception as exc:
                last_err = str(exc)
                time.sleep(1.5 * (attempt + 1))
    return item["id"], False, last_err


def _multipart_one_image(request_obj: Dict, part_name: str, img_bytes: bytes, filename: str) -> Tuple[bytes, str]:
    boundary = f"----TypeSafeBoundary{uuid.uuid4().hex}"
    chunks = [
        f"--{boundary}\r\n".encode(),
        b'Content-Disposition: form-data; name="request"\r\n',
        b"Content-Type: application/json\r\n\r\n",
        json.dumps(request_obj).encode("utf-8"),
        b"\r\n",
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="{part_name}"; filename="{filename}"\r\n'.encode(),
        b"Content-Type: image/jpeg\r\n\r\n",
        img_bytes,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def call_jev(api_key: str, item: Dict) -> Dict:
    img_path = TILE_DIR / f"{item['id']}.jpg"
    ref = f"ctx-{uuid.uuid4().hex[:10]}"
    req_obj = {
        "model": TYPESAFE_MODEL,
        "state": {"context_rgb": ref, "scale_note": SCALE_NOTE},
        "assets": {ref: {"type": "image", "part": "ctx_jpg"}},
        "questions": QUESTIONS,
    }
    body, content_type = _multipart_one_image(req_obj, "ctx_jpg", img_path.read_bytes(), img_path.name)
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
    with urllib.request.urlopen(req, timeout=60) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return {
        "id": item["id"],
        "name": item["name"],
        "state": item["state"],
        "lat": item["lat"],
        "lon": item["lon"],
        "model": res.get("model"),
        "usage": res.get("usage"),
        "answers": res.get("answers"),
    }


def extract_compact(ans: Dict) -> Dict[str, float]:
    def noul(k: str) -> float:
        return round(float(((ans or {}).get(k) or {}).get("noul", 0.0)), 3)

    u = (ans or {}).get("context_urban_intensity") or {}
    urban = float(u.get("score", 0.0))
    return {
        "wet": noul("ctx_freshwater_wetland"),
        "oasis": noul("ctx_irrigated_oasis"),
        "arid": noul("ctx_arid_matrix"),
        "tidal": noul("ctx_tidal_salt_marsh"),
        "canals": noul("ctx_agricultural_canals"),
        "ret_ponds": noul("ctx_suburban_retention_ponds"),
        "urban": round(urban, 2),
    }


def export_priors(targets: List[Dict]) -> None:
    if not JEV_CACHE.exists():
        raise SystemExit("No cached Jev scores found. Run --run-jev first.")
    by_id: Dict[str, Dict] = {}
    models = set()
    for line in JEV_CACHE.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            by_id[rec["id"]] = rec
            if rec.get("model"):
                models.add(rec["model"])

    points_out = []
    for t in targets:
        rec = by_id.get(t["id"])
        if not rec:
            continue
        f = extract_compact(rec["answers"])
        points_out.append({
            "id": t["id"],
            "lat": round(t["lat"], 4),
            "lon": round(t["lon"], 4),
            **f,
        })

    # Calibrated 2-part habitat offset parameters:
    # - wet_slopes: positive-only NEON OOF excess slopes for freshwater_wetland > 0.50 (capped at +1.5d),
    #   zero penalty on suburban/urban areas (wet <= 0.50). Verified to improve all 4 guilds on 16-Domain
    #   NEON CV (marsh Site MAE -0.22d, Night r +0.625->+0.675) AND transfer zero-shot to 14 unseen towns
    #   (pooled 40-series median 1.73 -> 1.56 doublings).
    # - oasis: conservative universal arid-West oasis boost for irrigated_oasis > 0.25 (6.0 d/unit, cap +2.5d),
    #   zero perturbation on humid towns (0.03-0.10 < 0.25), fixing desert irrigation under-prediction.
    payload = {
        "schema_version": 1,
        "source": "TypeSafe Jev offline 3 km NaturalColor aerial scoring (ArcGIS World Imagery / USGS NAIP)",
        "jev_models": sorted(models),
        "lookup_radius_km": 20.0,
        "wet_threshold": 0.50,
        "wet_cap_doublings": 1.50,
        "wet_slopes": {
            "floodwater": 4.88,
            "snowmelt": 0.0,
            "marsh": 11.47,
            "culex": 4.65,
        },
        "oasis_threshold": 0.25,
        "oasis_slope": 6.0,
        "oasis_cap_doublings": 2.50,
        "points": points_out,
    }
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(f"Wrote {OUT_PATH.relative_to(ROOT)}: {len(points_out)} points ({OUT_PATH.stat().st_size / 1024:.1f} KB)")

    # Print top wetland, oasis, and tidal anchors as sanity check
    top_oasis = sorted(points_out, key=lambda p: -p["oasis"])[:10]
    top_wet = sorted(points_out, key=lambda p: -p["wet"])[:10]
    top_tidal = sorted(points_out, key=lambda p: -p["tidal"])[:8]
    print("  Top oasis:", [(p["id"], p["oasis"], p["arid"]) for p in top_oasis])
    print("  Top wet  :", [(p["id"], p["wet"]) for p in top_wet])
    print("  Top tidal:", [(p["id"], p["tidal"]) for p in top_tidal])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-tiles", action="store_true")
    ap.add_argument("--run-jev", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    targets = load_targets()
    print(f"Targets loaded: {len(targets)} anchor points")

    if args.fetch_tiles:
        ok, failed = 0, []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(fetch_tile, t) for t in targets]
            for fut in as_completed(futs):
                tid, good, msg = fut.result()
                if good:
                    ok += 1
                else:
                    failed.append((tid, msg))
        print(f"3 km tiles ready: {ok}/{len(targets)} (failed: {len(failed)})")
        for tid, msg in failed[:10]:
            print(f"  FAILED {tid}: {msg}")

    if args.run_jev:
        api_key = load_typesafe_key()
        if not api_key:
            raise SystemExit("TYPESAFE_API_KEY is not set in environment or ~/.env")
        done = {}
        if JEV_CACHE.exists():
            for line in JEV_CACHE.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done[rec["id"]] = rec
        pending = [t for t in targets if t["id"] not in done and (TILE_DIR / f"{t['id']}.jpg").exists()]
        print(f"Jev cached: {len(done)} | pending: {len(pending)} (workers={args.workers})")
        total_in = total_out = 0

        def _one(item: Dict) -> Tuple[Dict, Dict]:
            for attempt in range(4):
                try:
                    return item, call_jev(api_key, item)
                except urllib.error.HTTPError as e:
                    err_body = e.read().decode("utf-8", errors="replace")[:300]
                    if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                        time.sleep(2.5 * (attempt + 1))
                        continue
                    raise RuntimeError(f"HTTP {e.code} on {item['id']}: {err_body}")

        with JEV_CACHE.open("a") as handle, ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_one, t) for t in pending]
            for i, fut in enumerate(as_completed(futs), 1):
                item, rec = fut.result()
                handle.write(json.dumps(rec) + "\n")
                handle.flush()
                u = rec.get("usage") or {}
                total_in += int(u.get("input_tokens", 0))
                total_out += int(u.get("output_tokens", 0))
                if i <= 3 or i % 30 == 0 or i == len(pending):
                    f = extract_compact(rec["answers"])
                    print(f"  [{i}/{len(pending)}] {item['id']}: wet={f['wet']:.2f} oasis={f['oasis']:.2f} "
                          f"arid={f['arid']:.2f} tidal={f['tidal']:.2f}", flush=True)
        print(f"Finished 301-point Jev batch. Tokens: input={total_in}, output={total_out}")

    if args.export:
        export_priors(targets)


if __name__ == "__main__":
    main()
