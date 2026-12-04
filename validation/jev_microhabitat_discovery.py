"""Stage 3B: Aerial-imagery microhabitat feature discovery using TypeSafe Jev (System One).

Follows TypeSafe's Autoresearch Feature Discovery pattern:
1. Fetches public USGS NAIP ~1 m aerial RGB tiles (512x512 px, ~500 m x 500 m) centered
   on public mosquito trap coordinates:
   - 41 CONUS NEON sites x 2 contrasting mosquito plots (highest-catch vs lowest-catch
     plot at the same site from validation/data/neon_plots.csv), enabling BOTH within-site
     microhabitat discrimination (same weather/climate!) and strict 20-Domain LODO CV.
   - 14 unseen US town networks x 2 representative coordinates from vecdyn_catalogue.csv
     (testing arid-West oasis / tule-marsh / urban-suburban residuals).
2. Sends one bundled multi-question TypeSafe/Jev request per tile (POST /v1/systemone,
   TypeSafe-Danger-Zone-Images: true) returning calibrated probabilities for 8 concrete
   mosquito-breeding microhabitat judgments that coarse NLCD / ESA WorldCover miss.
3. Evaluates Jev features strictly out-of-sample against ESA WorldCover (land_cover.csv),
   National Wetlands Inventory (wetlands.csv), and local topographic depression (HAND proxy).

Usage:
    python validation/jev_microhabitat_discovery.py --fetch-tiles
    python validation/jev_microhabitat_discovery.py --run-jev --max-calls 120
    python validation/jev_microhabitat_discovery.py --evaluate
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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from neon_common import NEON_DOMAIN, spearman  # noqa: E402

CACHE_DIR = HERE / "cache" / "naip"
JEV_CACHE = HERE / "cache" / "jev_microhabitat.jsonl"
MANIFEST_PATH = CACHE_DIR / "pilot_manifest.json"
RESULT_PATH = HERE / "results" / "jev_microhabitat_discovery.json"

NAIP_URL = (
    "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
    "?bbox={xmin:.6f},{ymin:.6f},{xmax:.6f},{ymax:.6f}&bboxSR=4326&imageSR=4326"
    "&size=512,512&format=jpg&f=image"
)
TYPESAFE_URL = "https://api.typesafe.ai/v1/systemone"
TYPESAFE_MODEL = "jev-latest"

# Half-width of each aerial tile in meters (~600 m x 600 m footprint at ~1.17 m/px).
TILE_HALF_M = 300.0

# ---------------------------------------------------------------------------
# All TypeSafe / Jev question wordings in one auditable place (typesafe-ai skill)
# ---------------------------------------------------------------------------
QUESTIONS: Dict[str, Dict] = {
    "standing_water_visible": {
        "type": "noul",
        "instructions": (
            "Does `aerial` clearly show standing or slow-moving surface water such as a pond, "
            "retention basin, lake, flooded depression, or marsh pool?"
        ),
    },
    "linear_waterway": {
        "type": "noul",
        "instructions": (
            "Does `aerial` clearly show a creek, stream, river, drainage ditch, wash, or irrigation canal?"
        ),
    },
    "irrigated_green_in_arid": {
        "type": "noul",
        "instructions": (
            "Does `aerial` show visibly irrigated green lawns, parks, golf courses, or lush green "
            "crops contrasted against dry brown soil, desert scrub, or arid surrounding terrain?"
        ),
    },
    "marsh_or_swamp_vegetation": {
        "type": "noul",
        "instructions": (
            "Does `aerial` show wetland, marsh, tule/reed beds, flooded grassland, or dense "
            "riparian swamp vegetation?"
        ),
    },
    "stormwater_or_impoundment": {
        "type": "noul",
        "instructions": (
            "Does `aerial` show human-engineered water features such as stormwater retention ponds, "
            "golf-course water hazards, detention basins, agricultural impoundments, or canals?"
        ),
    },
    "arid_bare_surround": {
        "type": "noul",
        "instructions": (
            "Is most of the undeveloped ground in `aerial` dry brown soil, rock, sparse desert "
            "scrub, or dry non-irrigated grassland?"
        ),
    },
    "urban_built_density": {
        "type": "score",
        "instructions": "How urbanized or built-up is the landscape shown in `aerial`?",
        "criteria": [
            "Undeveloped wildland, forest, wetland, desert, or open grassland with no buildings",
            "Rural scattered farmsteads, agricultural fields, or very sparse structures",
            "Suburban residential neighborhoods with houses, yards, and streets",
            "Dense urban development dominated by commercial buildings, apartments, and pavement",
        ],
    },
    "tree_canopy_shade": {
        "type": "score",
        "instructions": "How much tree canopy shade covers the landscape shown in `aerial`?",
        "criteria": [
            "Open ground, water, desert, crops, or pavement with almost no trees",
            "Sparse or scattered trees covering less than a third of the image",
            "Moderate tree cover mixed with yards, clearings, or roads",
            "Continuous dense forest or closed woodland canopy",
        ],
    },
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


def build_pilot_manifest() -> List[Dict]:
    """Select contrasting NEON trap plots (2/site) + representative US town coordinates (2/town)."""
    items: List[Dict] = []

    # 1. NEON plots: for each CONUS site, pick highest-catch and lowest-catch plot (same weather/climate!)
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
                "culex_genus": float(r["culex_genus"]),
                "total_catch": total,
            })

    for site, plots in sorted(by_site.items()):
        plots.sort(key=lambda p: p["total_catch"])
        chosen = [(plots[0], "low")]
        if len(plots) > 1:
            chosen.append((plots[-1], "high"))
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
                "total_catch": p["total_catch"],
                "floodwater": p["floodwater"],
                "snowmelt": p["snowmelt"],
                "culex": p["culex"],
            })

    # 2. Unseen US town networks from town_networks_test.json + vecdyn_catalogue.csv
    town_report = json.loads((HERE / "results" / "town_networks_test.json").read_text())
    town_names = sorted(town_report.get("networks", {}).keys())
    cat_by_net: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    with open(HERE / "data" / "vecdyn_catalogue.csv", newline="") as f:
        for r in csv.DictReader(f):
            net = r["network"]
            if net in town_names and r["latitude"] and r["longitude"]:
                cat_by_net[net].append((float(r["latitude"]), float(r["longitude"])))

    for net in town_names:
        pts = cat_by_net.get(net, [])
        if not pts:
            continue
        # Pick 2 distinct coordinates: median centroid + furthest point (or offset by ~2 km if single centroid)
        lats = sorted(p[0] for p in pts)
        lons = sorted(p[1] for p in pts)
        c_lat, c_lon = lats[len(lats) // 2], lons[len(lons) // 2]
        furthest = max(pts, key=lambda p: (p[0] - c_lat) ** 2 + (p[1] - c_lon) ** 2)
        if math.hypot(furthest[0] - c_lat, furthest[1] - c_lon) < 0.008:
            furthest = (c_lat + 0.015, c_lon + 0.015)
        slug = "".join(ch if ch.isalnum() else "_" for ch in net).strip("_")[:28]
        net_data = town_report["networks"][net]
        gaps = {g: net_data[g]["level_doublings"] for g in ("floodwater", "marsh", "culex") if g in net_data}
        for idx, (lat, lon) in enumerate(((c_lat, c_lon), furthest)):
            items.append({
                "tile_id": f"town_{slug}_{idx}",
                "kind": "town",
                "group": net,
                "site": net,
                "location": f"{lat:.4f},{lon:.4f}",
                "stratum": "center" if idx == 0 else "alt",
                "lat": lat,
                "lon": lon,
                "town_gaps": gaps,
                "mean_abs_gap": float(np.mean([abs(v) for v in gaps.values()])) if gaps else float("nan"),
                "mean_signed_gap": float(np.mean(list(gaps.values()))) if gaps else float("nan"),
            })

    return items


def fetch_naip_tile(item: Dict) -> Tuple[str, bool, str]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / f"{item['tile_id']}.jpg"
    if out_path.exists() and out_path.stat().st_size > 4000:
        return item["tile_id"], True, "cached"
    lat, lon = item["lat"], item["lon"]
    dlat = TILE_HALF_M / 111320.0
    dlon = TILE_HALF_M / (111320.0 * max(0.2, math.cos(math.radians(lat))))
    url = NAIP_URL.format(xmin=lon - dlon, ymin=lat - dlat, xmax=lon + dlon, ymax=lat + dlat)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MosquitoMap.US-research/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if len(data) > 4000 and data[:2] == b"\xff\xd8":
                out_path.write_bytes(data)
                return item["tile_id"], True, f"ok ({len(data)} B)"
            return item["tile_id"], False, f"non-jpeg ({len(data)} B)"
        except Exception as exc:
            if attempt == 2:
                return item["tile_id"], False, str(exc)
            time.sleep(1.5 * (attempt + 1))
    return item["tile_id"], False, "failed"


def fetch_all_tiles(manifest: List[Dict]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    ok = 0
    failed = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(fetch_naip_tile, item) for item in manifest]
        for fut in as_completed(futs):
            tid, success, msg = fut.result()
            if success:
                ok += 1
            else:
                failed.append((tid, msg))
    print(f"NAIP tiles ready: {ok}/{len(manifest)} (failed: {len(failed)})")
    for tid, msg in failed[:10]:
        print(f"  FAILED {tid}: {msg}")


def _multipart_body(request_obj: Dict, part_name: str, image_bytes: bytes, filename: str) -> Tuple[bytes, str]:
    boundary = f"----TypeSafeBoundary{uuid.uuid4().hex}"
    chunks = []
    chunks.append(f"--{boundary}\r\n".encode())
    chunks.append(b'Content-Disposition: form-data; name="request"\r\n')
    chunks.append(b"Content-Type: application/json\r\n\r\n")
    chunks.append(json.dumps(request_obj).encode("utf-8"))
    chunks.append(b"\r\n")
    chunks.append(f"--{boundary}\r\n".encode())
    chunks.append(f'Content-Disposition: form-data; name="{part_name}"; filename="{filename}"\r\n'.encode())
    chunks.append(b"Content-Type: image/jpeg\r\n\r\n")
    chunks.append(image_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def call_jev_on_tile(api_key: str, item: Dict) -> Dict:
    img_path = CACHE_DIR / f"{item['tile_id']}.jpg"
    img_bytes = img_path.read_bytes()
    ref = f"img-{uuid.uuid4().hex[:12]}"
    req_obj = {
        "model": TYPESAFE_MODEL,
        "state": {
            "aerial": ref,
            "scale_note": "Top-down ~600 m x 600 m (~1 m/px) US aerial photograph centered on a mosquito trap.",
        },
        "assets": {ref: {"type": "image", "part": "aerial_jpg"}},
        "questions": QUESTIONS,
    }
    body, content_type = _multipart_body(req_obj, "aerial_jpg", img_bytes, img_path.name)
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
        if qspec["type"] == "noul":
            out[f"jev_{qname}"] = float(a.get("noul", float("nan")))
        elif qspec["type"] == "score":
            # Prefer expected position over discrete level; falls back to score/position field
            if "score" in a:
                out[f"jev_{qname}"] = float(a["score"])
            elif "position" in a:
                out[f"jev_{qname}"] = float(a["position"])
            elif "probabilities" in a and isinstance(a["probabilities"], list):
                probs = a["probabilities"]
                out[f"jev_{qname}"] = float(sum(i * p for i, p in enumerate(probs)))
            else:
                out[f"jev_{qname}"] = float("nan")
    return out


def run_jev(manifest: List[Dict], max_calls: int, workers: int = 4) -> None:
    api_key = load_typesafe_key()
    if not api_key:
        raise SystemExit("TYPESAFE_API_KEY is not set in environment or ~/.env")
    done: Dict[str, Dict] = {}
    if JEV_CACHE.exists():
        for line in JEV_CACHE.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["tile_id"]] = rec
    pending = [m for m in manifest if m["tile_id"] not in done and (CACHE_DIR / f"{m['tile_id']}.jpg").exists()]
    to_run = pending[:max_calls]
    print(f"Jev cached: {len(done)} | pending with tile: {len(pending)} | running now: {len(to_run)} (workers={workers})")
    total_in = total_out = 0

    def _run_one(item: Dict) -> Tuple[Dict, Dict]:
        for attempt in range(4):
            try:
                return item, call_jev_on_tile(api_key, item)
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
            if i <= 3 or i % 15 == 0 or i == len(to_run):
                feats = extract_features(rec["answers"])
                print(f"  [{i}/{len(to_run)}] {item['tile_id']}: water={feats.get('jev_standing_water_visible', float('nan')):.2f} "
                      f"irrig={feats.get('jev_irrigated_green_in_arid', float('nan')):.2f} "
                      f"marsh={feats.get('jev_marsh_or_swamp_vegetation', float('nan')):.2f} "
                      f"urban={feats.get('jev_urban_built_density', float('nan')):.2f}", flush=True)
    print(f"Finished batch. Tokens this run: input={total_in}, output={total_out}")


def evaluate(manifest: List[Dict]) -> None:
    if not JEV_CACHE.exists():
        raise SystemExit("No Jev responses cached yet. Run --run-jev first.")
    jev_by_id = {}
    total_in = total_out = 0
    for line in JEV_CACHE.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            jev_by_id[rec["tile_id"]] = rec
            u = rec.get("usage") or {}
            total_in += int(u.get("input_tokens", 0))
            total_out += int(u.get("output_tokens", 0))

    # Load ESA WorldCover + NWI wetlands for NEON plots
    lc = pd.read_csv(HERE / "data" / "land_cover.csv")
    lc1 = lc[(lc["network"] == "NEON") & (lc["radius_m"] == 1000)].set_index("location")
    wet = pd.read_csv(HERE / "data" / "wetlands.csv")
    wet_neon = wet[wet["network"] == "NEON"].set_index("location")

    neon_rows = []
    town_rows = []
    for item in manifest:
        rec = jev_by_id.get(item["tile_id"])
        if not rec:
            continue
        row = {**item, **extract_features(rec["answers"])}
        if item["kind"] == "neon_plot":
            loc = item["location"]
            if loc in lc1.index:
                for col in ("tree", "grass", "crop", "built", "water", "wetland"):
                    row[f"wc_{col}"] = float(lc1.loc[loc, col])
            if loc in wet_neon.index:
                for col in ("emergent_share", "forested_share", "pond_share", "lake_share", "riverine_share"):
                    if col in wet_neon.columns:
                        row[f"nwi_{col}"] = float(wet_neon.loc[loc, col])
            neon_rows.append(row)
        else:
            town_rows.append(row)

    df_neon = pd.DataFrame(neon_rows)
    df_town = pd.DataFrame(town_rows)
    jev_cols = [c for c in df_neon.columns if c.startswith("jev_")]
    wc_cols = [c for c in df_neon.columns if c.startswith("wc_")]
    nwi_cols = [c for c in df_neon.columns if c.startswith("nwi_")]

    report: Dict = {
        "tiles_scored": len(jev_by_id),
        "tokens": {"input": total_in, "output": total_out},
        "neon_within_site": {},
        "neon_domain_cv": {},
        "town_residuals": {},
    }

    # A. Within-site high vs low plot discrimination (same site, same weather/climate!)
    pairs = []
    for site, grp in df_neon.groupby("site"):
        if set(grp["stratum"]) == {"low", "high"}:
            lo = grp[grp["stratum"] == "low"].iloc[0]
            hi = grp[grp["stratum"] == "high"].iloc[0]
            if hi["total_catch"] > lo["total_catch"] * 1.5:
                pairs.append((site, lo, hi))
    print(f"\nA. NEON within-site high vs low plot contrast ({len(pairs)} sites with >1.5x catch contrast):")
    for col in jev_cols + ["wc_water", "wc_wetland", "wc_tree", "nwi_emergent_share", "nwi_forested_share"]:
        if col not in df_neon.columns:
            continue
        diffs = [float(hi[col] - lo[col]) for _, lo, hi in pairs if pd.notna(hi[col]) and pd.notna(lo[col])]
        if diffs:
            pos_rate = float(np.mean([d > 0 for d in diffs]))
            mean_d = float(np.mean(diffs))
            report["neon_within_site"][col] = {"n_pairs": len(diffs), "mean_hi_minus_lo": mean_d, "hi_gt_lo_share": pos_rate}
            print(f"  {col:32s}: mean(hi-lo)={mean_d:+.3f}  hi>lo={pos_rate:.1%} (n={len(diffs)})")

    # B. Domain-grouped CV predicting log(total_catch + 0.05) across NEON plots
    y = np.log(df_neon["total_catch"].to_numpy() + 0.05)
    groups = df_neon["group"].to_numpy()
    gkf = GroupKFold(n_splits=min(5, len(set(groups))))
    print("\nB. NEON 5-fold Domain-Block CV predicting log plot catch (Ridge on standardized features):")
    feature_sets = {
        "WorldCover_only": wc_cols,
        "WorldCover+NWI": wc_cols + nwi_cols,
        "Jev_only": jev_cols,
        "WorldCover+NWI+Jev": wc_cols + nwi_cols + jev_cols,
    }
    for name, cols in feature_sets.items():
        X = df_neon[cols].fillna(0.0).to_numpy()
        preds = np.zeros_like(y)
        for tr, te in gkf.split(X, y, groups):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            m = Ridge(alpha=10.0).fit((X[tr] - mu) / sd, y[tr])
            preds[te] = m.predict((X[te] - mu) / sd)
        rho = spearman(y, preds)
        mae = float(np.mean(np.abs(y - preds)))
        report["neon_domain_cv"][name] = {"spearman": rho, "mae_log": mae}
        print(f"  {name:22s}: Spearman={rho:+.3f}  MAE(log)={mae:.3f}")

    # C. Unseen US Town Network residuals (mean across each town's 2 aerial tiles)
    if not df_town.empty:
        tmean = df_town.groupby("site").agg({**{c: "mean" for c in jev_cols}, "mean_signed_gap": "first", "mean_abs_gap": "first"}).reset_index()
        print(f"\nC. Unseen US Town Networks ({len(tmean)} towns): correlations with Hurdle level residual (signed gap = log2(model/obs)):")
        for col in jev_cols:
            rho_signed = spearman(tmean["mean_signed_gap"].to_numpy(), tmean[col].to_numpy())
            rho_abs = spearman(tmean["mean_abs_gap"].to_numpy(), tmean[col].to_numpy())
            report["town_residuals"][col] = {"spearman_signed_gap": rho_signed, "spearman_abs_gap": rho_abs}
            print(f"  {col:32s}: rho(signed_gap)={rho_signed:+.3f}  rho(|gap|)={rho_abs:+.3f}")
        print("\n  Town profiles (sorted by signed gap, negative = model too LOW):")
        tmean = tmean.sort_values("mean_signed_gap")
        report["town_table"] = []
        for _, r in tmean.iterrows():
            entry = {
                "town": r["site"],
                "signed_gap": round(float(r["mean_signed_gap"]), 2),
                "irrig_arid": round(float(r["jev_irrigated_green_in_arid"]), 2),
                "arid": round(float(r["jev_arid_bare_surround"]), 2),
                "water": round(float(r["jev_standing_water_visible"]), 2),
                "marsh": round(float(r["jev_marsh_or_swamp_vegetation"]), 2),
                "urban": round(float(r["jev_urban_built_density"]), 2),
            }
            report["town_table"].append(entry)
            print(f"  {entry['town']:30s} gap={entry['signed_gap']:+5.2f} | irrig={entry['irrig_arid']:.2f} arid={entry['arid']:.2f} water={entry['water']:.2f} marsh={entry['marsh']:.2f} urban={entry['urban']:.2f}")

    RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {RESULT_PATH.relative_to(HERE.parent)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fetch-tiles", action="store_true")
    p.add_argument("--run-jev", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--max-calls", type=int, default=120)
    args = p.parse_args()

    manifest = build_pilot_manifest()
    if args.fetch_tiles:
        fetch_all_tiles(manifest)
    if args.run_jev:
        run_jev(manifest, args.max_calls)
    if args.evaluate:
        evaluate(manifest)
    if not (args.fetch_tiles or args.run_jev or args.evaluate):
        print(f"Manifest built: {len(manifest)} tiles ({sum(m['kind']=='neon_plot' for m in manifest)} NEON plots, {sum(m['kind']=='town' for m in manifest)} town tiles)")


if __name__ == "__main__":
    main()
