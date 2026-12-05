"""Phase 2B Pilot: Two-Date Seasonal Wet-vs-Dry Sentinel-2 + TypeSafe Jev Hydrologic Permanence.

Tests whether showing TypeSafe Jev TWO seasonal 3 km x 3 km Sentinel-2 L2A true-color
images side-by-side in one state — spring-wet (Apr-Jun) vs late-summer-dry (Aug-Oct) —
separates permanent marsh/cattail swamps from ephemeral floodwater/pothole basins and
adds out-of-sample skill on 46 NEON sites beyond our static single-date 3 km Jev prior.

Usage:
    .venv/bin/python validation/phase2b_seasonal_wetdry_pilot.py
"""
from __future__ import annotations

import json
import math
import sys
import time
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import score_points_habitat as sph  # noqa: E402
import train_abundance as ta  # noqa: E402
from neon_common import NEON_DOMAIN, load_sites, spearman  # noqa: E402

TILE_DIR = HERE / "cache" / "s2_seasonal_3km"
JEV_CACHE = HERE / "cache" / "s2_seasonal_jev.jsonl"
OUT_PATH = HERE / "results" / "phase2b_seasonal_wetdry_pilot.json"

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
CROP_URL = (
    "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/"
    "{xmin:.5f},{ymin:.5f},{xmax:.5f},{ymax:.5f}/512x512.jpg"
    "?collection=sentinel-2-l2a&item={item}&assets=visual&asset_bidx=visual%7C1,2,3"
)

QUESTIONS = {
    "permanent_wetland": {
        "type": "noul",
        "instructions": (
            "Do natural freshwater wetlands, dark marshes, flooded swamps, or standing water bodies "
            "persist across BOTH `spring_wet_rgb` AND `late_dry_rgb`?"
        ),
        "criteria": {
            "true": "Visible dark marsh, flooded bottomland swamp, or persistent wetland water appears in both the spring image and the late-summer image.",
            "false": "No persistent natural wetland or swamp is visible in both dates (dry uplands, arid basins, or water only in spring are false).",
        },
    },
    "ephemeral_flood_drying": {
        "type": "noul",
        "instructions": (
            "Does `spring_wet_rgb` show wetter ground, flooded sloughs, braided floodplains, or "
            "prairie potholes that visibly dry out, shrink, or turn brown by `late_dry_rgb`?"
        ),
        "criteria": {
            "true": "Spring imagery shows noticeably more standing water, saturated floodplains, or green wet depressions that shrink or dry in late summer.",
            "false": "Hydrology looks unchanged between spring and late summer, or the landscape is uniformly dry or permanently flooded in both.",
        },
    },
    "summer_drought_stress": {
        "type": "noul",
        "instructions": (
            "Does vegetation in `late_dry_rgb` look markedly browner, drier, or more parched "
            "than in `spring_wet_rgb`?"
        ),
        "criteria": {
            "true": "Broad areas that were green in spring have visibly browned or dried out by late summer.",
            "false": "Vegetation remains similarly green (humid forest/marsh) or similarly dry desert in both images.",
        },
    },
    "hydrologic_regime": {
        "type": "choice",
        "instructions": "Comparing `spring_wet_rgb` and `late_dry_rgb`, what is the dominant surface water regime of this 3 km landscape?",
        "criteria": {
            "permanent_marsh_swamp": "Persistent marsh, swamp, bayou, or lake-fringe wetland present in both spring and late summer.",
            "seasonal_floodplain_pothole": "Seasonally wet floodplain, prairie potholes, or snowmelt meadows wetter in spring than late summer.",
            "stable_upland_forest_or_crop": "Well-drained upland forest, hills, or ordinary farmland without major wetland inundation.",
            "arid_dry_all_season": "Arid desert, dry shrubland, or semi-arid rangeland dry in both spring and late summer.",
        },
    },
}


def find_best_scene(lat: float, lon: float, dt_ranges: List[str]) -> Optional[Tuple[str, str]]:
    bbox = [lon - 0.015, lat - 0.015, lon + 0.015, lat + 0.015]
    for dt in dt_ranges:
        body = json.dumps({
            "collections": ["sentinel-2-l2a"],
            "bbox": bbox,
            "datetime": dt,
            "query": {"eo:cloud_cover": {"lt": 15}},
            "limit": 10,
        }).encode()
        req = urllib.request.Request(STAC_URL, data=body, headers={"Content-Type": "application/json", "User-Agent": "mosquitomap/1.0"})
        try:
            res = json.loads(urllib.request.urlopen(req, timeout=25).read())
            feats = res.get("features") or []
            if feats:
                feats.sort(key=lambda f: float(f["properties"].get("eo:cloud_cover", 100.0)))
                best = feats[0]
                return best["id"], best["properties"]["datetime"][:10]
        except Exception:
            time.sleep(1.0)
    return None


def fetch_pair(site) -> Tuple[str, bool, Dict]:
    TILE_DIR.mkdir(parents=True, exist_ok=True)
    p_wet = TILE_DIR / f"{site.key}_wet.jpg"
    p_dry = TILE_DIR / f"{site.key}_dry.jpg"
    meta_p = TILE_DIR / f"{site.key}_meta.json"
    if p_wet.exists() and p_dry.exists() and meta_p.exists():
        return site.key, True, json.loads(meta_p.read_text())

    lat, lon = site.lat, site.lon
    cos_lat = max(0.2, math.cos(math.radians(lat)))
    dlat = 1500.0 / 111320.0
    dlon = 1500.0 / (111320.0 * cos_lat)
    xmin, ymin, xmax, ymax = lon - dlon, lat - dlat, lon + dlon, lat + dlat

    if lat > 58.0:
        wet_ranges = ["2024-06-01T00:00:00Z/2024-07-15T23:59:59Z", "2023-06-01T00:00:00Z/2023-07-15T23:59:59Z"]
        dry_ranges = ["2024-08-15T00:00:00Z/2024-09-25T23:59:59Z", "2023-08-15T00:00:00Z/2023-09-25T23:59:59Z"]
    else:
        wet_ranges = ["2024-04-15T00:00:00Z/2024-06-20T23:59:59Z", "2023-04-15T00:00:00Z/2023-06-20T23:59:59Z"]
        dry_ranges = ["2024-08-15T00:00:00Z/2024-10-15T23:59:59Z", "2023-08-15T00:00:00Z/2023-10-15T23:59:59Z"]

    wet_sc = find_best_scene(lat, lon, wet_ranges)
    dry_sc = find_best_scene(lat, lon, dry_ranges)
    if not wet_sc or not dry_sc:
        return site.key, False, {"err": "no_scene"}

    for sc, outp in ((wet_sc, p_wet), (dry_sc, p_dry)):
        url = CROP_URL.format(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax, item=urllib.parse.quote(sc[0]))
        ok = False
        for attempt in range(3):
            try:
                data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mosquitomap/1.0"}), timeout=35).read()
                if len(data) > 4000 and data[:2] == b"\xff\xd8":
                    outp.write_bytes(data)
                    ok = True
                    break
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        if not ok:
            return site.key, False, {"err": "crop_failed"}

    meta = {"site": site.key, "wet_id": wet_sc[0], "wet_date": wet_sc[1], "dry_id": dry_sc[0], "dry_date": dry_sc[1]}
    meta_p.write_text(json.dumps(meta))
    return site.key, True, meta


def _multipart_two_images(req_obj: Dict, img1: bytes, name1: str, img2: bytes, name2: str) -> Tuple[bytes, str]:
    boundary = f"----TypeSafeBoundary{uuid.uuid4().hex}"
    chunks = [
        f"--{boundary}\r\n".encode(),
        b'Content-Disposition: form-data; name="request"\r\nContent-Type: application/json\r\n\r\n',
        json.dumps(req_obj).encode("utf-8"),
        f"\r\n--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="wet_jpg"; filename="{name1}"\r\nContent-Type: image/jpeg\r\n\r\n'.encode(),
        img1,
        f"\r\n--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="dry_jpg"; filename="{name2}"\r\nContent-Type: image/jpeg\r\n\r\n'.encode(),
        img2,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def call_jev_pair(api_key: str, site_key: str, meta: Dict) -> Dict:
    r1, r2 = f"wet-{uuid.uuid4().hex[:8]}", f"dry-{uuid.uuid4().hex[:8]}"
    req_obj = {
        "model": sph.TYPESAFE_MODEL,
        "state": {
            "spring_wet_rgb": r1,
            "spring_date": meta["wet_date"],
            "late_dry_rgb": r2,
            "late_summer_date": meta["dry_date"],
            "scale_note": "Two co-registered 3 km x 3 km Sentinel-2 true-color satellite tiles (10 m/px) of the exact same US NEON ecological site in spring (wet season) vs late summer (dry season).",
        },
        "assets": {
            r1: {"type": "image", "part": "wet_jpg"},
            r2: {"type": "image", "part": "dry_jpg"},
        },
        "questions": QUESTIONS,
    }
    p_wet = TILE_DIR / f"{site_key}_wet.jpg"
    p_dry = TILE_DIR / f"{site_key}_dry.jpg"
    body, ctype = _multipart_two_images(req_obj, p_wet.read_bytes(), p_wet.name, p_dry.read_bytes(), p_dry.name)
    req = urllib.request.Request(
        sph.TYPESAFE_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "TypeSafe-Danger-Zone-Images": "true",
            "Content-Type": ctype,
        },
    )
    last_exc = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            return {"site": site_key, "meta": meta, "usage": res.get("usage"), "answers": res.get("answers")}
        except Exception as exc:
            last_exc = exc
            time.sleep(2.0 * (attempt + 1))
    raise last_exc


def main() -> None:
    api_key = sph.load_typesafe_key()
    sites = load_sites()
    print(f"Fetching spring-wet vs late-dry Sentinel-2 pairs for {len(sites)} NEON sites...", flush=True)
    metas: Dict[str, Dict] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(fetch_pair, s) for s in sites]
        for f in as_completed(futs):
            sk, ok, m = f.result()
            if ok:
                metas[sk] = m
            else:
                print(f"  WARN {sk}: {m}", flush=True)
    print(f"Sentinel-2 seasonal pairs ready: {len(metas)}/{len(sites)}", flush=True)

    cached: Dict[str, Dict] = {}
    if JEV_CACHE.exists():
        for line in JEV_CACHE.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                cached[r["site"]] = r

    todo = [sk for sk in sorted(metas) if sk not in cached]
    if todo:
        print(f"Scoring {len(todo)} dual-date NEON sites via TypeSafe Jev...", flush=True)
        tok = 0
        with ThreadPoolExecutor(max_workers=6) as ex, open(JEV_CACHE, "a", encoding="utf-8") as fh:
            futs = {ex.submit(call_jev_pair, api_key, sk, metas[sk]): sk for sk in todo}
            for f in as_completed(futs):
                sk = futs[f]
                try:
                    rec = f.result()
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    cached[sk] = rec
                    tok += int((rec.get("usage") or {}).get("input_tokens", 0))
                except Exception as exc:
                    print(f"  ERR Jev {sk}: {exc}", flush=True)
        print(f"Scored {len(todo)} sites (tokens_in={tok:,})", flush=True)

    # Evaluate correlation & out-of-sample residual gain vs static Jev 3 km wet prior
    neon = ta.build_table()
    # Load static Jev 3 km wet scores from jev_dual_rgb.jsonl
    static_wet: Dict[str, float] = {}
    dual_cache = HERE / "cache" / "jev_dual_rgb.jsonl"
    if dual_cache.exists():
        for line in dual_cache.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") == "neon":
                ans = r.get("answers") or {}
                static_wet[r["site"]] = float((ans.get("ctx_freshwater_wetland") or {}).get("noul", 0.0))

    # Compute NEON site-level mean log catches and OOF Domain-CV residuals per guild
    doms = neon["site"].map(NEON_DOMAIN).to_numpy()
    site_obs: Dict[str, Dict[str, float]] = {}
    site_res: Dict[str, Dict[str, float]] = {g: {} for g in ta.TARGETS}
    for g in ta.TARGETS:
        oof_log, _, _ = ta.held_out_hurdle_ensemble(neon, g, river=(g == "floodwater"), groups=doms, n_splits=5)
        y_log = np.log(neon[g].to_numpy() + ta.FLOOR)
        for sk, idx in neon.groupby("site").indices.items():
            site_obs.setdefault(sk, {})[g] = float(y_log[idx].mean())
            site_res[g][sk] = float((y_log[idx].mean() - oof_log[idx].mean()) / math.log(2.0))

    common = sorted(sk for sk in cached if sk in site_obs)
    perm = np.array([float(((cached[sk]["answers"] or {}).get("permanent_wetland") or {}).get("noul", 0.0)) for sk in common])
    ephem = np.array([float(((cached[sk]["answers"] or {}).get("ephemeral_flood_drying") or {}).get("noul", 0.0)) for sk in common])
    drought = np.array([float(((cached[sk]["answers"] or {}).get("summer_drought_stress") or {}).get("noul", 0.0)) for sk in common])
    swet = np.array([static_wet.get(sk, float("nan")) for sk in common])
    valid_s = np.isfinite(swet)

    report = {"sites_scored": len(common), "correlations": {}, "per_site": {}}
    for sk in common:
        ans = cached[sk]["answers"] or {}
        report["per_site"][sk] = {
            "permanent_wetland": round(float((ans.get("permanent_wetland") or {}).get("noul", 0.0)), 3),
            "ephemeral_flood_drying": round(float((ans.get("ephemeral_flood_drying") or {}).get("noul", 0.0)), 3),
            "summer_drought_stress": round(float((ans.get("summer_drought_stress") or {}).get("noul", 0.0)), 3),
            "regime": (ans.get("hydrologic_regime") or {}).get("choice"),
            "static_3km_wet": round(static_wet.get(sk, -1.0), 3),
        }

    print(f"\n=== Phase 2B Seasonal Wet-vs-Dry Jev Pilot ({len(common)} NEON sites) ===")
    print(f"{'Guild':<12} | {'r(obs,perm)':>11} {'r(obs,ephem)':>12} {'r(obs,static)':>13} | {'r(res,perm)':>11} {'r(res,ephem)':>12} {'r(res,static)':>13}")
    for g in ta.TARGETS:
        obs_v = np.array([site_obs[sk][g] for sk in common])
        res_v = np.array([site_res[g][sk] for sk in common])
        c = {
            "r_obs_perm": round(spearman(obs_v, perm), 3),
            "r_obs_ephem": round(spearman(obs_v, ephem), 3),
            "r_obs_drought": round(spearman(obs_v, drought), 3),
            "r_obs_static_wet": round(spearman(obs_v[valid_s], swet[valid_s]), 3),
            "r_res_perm": round(spearman(res_v, perm), 3),
            "r_res_ephem": round(spearman(res_v, ephem), 3),
            "r_res_static_wet": round(spearman(res_v[valid_s], swet[valid_s]), 3),
        }
        report["correlations"][g] = c
        print(
            f"{g:<12} | {c['r_obs_perm']:>+11.3f} {c['r_obs_ephem']:>+12.3f} {c['r_obs_static_wet']:>+13.3f} | "
            f"{c['r_res_perm']:>+11.3f} {c['r_res_ephem']:>+12.3f} {c['r_res_static_wet']:>+13.3f}"
        )

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {OUT_PATH.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
