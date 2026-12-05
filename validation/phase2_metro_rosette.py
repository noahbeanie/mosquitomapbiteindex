"""Phase 2A: 5-Tile Metro Rosette Aerial Habitat Benchmark & Anchor Enrichment.

City-center 3 km tiles frequently land on downtown concrete (urban >= 2.5), missing
irrigated suburban lawns/canals (Salt Lake City, Riverside, Boise, Fresno) and perimeter
bayous/marshes (New Orleans, Miami, Minneapolis) 5-8 km outside City Hall.

This script:
  1. (--benchmark) Fetches a 5-tile rosette (center + N/S/E/W at 6 km) for all 14 unseen
     US municipal CO2 trap networks, scores them with TypeSafe Jev (exact 7 validated
     questions from score_points_habitat.py), and benchmarks aggregation rules strictly
     zero-shot against town_networks_test.py.
  2. (--expand-anchors) Once an aggregation rule is verified, scores the 4 suburban ring
     tiles for key dense-urban / arid-West anchor cities in web/data/points.json and
     exports updated mosquitomap/data/habitat_priors.json.

Usage:
    .venv/bin/python validation/phase2_metro_rosette.py --benchmark
    .venv/bin/python validation/phase2_metro_rosette.py --expand-anchors --agg p75
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import score_points_habitat as sph  # noqa: E402
import town_networks_test as tnt  # noqa: E402
from fetch_vecdyn import catalogue, centre  # noqa: E402
from mosquitomap import habitat, learned  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402
from train_abundance import FLOOR  # noqa: E402

ROSETTE_TILE_DIR = HERE / "cache" / "rosette_3km"
ROSETTE_JEV_CACHE = HERE / "cache" / "rosette_jev_3km.jsonl"
OUT_BENCH = HERE / "results" / "phase2_metro_rosette_benchmark.json"
RING_KM = 6.0

OFFSETS = (
    ("c", 0.0, 0.0),
    ("n", RING_KM, 0.0),
    ("s", -RING_KM, 0.0),
    ("e", 0.0, RING_KM),
    ("w", 0.0, -RING_KM),
)


def offset_latlon(lat: float, lon: float, north_km: float, east_km: float) -> Tuple[float, float]:
    dlat = north_km / 111.32
    dlon = east_km / (111.32 * max(0.2, math.cos(math.radians(lat))))
    return round(lat + dlat, 5), round(lon + dlon, 5)


def slugify(name: str) -> str:
    return "".join(c.lower() if c.isalnum() else "-" for c in name).strip("-")


def fetch_rosette_tile(tile_id: str, lat: float, lon: float) -> Tuple[str, bool, str]:
    ROSETTE_TILE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ROSETTE_TILE_DIR / f"{tile_id}.jpg"
    if out_path.exists() and out_path.stat().st_size > 4000:
        return tile_id, True, "cached"
    cos_lat = max(0.2, math.cos(math.radians(lat)))
    dlat = sph.HALF_M / 111320.0
    dlon = sph.HALF_M / (111320.0 * cos_lat)
    urls = [
        sph.ESRI_URL.format(xmin=lon - dlon, ymin=lat - dlat, xmax=lon + dlon, ymax=lat + dlat),
        sph.NAIP_URL.format(xmin=lon - dlon, ymin=lat - dlat, xmax=lon + dlon, ymax=lat + dlat),
    ]
    last_err = "unknown"
    for url in urls:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "MosquitoMap.US-research/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
                if len(data) > 4000 and data[:2] == b"\xff\xd8":
                    out_path.write_bytes(data)
                    return tile_id, True, f"ok ({len(data)} B)"
            except Exception as exc:
                last_err = str(exc)
                time.sleep(1.5 * (attempt + 1))
    return tile_id, False, last_err


def load_jev_cache() -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    if ROSETTE_JEV_CACHE.exists():
        for line in ROSETTE_JEV_CACHE.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["id"]] = rec
    return out


def score_tiles_jev(tiles: List[Dict], api_key: str) -> Dict[str, Dict]:
    cached = load_jev_cache()
    todo = [t for t in tiles if t["id"] not in cached]
    if not todo:
        print(f"All {len(tiles)} rosette tiles already Jev-scored in cache.", flush=True)
        return cached

    print(f"Fetching {len(todo)} rosette tiles...", flush=True)
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(fetch_rosette_tile, t["id"], t["lat"], t["lon"]) for t in todo]
        ok = 0
        for f in as_completed(futs):
            tid, success, msg = f.result()
            if success:
                ok += 1
            else:
                print(f"  WARN tile {tid} failed: {msg}", flush=True)
    print(f"Tiles ready: {ok}/{len(todo)}", flush=True)

    ready = [t for t in todo if (ROSETTE_TILE_DIR / f"{t['id']}.jpg").exists()]
    print(f"Scoring {len(ready)} tiles via TypeSafe Jev...", flush=True)
    tok_in = 0

    def _call(t: Dict) -> Dict:
        img_path = ROSETTE_TILE_DIR / f"{t['id']}.jpg"
        import uuid as _uuid
        ref = f"ctx-{_uuid.uuid4().hex[:10]}"
        req_obj = {
            "model": sph.TYPESAFE_MODEL,
            "state": {"context_rgb": ref, "scale_note": sph.SCALE_NOTE},
            "assets": {ref: {"type": "image", "part": "ctx_jpg"}},
            "questions": sph.QUESTIONS,
        }
        body, ctype = sph._multipart_one_image(req_obj, "ctx_jpg", img_path.read_bytes(), img_path.name)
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
                return {
                    "id": t["id"], "base_id": t["base_id"], "dir": t["dir"],
                    "lat": t["lat"], "lon": t["lon"], "model": res.get("model"),
                    "usage": res.get("usage"), "answers": res.get("answers"),
                }
            except Exception as exc:
                last_exc = exc
                time.sleep(2.0 * (attempt + 1))
        raise last_exc

    with ThreadPoolExecutor(max_workers=8) as ex, open(ROSETTE_JEV_CACHE, "a", encoding="utf-8") as fh:
        futs = {ex.submit(_call, t): t for t in ready}
        done = 0
        for f in as_completed(futs):
            t = futs[f]
            try:
                rec = f.result()
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                cached[rec["id"]] = rec
                tok_in += int((rec.get("usage") or {}).get("input_tokens", 0))
                done += 1
                if done % 25 == 0 or done == len(ready):
                    print(f"  Jev scored {done}/{len(ready)} (tokens_in={tok_in:,})", flush=True)
            except Exception as exc:
                print(f"  ERR Jev {t['id']}: {exc}", flush=True)
    return cached


def aggregate_rosette(center_feat: Dict[str, float], ring_feats: List[Dict[str, float]], mode: str) -> Dict[str, float]:
    all_f = [center_feat] + ring_feats
    keys = ("wet", "oasis", "arid", "tidal", "canals", "ret_ponds", "urban")
    if mode == "center_only":
        return dict(center_feat)
    if mode == "mean":
        return {k: round(float(np.mean([f[k] for f in all_f])), 3) for k in keys}
    if mode == "p75":
        # 75th percentile (2nd highest of 5 tiles) for habitat features; mean for urban/arid
        out = {}
        for k in keys:
            vals = sorted(f[k] for f in all_f)
            if k in ("urban", "arid"):
                out[k] = round(float(np.mean(vals)), 3)
            else:
                out[k] = round(float(np.percentile(vals, 75)), 3)
        return out
    if mode == "ring_oasis_only":
        # Keep center for wet/tidal/etc., but use 75th percentile of 5 tiles ONLY for oasis/canals/ret_ponds
        out = dict(center_feat)
        for k in ("oasis", "canals", "ret_ponds"):
            out[k] = round(float(np.percentile([f[k] for f in all_f], 75)), 3)
        return out
    if mode == "max":
        out = {}
        for k in keys:
            vals = [f[k] for f in all_f]
            out[k] = round(float(np.mean(vals) if k in ("urban", "arid") else max(vals)), 3)
        return out
    raise ValueError(mode)


def run_benchmark(api_key: str) -> None:
    by_network: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for e in catalogue():
        by_network[e["network"]].append(e)
    kept = tnt.saved_nightly()

    # Identify all CO2 networks with >= 40 nights & weather
    town_meta: Dict[str, Dict] = {}
    tiles: List[Dict] = []
    for name, entries in sorted(by_network.items()):
        obs = kept.get(name) or {}
        if len(obs) < tnt.MIN_NIGHTS:
            continue
        days, src = tnt.weather_for(name)
        if not days:
            continue
        lat, lon = centre(entries)
        slug = slugify(name)
        town_meta[name] = {"slug": slug, "lat": lat, "lon": lon, "days": days, "obs": obs, "entries": entries}
        for dcode, nk, ek in OFFSETS:
            tlat, tlon = offset_latlon(lat, lon, nk, ek)
            tiles.append({"id": f"town-{slug}-{dcode}", "base_id": slug, "dir": dcode, "lat": tlat, "lon": tlon})

    print(f"Found {len(town_meta)} CO2 validation town networks ({len(tiles)} rosette tiles).", flush=True)
    cached = score_tiles_jev(tiles, api_key)

    # Precompute base (habitat={}) catches for every town so we can compare aggregation rules fast
    town_base: Dict[str, Dict] = {}
    for name, meta in town_meta.items():
        days = meta["days"]
        lat = meta["lat"]
        water = water_balance(days, lat)
        sim = simulate_all(days, lat, water=water)
        climate = learned.climate_from_days(days, lat=lat)
        river = learned.flow_ranks(tnt.load_flow(name))
        # Neutral catch (no habitat multiplier)
        catch0 = learned.predict_catch(days, lat, climate, water, sim, first=0, river=river)
        idx = {d.day: i for i, d in enumerate(days)}
        obs_by_g: Dict[str, List[float]] = {g: [] for g in tnt.GUILDS}
        base_by_g: Dict[str, List[float]] = {g: [] for g in tnt.GUILDS}
        for night, vals in sorted(meta["obs"].items()):
            i = idx.get(night)
            if i is None or any(catch0[g][i] is None for g in tnt.GUILDS):
                continue
            for g in tnt.GUILDS:
                obs_by_g[g].append(vals[g] / tnt.NIGHT_HOURS)
                base_by_g[g].append(catch0[g][i])
        slug = meta["slug"]
        c_feat = sph.extract_compact(cached[f"town-{slug}-c"]["answers"])
        r_feats = [sph.extract_compact(cached[f"town-{slug}-{d}"]["answers"]) for d in ("n", "s", "e", "w")]
        town_base[name] = {
            "lat": lat, "lon": meta["lon"], "precip": climate.annual_precip_mm,
            "obs": {g: np.array(obs_by_g[g]) for g in tnt.GUILDS},
            "base": {g: np.array(base_by_g[g]) for g in tnt.GUILDS},
            "center": c_feat, "ring": r_feats,
        }

    # Print town center vs rosette summary
    print("\nTown Rosette Habitat Features (center -> p75 across 5 tiles):")
    for name, tb in sorted(town_base.items()):
        c = tb["center"]
        p75 = aggregate_rosette(c, tb["ring"], "p75")
        print(
            f"  {name:<30s} precip={tb['precip']:5.0f}mm | "
            f"wet {c['wet']:.2f}->{p75['wet']:.2f}  oasis {c['oasis']:.2f}->{p75['oasis']:.2f}  "
            f"urban {c['urban']:.1f}->{p75['urban']:.1f}"
        )

    modes = ("no_habitat", "packaged_lookup", "center_only", "mean", "p75", "ring_oasis_only", "max")
    summary: Dict[str, Dict] = {}
    print("\n=== Zero-Shot 14-Town Level Error Benchmark (40 town-guild series) ===")
    for mode in modes:
        all_errs, arid_errs, humid_errs = [], [], []
        per_town_signed: Dict[str, Dict[str, float]] = {}
        for name, tb in sorted(town_base.items()):
            if mode == "no_habitat":
                mults = {g: 1.0 for g in tnt.GUILDS}
            elif mode == "packaged_lookup":
                mults = habitat.guild_multipliers(tb["lat"], tb["lon"], annual_precip_mm=tb["precip"])
            else:
                feat = aggregate_rosette(tb["center"], tb["ring"], mode)
                mults = habitat.guild_multipliers(tb["lat"], tb["lon"], annual_precip_mm=tb["precip"], habitat=feat)
            per_town_signed[name] = {}
            for g in tnt.GUILDS:
                obs = tb["obs"][g]
                if obs.mean() * tnt.NIGHT_HOURS < tnt.MIN_CATCH:
                    continue
                pred = tb["base"][g] * mults[g]
                err = float(np.log2((pred.mean() + FLOOR) / (obs.mean() + FLOOR)))
                per_town_signed[name][g] = round(err, 2)
                all_errs.append(abs(err))
                if tb["precip"] < 600.0:
                    arid_errs.append(abs(err))
                else:
                    humid_errs.append(abs(err))
        summary[mode] = {
            "all_median": round(float(np.median(all_errs)), 3),
            "all_mean": round(float(np.mean(all_errs)), 3),
            "all_p90": round(float(np.percentile(all_errs, 90)), 3),
            "arid_median": round(float(np.median(arid_errs)), 3),
            "arid_mean": round(float(np.mean(arid_errs)), 3),
            "humid_median": round(float(np.median(humid_errs)), 3),
            "humid_mean": round(float(np.mean(humid_errs)), 3),
            "per_town": per_town_signed,
        }
        s = summary[mode]
        print(
            f"  {mode:<16s} | ALL med={s['all_median']:.3f}d mean={s['all_mean']:.3f}d p90={s['all_p90']:.2f}d | "
            f"ARID med={s['arid_median']:.3f}d mean={s['arid_mean']:.3f}d | HUMID med={s['humid_median']:.3f}d"
        )

    OUT_BENCH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nwrote {OUT_BENCH.relative_to(ROOT)}", flush=True)


def expand_anchors(api_key: str, agg_mode: str, max_cities: int) -> None:
    """Score 4 suburban ring tiles (N/S/E/W at 6 km) for dense urban & arid-West anchor cities."""
    targets = sph.load_targets()
    prior_data = json.loads(sph.OUT_PATH.read_text())
    by_id = {p["id"]: p for p in prior_data["points"]}
    arid_states = {"AZ", "CA", "CO", "ID", "NM", "NV", "OR", "TX", "UT", "WA", "WY"}

    # Select cities where downtown center tile is dense urban core (urban >= 2.5) OR in arid/semi-arid West
    chosen = []
    for t in targets:
        p = by_id.get(t["id"])
        if not p:
            continue
        if t["id"].startswith("park-"):
            continue  # National Parks are wildland anchors, not urban downtowns
        if p["urban"] >= 2.5 or t.get("state") in arid_states:
            chosen.append(t)
    # Sort by urban intensity descending so densest downtowns are prioritized if capped
    chosen.sort(key=lambda t: (-by_id[t["id"]]["urban"], t["id"]))
    if max_cities > 0:
        chosen = chosen[:max_cities]

    ring_tiles: List[Dict] = []
    for t in chosen:
        for dcode, nk, ek in OFFSETS[1:]:  # N, S, E, W (center already in points_jev_3km.jsonl!)
            tlat, tlon = offset_latlon(t["lat"], t["lon"], nk, ek)
            ring_tiles.append({"id": f"pt-{t['id']}-{dcode}", "base_id": t["id"], "dir": dcode, "lat": tlat, "lon": tlon})

    print(f"Expanding {len(chosen)} metro anchors with {len(ring_tiles)} suburban 6 km ring tiles...", flush=True)
    cached = score_tiles_jev(ring_tiles, api_key)

    # Rebuild points list using center from points_jev_3km.jsonl + ring tiles from rosette cache
    center_jev = {}
    for line in sph.JEV_CACHE.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            center_jev[rec["id"]] = sph.extract_compact(rec["answers"])

    updated = 0
    new_points = []
    for p in prior_data["points"]:
        pid = p["id"]
        c_feat = center_jev.get(pid, {k: p[k] for k in ("wet", "oasis", "arid", "tidal", "canals", "ret_ponds", "urban")})
        r_keys = [f"pt-{pid}-{d}" for d in ("n", "s", "e", "w")]
        if all(k in cached for k in r_keys):
            r_feats = [sph.extract_compact(cached[k]["answers"]) for k in r_keys]
            merged = aggregate_rosette(c_feat, r_feats, agg_mode)
            new_points.append({"id": pid, "lat": p["lat"], "lon": p["lon"], **merged})
            updated += 1
        else:
            new_points.append(p)

    prior_data["points"] = new_points
    prior_data["rosette_anchors_updated"] = updated
    prior_data["rosette_aggregation"] = agg_mode
    prior_data["rosette_radius_km"] = RING_KM
    sph.OUT_PATH.write_text(json.dumps(prior_data, separators=(",", ":")) + "\n")
    print(f"Updated {updated}/{len(new_points)} points in {sph.OUT_PATH.relative_to(ROOT)} (agg={agg_mode})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--expand-anchors", action="store_true")
    ap.add_argument("--agg", default="ring_oasis_only")
    ap.add_argument("--max-cities", type=int, default=0)
    args = ap.parse_args()

    api_key = sph.load_typesafe_key()
    if not api_key:
        raise SystemExit("TYPESAFE_API_KEY not set")
    if args.benchmark:
        run_benchmark(api_key)
    if args.expand_anchors:
        expand_anchors(api_key, args.agg, args.max_cities)


if __name__ == "__main__":
    main()
