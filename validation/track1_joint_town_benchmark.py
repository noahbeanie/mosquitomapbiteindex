"""Track 1 Benchmark: Joint Wildland (NEON) + Municipal Town 2-Stage Hurdle GBDT.

Tests whether training our regularized, site-balanced 2-stage Hurdle GBDT jointly on
46 NEON wildland sites PLUS the other 13 US municipal CO2 trap networks improves
strictly held-out town timing (Row 5) and level error (Row 6) without hurting
NEON 20-Domain Spatial Block CV (Rows 2, 4, 4b).

Compares 4 clean variants strictly out-of-sample (Leave-One-Town-Out CV + NEON Domain CV):
  0_wildland_only_hurdle  : current packaged Hurdle trained on NEON only (+ habitat priors)
  1_joint_hurdle_no_flag  : Hurdle trained on NEON + 13 towns (balanced weight=120/network)
  2_joint_hurdle_with_flag: same with explicit is_town flag (1 on towns, 0 on wildland)
  3_joint_hurdle_debiased : joint Hurdle trained on habitat-debiased targets (y / mult),
                            then multiplied by habitat prior at inference time

Usage:
    .venv/bin/python validation/track1_joint_town_benchmark.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import score_points_habitat as sph  # noqa: E402
import town_networks_test as tnt  # noqa: E402
import train_abundance as ta  # noqa: E402
from fetch_vecdyn import catalogue, centre  # noqa: E402
from mosquitomap import activity, habitat, learned  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402
from mosquitomap.guilds import CULEX, FLOODWATER  # noqa: E402
from neon_common import NEON_DOMAIN, load_sites, spearman  # noqa: E402
from phase2_metro_rosette import aggregate_rosette, load_jev_cache, slugify  # noqa: E402

OUT_PATH = HERE / "results" / "track1_joint_town_benchmark.json"


def build_town_frames_with_habitat() -> Tuple[Dict[str, pd.DataFrame], Dict[str, Dict[str, float]]]:
    by_net: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for e in catalogue():
        by_net[e["network"]].append(e)
    kept = tnt.saved_nightly()
    rosette_cache = load_jev_cache()

    frames: Dict[str, pd.DataFrame] = {}
    mults_by_town: Dict[str, Dict[str, float]] = {}
    for name, entries in sorted(by_net.items()):
        obs = kept.get(name) or {}
        if len(obs) < tnt.MIN_NIGHTS:
            continue
        days, _ = tnt.weather_for(name)
        if not days:
            continue
        lat, lon = centre(entries)
        water = water_balance(days, lat)
        sim = simulate_all(days, lat, water=water)
        climate = learned.climate_from_days(days, lat=lat)
        river = learned.flow_ranks(tnt.load_flow(name))
        builder = learned.FeatureBuilder(days, lat, climate, water, sim, river)
        idx = {d.day: i for i, d in enumerate(days)}
        recs = []
        for night, vals in sorted(obs.items()):
            i = idx.get(night)
            if i is None:
                continue
            row = builder.row(i)
            if row is None:
                continue
            row["site"] = name
            row["is_town"] = 1.0
            for g in ta.TARGETS:
                row[g] = vals[g] / tnt.NIGHT_HOURS
                curve = FLOODWATER if g in ("floodwater", "snowmelt") else CULEX
                row[f"thermal_{g}"] = round(activity.thermal_factor(curve, row["t_night"]), 6)
            recs.append(row)
        if len(recs) >= tnt.MIN_NIGHTS:
            frames[name] = pd.DataFrame.from_records(recs)
            slug = slugify(name)
            ckey = f"town-{slug}-c"
            if ckey in rosette_cache and all(f"town-{slug}-{d}" in rosette_cache for d in ("n", "s", "e", "w")):
                cf = sph.extract_compact(rosette_cache[ckey]["answers"])
                rf = [sph.extract_compact(rosette_cache[f"town-{slug}-{d}"]["answers"]) for d in ("n", "s", "e", "w")]
                feat = aggregate_rosette(cf, rf, "p75")
                mults_by_town[name] = habitat.guild_multipliers(lat, lon, annual_precip_mm=climate.annual_precip_mm, habitat=feat)
            else:
                mults_by_town[name] = habitat.guild_multipliers(lat, lon, annual_precip_mm=climate.annual_precip_mm)
    return frames, mults_by_town


def fit_predict_hurdle(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    guild: str,
    members: List[List[str]],
    y_col: str,
) -> Tuple[np.ndarray, float]:
    y_raw = tr_df[y_col].to_numpy()
    y_pos = (y_raw > 0.0).astype(int)
    w = ta.site_weights(tr_df)
    pos_m = y_raw > 0.0

    tp_list, tm_list, tr_lp_list = [], [], []
    for names in members:
        X_tr = np.column_stack([tr_df[f"thermal_{guild}" if n == "thermal" else n].to_numpy() for n in names])
        X_te = np.column_stack([te_df[f"thermal_{guild}" if n == "thermal" else n].to_numpy() for n in names])
        clf = HistGradientBoostingClassifier(**ta.HURDLE_SETTINGS).fit(X_tr, y_pos, sample_weight=w)
        reg = HistGradientBoostingRegressor(**ta.HURDLE_SETTINGS).fit(X_tr[pos_m], np.log(y_raw[pos_m]), sample_weight=w[pos_m])
        tp_list.append(clf.predict_proba(X_te)[:, 1])
        tm_list.append(reg.predict(X_te))
        tr_lp_list.append(reg.predict(X_tr))

    # Positive Duan smearing on training positives (simple consistent estimate across variants)
    lp_tr_avg = np.mean(tr_lp_list, axis=0)
    sm = ta.positive_smear(y_raw, lp_tr_avg)
    pred = np.mean(tp_list, axis=0) * sm * np.exp(np.mean(tm_list, axis=0))
    return pred, sm


def main() -> None:
    print("Loading NEON (46 sites) + 14 US town networks with 5-tile rosette habitat priors...", flush=True)
    neon = ta.build_table()
    neon["is_town"] = 0.0
    towns, mults_by_town = build_town_frames_with_habitat()
    town_names = sorted(towns.keys())
    print(f"Loaded {len(neon)} NEON rows + {len(towns)} town networks ({sum(len(df) for df in towns.values())} town nights)", flush=True)

    # Also build NEON habitat multipliers (using static 3km Jev where available, else neutral)
    neon_mults: Dict[str, Dict[str, float]] = {}
    dual_cache = HERE / "cache" / "jev_dual_rgb.jsonl"
    neon_wet: Dict[str, float] = {}
    if dual_cache.exists():
        for line in dual_cache.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") == "neon":
                neon_wet[r["site"]] = float(((r.get("answers") or {}).get("ctx_freshwater_wetland") or {}).get("noul", 0.0))
    for s in load_sites():
        w = neon_wet.get(s.key)
        neon_mults[s.key] = habitat.guild_multipliers(s.lat, s.lon, annual_precip_mm=1000.0, habitat={"wet": w, "oasis": 0.0, "urban": 0.0}) if w is not None else {g: 1.0 for g in ta.TARGETS}

    # Pre-attach habitat-debiased targets
    for g in ta.TARGETS:
        neon[f"{g}_deb"] = neon[g] / neon["site"].map(lambda s: neon_mults.get(s, {}).get(g, 1.0))
        for tn, df in towns.items():
            df[f"{g}_deb"] = df[g] / mults_by_town[tn][g]

    variants = (
        ("0_wildland_only_hurdle", False, False, False),
        ("1_joint_hurdle_no_flag", True, False, False),
        ("2_joint_hurdle_with_flag", True, True, False),
        ("3_joint_hurdle_debiased", True, True, True),
    )

    all_town_df = pd.concat([towns[t] for t in town_names], ignore_index=True)
    doms = neon["site"].map(NEON_DOMAIN).to_numpy()
    lats = {s.key: s.lat for s in load_sites()}
    report: Dict[str, Dict] = {}

    for vname, use_towns, use_flag, debias in variants:
        print(f"\n=== {vname} ===", flush=True)
        town_timings_all, town_levels_all = [], []
        by_guild_town: Dict[str, Dict[str, float]] = {}
        neon_cv_summary: Dict[str, Dict[str, float]] = {}

        for g in ta.TARGETS:
            base_members = learned.river_members(g) if g == "floodwater" else learned.GUILD_MEMBERS[g]
            members = [list(m) + (["is_town"] if use_flag else []) for m in base_members]
            y_col = f"{g}_deb" if debias else g

            # 1. Strict Town-Held-Out CV on all 14 towns (fit once on NEON for baseline;
            #    5-fold whole-town GroupKFold for joint models — every town 100% unseen when scored!)
            g_timings, g_levels = [], []
            qual_towns = [tn for tn in town_names if towns[tn][g].mean() * tnt.NIGHT_HOURS >= tnt.MIN_CATCH]
            if not use_towns:
                all_q = pd.concat([towns[tn].assign(_tn=tn) for tn in qual_towns], ignore_index=True)
                preds_all, _ = fit_predict_hurdle(neon, all_q, g, members, y_col)
                all_q["_pred"] = preds_all
                for tn in qual_towns:
                    sub = all_q[all_q["_tn"] == tn]
                    pred = sub["_pred"].to_numpy() * mults_by_town[tn][g]
                    obs = sub[g].to_numpy()
                    g_timings.append(spearman(obs, pred))
                    g_levels.append(abs(float(np.log2((pred.mean() + ta.FLOOR) / (obs.mean() + ta.FLOOR)))))
            else:
                # Partition all 14 towns into 5 disjoint folds so every held-out town is 100% unseen
                fold_map = {tn: i % 5 for i, tn in enumerate(town_names)}
                for fold in range(5):
                    te_names = [tn for tn in qual_towns if fold_map[tn] == fold]
                    if not te_names:
                        continue
                    tr_towns = [towns[tn] for tn in town_names if fold_map[tn] != fold]
                    tr = pd.concat([neon] + tr_towns, ignore_index=True)
                    te_df = pd.concat([towns[tn].assign(_tn=tn) for tn in te_names], ignore_index=True)
                    preds_te, _ = fit_predict_hurdle(tr, te_df, g, members, y_col)
                    te_df["_pred"] = preds_te
                    for tn in te_names:
                        sub = te_df[te_df["_tn"] == tn]
                        pred = sub["_pred"].to_numpy() * mults_by_town[tn][g]
                        obs = sub[g].to_numpy()
                        g_timings.append(spearman(obs, pred))
                        g_levels.append(abs(float(np.log2((pred.mean() + ta.FLOOR) / (obs.mean() + ta.FLOOR)))))

            town_timings_all.extend(g_timings)
            town_levels_all.extend(g_levels)
            by_guild_town[g] = {
                "timing_med": round(float(np.median(g_timings)), 3) if g_timings else float("nan"),
                "level_med": round(float(np.median(g_levels)), 3) if g_levels else float("nan"),
                "n_series": len(g_timings),
            }

            # 2. 5-Fold NEON Domain-Block CV (training on 4 NEON folds + all towns if joint)
            oof_lin = np.zeros(len(neon))
            for tr_i, te_i in GroupKFold(n_splits=5).split(neon, groups=doms):
                tr_n = neon.iloc[tr_i]
                te_n = neon.iloc[te_i]
                tr_full = pd.concat([tr_n, all_town_df], ignore_index=True) if use_towns else tr_n
                pred_n, _ = fit_predict_hurdle(tr_full, te_n, g, members, y_col)
                oof_lin[te_i] = pred_n
            ev = ta.evaluate(neon, g, np.log(oof_lin + ta.FLOOR), lats)
            neon_cv_summary[g] = {
                "within": round(ev["within_site"], 3),
                "warm": round(ev["warm_season"], 3),
                "rank": round(ev["between_sites"], 3),
                "level_med": round(ev["level_error_doublings_median"], 2),
            }
            print(
                f"  {g:11s} | NEON yr={ev['within_site']:.3f} warm={ev['warm_season']:.3f} rank={ev['between_sites']:.3f} "
                f"| LOTO TOWN time={by_guild_town[g]['timing_med']:.3f} lvl={by_guild_town[g]['level_med']:.2f}d",
                flush=True,
            )

        pooled = {
            "town_timing_median": round(float(np.median(town_timings_all)), 3),
            "town_level_median": round(float(np.median(town_levels_all)), 3),
            "town_level_mean": round(float(np.mean(town_levels_all)), 3),
            "town_level_p90": round(float(np.percentile(town_levels_all, 90)), 2),
        }
        print(
            f"  >> POOLED 40 TOWN SERIES: timing med={pooled['town_timing_median']:.3f} | "
            f"level med={pooled['town_level_median']:.3f}d mean={pooled['town_level_mean']:.3f}d p90={pooled['town_level_p90']:.2f}d",
            flush=True,
        )
        report[vname] = {"pooled_town": pooled, "by_guild_town": by_guild_town, "neon_domain_cv": neon_cv_summary}

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {OUT_PATH.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
