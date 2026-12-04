"""Stage 3B: Head-to-head evaluation of Jev aerial microhabitat features vs. physical DEM HAND proxy,
ESA WorldCover, NWI wetlands, and MODIS summer greenness across NEON plots and 14 unseen US towns.
"""
from __future__ import annotations

import json
import math
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, LeaveOneOut

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from jev_microhabitat_discovery import JEV_CACHE, MANIFEST_PATH, QUESTIONS, extract_features  # noqa: E402
from neon_common import spearman  # noqa: E402

DEM_CACHE = HERE / "cache" / "naip" / "dem_hand_proxy.json"
OUT_PATH = HERE / "results" / "stage3b_microhabitat_benchmark.json"


def load_neon_relative_elevation() -> Dict[str, Dict[str, float]]:
    """Exact surveyed elevation & within-site height above lowest plot (HAND proxy) from neon_plots.csv."""
    df = pd.read_csv(HERE / "data" / "neon_plots.csv")
    site_min = df.groupby("site")["elevation"].transform("min")
    site_mean = df.groupby("site")["elevation"].transform("mean")
    site_span = df.groupby("site")["elevation"].transform(lambda s: s.max() - s.min())
    df["hand_proxy_m"] = df["elevation"] - site_min
    df["depression_m"] = site_mean - df["elevation"]
    df["relief_m"] = site_span
    out: Dict[str, Dict[str, float]] = {}
    for _, r in df.iterrows():
        out[str(r["plot"])] = {
            "elev_m": float(r["elevation"]),
            "hand_proxy_m": float(r["hand_proxy_m"]),
            "depression_m": float(r["depression_m"]),
            "relief_m": float(r["relief_m"]),
        }
    return out


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    jev_by_id = {r["tile_id"]: r for r in (json.loads(l) for l in JEV_CACHE.read_text().splitlines() if l.strip())}
    neon_elev = load_neon_relative_elevation()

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
        row = {**item, **extract_features(rec["answers"])}
        if item["kind"] == "neon_plot":
            loc = item["location"]
            row.update(neon_elev.get(loc, {}))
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
            town_rows.append(row)

    df_neon = pd.DataFrame(neon_rows)
    df_town = pd.DataFrame(town_rows)
    jev_cols = [c for c in df_neon.columns if c.startswith("jev_")]
    wc_cols = [c for c in df_neon.columns if c.startswith("wc_")]
    nwi_cols = [c for c in df_neon.columns if c.startswith("nwi_")]
    dem_cols = ["hand_proxy_m", "depression_m", "relief_m"]

    report: Dict = {"neon_within_site": {}, "neon_domain_cv": {}, "town_loto_cv": {}}

    # 1. Within-site contrast: relative elevation (HAND proxy) vs Jev vs WorldCover vs NWI
    pairs = []
    for site, grp in df_neon.groupby("site"):
        if set(grp["stratum"]) == {"low", "high"}:
            lo = grp[grp["stratum"] == "low"].iloc[0]
            hi = grp[grp["stratum"] == "high"].iloc[0]
            if hi["total_catch"] > lo["total_catch"] * 1.5:
                pairs.append((site, lo, hi))
    print(f"1. NEON within-site contrast (n={len(pairs)} site pairs):")
    for col in ["jev_linear_waterway", "jev_standing_water_visible", "jev_arid_bare_surround",
                "hand_proxy_m", "depression_m", "wc_water", "nwi_emergent_share"]:
        diffs = [float(hi[col] - lo[col]) for _, lo, hi in pairs if pd.notna(hi.get(col)) and pd.notna(lo.get(col))]
        report["neon_within_site"][col] = {"mean_hi_minus_lo": float(np.mean(diffs)), "hi_gt_lo": float(np.mean([d > 0 for d in diffs]))}
        print(f"  {col:30s}: mean(hi-lo)={np.mean(diffs):+7.3f}  hi>lo={np.mean([d > 0 for d in diffs]):.1%}")

    # 2. NEON 5-fold Domain CV
    y = np.log(df_neon["total_catch"].to_numpy() + 0.05)
    groups = df_neon["group"].to_numpy()
    gkf = GroupKFold(n_splits=5)
    print("\n2. NEON 5-fold Domain-Block CV (Ridge, alpha=10):")
    for name, cols in [
        ("WorldCover_only", wc_cols),
        ("Elev_HAND_only", dem_cols),
        ("Jev_only", jev_cols),
        ("WorldCover+NWI", wc_cols + nwi_cols),
        ("WorldCover+NWI+Elev", wc_cols + nwi_cols + dem_cols),
        ("WorldCover+NWI+Jev", wc_cols + nwi_cols + jev_cols),
        ("WorldCover+NWI+Elev+Jev", wc_cols + nwi_cols + dem_cols + jev_cols),
    ]:
        X = df_neon[cols].fillna(0.0).to_numpy()
        preds = np.zeros_like(y)
        for tr, te in gkf.split(X, y, groups):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            preds[te] = Ridge(alpha=10.0).fit((X[tr] - mu) / sd, y[tr]).predict((X[te] - mu) / sd)
        rho, mae = spearman(y, preds), float(np.mean(np.abs(y - preds)))
        report["neon_domain_cv"][name] = {"spearman": rho, "mae_log": mae}
        print(f"  {name:24s}: Spearman={rho:+.3f}  MAE(log)={mae:.3f}")

    # 3. 14 Unseen US Towns Leave-One-Town-Out CV predicting remaining Hurdle signed gap!
    agg = {c: "mean" for c in jev_cols + ["green_summer", "green_summer_share"]}
    agg["mean_signed_gap"] = "first"
    tdf = df_town.groupby("site").agg(agg).reset_index()
    yt = tdf["mean_signed_gap"].to_numpy()
    loo = LeaveOneOut()
    print(f"\n3. 14 Unseen US Towns — Leave-One-Town-Out CV predicting Hurdle signed residual (median |gap| before={np.median(np.abs(yt)):.2f}, mean |gap|={np.mean(np.abs(yt)):.2f}):")
    report["town_loto_cv"]["raw_packaged_hurdle"] = {
        "median_abs_gap": float(np.median(np.abs(yt))),
        "mean_abs_gap": float(np.mean(np.abs(yt))),
    }
    for name, cols in [
        ("LOO_constant_offset", []),
        ("MODIS_greenness", ["green_summer", "green_summer_share"]),
        ("Jev_arid_oasis_2feat", ["jev_irrigated_green_in_arid", "jev_arid_bare_surround"]),
        ("Jev_water_canopy_4feat", ["jev_irrigated_green_in_arid", "jev_arid_bare_surround", "jev_standing_water_visible", "jev_tree_canopy_shade"]),
        ("Jev_all_8feat", jev_cols),
        ("Jev_oasis+MODIS_green", ["jev_irrigated_green_in_arid", "jev_arid_bare_surround", "green_summer"]),
    ]:
        preds = np.zeros_like(yt)
        for tr, te in loo.split(yt):
            if not cols:
                preds[te] = yt[tr].mean()
            else:
                X = tdf[cols].fillna(0.0).to_numpy()
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
                preds[te] = Ridge(alpha=5.0).fit((X[tr] - mu) / sd, yt[tr]).predict((X[te] - mu) / sd)
        rem = yt - preds
        med, mean_e, rho = float(np.median(np.abs(rem))), float(np.mean(np.abs(rem))), spearman(yt, preds) if cols else 0.0
        report["town_loto_cv"][name] = {"median_abs_gap": med, "mean_abs_gap": mean_e, "spearman_pred_gap": rho}
        print(f"  {name:24s}: LOO median |rem|={med:.2f}  mean |rem|={mean_e:.2f}  Spearman(pred,gap)={rho:+.3f}")

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {OUT_PATH.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
