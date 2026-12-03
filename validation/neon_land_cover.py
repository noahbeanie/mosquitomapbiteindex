"""How much does the land cover around a trap matter, and would the model gain from it?

NEON records the land-cover class (National Land Cover Database) of each of its 518
trap locations. Two questions, asked before any map data is wired into the package:

1. Inside one site, under one weather, how far apart are trap locations, and how
   much of that is their land-cover class? Class effects are estimated on four
   fifths of the sites and scored on trap locations at the remaining fifth.

2. Between sites, does knowing a site's mix of land cover (the share of its trap
   locations in wetland, forest and open classes) improve the learned abundance
   model at sites it has not seen? NEON spreads its trap locations over a site's
   cover types in proportion to their area, so the mix is a fair summary.

Nothing here changes the package.

    pip install numpy pandas scikit-learn
    python validation/neon_land_cover.py
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from neon_common import HERE, load_sites, spearman
from train_abundance import FLOOR, TARGETS, build_table, evaluate, held_out

from mosquitomap import learned  # noqa: E402

MIN_SAMPLES = 20       # night samples for a trap location's mean to count
GROUPS = {"wetland": ("woodyWetlands", "emergentHerbaceousWetlands", "sedgeHerbaceous"),
          "forest": ("evergreenForest", "deciduousForest", "mixedForest"),
          "open": ("grasslandHerbaceous", "shrubScrub", "pastureHay", "cultivatedCrops", "dwarfScrub")}
COLUMNS = {"floodwater": "summer_flood", "snowmelt": "snowmelt", "marsh": "marsh", "culex": "culex_genus"}


def load_plots() -> pd.DataFrame:
    plots = pd.read_csv(HERE / "data" / "neon_plots.csv")
    plots["summer_flood"] = plots["floodwater"] - plots["snowmelt"]
    plots["marsh"] = plots["culex"] - plots["culex_genus"]
    plots["group"] = "other"
    for group, classes in GROUPS.items():
        plots.loc[plots["nlcd"].isin(classes), "group"] = group
    return plots


def within_sites(plots: pd.DataFrame, column: str) -> Dict:
    """Class effects in doublings relative to the site, fitted and scored on different sites."""
    kept = plots[plots["night_samples"] >= MIN_SAMPLES].copy()
    kept["y"] = np.log2(kept[column] + FLOOR)
    site_mean = kept.groupby("site")[column].transform("mean")
    kept = kept[site_mean > 10 * FLOOR]                      # sites that have the guild at all
    kept = kept[kept.groupby("site")["nlcd"].transform("nunique") >= 2]
    kept["offset"] = kept["y"] - kept.groupby("site")["y"].transform("mean")
    predicted = np.zeros(len(kept))
    sites = kept["site"].to_numpy()
    for train, test in GroupKFold(n_splits=5).split(kept, groups=sites):
        effect = kept.iloc[train].groupby("nlcd")["offset"].mean()
        predicted[test] = kept.iloc[test]["nlcd"].map(effect).fillna(0.0).to_numpy()
    residual = kept["offset"].to_numpy() - predicted
    effects = kept.groupby("nlcd")["offset"].agg(["mean", "count"])
    return {"trap_locations": int(len(kept)), "sites": int(kept["site"].nunique()),
            "spread_doublings": float(kept["offset"].std()),
            "held_out_rank_correlation": spearman(kept["offset"].to_numpy(), predicted),
            "held_out_variance_explained": float(1.0 - residual.var() / kept["offset"].var()),
            "class_effect_doublings": {k: [round(float(r["mean"]), 2), int(r["count"])]
                                       for k, r in effects.iterrows() if r["count"] >= 8}}


def site_mix(plots: pd.DataFrame) -> pd.DataFrame:
    share = plots.groupby("site")["group"].value_counts(normalize=True).unstack(fill_value=0.0)
    return share.reindex(columns=list(GROUPS), fill_value=0.0).add_prefix("land_")


def main() -> None:
    plots = load_plots()
    report: Dict = {"within_sites": {}, "between_sites": {}, "scorecard": {}}
    print("Inside a site: trap locations relative to their site's mean, in doublings\n")
    print(f"{'':<16}{'locations':>10}{'spread':>8}{'rank corr.':>12}{'variance explained':>20}   largest class effects")
    for guild, column in COLUMNS.items():
        s = within_sites(plots, column)
        report["within_sites"][guild] = s
        top = sorted(s["class_effect_doublings"].items(), key=lambda kv: -abs(kv[1][0]))[:3]
        print(f"{guild:<16}{s['trap_locations']:>10}{s['spread_doublings']:>8.2f}{s['held_out_rank_correlation']:>+12.2f}"
              f"{s['held_out_variance_explained']:>20.2f}   " + ", ".join(f"{k} {v[0]:+.1f}" for k, v in top))
        report["scorecard"][f"{guild}: land-cover class, rank corr. inside held-out sites"] = [
            s["held_out_rank_correlation"], True]

    table = build_table().merge(site_mix(plots), left_on="site", right_index=True, how="left")
    extra = [f"land_{g}" for g in GROUPS]
    lats = {s.key: s.lat for s in load_sites()}
    print("\nBetween sites: the learned model with and without each site's land-cover mix (held-out sites)\n")
    print(f"{'':<16}{'':<22}{'within':>8}{'warm':>8}{'between':>9}{'level error (median, worst tenth)':>36}")
    for guild in TARGETS:
        target = np.log(table[guild].to_numpy() + FLOOR)
        report["between_sites"][guild] = {}
        for name, added in (("weather and climate", []), ("+ land-cover mix", extra)):
            prediction = np.mean([held_out(table, guild, list(m) + added, target)
                                  for m in learned.GUILD_MEMBERS[guild]], axis=0)
            s = evaluate(table, guild, prediction, lats)
            report["between_sites"][guild][name] = s
            print(f"{guild:<16}{name:<22}{s['within_site']:>8.2f}{s['warm_season']:>8.2f}{s['between_sites']:>9.2f}"
                  f"{s['level_error_doublings_median']:>20.2f}{s['level_error_doublings_p90']:>8.2f}")
        a, b = (report["between_sites"][guild][k] for k in ("weather and climate", "+ land-cover mix"))
        report["scorecard"][f"{guild}: gain in ranking places from land-cover mix"] = [
            b["between_sites"] - a["between_sites"], True]
    out = HERE / "results" / "neon_land_cover.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
