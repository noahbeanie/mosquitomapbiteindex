"""Would land cover from a global map improve the model? Three tests before adopting it.

Weather cannot tell a marsh from a car park. ESA WorldCover gives the share of tree
cover, grass, crops, built-up land, water and wetland around any point on Earth
(fetch_land_cover.py). Before those shares go into the package they are tested here:

A. Between sites. The learned model with and without each NEON site's land cover
   within 5 km, scored on held-out sites. This is the form the package would use.

B. Carried to towns. The same trees, fitted on NEON sites, applied to two Florida
   mosquito control districts whose catches differ fifty-fold under similar weather.
   Does land cover move the model's level toward each district's traps?

C. Between traps. Inside one network, under one weather, does the land cover within
   1 km of a trap say which traps catch more? Fitted on NEON trap locations and
   applied to Florida's and Chicago's traps, and across held-out NEON sites.

With --wetlands the same three tests are run on mapped wetlands by type within 2 km,
from the US National Wetlands Inventory (fetch_wetlands.py), which sees the wet
prairies and swamps the general map calls grass and forest.

Nothing here changes the package.

    pip install numpy pandas scikit-learn
    python validation/fetch_land_cover.py
    python validation/land_cover_test.py
    python validation/fetch_wetlands.py
    python validation/land_cover_test.py --wetlands
"""
from __future__ import annotations

import json
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

import chicago_town_test as chicago
import florida_districts_test as florida
from neon_common import HERE, load_sites, spearman
from train_abundance import FLOOR, SETTINGS, TARGETS, build_table, evaluate, held_out, matrix

from mosquitomap import activity, learned  # noqa: E402
from mosquitomap.guilds import CULEX, FLOODWATER  # noqa: E402

WETLANDS = "--wetlands" in sys.argv
if WETLANDS:
    SHARES = ["wetlands", "emergent_share", "forested_share", "pond_share", "lake_share", "riverine_share",
              "tidal_share", "emergent_n", "forested_n", "pond_n"]
    WIDE, NEAR, LABEL, RESULT = 2000, 2000, "mapped wetlands within 2 km", "wetlands_test.json"
else:
    SHARES = ["tree", "open", "crop", "built", "water", "wetland"]
    WIDE, NEAR, LABEL, RESULT = 5000, 1000, "land cover", "land_cover_test.json"
FEATURES = [f"lc_{name}" for name in SHARES]
PLOT_COLUMNS = {"floodwater": "summer_flood", "snowmelt": "snowmelt", "marsh": "marsh", "culex": "culex_genus"}


def land_cover() -> pd.DataFrame:
    if WETLANDS:
        return pd.read_csv(HERE / "data" / "wetlands.csv")
    table = pd.read_csv(HERE / "data" / "land_cover.csv")
    table["open"] = table["grass"] + table["shrub"] + table["bare"] + table["moss"] + table["snow"]
    table["wetland"] = table["wetland"] + table["mangrove"]
    return table


def site_features(cover: pd.DataFrame, network: str, radius: int) -> pd.DataFrame:
    rows = cover[(cover["network"] == network) & (cover["radius_m"] == radius)]
    return rows.groupby("site")[SHARES].mean().add_prefix("lc_")


def between_sites(table: pd.DataFrame, lats: Dict[str, float], report: Dict) -> None:
    print(f"A. Held-out NEON sites, with and without {LABEL}\n")
    print(f"{'':<12}{'':<22}{'within':>8}{'warm':>8}{'between':>9}{'level error (median, worst tenth)':>36}")
    for guild in TARGETS:
        target = np.log(table[guild].to_numpy() + FLOOR)
        report["between_sites"][guild] = {}
        for name, added in (("weather and climate", []), ("+ land cover", FEATURES)):
            prediction = np.mean([held_out(table, guild, list(m) + added, target)
                                  for m in learned.GUILD_MEMBERS[guild]], axis=0)
            s = evaluate(table, guild, prediction, lats)
            report["between_sites"][guild][name] = s
            print(f"{guild:<12}{name:<22}{s['within_site']:>8.2f}{s['warm_season']:>8.2f}{s['between_sites']:>9.2f}"
                  f"{s['level_error_doublings_median']:>20.2f}{s['level_error_doublings_p90']:>8.2f}")
        a, b = (report["between_sites"][guild][k] for k in ("weather and climate", "+ land cover"))
        report["scorecard"][f"{guild}: gain in ranking places from land cover"] = [
            b["between_sites"] - a["between_sites"], True]


def carried_to_towns(table: pd.DataFrame, cover: pd.DataFrame, report: Dict) -> None:
    print("\nB. Two Florida districts: how far the model's level sits from the traps, in doublings\n")
    print(f"{'':<30}{'':<12}{'weather and climate':>21}{'+ land cover':>14}")
    district_cover = site_features(cover, "Florida districts", WIDE)
    labels = {"Orange County (Orlando)": "Orange", "Manatee County (Bradenton)": "Manatee"}
    errors: Dict[str, List[float]] = {"weather and climate": [], "+ land cover": []}
    for name, (pattern, city, need) in florida.DISTRICTS.items():
        observed, _ = florida.nightly(pattern, need)
        predicted = florida.model(city)
        nights = sorted(n for n in observed if predicted["features"].get(n))
        report["towns"][name] = {}
        for guild in florida.GUILDS:
            target = np.log(table[guild].to_numpy() + FLOOR)
            obs = float(np.mean([observed[n][guild] for n in nights]))
            line = f"{name:<30}{guild:<12}"
            for label, added in (("weather and climate", []), ("+ land cover", FEATURES)):
                values = []
                for member in learned.GUILD_MEMBERS[guild]:
                    names = list(member) + added
                    trees = HistGradientBoostingRegressor(**SETTINGS).fit(matrix(table, guild, names), target)
                    rows = []
                    for n in nights:
                        row = dict(predicted["features"][n], **district_cover.loc[labels[name]].to_dict())
                        curve = FLOODWATER if guild == "floodwater" else CULEX
                        row["thermal"] = round(activity.thermal_factor(curve, row["t_night"]), 6)
                        rows.append([row[f] for f in names])
                    values.append(trees.predict(np.array(rows)))
                catch = np.exp(np.mean(values, axis=0)) - FLOOR
                level = float(np.log2((catch.mean() * florida.NIGHT_HOURS + 0.01) / (obs + 0.01)))
                report["towns"][name].setdefault(guild, {})[label] = level
                if obs >= 1.0:
                    errors[label].append(abs(level))
                line += f"{level:>+21.1f}" if not added else f"{level:>+14.1f}"
            print(line)
    for label, values in errors.items():
        report["towns"][f"median absolute level error, {label}"] = float(np.median(values))
    print(f"{'median size of the error':<42}{np.median(errors['weather and climate']):>21.1f}"
          f"{np.median(errors['+ land cover']):>14.1f}")
    report["scorecard"]["Florida districts: level error with land cover, doublings"] = [
        float(np.median(errors["+ land cover"])), False]


def trap_offsets(cover: pd.DataFrame) -> pd.DataFrame:
    """One row per trap location and guild: catch relative to its network's mean, with land cover at 1 km."""
    near = cover[cover["radius_m"] == NEAR].set_index(["network", "location"])[SHARES].add_prefix("lc_")
    records = []
    plots = pd.read_csv(HERE / "data" / "neon_plots.csv")
    plots["summer_flood"] = plots["floodwater"] - plots["snowmelt"]
    plots["marsh"] = plots["culex"] - plots["culex_genus"]
    plots = plots[plots["night_samples"] >= 20]
    for guild, column in PLOT_COLUMNS.items():
        for site, rows in plots.groupby("site"):
            if rows[column].mean() <= 10 * FLOOR or len(rows) < 4:
                continue
            y = np.log2(rows[column] + FLOOR)
            for plot, value in zip(rows["plot"], y - y.mean()):
                records.append({"network": "NEON", "group": site, "location": plot, "guild": guild, "offset": value})
    for name, (pattern, _, need) in florida.DISTRICTS.items():
        _, sites = florida.nightly(pattern, need)
        for guild in florida.GUILDS:
            y = {k: np.log2(v[guild] + 0.1) for k, v in sites.items()}
            mean = float(np.mean(list(y.values())))
            records += [{"network": "Florida districts", "group": name, "location": k, "guild": guild,
                         "offset": v - mean} for k, v in y.items()]
    _, _, by_trap = chicago.observed()
    y = {k: np.log2(np.mean(v) + 0.1) for k, v in by_trap.items()}
    mean = float(np.mean(list(y.values())))
    records += [{"network": "Chicago", "group": "Chicago", "location": k, "guild": "culex", "offset": v - mean}
                for k, v in y.items()]
    frame = pd.DataFrame.from_records(records)
    return frame.join(near, on=["network", "location"]).dropna(subset=FEATURES)


def between_traps(cover: pd.DataFrame, report: Dict) -> None:
    frame = trap_offsets(cover)
    settings = dict(max_iter=100, learning_rate=0.05, max_leaf_nodes=6, min_samples_leaf=15, random_state=0)
    print(f"\nC. Between traps in one network: rank correlation of catch with what {LABEL} predicts\n")
    print(f"{'':<12}{'traps':>7}{'spread, doublings':>19}{'held-out NEON sites':>21}"
          f"{'Orange':>9}{'Manatee':>9}{'Chicago':>9}")
    for guild in PLOT_COLUMNS:
        rows = frame[frame["guild"] == guild]
        neon = rows[rows["network"] == "NEON"]
        out = np.zeros(len(neon))
        for train, test in GroupKFold(n_splits=5).split(neon, groups=neon["group"].to_numpy()):
            fitted = HistGradientBoostingRegressor(**settings).fit(neon.iloc[train][FEATURES], neon.iloc[train]["offset"])
            out[test] = fitted.predict(neon.iloc[test][FEATURES])
        s = {"traps": int(len(neon)), "spread_doublings": float(neon["offset"].std()),
             "held_out_neon": spearman(neon["offset"].to_numpy(), out)}
        fitted = HistGradientBoostingRegressor(**settings).fit(neon[FEATURES], neon["offset"])
        line = f"{guild:<12}{s['traps']:>7}{s['spread_doublings']:>19.2f}{s['held_out_neon']:>+21.2f}"
        for label in ("Orange County (Orlando)", "Manatee County (Bradenton)", "Chicago"):
            other = rows[rows["group"] == label]
            value = spearman(other["offset"].to_numpy(), fitted.predict(other[FEATURES])) if len(other) >= 10 else float("nan")
            s[label] = value
            line += f"{value:>+9.2f}" if np.isfinite(value) else f"{'':>9}"
        report["between_traps"][guild] = s
        print(line)
        report["scorecard"][f"{guild}: land cover within 1 km, rank corr. inside held-out sites"] = [
            s["held_out_neon"], True]


def main() -> None:
    cover = land_cover()
    table = build_table().merge(site_features(cover, "NEON", WIDE), left_on="site", right_index=True, how="left")
    lats = {s.key: s.lat for s in load_sites()}
    report: Dict = {"between_sites": {}, "towns": {}, "between_traps": {}, "scorecard": {}}
    between_sites(table, lats, report)
    carried_to_towns(table, cover, report)
    between_traps(cover, report)
    out = HERE / "results" / RESULT
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
