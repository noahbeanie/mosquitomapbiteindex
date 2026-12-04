"""Can the level at one trap be told from what is around it? Trap sites in towns.

The town test (town_networks_test.py) treats a network as one place and finds the
packaged model several doublings too low at most of them. But a district does not
put its traps at random: it puts them where the mosquitoes are, and within one
network the traps differ from each other by more than the networks do. This test
works at the level of the single trap site.

For every trap site with 15 or more CO2-baited collections, the mean catch of
biting mosquitoes (the four learned guilds, marsh mosquitoes and Culex weighted by
how readily they bite people) is compared with the packaged model's mean for the
same nights. The gap, in doublings, is what a map would get wrong at that spot.
Each network is then held out in turn and its sites' gaps predicted from the other
networks:

  one level for towns    the typical gap at the other networks' sites
  land cover             trees on what covers the ground within 1 km and 5 km (ESA WorldCover)
  ... and wetlands       the same with mapped wetlands within 2 km (National Wetlands Inventory)
  ... and climate        the same with the place's climate and latitude
  the model's own level  how many mosquitoes the model expects there, as trees and as a straight line:
                         it asks whether the model spreads places further apart than the traps do
  dryness of the climate a straight line on rain over evaporation: it asks whether dry places read too low

and scored by the median size of the remaining gap at a site, the remaining gap of a
network as a whole, and how well the sites of one network are ranked. Fourteen
networks are few, so each candidate's error at a site is also compared with "one
level for towns" over 2,000 redraws of the networks: the range given holds nine
redraws in ten, and a range that spans zero is no difference. "Own network
known" removes each network's own typical gap, which no prediction can know for a new
place: it shows how much of the error is between the traps of one network.

Weather is one record per network, so differences in weather between the traps of
one network (which matter for the statewide ones) are counted as gap.

    pip install numpy pandas scikit-learn
    python validation/fetch_vecdyn.py
    python validation/fetch_land_cover.py --towns
    python validation/fetch_wetlands.py --towns
    python validation/trap_level_test.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import learned  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402

from fetch_rivers import load_flow  # noqa: E402
from fetch_vecdyn import FOLDER, catalogue, centre, trap_site  # noqa: E402
from florida_districts_test import NIGHT_HOURS  # noqa: E402
from neon_common import spearman  # noqa: E402
from town_networks_test import GUILDS, collections, weather_for  # noqa: E402

MIN_COLLECTIONS = 15
FLOOR = 0.5          # mosquitoes per trap-night, added to both sides before the ratio is taken
COVER = ["tree", "crop", "built", "water", "wetland", "open"]
WETLANDS = ["emergent_share", "forested_share", "pond_share", "lake_share", "riverine_share", "tidal_share"]
CLIMATE = ["latitude", "mean_temp_c", "annual_precip_mm", "aridity"]
TREES = dict(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=8, l2_regularization=1.0, random_state=0)
ZENODO_LABEL = {"Orange County, Florida": "Orange", "Manatee County, Florida": "Manatee"}


def site_table() -> pd.DataFrame:
    """One row per trap site: mean catch and the packaged model's mean for the same nights, by guild."""
    by_network: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for e in catalogue():
        by_network[e["network"]].append(e)
    records = []
    for name, entries in sorted(by_network.items()):
        days, source = weather_for(name)
        if not days:
            continue
        lat = centre(entries)[0]
        water = water_balance(days, lat)
        sim = simulate_all(days, lat, water=water)
        climate = learned.climate_from_days(days, lat=lat)
        catch = learned.predict_catch(days, lat, climate, water, sim, first=0, river=load_flow(name))
        index = {d.day: i for i, d in enumerate(days)}
        sums: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for night, site, values in collections(name, entries):
            i = index.get(night)
            if not site or i is None or any(catch[g][i] is None for g in GUILDS):
                continue
            sums[site]["n"] += 1
            for g in GUILDS:
                sums[site][f"obs_{g}"] += values[g]
                sums[site][f"model_{g}"] += catch[g][i] * NIGHT_HOURS
        for site, s in sums.items():
            if s["n"] < MIN_COLLECTIONS:
                continue
            row = {"network": name, "location": site, "collections": int(s["n"]), "weather": source,
                   "latitude": float(site.split(",")[0]), "mean_temp_c": climate.mean_temp_c,
                   "annual_precip_mm": climate.annual_precip_mm, "aridity": climate.aridity}
            for g in GUILDS:
                row[f"obs_{g}"], row[f"model_{g}"] = s[f"obs_{g}"] / s["n"], s[f"model_{g}"] / s["n"]
            row["obs"] = sum(row[f"obs_{g}"] for g in GUILDS)
            row["model"] = sum(row[f"model_{g}"] for g in GUILDS)
            row["gap"] = float(np.log2((row["model"] + FLOOR) / (row["obs"] + FLOOR)))
            row["expected"] = float(np.log2(row["model"] + FLOOR))
            records.append(row)
    return pd.DataFrame.from_records(records)


def surroundings() -> pd.DataFrame:
    """Land cover and mapped wetlands for every trap site, indexed by network and site."""
    frames = []
    for cover_path, wet_path, towns in ((FOLDER / "land_cover.csv", FOLDER / "wetlands.csv", True),
                                        (HERE / "data" / "land_cover.csv", HERE / "data" / "wetlands.csv", False)):
        if not cover_path.exists():
            continue
        cover = pd.read_csv(cover_path)
        cover["open"] = cover["grass"] + cover["shrub"] + cover["bare"] + cover["moss"] + cover["snow"]
        cover["wetland"] = cover["wetland"] + cover["mangrove"]
        wide = cover.pivot_table(index=["network", "site", "location"], columns="radius_m", values=COVER)
        wide.columns = [f"{name}_{radius // 1000}km" for name, radius in wide.columns]
        if wet_path.exists():
            wet = pd.read_csv(wet_path).drop_duplicates(["network", "site", "location"])
            wide = wide.join(wet.set_index(["network", "site", "location"])[WETLANDS])
        wide = wide.reset_index()
        if not towns:   # the Florida district files: name the network and the site the way this test does
            label = {v: k for k, v in ZENODO_LABEL.items()}
            wide = wide[wide["site"].isin(label)].copy()
            wide["network"] = wide["site"].map(label)
            wide["location"] = [trap_site(*loc.split(",")) for loc in wide["location"]]
        frames.append(wide.drop(columns="site"))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).groupby(["network", "location"]).mean()


def held_out(table: pd.DataFrame, features: List[str], straight_line: bool = False) -> np.ndarray:
    """Each network's gaps predicted from the other networks, every network counting the same.

    With no features it is one level for towns; otherwise trees, or a straight line if asked for.
    """
    out = np.full(len(table), np.nan)
    weight = 1.0 / table.groupby("network")["gap"].transform("size").to_numpy()
    for name in table["network"].unique():
        test = (table["network"] == name).to_numpy()
        x, y = table.loc[~test, features].to_numpy(), table.loc[~test, "gap"].to_numpy()
        if not features:   # the mean over the other networks of their typical gap
            out[test] = table[~test].groupby("network")["gap"].median().mean()
        elif straight_line:
            root = np.sqrt(weight[~test])
            design = np.column_stack([np.ones(len(x)), x])
            fit = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
            out[test] = np.column_stack([np.ones(test.sum()), table.loc[test, features].to_numpy()]) @ fit
        else:
            out[test] = HistGradientBoostingRegressor(**TREES).fit(x, y, sample_weight=weight[~test]).predict(
                table.loc[test, features].to_numpy())
    return out


def summary(table: pd.DataFrame, prediction: np.ndarray) -> Dict:
    left = table.assign(left=table["gap"].to_numpy() - prediction, predicted=prediction)
    ranks = [spearman(list(rows["gap"]), list(rows["predicted"])) for _, rows in left.groupby("network")
             if len(rows) >= 15 and rows["predicted"].nunique() > 1]
    at_site = left.groupby("network")["left"].apply(lambda v: v.abs().median())
    return {"site_error": float(at_site.median()), "by_network": at_site.round(3).to_dict(),
            "network_error": float(left.groupby("network")["left"].median().abs().median()),
            "ranking_within_a_network": float(np.median(ranks)) if ranks else None}


def main() -> None:
    table = site_table()
    around = surroundings()
    if len(around):
        table = table.join(around, on=["network", "location"])
    cover = [c for c in table.columns if c.endswith("_1km") or c.endswith("_5km")]
    have_cover = table.dropna(subset=cover) if cover else table.iloc[:0]
    report: Dict = {"networks": {}, "held_out": {}, "scorecard": {}}
    print(f"{len(table)} trap sites with {MIN_COLLECTIONS} or more CO2-baited collections, in {table['network'].nunique()} networks; "
          f"{len(have_cover)} with land cover\n")
    print(f"{'':<32}{'sites':>6}{'catch a night':>15}{'model':>8}{'gap':>7}{'spread between its sites':>27}")
    for name, rows in table.groupby("network"):
        spread = float((rows["gap"] - rows["gap"].median()).abs().median())
        report["networks"][name] = {"sites": len(rows), "catch_per_trap_night": float(rows["obs"].median()),
                                    "model": float(rows["model"].median()), "gap": float(rows["gap"].median()),
                                    "spread_between_sites": spread, "weather": rows["weather"].iloc[0]}
        print(f"{name:<32}{len(rows):>6}{rows['obs'].median():>15.1f}{rows['model'].median():>8.1f}"
              f"{rows['gap'].median():>+7.1f}{spread:>27.1f}")

    table = have_cover.reset_index(drop=True)
    if table["network"].nunique() < 4:
        print("\nland cover for the trap sites is not here yet: python validation/fetch_land_cover.py --towns")
        return
    wetlands = [c for c in WETLANDS if c in table.columns and table[c].notna().all()]
    candidates = {"as packaged": None, "own network known": "own", "one level for towns": [],
                  "land cover": cover, "land cover and wetlands": cover + wetlands if wetlands else None,
                  "land cover, wetlands and climate": cover + wetlands + CLIMATE if wetlands else None,
                  "climate alone": CLIMATE, "dryness of the climate, a straight line": ["aridity"],
                  "the model's own level, a straight line": ["expected"], "the model's own level": ["expected"],
                  "the model's own level and land cover": ["expected"] + cover,
                  "all of them": ["expected"] + cover + wetlands + CLIMATE if wetlands else None}
    print(f"\nEach network held out in turn ({len(table)} sites in {table['network'].nunique()} networks). Doublings left over:\n")
    print(f"{'':<42}{'at a site':>10}{'against one level for towns':>30}{'for a network':>15}{'ranking within a network':>26}")
    draws = np.random.default_rng(0).integers(0, table["network"].nunique(), size=(2000, table["network"].nunique()))
    for label, features in candidates.items():
        if label == "as packaged":
            prediction = np.zeros(len(table))
        elif features == "own":
            prediction = table.groupby("network")["gap"].transform("median").to_numpy()
        elif features is None:
            continue
        else:
            prediction = held_out(table, features, straight_line="straight line" in label)
        s = summary(table, prediction)
        report["held_out"][label] = s
        rank = "-" if s["ranking_within_a_network"] is None else f"{s['ranking_within_a_network']:+.2f}"
        against = ""
        if label not in ("as packaged", "own network known", "one level for towns"):
            mine = np.array(list(s["by_network"].values()))
            base = np.array(list(report["held_out"]["one level for towns"]["by_network"].values()))
            change = np.median(mine[draws], axis=1) - np.median(base[draws], axis=1)   # the same networks drawn for both
            s["change_against_one_level_for_towns"] = [float(v) for v in np.percentile(change, [5, 95])]
            against = "{:+.2f} to {:+.2f}".format(*s["change_against_one_level_for_towns"])
        print(f"{label:<42}{s['site_error']:>10.2f}{against:>30}{s['network_error']:>15.2f}{rank:>26}")
    best = report["held_out"]
    report["scorecard"] = {
        "town trap sites / level error at a site as packaged, doublings": [best["as packaged"]["site_error"], False],
        "town trap sites / level error at a site, one level for towns": [best["one level for towns"]["site_error"], False],
        "town trap sites / level error at a site, from land cover": [best["land cover"]["site_error"], False],
        "town trap sites / level error of a network, one level for towns": [best["one level for towns"]["network_error"], False],
    }
    out = HERE / "results" / "trap_level_test.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
