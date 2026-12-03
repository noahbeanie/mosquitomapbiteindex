"""Can town trap data teach the Culex model what wildland traps cannot?

The first town test (chicago_town_test.py) failed. This asks what fixes it, before
anything is changed in the package. Three models are scored on Chicago summers they
did not see while being fitted:

  wildland only        Culex-genus catches at NEON sites (what the package can learn today)
  wildland + town      the same, plus Chicago's weekly counts as a "town" training site
  town only            Chicago's counts alone

Chicago years are held out five at a time: a model is fitted without them and scored
on them, so all twenty summers are scored by models that never saw them. The NEON
side is checked too: adding the town rows must not lower scores at held-out
wildland sites.

Chicago rows. Each week's gravid-trap count is given to each of its seven days, with
that day's weather features and one seventh of the weight, so the trees learn the
expected catch from daily weather exactly as they do at NEON sites. Counts are put
on the wildland scale (females per CO2-trap hour) with a conversion measured in
Chicago itself: the city ran CO2-baited light traps alongside its gravid traps from
2007 to 2016.

    pip install numpy pandas scikit-learn
    python validation/fetch_chicago.py
    python validation/town_culex.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import timedelta
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

import chicago_town_test as town
from fetch_chicago import LAT, TRAPS, WEATHER
from neon_common import HERE, load_sites
from train_abundance import FLOOR, SETTINGS, build_table, evaluate

from mosquitomap import learned, openmeteo  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402

NIGHT_HOURS = 15.4          # median length of a NEON night trap, to put a nightly count per trap-hour
MEMBERS = [list(m) + ["town"] for m in learned.GUILD_MEMBERS["culex"]]
YEAR_FOLDS = 5


def light_trap_ratio() -> Tuple[float, int]:
    """Culex per CO2 light-trap collection over Culex per gravid-trap collection, same weeks."""
    sums: Dict[Tuple[str, int, int], float] = defaultdict(float)
    traps: Dict[Tuple[str, int, int], set] = defaultdict(set)
    with open(TRAPS, newline="") as handle:
        for r in csv.DictReader(handle):
            if r["trap_type"] in ("GRAVID", "CDC"):
                key = (r["trap_type"], int(r["season_year"]), int(r["week"]))
                sums[key] += float(r["number_of_mosquitoes"] or 0.0)
                traps[key].add(r["trap"])
    ratios = []
    for (kind, year, week), total in sums.items():
        other = ("GRAVID", year, week)
        if kind == "CDC" and sums.get(other, 0.0) > 0.0 and len(traps[(kind, year, week)]) >= 3:
            ratios.append((total / len(traps[(kind, year, week)])) / (sums[other] / len(traps[other])))
    return float(np.median(ratios)), len(ratios)


def chicago_frame(ratio: float) -> pd.DataFrame:
    """One row per day of every trapped week: features, the week's catch per trap-hour, weight 1/7."""
    days = openmeteo.parse_daily(json.loads(WEATHER.read_text()))
    water = water_balance(days, LAT)
    sim = simulate_all(days, LAT, water=water)
    builder = learned.FeatureBuilder(days, LAT, learned.climate_from_days(days), water, sim)
    index = {d.day: i for i, d in enumerate(days)}
    observed, starts, _ = town.observed()
    records: List[Dict] = []
    for (year, week), count in observed.items():
        for k in range(7):
            day = starts[(year, week)] + timedelta(days=k)
            row = builder.named(index[day], "culex") if day in index else None
            if row is None:
                continue
            row.update(site="CHICAGO", year=year, week=week, date=day.isoformat(), town=1.0, weight=1.0 / 7.0,
                       culex_genus=count * ratio / NIGHT_HOURS, observed=count)
            records.append(row)
    return pd.DataFrame.from_records(records)


def fit(frame: pd.DataFrame) -> List[Tuple[List[str], HistGradientBoostingRegressor]]:
    target = np.log(frame["culex_genus"].to_numpy() + FLOOR)
    return [(names, HistGradientBoostingRegressor(**SETTINGS).fit(
        frame[names].to_numpy(), target, sample_weight=frame["weight"].to_numpy())) for names in MEMBERS]


def predict(models, frame: pd.DataFrame) -> np.ndarray:
    return np.exp(np.mean([m.predict(frame[names].to_numpy()) for names, m in models], axis=0)) - FLOOR


def chicago_scores(chicago: pd.DataFrame, prediction: np.ndarray) -> Dict[str, float]:
    frame = chicago.assign(prediction=prediction)
    weekly = frame.groupby(["year", "week"]).agg(observed=("observed", "first"), prediction=("prediction", "mean"))
    obs = {k: float(v) for k, v in weekly["observed"].items()}
    pred = {k: float(v) for k, v in weekly["prediction"].items()}
    return town.scores(obs, pred)


def held_out_years(chicago: pd.DataFrame, extra: pd.DataFrame) -> np.ndarray:
    """Chicago predictions from models fitted without that block of years (plus `extra` rows, if any)."""
    out = np.zeros(len(chicago))
    years = sorted(chicago["year"].unique())
    for fold in range(YEAR_FOLDS):
        held = set(years[fold::YEAR_FOLDS])
        test = chicago["year"].isin(held).to_numpy()
        models = fit(pd.concat([extra, chicago[~test]], ignore_index=True))
        out[test] = predict(models, chicago[test])
    return out


def neon_held_out(neon: pd.DataFrame, extra: pd.DataFrame, lats: Dict[str, float]) -> Dict[str, float]:
    """Scores at held-out wildland sites, with `extra` rows always in the training set."""
    out = np.zeros(len(neon))
    for train, test in GroupKFold(n_splits=5).split(neon, groups=neon["site"].to_numpy()):
        models = fit(pd.concat([neon.iloc[train], extra], ignore_index=True))
        out[test] = predict(models, neon.iloc[test])
    return evaluate(neon, "culex_genus", np.log(out + FLOOR), lats)


def neon_frame() -> pd.DataFrame:
    table = build_table()
    table["culex_genus"], table["active_culex_genus"] = table["culex"], table["active_culex"]
    table["thermal"] = table["thermal_culex"]
    return table.assign(town=0.0, weight=1.0)


def main() -> None:
    ratio, weeks = light_trap_ratio()
    print(f"Chicago CO2 light traps caught {ratio:.2f} times the Culex of its gravid traps "
          f"(median of {weeks} weeks with both)\n")
    neon, chicago = neon_frame(), chicago_frame(ratio)
    lats = {s.key: s.lat for s in load_sites()}
    empty = neon.iloc[:0]
    report: Dict = {"light_to_gravid_ratio": ratio, "weeks_with_both": weeks, "chicago": {}, "neon_held_out": {}}

    wildland = fit(neon)
    variants = {
        "wildland only": predict(wildland, chicago.assign(town=0.0)),
        "wildland + town, years held out": held_out_years(chicago, neon),
        "town only, years held out": held_out_years(chicago, empty),
    }
    print(f"{'Chicago, 20 summers':<36}{'within a season':>16}{'between years':>15}{'beyond the calendar':>21}")
    for name, prediction in variants.items():
        s = chicago_scores(chicago, prediction)
        report["chicago"][name] = s
        print(f"{name:<36}{s['within_season_median']:>+16.2f}{s['between_years']:>+15.2f}"
              f"{s['beyond_the_calendar']:>+21.2f}")
    calendar = json.loads((HERE / "results" / "chicago_town_test.json").read_text())["scores"]
    calendar = [v for k, v in calendar.items() if k.startswith("calendar alone")][0]
    print(f"{'the calendar alone':<36}{calendar['within_season_median']:>+16.2f}")

    print(f"\n{'held-out wildland sites':<36}{'within':>10}{'warm':>8}{'between':>10}")
    for name, extra in (("wildland only", empty), ("wildland + town", chicago)):
        s = neon_held_out(neon, extra, lats)
        report["neon_held_out"][name] = s
        print(f"{name:<36}{s['within_site']:>10.2f}{s['warm_season']:>8.2f}{s['between_sites']:>10.2f}")
    out = HERE / "results" / "town_culex.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
