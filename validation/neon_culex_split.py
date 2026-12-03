"""Was it right to split the standing-water guild into Culex and marsh mosquitoes?

Until this test the package had one standing-water guild: genus Culex lumped with
Coquillettidia, Anopheles, Mansonia and Culiseta. In the NEON traps the second group
is two thirds of the catch and, north of 40 N, nearly all of it. The first town test
(chicago_town_test.py) failed because the lumped model gave Chicago a marsh
mosquito's season.

This trains the same trees on the lumped guild and on each part, scores them on
held-out NEON sites, and applies each to Chicago's weather to see which has the
shape of the city's Culex season. The package now uses the two parts.

    pip install numpy pandas scikit-learn
    python validation/fetch_chicago.py
    python validation/neon_culex_split.py
"""
from __future__ import annotations

import json
from typing import Dict

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

import chicago_town_test as town
from fetch_chicago import LAT, WEATHER
from neon_common import HERE, load_sites
from train_abundance import BANDS, FLOOR, SETTINGS, build_table, evaluate, held_out, matrix

from mosquitomap import learned, openmeteo  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402

PARTS = {"one lumped guild": "standing", "Culex only (packaged)": "culex",
         "marsh and pond genera (packaged)": "marsh"}
MEMBERS = learned.GUILD_MEMBERS["culex"]


def main() -> None:
    table = build_table()
    lats = {s.key: s.lat for s in load_sites()}

    report: Dict = {"culex_share_of_guild_catch": {}, "held_out_sites": {}, "chicago": {}}
    site_mean = table.groupby("site")[["standing", "culex"]].mean()
    print("Culex as a share of the standing-water catch:")
    for band, lo, hi in (("all sites", -90.0, 90.0),) + BANDS:
        rows = site_mean[[lo <= lats[s] < hi for s in site_mean.index]]
        share = float(rows["culex"].sum() / rows["standing"].sum())
        report["culex_share_of_guild_catch"][band] = share
        print(f"  {band:<16}{share:>6.2f}")

    days = openmeteo.parse_daily(json.loads(WEATHER.read_text()))
    water = water_balance(days, LAT)
    sim = simulate_all(days, LAT, water=water)
    builder = learned.FeatureBuilder(days, LAT, learned.climate_from_days(days), water, sim)
    rows = [(d.day, builder.named(i, "culex")) for i, d in enumerate(days)]
    rows = [(day, row) for day, row in rows if row is not None]
    observed, starts, _ = town.observed()

    print(f"\n{'':<26}{'held-out NEON sites':>34}{'Chicago, 20 seasons':>40}")
    print(f"{'':<26}{'within':>10}{'warm':>8}{'between':>10}{'sites':>6}"
          f"{'within season':>18}{'between years':>15}{'peak week':>11}")
    for name, part in PARTS.items():
        target = np.log(table[part].to_numpy() + FLOOR)
        prediction = np.mean([held_out(table, part, m, target) for m in MEMBERS], axis=0)
        s = evaluate(table, part, prediction, lats)
        report["held_out_sites"][name] = s
        fitted = [(m, HistGradientBoostingRegressor(**SETTINGS).fit(matrix(table, part, m), target))
                  for m in MEMBERS]
        logs = np.mean([f.predict(np.array([[row[n] for n in m] for _, row in rows])) for m, f in fitted], axis=0)
        daily = {day: float(np.exp(v) - FLOOR) for (day, _), v in zip(rows, logs)}
        weekly = {k: town.weekly(daily, starts[k], 0) for k in observed}
        c = town.scores(observed, weekly)
        by_week: Dict[int, list] = {}
        for (_, week), value in weekly.items():
            by_week.setdefault(week, []).append(value)
        shape = {w: float(np.nanmean(v)) for w, v in sorted(by_week.items()) if len(v) >= 10}
        peak = max(shape, key=shape.get)
        report["chicago"][name] = {**c, "mean_by_week": {str(w): round(v, 3) for w, v in shape.items()},
                                   "peak_week": peak}
        print(f"{name:<26}{s['within_site']:>10.2f}{s['warm_season']:>8.2f}{s['between_sites']:>10.2f}"
              f"{s['sites']:>6}{c['within_season_median']:>+18.2f}{c['between_years']:>+15.2f}{peak:>11}")
    by_week = {}
    for (_, week), value in observed.items():
        by_week.setdefault(week, []).append(value)
    shape = {w: float(np.mean(v)) for w, v in sorted(by_week.items()) if len(v) >= 10}
    report["chicago"]["observed_mean_by_week"] = {str(w): round(v, 2) for w, v in shape.items()}
    print(f"{'Chicago traps':<26}{'':>68}{max(shape, key=shape.get):>11}")
    out = HERE / "results" / "neon_culex_split.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
