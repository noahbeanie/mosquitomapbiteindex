"""First test of the container guild, and first test outside the United States.

The index's container Aedes (Ae. aegypti, Ae. albopictus) come from a hand-built
chain: rain keeps containers wet, larvae develop at a temperature-dependent rate,
adults die at about a tenth a day. Light traps barely catch these species, so that
chain had never been compared with a single count.

VectAbundance (Da Re et al. 2024) holds weekly Ae. albopictus egg counts from
ovitraps in 149 cells of 0.1 degree in Italy, Albania, Switzerland and France,
2010-2022. For every cell whose weather has been downloaded, the weekly eggs per
ovitrap are rank-correlated with:

  the hand-built chain      modelled container abundance x its temperature response
  temperature alone         the week's mean temperature
  the calendar alone        the same cell's average for that week in its other years
  learned, cells held out   the package's weather features and trees, trained on
                            four fifths of the cells and scored on the rest

Scores: within a cell over all weeks; within the warm season (weeks 22-40); between
years (season means, cells with four or more years); beyond the calendar (the
week-of-year normal removed from both sides); and between cells (season means).

Caveats: eggs are not biting adults, and they follow them by a week or so. Most
Italian cells are treated with larvicide. The model's temperature curves are
Ae. aegypti's; these are Ae. albopictus, which tolerates more cold.

    pip install numpy pandas scikit-learn openpyxl
    python validation/fetch_vectabundance.py
    python validation/vectabundance_test.py
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import activity, learned, openmeteo  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402
from mosquitomap.guilds import CONTAINER  # noqa: E402

from fetch_vectabundance import load_cells, weather_path  # noqa: E402
from neon_common import spearman  # noqa: E402

SEASON = range(22, 41)     # late May to early October
MIN_WEEKS = 20
FEATURES = learned.WEATHER_FEATURES + learned.CLIMATE_FEATURES


def cell_table(cell: Dict, path: Path) -> List[Dict]:
    """One row per observed week: eggs, the chain's value, temperature and the learned features."""
    days = openmeteo.parse_daily(json.loads(path.read_text()))
    lat = cell["latitude"]
    water = water_balance(days, lat)
    sim = simulate_all(days, lat, water=water)
    climate = learned.climate_from_days(days)
    builder = learned.FeatureBuilder(days, lat, climate, water, sim) if climate else None
    index = {d.day: i for i, d in enumerate(days)}
    rows = []
    for stamp, eggs in cell["weeks"]:
        end = date.fromisoformat(stamp)
        span = [index[end - timedelta(days=k)] for k in range(7) if end - timedelta(days=k) in index]
        if len(span) < 7:
            continue
        chain, temperature = [], []
        for i in span:
            night = 0.5 * (days[i].tmean_c + days[min(i + 1, len(days) - 1)].tmin_c)
            chain.append(sim["container_tiger"][i] * activity.tiger_thermal(night))
            temperature.append(days[i].tmean_c)
        mid = span[3]
        features = builder.row(mid) if builder else None
        hybrid_features = None
        if features is not None:
            from mosquitomap.abundance import tiger_diapause_gate
            mid_night = 0.5 * (days[mid].tmean_c + days[min(mid + 1, len(days) - 1)].tmin_c)
            hybrid_features = dict(features)
            hybrid_features.update(
                diapause_gate=round(tiger_diapause_gate(lat, days[mid].day.timetuple().tm_yday), 6),
                tiger_thermal=round(activity.tiger_thermal(mid_night), 6),
                sim_container=round(sim["container"][mid], 6),
                sim_container_tiger=round(sim["container_tiger"][mid], 6),
                container_water=round(water[mid].container_mm, 4),
            )
        rows.append({"year": end.isocalendar()[0], "week": end.isocalendar()[1], "eggs": eggs,
                     "hand-built chain": float(np.mean(chain)), "temperature alone": float(np.mean(temperature)),
                     "features": features, "hybrid_features": hybrid_features})
    return rows


def calendar(rows: List[Dict]) -> None:
    """Each week scored by the same cell's mean log eggs for that week in its other years."""
    for r in rows:
        others = [np.log(o["eggs"] + 1.0) for o in rows if o["week"] == r["week"] and o["year"] != r["year"]]
        r["the calendar alone"] = float(np.mean(others)) if len(others) >= 2 else float("nan")


def cell_scores(rows: List[Dict], key: str) -> Dict[str, float]:
    rows = [r for r in rows if r.get(key) is not None and np.isfinite(r[key])]
    out = {"within": float("nan"), "warm": float("nan"), "years": float("nan"), "beyond": float("nan"),
           "season_obs": float("nan"), "season_pred": float("nan")}
    if len(rows) < MIN_WEEKS or sum(r["eggs"] > 0 for r in rows) < 8:
        return out
    out["within"] = spearman([r["eggs"] for r in rows], [r[key] for r in rows])
    warm = [r for r in rows if r["week"] in SEASON]
    if len(warm) >= 12:
        out["warm"] = spearman([r["eggs"] for r in warm], [r[key] for r in warm])
        out["season_obs"] = float(np.mean([r["eggs"] for r in warm]))
        out["season_pred"] = float(np.mean([r[key] for r in warm]))
    seasons: Dict[int, List[Dict]] = {}
    for r in warm:
        seasons.setdefault(r["year"], []).append(r)
    seasons = {y: v for y, v in seasons.items() if len(v) >= 12}
    if len(seasons) >= 4:
        out["years"] = spearman([np.mean([r["eggs"] for r in v]) for v in seasons.values()],
                                [np.mean([r[key] for r in v]) for v in seasons.values()])
    a, b = [], []
    for r in warm:   # anomalies from the other years' normal for that week
        others = [o for o in warm if o["week"] == r["week"] and o["year"] != r["year"]]
        if len(others) >= 2:
            a.append(np.log(r["eggs"] + 1.0) - np.mean([np.log(o["eggs"] + 1.0) for o in others]))
            b.append(r[key] - np.mean([o[key] for o in others]))
    if len(a) >= MIN_WEEKS:
        out["beyond"] = spearman(a, b)
    return out


def learned_held_out(cells: Dict[str, List[Dict]]) -> None:
    """Adds held-out tree predictions (legacy climate-included + packaged lat-invariant hurdle hybrid)."""
    import math
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold

    from mosquitomap.abundance import tiger_diapause_gate
    from phase3b_container_benchmark import LAT_INV_WITH_MECH
    from train_abundance import HURDLE_SETTINGS, SETTINGS

    rows = [(key, r) for key, table in cells.items() for r in table if r["features"] is not None]
    x = np.array([[r["features"][n] for n in FEATURES] for _, r in rows])
    y_raw = np.array([r["eggs"] for _, r in rows])
    y = np.log(y_raw + 1.0)
    y_pos = (y_raw > 0.0).astype(int)
    groups = np.array([key for key, _ in rows])
    for train, test in GroupKFold(n_splits=5).split(x, groups=groups):
        model = HistGradientBoostingRegressor(**SETTINGS).fit(x[train], y[train])
        for i, value in zip(test, model.predict(x[test])):
            rows[i][1]["learned, cells held out"] = float(value)

    # Strictly 5-fold cell-held-out CV of the packaged latitude-invariant Hurdle hybrid
    x_h = np.array([[r["hybrid_features"][n] for n in LAT_INV_WITH_MECH] for _, r in rows])
    for train, test in GroupKFold(n_splits=5).split(x_h, groups=groups):
        clf = HistGradientBoostingClassifier(**HURDLE_SETTINGS).fit(x_h[train], y_pos[train])
        tr_p = train[y_raw[train] > 0.0]
        reg = HistGradientBoostingRegressor(**HURDLE_SETTINGS).fit(x_h[tr_p], np.log(y_raw[tr_p]))
        preds = clf.predict_proba(x_h[test])[:, 1] * np.exp(reg.predict(x_h[test]))
        for i, val in zip(test, preds):
            hf = rows[i][1]["hybrid_features"]
            hyb_ab = math.sqrt(max(0.0, float(val)) * max(0.0, hf["sim_container_tiger"]))
            rows[i][1]["packaged hybrid (held out)"] = float(hyb_ab * hf["tiger_thermal"])


def main() -> None:
    cells = {key: cell for key, cell in load_cells().items() if weather_path(key).exists()}
    tables = {key: cell_table(cell, weather_path(key)) for key, cell in cells.items()}
    tables = {key: rows for key, rows in tables.items() if len(rows) >= MIN_WEEKS}
    for rows in tables.values():
        calendar(rows)
    learned_held_out(tables)
    countries: Dict[str, int] = {}
    for key in tables:
        countries[cells[key]["country"]] = countries.get(cells[key]["country"], 0) + 1
    report: Dict = {"cells": len(tables), "cells_by_country": countries,
                    "weeks": int(sum(len(r) for r in tables.values())), "scores": {}, "scorecard": {}}
    print(f"{len(tables)} cells ({', '.join(f'{n} {c}' for c, n in sorted(countries.items()))}), "
          f"{report['weeks']} weeks of ovitrap counts\n")
    print(f"{'':<26}{'within a cell':>14}{'warm season':>13}{'between years':>15}{'beyond calendar':>17}{'between cells':>15}")
    for key in ("hand-built chain", "packaged hybrid (held out)", "temperature alone", "the calendar alone", "learned, cells held out"):
        per_cell = [cell_scores(rows, key) for rows in tables.values()]

        def median(name: str) -> float:
            values = [s[name] for s in per_cell if np.isfinite(s[name])]
            return float(np.median(values)) if values else float("nan")
        pairs = [(s["season_obs"], s["season_pred"]) for s in per_cell if np.isfinite(s["season_pred"])]
        between = spearman([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) >= 8 else float("nan")
        if key == "the calendar alone":
            between = float("nan")   # it is built from the cell's own counts
        s = {"within_cell": median("within"), "warm_season": median("warm"), "between_years": median("years"),
             "beyond_the_calendar": median("beyond"), "between_cells": between,
             "cells_scored": int(sum(np.isfinite(c["within"]) for c in per_cell))}
        report["scores"][key] = s
        print(f"{key:<26}{s['within_cell']:>+14.2f}{s['warm_season']:>+13.2f}{s['between_years']:>+15.2f}"
              f"{s['beyond_the_calendar']:>+17.2f}{s['between_cells']:>+15.2f}")
    pkg = report["scores"]["packaged hybrid (held out)"]
    report["scorecard"] = {"Europe, timing over the year": [pkg["within_cell"], True],
                           "Europe, timing in the warm season": [pkg["warm_season"], True],
                           "Europe, ranking places": [pkg["between_cells"], True]}
    out = HERE / "results" / "vectabundance_test.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
