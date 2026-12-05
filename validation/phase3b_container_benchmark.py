"""Phase 3B Benchmark: Latitude-Invariant & Hurdle Learned Container Aedes Models.

Tests whether a pure-Python exportable learned container Aedes model trained on the
32 European VectAbundance ovitrap cells (14,367 weeks) can simultaneously:
  1. Massively beat the hand-built container ODE on held-out European cells (5-fold GroupKFold),
     especially warm-season timing (baseline 0.333) and beyond-calendar (0.166), AND
  2. Transfer zero-shot across the Atlantic to St. Augustine, Florida BG-Sentinel traps
     (29.9 N, 14 deg south of Italy) and beat BOTH the hand-built chain (0.590) AND
     temperature alone (0.671)!

Key hypothesis: the legacy European tree failed to transfer to Florida (0.565) because
it split on raw CLIMATE_FEATURES and raw northern day_length (15.5 h in Milan vs 14.0 h
in Florida). Replacing climate/latitude shortcuts with latitude-invariant weather,
asymmetric biological photoperiodic diapause_gate(lat, doy), and the mechanistic ODE state
should transfer cleanly across continents.

Usage:
    .venv/bin/python validation/phase3b_container_benchmark.py
"""
from __future__ import annotations

import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from mosquitomap import activity, learned, openmeteo  # noqa: E402
from mosquitomap.abundance import simulate_all, tiger_diapause_gate, water_balance  # noqa: E402
from mosquitomap.guilds import CONTAINER  # noqa: E402
from mosquitomap.index import daily_weather  # noqa: E402

from climatology import load as load_city_weather  # noqa: E402
from fetch_vectabundance import load_cells, weather_path  # noqa: E402
from fetch_weather import SITES, YEARS  # noqa: E402
from florida_districts_test import CONTAINER_SERIES, beyond_calendar, nightly  # noqa: E402
from neon_common import spearman  # noqa: E402
from train_abundance import HURDLE_SETTINGS, SETTINGS  # noqa: E402
from vectabundance_test import FEATURES as LEGACY_EU_FEATURES, MIN_WEEKS, SEASON, cell_scores  # noqa: E402

OUT_PATH = HERE / "results" / "phase3b_container_benchmark.json"

LAT_INV_WEATHER = [
    "t_night", "t_3", "t_7", "t_14", "t_30", "t_60",
    "p_3", "p_7", "p_14", "p_28", "p_56",
    "wet_days_28", "since_5mm", "et0_28", "balance_28",
    "day_length_change", "diapause_gate", "tiger_thermal",
]
LAT_INV_WITH_MECH = LAT_INV_WEATHER + ["sim_container", "sim_container_tiger", "container_water"]
PURE_THERMAL_HYDRO = [
    "t_night", "t_7", "t_14", "t_30",
    "p_7", "p_14", "p_28", "wet_days_28", "balance_28",
    "diapause_gate", "tiger_thermal", "sim_container_tiger",
]


def _extra_row(days, lat: float, water, sim, i: int) -> Dict[str, float]:
    d = days[i]
    doy = d.day.timetuple().tm_yday
    night = 0.5 * (d.tmean_c + days[min(i + 1, len(days) - 1)].tmin_c)
    return {
        "diapause_gate": round(tiger_diapause_gate(lat, doy), 6),
        "tiger_thermal": round(activity.tiger_thermal(night), 6),
        "sim_container": round(sim["container"][i], 6),
        "sim_container_tiger": round(sim["container_tiger"][i], 6),
        "container_water": round(water[i].container_mm, 4),
    }


def build_europe_tables() -> Dict[str, List[Dict]]:
    cells = {k: c for k, c in load_cells().items() if weather_path(k).exists()}
    tables: Dict[str, List[Dict]] = {}
    for key, cell in cells.items():
        days = openmeteo.parse_daily(json.loads(weather_path(key).read_text()))
        lat = cell["latitude"]
        water = water_balance(days, lat)
        sim = simulate_all(days, lat, water=water)
        climate = learned.climate_from_days(days, lat=lat)
        builder = learned.FeatureBuilder(days, lat, climate, water, sim) if climate else None
        index = {d.day: i for i, d in enumerate(days)}
        rows = []
        for stamp, eggs in cell["weeks"]:
            end = date.fromisoformat(stamp)
            span = [index[end - timedelta(days=k)] for k in range(7) if end - timedelta(days=k) in index]
            if len(span) < 7:
                continue
            mid = span[3]
            feat = builder.row(mid) if builder else None
            if feat is None:
                continue
            feat.update(_extra_row(days, lat, water, sim, mid))
            chain = [sim["container_tiger"][i] * activity.tiger_thermal(
                0.5 * (days[i].tmean_c + days[min(i + 1, len(days) - 1)].tmin_c)
            ) for i in span]
            temp = [days[i].tmean_c for i in span]
            rows.append({
                "year": end.isocalendar()[0],
                "week": end.isocalendar()[1],
                "eggs": float(eggs),
                "hand_chain": float(np.mean(chain)),
                "temp_alone": float(np.mean(temp)),
                "features": feat,
            })
        if len(rows) >= MIN_WEEKS:
            tables[key] = rows
    return tables


def build_florida_table():
    _, pattern, city = CONTAINER_SERIES
    observed, _ = nightly(pattern, "BG")
    st_aug_p = HERE / "cache" / "florida_districts" / "daily_st_augustine.json"
    if st_aug_p.exists():
        days = openmeteo.parse_daily(json.loads(st_aug_p.read_text()))
        lat = 29.8947
    else:
        days = daily_weather(load_city_weather(city, YEARS))
        lat = SITES[city][0]
    water = water_balance(days, lat)
    sim = simulate_all(days, lat, water=water)
    climate = learned.climate_from_days(days, lat=lat)
    builder = learned.FeatureBuilder(days, lat, climate, water, sim)
    idx = {d.day: i for i, d in enumerate(days)}
    rows = []
    for n in sorted(observed):
        i = idx.get(n)
        if i is None:
            continue
        feat = builder.row(i)
        if feat is None:
            continue
        feat.update(_extra_row(days, lat, water, sim, i))
        night_t = 0.5 * (days[i].tmean_c + days[min(i + 1, len(days) - 1)].tmin_c)
        rows.append({
            "night": n,
            "obs": float(observed[n]["container"]),
            "hand_chain": sim["container"][i] * activity.thermal_factor(CONTAINER, night_t),
            "hand_tiger": sim["container_tiger"][i] * activity.tiger_thermal(night_t),
            "temp_alone": days[i].tmean_c,
            "features": feat,
        })
    return rows


def score_europe(tables: Dict[str, List[Dict]], key: str) -> Dict[str, float]:
    per = [cell_scores(rows, key) for rows in tables.values()]
    def med(name: str) -> float:
        vals = [s[name] for s in per if np.isfinite(s[name])]
        return round(float(np.median(vals)), 4) if vals else float("nan")
    pairs = [(s["season_obs"], s["season_pred"]) for s in per if np.isfinite(s["season_pred"])]
    between = round(spearman([p[0] for p in pairs], [p[1] for p in pairs]), 4) if len(pairs) >= 8 else float("nan")
    return {
        "within_cell": med("within"),
        "warm_season": med("warm"),
        "between_years": med("years"),
        "beyond_calendar": med("beyond"),
        "between_cells": between,
    }


def score_florida(fl_rows: List[Dict], preds: Sequence[float], log_pred: bool = False) -> Dict[str, float]:
    nights = [r["night"] for r in fl_rows]
    obs = [r["obs"] for r in fl_rows]
    return {
        "timing": round(spearman(obs, preds), 4),
        "beyond_calendar": round(beyond_calendar(nights, obs, list(preds), log_pred=log_pred), 4),
    }


def main() -> None:
    print("Loading 32 European VectAbundance cells + St. Augustine BG-Sentinel...", flush=True)
    eu = build_europe_tables()
    fl = build_florida_table()
    flat = [(k, r) for k, rows in eu.items() for r in rows]
    y_eu = np.array([r["eggs"] for _, r in flat])
    y_log = np.log(y_eu + 1.0)
    y_pos = (y_eu > 0.0).astype(int)
    groups = np.array([k for k, _ in flat])
    gkf = GroupKFold(n_splits=5)

    results: Dict[str, Dict] = {}

    # Baselines
    results["0_hand_chain"] = {
        "europe": score_europe(eu, "hand_chain"),
        "st_augustine": score_florida(fl, [r["hand_chain"] for r in fl], log_pred=True),
    }
    results["0b_hand_tiger"] = {
        "europe": score_europe(eu, "hand_chain"),
        "st_augustine": score_florida(fl, [r["hand_tiger"] for r in fl], log_pred=True),
    }
    results["1_temp_alone"] = {
        "europe": score_europe(eu, "temp_alone"),
        "st_augustine": score_florida(fl, [r["temp_alone"] for r in fl], log_pred=False),
    }

    configs = [
        ("2_eu_full_legacy", LEGACY_EU_FEATURES, "reg", SETTINGS),
        ("3_lat_inv_weather_reg", LAT_INV_WEATHER, "reg", HURDLE_SETTINGS),
        ("4_lat_inv_mech_reg", LAT_INV_WITH_MECH, "reg", HURDLE_SETTINGS),
        ("5_lat_inv_mech_hurdle", LAT_INV_WITH_MECH, "hurdle", HURDLE_SETTINGS),
        ("6_compact_thermal_hydro_hurdle", PURE_THERMAL_HYDRO, "hurdle", dict(
            max_iter=150, learning_rate=0.04, max_leaf_nodes=8, min_samples_leaf=40,
            l2_regularization=5.0, max_features=0.8, random_state=0)),
        ("7_compact_thermal_hydro_reg", PURE_THERMAL_HYDRO, "reg", dict(
            max_iter=150, learning_rate=0.04, max_leaf_nodes=8, min_samples_leaf=40,
            l2_regularization=5.0, max_features=0.8, random_state=0)),
    ]

    for name, feats, kind, params in configs:
        X_eu = np.array([[r["features"][f] for f in feats] for _, r in flat])
        X_fl = np.array([[r["features"][f] for f in feats] for r in fl])
        oof = np.zeros(len(flat))
        for tr, te in gkf.split(X_eu, groups=groups):
            if kind == "reg":
                m = HistGradientBoostingRegressor(**params).fit(X_eu[tr], y_log[tr])
                oof[te] = np.maximum(0.0, np.exp(m.predict(X_eu[te])) - 1.0)
            else:
                clf = HistGradientBoostingClassifier(**params).fit(X_eu[tr], y_pos[tr])
                tr_p = tr[y_eu[tr] > 0.0]
                reg = HistGradientBoostingRegressor(**params).fit(X_eu[tr_p], np.log(y_eu[tr_p]))
                oof[te] = clf.predict_proba(X_eu[te])[:, 1] * np.exp(reg.predict(X_eu[te]))
        for (_, r), val in zip(flat, oof):
            r[name] = float(val)

        # Zero-shot transfer to St. Augustine, FL
        if kind == "reg":
            mf = HistGradientBoostingRegressor(**params).fit(X_eu, y_log)
            fl_pred = np.maximum(0.0, np.exp(mf.predict(X_fl)) - 1.0)
        else:
            clff = HistGradientBoostingClassifier(**params).fit(X_eu, y_pos)
            regf = HistGradientBoostingRegressor(**params).fit(X_eu[y_eu > 0.0], np.log(y_eu[y_eu > 0.0]))
            fl_pred = clff.predict_proba(X_fl)[:, 1] * np.exp(regf.predict(X_fl))

        results[name] = {
            "europe": score_europe(eu, name),
            "st_augustine": score_florida(fl, fl_pred, log_pred=True),
        }

        # Also test 50/50 geometric hybrid with hand-built mechanistic tiger chain
        hyb_name = f"{name}_hybrid"
        for (_, r), val in zip(flat, oof):
            r[hyb_name] = float(math.sqrt(max(0.0, val) * max(1e-6, r["hand_chain"])))
        fl_hyb = [math.sqrt(max(0.0, p) * max(1e-6, r["hand_tiger"])) for p, r in zip(fl_pred, fl)]
        results[hyb_name] = {
            "europe": score_europe(eu, hyb_name),
            "st_augustine": score_florida(fl, fl_hyb, log_pred=True),
        }

    print(f"\n{'Model':<38s} | {'EU yr':>6} {'warm':>6} {'yrs':>6} {'bey':>6} {'rank':>6} | {'FL time':>7} {'FL bey':>7}")
    print("-" * 96)
    for name, res in results.items():
        e, f = res["europe"], res["st_augustine"]
        print(
            f"{name:<38s} | {e['within_cell']:>6.3f} {e['warm_season']:>6.3f} "
            f"{e['between_years']:>6.3f} {e['beyond_calendar']:>6.3f} {e['between_cells']:>6.3f} | "
            f"{f['timing']:>7.3f} {f['beyond_calendar']:>7.3f}"
        )

    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {OUT_PATH.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
