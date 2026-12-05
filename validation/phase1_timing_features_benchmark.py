"""Phase 1B Benchmark: Long-memory hydrology, thermal brood-emergence clock, and synoptic night anomalies.

Evaluates each candidate dynamical feature family strictly out-of-sample on:
  1. 20-Domain NEON Spatial Block CV (Row 4 seasonal timing & Row 4b warm-season timing)
  2. All 14 unseen US municipal CO2 trap networks (Row 5 town timing & Row 6 town level)

Only features that demonstrably improve out-of-sample performance without regressing
other guilds or towns should be promoted into mosquitomap/learned.py.

Usage:
    .venv/bin/python validation/phase1_timing_features_benchmark.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import town_networks_test as tnt  # noqa: E402
import train_abundance as ta  # noqa: E402
from mosquitomap import activity, learned  # noqa: E402
from mosquitomap.abundance import DailyWeather, hargreaves_et0, simulate_all, water_balance  # noqa: E402
from mosquitomap.guilds import CULEX, FLOODWATER  # noqa: E402
from neon_common import NEON_DOMAIN, load_bouts, load_sites, load_weather, spearman  # noqa: E402
from neon_transfer import MIN_BOUTS, MIN_NONZERO, night_rows  # noqa: E402
from fetch_rivers import load_flow  # noqa: E402

OUT_PATH = HERE / "results" / "phase1_timing_features_benchmark.json"


def extra_features_for_days(days: Sequence[DailyWeather], lat: float) -> Dict[int, Dict[str, float]]:
    """Compute candidate long-memory hydrology, thermal brood-clock, and synoptic features per day index."""
    n = len(days)
    rain = [0.0]
    et0 = [0.0]
    gdd = [0.0]
    dtr = [0.0]
    for d in days:
        rain.append(rain[-1] + d.precip_mm)
        e = d.et0_mm if d.et0_mm is not None else hargreaves_et0(d.day, lat, d.tmean_c, d.tmin_c, d.tmax_c)
        et0.append(et0[-1] + e)
        gdd.append(gdd[-1] + max(0.0, d.tmean_c - 10.0))
        dtr.append(dtr[-1] + max(0.0, d.tmax_c - d.tmin_c))

    out: Dict[int, Dict[str, float]] = {}
    for i in range(90, n):
        i1 = i + 1
        # Long-memory hydrology (180d & 365d, gracefully scaled if <365d history available)
        w180 = min(180, i1)
        w365 = min(365, i1)
        p180 = (rain[i1] - rain[i1 - w180]) * (180.0 / w180)
        e180 = (et0[i1] - et0[i1 - w180]) * (180.0 / w180)
        p365 = (rain[i1] - rain[i1 - w365]) * (365.0 / w365)
        e365 = (et0[i1] - et0[i1 - w365]) * (365.0 / w365)
        b180 = p180 - e180
        b365 = p365 - e365
        p28 = rain[i1] - rain[i1 - 28]
        e28 = et0[i1] - et0[i1 - 28]
        b28 = p28 - e28

        # Thermal-time brood emergence pulse: rainfall k=5..35 days ago weighted by degree-days since rain
        # peaking at ~140 GDD10 (typical Aedes vexans / floodwater egg-to-adult thermal requirement).
        brood_pulse = 0.0
        brood_culex = 0.0
        for k in range(5, min(36, i1)):
            pr = days[i - k].precip_mm
            if pr < 2.0:
                continue
            dg = gdd[i1] - gdd[i1 - k]
            if 30.0 <= dg <= 360.0:
                brood_pulse += pr * math.exp(-0.5 * ((dg - 140.0) / 55.0) ** 2)
                brood_culex += pr * math.exp(-0.5 * ((dg - 200.0) / 70.0) ** 2)

        p_lag_10_24 = rain[i1 - 9] - rain[max(0, i1 - 24)]
        dtr_3 = (dtr[i1] - dtr[i1 - 3]) / 3.0
        dtr_7 = (dtr[i1] - dtr[i1 - 7]) / 7.0
        doy = days[i].day.timetuple().tm_yday
        ang = 2.0 * math.pi * doy / 365.25
        # Nights since last >=15 mm rain and GDD accumulated since then
        gdd_since_15 = 0.0
        for k in range(0, min(60, i1)):
            if days[i - k].precip_mm >= 15.0:
                gdd_since_15 = gdd[i1] - gdd[i1 - k]
                break
        else:
            gdd_since_15 = 600.0

        out[i] = {
            "p_180": round(p180, 4),
            "p_365": round(p365, 4),
            "balance_180": round(b180, 4),
            "balance_365": round(b365, 4),
            "water_anom_28": round(b28 - b365 / 13.0, 4),
            "brood_pulse": round(brood_pulse, 4),
            "brood_culex": round(brood_culex, 4),
            "p_lag_10_24": round(p_lag_10_24, 4),
            "gdd_since_15": round(min(gdd_since_15, 600.0), 4),
            "dtr_3": round(dtr_3, 4),
            "dtr_7": round(dtr_7, 4),
            "sin_doy": round(math.sin(ang), 6),
            "cos_doy": round(math.cos(ang), 6),
        }
    return out


def build_enriched_neon_table() -> pd.DataFrame:
    bouts = load_bouts()
    records: List[Dict] = []
    for site in load_sites():
        days = load_weather(site.key)
        if days is None:
            continue
        nights = night_rows(bouts[site.key], days)
        if len(nights) < MIN_BOUTS:
            continue
        climate = learned.climate_from_days(days, lat=site.lat)
        water = water_balance(days, site.lat)
        sim = simulate_all(days, site.lat)
        river = learned.flow_ranks(load_flow(f"neon {site.key}"))
        builder = learned.FeatureBuilder(days, site.lat, climate, water, sim, river)
        extras = extra_features_for_days(days, site.lat)
        for i, bout in nights:
            row = builder.row(i - 1)
            if row is None or (i - 1) not in extras:
                continue
            row.update(extras[i - 1])
            row["t_anom_14"] = round(row["t_night"] - row["t_14"], 4)
            row["t_anom_30"] = round(row["t_night"] - row["t_30"], 4)
            row.update(
                site=site.key, date=bout.day.isoformat(),
                floodwater=bout.catch["summer_flood"],
                snowmelt=bout.catch["snowmelt"],
                marsh=bout.catch["bite_marsh"],
                culex=bout.catch["bite_culex"],
            )
            for key in ta.TARGETS:
                source = "floodwater" if key in ("floodwater", "snowmelt") else "culex"
                thermal = round(activity.thermal_factor(ta.MECHANISTIC[source], row["t_night"]), 6)
                row[f"thermal_{key}"] = thermal
                row[f"active_{key}"] = row["t_night"] >= 8.0 if key == "snowmelt" else thermal > 0.25
            records.append(row)
    return pd.DataFrame.from_records(records)


def build_enriched_town_tables() -> Dict[str, pd.DataFrame]:
    by_network: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for e in tnt.catalogue():
        by_network[e["network"]].append(e)
    kept = tnt.saved_nightly()
    out: Dict[str, pd.DataFrame] = {}
    for name, entries in sorted(by_network.items()):
        observed = kept.get(name, {})
        days, _ = tnt.weather_for(name)
        if not days or len(observed) < tnt.MIN_NIGHTS:
            continue
        lat, _ = tnt.centre(entries)
        water = water_balance(days, lat)
        sim = simulate_all(days, lat, water=water)
        climate = learned.climate_from_days(days, lat=lat)
        river = load_flow(name)
        builder = learned.FeatureBuilder(days, lat, climate, water, sim, learned.flow_ranks(river))
        extras = extra_features_for_days(days, lat)
        idx = {d.day: i for i, d in enumerate(days)}
        rows = []
        for night, vals in sorted(observed.items()):
            i = idx.get(night)
            if i is None or i not in extras:
                continue
            row = builder.row(i)
            if row is None:
                continue
            row.update(extras[i])
            row["t_anom_14"] = round(row["t_night"] - row["t_14"], 4)
            row["t_anom_30"] = round(row["t_night"] - row["t_30"], 4)
            row["night"] = night
            for g in tnt.GUILDS:
                row[g] = vals[g] / tnt.NIGHT_HOURS
                curve = FLOODWATER if g in ("floodwater", "snowmelt") else CULEX
                row[f"thermal_{g}"] = round(activity.thermal_factor(curve, row["t_night"]), 6)
            rows.append(row)
        df = pd.DataFrame.from_records(rows)
        if len(df) >= tnt.MIN_NIGHTS:
            out[name] = df
    return out


def eval_variant(
    neon: pd.DataFrame,
    towns: Dict[str, pd.DataFrame],
    lats: Dict[str, float],
    extra_cols_by_guild: Dict[str, List[str]],
) -> Dict[str, Dict[str, float]]:
    doms = np.array([NEON_DOMAIN.get(s, s) for s in neon["site"]])
    w_all = ta.site_weights(neon)
    gkf = GroupKFold(n_splits=5)
    results: Dict[str, Dict[str, float]] = {}

    for g in ta.TARGETS:
        use_river = g == "floodwater"
        base_members = learned.river_members(g) if use_river else learned.GUILD_MEMBERS[g]
        extra = extra_cols_by_guild.get(g, [])
        members = [list(m) + extra for m in base_members]
        y_raw = neon[g].to_numpy()
        y_pos = (y_raw > 0.0).astype(int)

        # 1. Strict 5-fold NEON Domain-Block CV
        oof_p_list, oof_m_list = [], []
        full_models = []
        for names in members:
            X = np.column_stack([neon[f"thermal_{g}" if n == "thermal" else n].to_numpy() for n in names])
            oof_p, oof_m = np.zeros(len(neon)), np.zeros(len(neon))
            for tr, te in gkf.split(X, y_pos, doms):
                clf = HistGradientBoostingClassifier(**ta.HURDLE_SETTINGS).fit(X[tr], y_pos[tr], sample_weight=w_all[tr])
                oof_p[te] = clf.predict_proba(X[te])[:, 1]
                pos_tr = tr[y_raw[tr] > 0.0]
                reg = HistGradientBoostingRegressor(**ta.HURDLE_SETTINGS).fit(X[pos_tr], np.log(y_raw[pos_tr]), sample_weight=w_all[pos_tr])
                oof_m[te] = reg.predict(X[te])
            oof_p_list.append(oof_p)
            oof_m_list.append(oof_m)
            # Refit on all NEON sites for strictly zero-shot evaluation on the 14 unseen towns
            clf_f = HistGradientBoostingClassifier(**ta.HURDLE_SETTINGS).fit(X, y_pos, sample_weight=w_all)
            pos_all = y_raw > 0.0
            reg_f = HistGradientBoostingRegressor(**ta.HURDLE_SETTINGS).fit(X[pos_all], np.log(y_raw[pos_all]), sample_weight=w_all[pos_all])
            full_models.append((names, clf_f, reg_f))

        p_avg = np.mean(oof_p_list, axis=0)
        m_avg = np.mean(oof_m_list, axis=0)
        sm = ta.positive_smear(y_raw, m_avg)
        lin_oof = p_avg * sm * np.exp(m_avg)
        log_oof = np.log(lin_oof + ta.FLOOR)
        ev = ta.evaluate(neon, g, log_oof, lats)

        # 2. Strictly zero-shot evaluation on the 14 unseen US town networks
        t_timings, t_levels = [], []
        for tname, tdf in towns.items():
            if tdf[g].mean() * tnt.NIGHT_HOURS < tnt.MIN_CATCH:
                continue
            tp, tm = [], []
            for names, clf_f, reg_f in full_models:
                Xt = np.column_stack([tdf[f"thermal_{g}" if n == "thermal" else n].to_numpy() for n in names])
                tp.append(clf_f.predict_proba(Xt)[:, 1])
                tm.append(reg_f.predict(Xt))
            tpred = np.mean(tp, axis=0) * sm * np.exp(np.mean(tm, axis=0))
            obs = tdf[g].to_numpy()
            t_timings.append(spearman(obs, tpred))
            t_levels.append(abs(float(np.log2((tpred.mean() + ta.FLOOR) / (obs.mean() + ta.FLOOR)))))

        results[g] = {
            "neon_within": round(ev["within_site"], 4),
            "neon_warm": round(ev["warm_season"], 4),
            "neon_between": round(ev["between_sites"], 4),
            "neon_level_med": round(ev["level_error_doublings_median"], 3),
            "town_timing_med": round(float(np.median(t_timings)), 4) if t_timings else float("nan"),
            "town_level_med": round(float(np.median(t_levels)), 3) if t_levels else float("nan"),
            "town_n": len(t_timings),
        }
    return results


def main() -> None:
    print("Building enriched NEON and 14-town feature tables...", flush=True)
    neon = build_enriched_neon_table()
    towns = build_enriched_town_tables()
    lats = {s.key: s.lat for s in load_sites()}
    print(f"Loaded {len(neon)} NEON site-nights ({neon['site'].nunique()} sites) + {len(towns)} town networks", flush=True)

    experiments = [
        ("0_baseline", {}),
        ("1_long_hydro", {g: ["p_180", "p_365", "balance_180", "balance_365", "water_anom_28"] for g in ta.TARGETS}),
        ("2_brood_clock", {g: ["brood_pulse", "brood_culex", "p_lag_10_24", "gdd_since_15"] for g in ta.TARGETS}),
        ("3_synoptic_anom", {g: ["t_anom_14", "t_anom_30", "dtr_3", "dtr_7"] for g in ta.TARGETS}),
        ("4_seasonal_harm", {g: ["sin_doy", "cos_doy"] for g in ta.TARGETS}),
        ("5_hydro_plus_synoptic", {
            g: ["balance_180", "balance_365", "water_anom_28", "t_anom_14", "dtr_7"]
            for g in ta.TARGETS
        }),
        ("6_guild_targeted", {
            "floodwater": ["brood_pulse", "p_lag_10_24", "water_anom_28", "t_anom_14", "dtr_7"],
            "snowmelt": ["p_365", "t_anom_14", "dtr_7", "sin_doy", "cos_doy"],
            "marsh": ["p_180", "p_365", "balance_180", "balance_365", "water_anom_28", "sin_doy", "cos_doy", "t_anom_14"],
            "culex": ["brood_culex", "balance_180", "water_anom_28", "t_anom_14", "dtr_7", "sin_doy", "cos_doy"],
        }),
    ]

    all_res: Dict[str, Dict] = {}
    for name, spec in experiments:
        res = eval_variant(neon, towns, lats, spec)
        all_res[name] = res
        print(f"\n=== {name} ===", flush=True)
        for g in ta.TARGETS:
            r = res[g]
            print(
                f"  {g:11s} | NEON yr={r['neon_within']:.3f} warm={r['neon_warm']:.3f} rank={r['neon_between']:.3f} lvl={r['neon_level_med']:.2f}d "
                f"| TOWN time={r['town_timing_med']:.3f} lvl={r['town_level_med']:.2f}d",
                flush=True,
            )

    OUT_PATH.write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"\nwrote {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
