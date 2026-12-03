"""Phase 2 held-out feature ablation for marsh phenology and urban Culex timing.

Tests candidate ecological features via strict 5-fold site-grouped CV on all 46 NEON sites,
plus zero-shot evaluation on Chicago's 20-season WNV gravid-trap record and cached CO2 town networks.

    .venv/bin/python validation/marsh_culex_features_test.py
"""
from __future__ import annotations

import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from mosquitomap import learned, openmeteo  # noqa: E402
from mosquitomap.abundance import DailyWeather, hargreaves_et0, simulate_all, water_balance  # noqa: E402
import chicago_town_test as chi  # noqa: E402
from fetch_rivers import load_flow  # noqa: E402
from neon_common import load_bouts, load_sites, load_weather, spearman  # noqa: E402
from neon_transfer import MIN_BOUTS, night_rows  # noqa: E402
from train_abundance import FLOOR, SETTINGS, evaluate  # noqa: E402


def compute_extra_features(days: Sequence[DailyWeather], lat: float) -> Dict[int, Dict[str, float]]:
    """Compute candidate Phase 2 features per day index `d` (matching FeatureBuilder.row(d))."""
    n = len(days)
    # Normal annual GDD10 across the multi-year record
    gdd_by_year: Dict[int, float] = {}
    for d in days:
        gdd_by_year[d.day.year] = gdd_by_year.get(d.day.year, 0.0) + max(0.0, d.tmean_c - 10.0)
    full_years = [v for y, v in gdd_by_year.items() if sum(1 for d in days if d.day.year == y) >= 350]
    normal_gdd10 = float(np.mean(full_years)) if full_years else max(150.0, float(np.mean(list(gdd_by_year.values()))))

    precip = [d.precip_mm for d in days]
    tmean = [d.tmean_c for d in days]
    tmin = [d.tmin_c for d in days]
    et0 = [d.et0_mm if d.et0_mm is not None else hargreaves_et0(d.day, lat, d.tmean_c, d.tmin_c, d.tmax_c) for d in days]

    # Cumulative arrays
    cum_p = [0.0]
    cum_et0 = [0.0]
    cum_t = [0.0]
    cum_dry_warm = [0.0]
    for p, e, t in zip(precip, et0, tmean):
        cum_p.append(cum_p[-1] + p)
        cum_et0.append(cum_et0[-1] + e)
        cum_t.append(cum_t[-1] + t)
        cum_dry_warm.append(cum_dry_warm[-1] + (1.0 if p < 3.0 and t >= 18.0 else 0.0))

    # GDD10 YTD and catch-basin flush survival state
    gdd_ytd: List[float] = [0.0] * n
    flush_state: List[float] = [1.0] * n
    gdd_acc = 0.0
    f_cur = 1.0
    for k, d in enumerate(days):
        if (d.day.month, d.day.day) == (1, 1):
            gdd_acc = 0.0
        gdd_acc += max(0.0, d.tmean_c - 10.0)
        gdd_ytd[k] = gdd_acc
        # Geery & Holub (1989): heavy storms (>8 mm/d) flush catch-basin larvae; recovers over ~10 days
        if d.precip_mm >= 8.0:
            surv = math.exp(-(d.precip_mm - 8.0) / 28.0)
            f_cur *= surv
        f_cur = f_cur + 0.12 * (1.0 - f_cur)
        flush_state[k] = f_cur

    out: Dict[int, Dict[str, float]] = {}
    for d in range(180, n):
        d1 = d + 1
        nxt = min(d + 1, n - 1)
        t_night = 0.5 * (tmean[d] + tmin[nxt])
        t_14 = (cum_t[d1] - cum_t[d1 - 14]) / 14.0
        p_180 = cum_p[d1] - cum_p[d1 - 180]
        et0_180 = cum_et0[d1] - cum_et0[d1 - 180]
        max_p1_14 = max(precip[d - 13 : d1])
        max_p3_14 = max(cum_p[j + 1] - cum_p[j - 2] for j in range(d - 11, d1))
        doy = days[nxt].day.timetuple().tm_yday
        dl = learned.day_length(lat, doy)
        dl_chg = dl - learned.day_length(lat, doy - 14)
        # Photoperiodic diapause cue (Field et al. 2022): shortening days <= 13.5h and cool t_14 <= 20 C
        dl_sig = min(1.0, max(0.0, (14.0 - dl) / 1.5)) if dl_chg < 0 else 0.0
        t_sig = min(1.0, max(0.0, (22.0 - t_14) / 6.0))
        diapause = dl_sig * t_sig

        out[d] = {
            "gdd10_norm": round(gdd_ytd[d] / max(normal_gdd10, 150.0), 6),
            "t_night_anom": round(t_night - t_14, 6),
            "p_180": round(p_180, 6),
            "balance_180": round(p_180 - et0_180, 6),
            "max_p1_14": round(max_p1_14, 6),
            "max_p3_14": round(max_p3_14, 6),
            "dry_warm_21": round(cum_dry_warm[d1] - cum_dry_warm[d1 - 21], 6),
            "basin_flush": round(flush_state[d], 6),
            "diapause_cue": round(diapause, 6),
        }
    return out


def build_neon_table() -> pd.DataFrame:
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
        sim = simulate_all(days, site.lat, water=water)
        river = learned.flow_ranks(load_flow(f"neon {site.key}"))
        builder = learned.FeatureBuilder(days, site.lat, climate, water, sim, river)
        extra = compute_extra_features(days, site.lat)
        for i, bout in nights:
            d = i - 1
            row = builder.row(d)
            if row is None or d not in extra:
                continue
            row.update(extra[d])
            row.update(
                site=site.key,
                date=bout.day.isoformat(),
                floodwater=bout.catch["summer_flood"],
                snowmelt=bout.catch["snowmelt"],
                marsh=bout.catch["bite_marsh"],
                culex=bout.catch["bite_culex"],
            )
            for key in ("marsh", "culex"):
                thermal = round(learned.activity.thermal_factor(learned.CULEX, row["t_night"]), 6)
                row[f"active_{key}"] = thermal > 0.25
            records.append(row)
    return pd.DataFrame.from_records(records)


def eval_variant(
    table: pd.DataFrame,
    lats: Dict[str, float],
    guild: str,
    add_weather: Sequence[str],
    add_climate: Sequence[str] = (),
) -> Tuple[Dict[str, float], List[Tuple[HistGradientBoostingRegressor, List[str]]]]:
    members = [
        list(learned.GUILD_MEMBERS[guild][0]) + list(add_weather),
        list(learned.GUILD_MEMBERS[guild][1]) + list(add_weather) + list(add_climate),
    ]
    target = np.log(table[guild].to_numpy() + FLOOR)
    groups = table["site"].to_numpy()
    member_oof = []
    fitted = []
    for names in members:
        x = np.column_stack([table[n].to_numpy() for n in names])
        oof = np.zeros(len(table))
        for tr, te in GroupKFold(n_splits=5).split(x, groups=groups):
            oof[te] = HistGradientBoostingRegressor(**SETTINGS).fit(x[tr], target[tr]).predict(x[te])
        member_oof.append(oof)
        fitted.append((HistGradientBoostingRegressor(**SETTINGS).fit(x, target), names))
    pred = np.mean(member_oof, axis=0)
    return evaluate(table, guild, pred, lats), fitted


def eval_chicago(fitted_members: List[Tuple[HistGradientBoostingRegressor, List[str]]]) -> Dict[str, float]:
    days = openmeteo.parse_daily(json.loads(chi.WEATHER.read_text()))
    water = water_balance(days, chi.LAT)
    sim = simulate_all(days, chi.LAT, water=water)
    climate = learned.climate_from_days(days, lat=chi.LAT)
    builder = learned.FeatureBuilder(days, chi.LAT, climate, water, sim)
    extra = compute_extra_features(days, chi.LAT)
    daily_pred: Dict[date, float] = {}
    for i, d in enumerate(days):
        row = builder.row(i)
        if row is None or i not in extra:
            continue
        row.update(extra[i])
        lp = np.mean([m.predict([[row[n] for n in names]])[0] for m, names in fitted_members])
        daily_pred[d.day] = max(0.0, math.exp(float(lp)) - FLOOR)
    obs, starts, _ = chi.observed()
    pred_wk = {k: chi.weekly(daily_pred, starts[k], 0) for k in obs}
    return chi.scores(obs, pred_wk)


def main() -> None:
    table = build_neon_table()
    lats = {s.key: s.lat for s in load_sites()}
    print(f"Loaded {len(table)} site-nights across {table['site'].nunique()} NEON sites\n")

    print("=== MARSH FEATURE ABLATION (46 NEON sites held out) ===")
    marsh_variants = [
        ("baseline", [], []),
        ("+gdd10_norm", ["gdd10_norm"], []),
        ("+t_night_anom", ["t_night_anom"], []),
        ("+p_180", ["p_180"], []),
        ("+balance_180", ["balance_180"], []),
        ("+gdd_norm+t_anom", ["gdd10_norm", "t_night_anom"], []),
        ("+gdd_norm+bal180", ["gdd10_norm", "balance_180"], []),
        ("+gdd_norm+p180+tanom", ["gdd10_norm", "p_180", "t_night_anom"], []),
        ("+all_marsh", ["gdd10_norm", "t_night_anom", "p_180", "balance_180"], []),
    ]
    print(f"  {'variant':<24s}{'within':>8s}{'warm':>8s}{'between':>9s}{'med_err':>9s}{'p90_err':>9s}")
    for name, aw, ac in marsh_variants:
        ev, _ = eval_variant(table, lats, "marsh", aw, ac)
        print(
            f"  {name:<24s}{ev['within_site']:>+8.3f}{ev['warm_season']:>+8.3f}"
            f"{ev['between_sites']:>+9.3f}{ev['level_error_doublings_median']:>9.2f}"
            f"{ev['level_error_doublings_p90']:>9.2f}"
        )

    print("\n=== CULEX FEATURE ABLATION (46 NEON sites + Chicago 20 seasons) ===")
    culex_variants = [
        ("baseline", [], []),
        ("+gdd10_norm", ["gdd10_norm"], []),
        ("+t_night_anom", ["t_night_anom"], []),
        ("+max_p1_14", ["max_p1_14"], []),
        ("+dry_warm_21", ["dry_warm_21"], []),
        ("+basin_flush", ["basin_flush"], []),
        ("+diapause_cue", ["diapause_cue"], []),
        ("+flush+dry_warm", ["max_p1_14", "dry_warm_21", "basin_flush"], []),
        ("+flush+dry+diapause", ["max_p1_14", "dry_warm_21", "basin_flush", "diapause_cue"], []),
        ("+all_culex", ["gdd10_norm", "t_night_anom", "max_p1_14", "dry_warm_21", "basin_flush", "diapause_cue"], []),
    ]
    print(
        f"  {'variant':<24s}{'N_in':>7s}{'N_warm':>8s}{'N_bet':>7s}{'N_med':>7s}"
        f" | {'Chi_in':>7s}{'Chi_yr':>7s}{'Chi_bey':>8s}{'Chi_all':>8s}"
    )
    for name, aw, ac in culex_variants:
        ev, fitted = eval_variant(table, lats, "culex", aw, ac)
        cs = eval_chicago(fitted)
        print(
            f"  {name:<24s}{ev['within_site']:>+7.3f}{ev['warm_season']:>+8.3f}"
            f"{ev['between_sites']:>+7.3f}{ev['level_error_doublings_median']:>7.2f}"
            f" | {cs['within_season_median']:>+7.3f}{cs['between_years']:>+7.3f}"
            f"{cs['beyond_the_calendar']:>+8.3f}{cs['all_weeks']:>+8.3f}"
        )


if __name__ == "__main__":
    main()
