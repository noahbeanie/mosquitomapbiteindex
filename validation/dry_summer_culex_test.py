"""Fit and score dry-summer Culex candidates on licensed California trap data.

    python validation/dry_summer_culex_test.py

Fits only on VectorSurv California and Kern County. Western VecDyn towns are an
independent check. Predictions and observations are females per trap-night.
The packaged model is not changed by this script.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from dry_summer_culex import (  # noqa: E402
    NIGHT_HOURS,
    blend,
    day_length_hours,
    dry_summer_weight,
    duan_smear,
    fit_linear,
    level_error_night,
    per_trap_night,
    predict_linear,
    prior_winter_precip_mm,
    region_of,
    seasonal_curve,
    summer_precip_mm,
    window_mean_temp,
)
from heldout_traps import (  # noqa: E402
    aggregate_kern,
    aggregate_vectorsurv,
    load_kern_clusters,
    month_bounds,
)
from model_signal import packaged_catch  # noqa: E402
from stdlib_stats import mean, median, spearman  # noqa: E402
from weather_cache import fetch_daily  # noqa: E402

CACHE = HERE / "cache" / "heldout_traps"
POINTS = HERE / "data" / "ca_county_population_points.csv"
IRRIG = HERE / "data" / "county_irrigated_share.csv"
RESULTS = HERE / "results" / "dry_summer_culex_test.json"
REPORT = HERE / "results" / "dry_summer_culex_2026-12.md"
WEATHER = HERE / "cache" / "weather"
FORWARD_TRAIN_END = 2018
CURVE_TERMS = ("t14", "t14_sq", "day_length", "day_length_lag", "after_solstice", "irrigated")
CANDIDATES = ("season_v101", "curve_temp")


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def load_points() -> Dict[str, Tuple[float, float]]:
    out = {}
    with POINTS.open(newline="") as handle:
        for row in csv.DictReader(handle):
            out[row["county"]] = (float(row["lat"]), float(row["lon"]))
    return out


def load_irrigated() -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    with IRRIG.open(newline="") as handle:
        for row in csv.DictReader(handle):
            raw = row["irrigated_land_share"]
            out[row["place"]] = None if raw in ("", "None") else float(raw)
    return out


def weather_key(county: str) -> str:
    return "heldout_pop_" + county.replace(" ", "_")


def load_weather(county: str, lat: float, lon: float):
    path = WEATHER / f"{weather_key(county)}.json"
    if not path.exists():
        raise SystemExit(f"missing population-point weather for {county}")
    return fetch_daily(lat, lon, date(2001, 1, 1), date(2026, 12, 15), weather_key(county))


def month_features(days, lat: float, year: int, month: int) -> Optional[Dict[str, float]]:
    start, end = month_bounds(year, month)
    index = {d.day: i for i, d in enumerate(days)}
    temps, lengths, lags = [], [], []
    day = start
    while day <= end:
        temp = window_mean_temp(days, index, day, 14)
        if temp is not None:
            temps.append(temp)
            lengths.append(day_length_hours(lat, day.timetuple().tm_yday))
            lag_day = day - timedelta(days=30)
            lags.append(day_length_hours(lat, lag_day.timetuple().tm_yday))
        day += timedelta(days=1)
    if not temps:
        return None
    t14 = mean(temps)
    return {
        "t14": t14,
        "t14_sq": t14 * t14,
        "day_length": mean(lengths),
        "day_length_lag": mean(lags),
        "after_solstice": 1.0 if month >= 7 else 0.0,
    }


def v101_month_night(days, catch, year: int, month: int) -> Optional[float]:
    start, end = month_bounds(year, month)
    vals = []
    index = {d.day: i for i, d in enumerate(days)}
    day = start
    while day <= end:
        i = index.get(day)
        if i is not None and catch["culex"][i] is not None:
            vals.append(per_trap_night(catch["culex"][i]))
        day += timedelta(days=1)
    return mean(vals) if vals else None


def build_rows() -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    points = load_points()
    irrigated = load_irrigated()
    models = {}
    climate = {}
    for county, (lat, lon) in points.items():
        days = load_weather(county, lat, lon)
        catch = packaged_catch(days, lat, lon)
        if catch is None:
            raise SystemExit(f"v1.0.1 could not score {county}")
        summer = summer_precip_mm(days)
        models[county] = (days, catch, lat)
        climate[county] = {
            "lat": lat, "lon": lon, "summer_precip_mm": summer,
            "weight": dry_summer_weight(summer),
            "irrigated_land_share": irrigated.get(county),
        }
    rows: List[Dict[str, object]] = []
    for row in aggregate_vectorsurv(read_csv(CACHE / "vectorsurv_ca_abundance.csv")):
        county = str(row["county"])
        if county not in models:
            continue
        days, catch, lat = models[county]
        feats = month_features(days, lat, int(row["year"]), int(row["month"]))
        base = v101_month_night(days, catch, int(row["year"]), int(row["month"]))
        share = irrigated.get(county)
        if feats is None or base is None or share is None:
            continue
        item = dict(row)
        item.update(feats)
        item["irrigated"] = share
        item["v101"] = base
        item["region"] = region_of(county)
        item["weight"] = climate[county]["weight"]
        item["series"] = "vectorsurv"
        item["period"] = int(row["month"])
        item["log_obs"] = math.log(float(row["per_trap_night"]) + 0.01)
        rows.append(item)
    clusters = load_kern_clusters(CACHE / "trapstation_info_clean.csv")
    kern_rows = []
    for name in ("abund_tar_full_clean.csv", "abund_quinq_full_clean.csv"):
        kern_rows.extend(read_csv(CACHE / name))
    weekly = aggregate_kern(kern_rows, clusters)
    klat, klon = points["Kern"]
    kdays = load_weather("Kern", klat, klon)
    kcatch = packaged_catch(kdays, klat, klon)
    kindex = {d.day: i for i, d in enumerate(kdays)}
    by_day = defaultdict(list)
    for item in weekly:
        by_day[item["day"]].append(item)
    share = irrigated.get("Kern")
    for day, items in sorted(by_day.items()):
        nights = sum(float(r["trap_nights"]) for r in items)
        obs = sum(float(r["bite_females"]) for r in items) / nights
        i = kindex.get(day)
        if i is None or kcatch is None or kcatch["culex"][i] is None or share is None:
            continue
        temp = window_mean_temp(kdays, kindex, day, 14)
        if temp is None:
            continue
        lag = day - timedelta(days=30)
        rows.append({
            "county": "Kern", "trap_type": "KERN", "year": day.year, "month": day.month,
            "period": day.isocalendar()[1],
            "per_trap_night": obs, "v101": per_trap_night(kcatch["culex"][i]),
            "region": "south_valley", "weight": climate["Kern"]["weight"], "series": "kern",
            "t14": temp, "t14_sq": temp * temp,
            "day_length": day_length_hours(klat, day.timetuple().tm_yday),
            "day_length_lag": day_length_hours(klat, lag.timetuple().tm_yday),
            "after_solstice": 1.0 if day.month >= 7 else 0.0,
            "irrigated": share,
            "log_obs": math.log(obs + 0.01),
        })
    add_v101_anomaly(rows)
    return rows, climate


def add_v101_anomaly(rows: List[Dict[str, object]]) -> None:
    """v1.0.1 anomaly uses only the model's own predictions at that place."""
    groups: Dict[Tuple[str, str, int], List[float]] = defaultdict(list)
    for row in rows:
        groups[(str(row["county"]), str(row["trap_type"]), int(row["period"]))].append(
            math.log(float(row["v101"]) + 0.01))
    for row in rows:
        key = (str(row["county"]), str(row["trap_type"]), int(row["period"]))
        row["v101_anom"] = math.log(float(row["v101"]) + 0.01) - mean(groups[key])


def series_key(row: Dict[str, object]) -> str:
    return str(row["series"]) + ":" + str(row["trap_type"])


def fit_curve(train: Sequence[Dict[str, object]]) -> Optional[Dict[str, object]]:
    """Shared curved-temperature slopes, one intercept per trap series, Duan smear."""
    series = sorted({series_key(r) for r in train})
    if not series:
        return None
    # Encode series intercepts as dummy columns plus shared slopes.
    names = list(CURVE_TERMS) + [f"series_{s}" for s in series[1:]]
    packed = []
    for row in train:
        item = {name: float(row[name]) for name in CURVE_TERMS}
        item["log_obs"] = float(row["log_obs"])
        for s in series[1:]:
            item[f"series_{s}"] = 1.0 if series_key(row) == s else 0.0
        packed.append(item)
    coef = fit_linear(packed, names)
    if coef is None:
        return None
    fitted_log = []
    obs = []
    for row, item in zip(train, packed):
        lp = coef[0] + sum(c * item[n] for c, n in zip(coef[1:], names))
        fitted_log.append(lp)
        obs.append(float(row["per_trap_night"]))
    return {"kind": "curve_temp", "coef": coef, "names": names, "series": series,
            "smear": duan_smear(obs, fitted_log)}


def predict_curve(model: Dict[str, object], row: Dict[str, object]) -> float:
    item = {name: float(row[name]) for name in CURVE_TERMS}
    for s in model["series"][1:]:
        item[f"series_{s}"] = 1.0 if series_key(row) == s else 0.0
    return predict_linear(model["coef"], item, model["names"], float(model["smear"]))


def fit_season(train: Sequence[Dict[str, object]]) -> Optional[Dict[str, object]]:
    """Seasonal curve from training counties, county level from irrigation, plus a v1.0.1 anomaly."""
    co2 = [r for r in train if r["trap_type"] == "CO2"]
    if len(co2) < 24:
        co2 = list(train)
    curve = seasonal_curve(co2, "month")
    if not curve:
        return None
    # Between-county level from irrigated share, using training-county mean CO2 catch.
    by_county: Dict[str, List[float]] = defaultdict(list)
    share = {}
    for row in co2:
        by_county[str(row["county"])].append(float(row["per_trap_night"]))
        share[str(row["county"])] = float(row["irrigated"])
    level_rows = []
    for county, vals in by_county.items():
        level_rows.append({"irrigated": share[county], "log_obs": math.log(mean(vals) + 0.01)})
    level_coef = fit_linear(level_rows, ["irrigated"])
    if level_coef is None:
        return None
    # Anomaly slope on training rows after removing county mean and seasonal shape.
    anom_rows = []
    county_mean = {c: mean(v) for c, v in by_county.items()}
    for row in co2:
        shape = curve.get(int(row["month"]))
        if not shape:
            continue
        base = math.log(county_mean[str(row["county"])] + 0.01) + math.log(shape)
        anom_rows.append({"v101_anom": float(row["v101_anom"]),
                          "log_obs": float(row["log_obs"]) - base})
    anom_coef = fit_linear(anom_rows, ["v101_anom"]) if len(anom_rows) >= 8 else [0.0, 0.0]
    if anom_coef is None:
        anom_coef = [0.0, 0.0]
    model = {"kind": "season_v101", "curve": curve, "level_coef": level_coef,
             "anom_coef": anom_coef, "smear": 1.0}
    fitted = []
    obs = []
    for row in co2:
        pred = predict_season(model, row, apply_smear=False)
        if pred is None:
            continue
        fitted.append(math.log(pred + 0.01))
        obs.append(float(row["per_trap_night"]))
    model["smear"] = duan_smear(obs, fitted)
    return model


def predict_season(model: Dict[str, object], row: Dict[str, object], apply_smear: bool = True) -> Optional[float]:
    # Seasonal shape is monthly. Kern weeks use the month, while beyond-calendar
    # scoring keeps the ISO week in ``period``.
    shape = model["curve"].get(int(row["month"]))
    if not shape:
        return None
    level = math.exp(model["level_coef"][0] + model["level_coef"][1] * float(row["irrigated"]))
    anom = model["anom_coef"][0] + model["anom_coef"][1] * float(row["v101_anom"])
    pred = level * shape * math.exp(anom)
    if apply_smear:
        pred *= float(model["smear"])
    return pred


def fit_candidate(name: str, train: Sequence[Dict[str, object]]) -> Optional[Dict[str, object]]:
    if name == "curve_temp":
        return fit_curve(train)
    if name == "season_v101":
        return fit_season(train)
    return None


def predict_candidate(model: Dict[str, object], row: Dict[str, object]) -> Optional[float]:
    if model["kind"] == "curve_temp":
        raw = predict_curve(model, row)
    else:
        raw = predict_season(model, row)
    if raw is None:
        return None
    return blend(float(row["v101"]), raw, float(row["weight"]))


def training_calendar(train: Sequence[Dict[str, object]], row: Dict[str, object]) -> Optional[float]:
    """LORO calendar: training regions only, each county normalized before pooling."""
    pool = [r for r in train if r["trap_type"] == row["trap_type"] and r["series"] == row["series"]]
    period_key = "period"
    if not pool and row["series"] == "kern":
        # South valley is the only Kern fold, so a held-out Kern calendar uses
        # the training regions' CO2 monthly shape rather than Kern's own weeks.
        pool = [r for r in train if r["trap_type"] == "CO2"]
        period_key = "month"
    curve = seasonal_curve(pool, period_key)
    shape = curve.get(int(row["month"] if period_key == "month" else row["period"]))
    if not shape or not pool:
        return None
    level = mean([float(r["per_trap_night"]) for r in pool])
    return level * shape


def own_calendar(history: Sequence[Dict[str, object]], row: Dict[str, object]) -> Optional[float]:
    same = [float(r["per_trap_night"]) for r in history
            if r["county"] == row["county"] and r["trap_type"] == row["trap_type"]
            and r["series"] == row["series"] and int(r["period"]) == int(row["period"])
            and int(r["year"]) != int(row["year"])]
    if len(same) < 3:
        return None
    return mean(same)


def score_rows(rows: Sequence[Dict[str, object]], pred_key: str, comparable: bool,
               report_beyond: bool = True) -> Dict[str, float]:
    usable = [r for r in rows if r.get(pred_key) is not None]
    by_county: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in usable:
        by_county[str(row["county"])].append(row)
    timing, signed, absolute = [], [], []
    for items in by_county.values():
        if len(items) < 12:
            continue
        rho = spearman([float(r["per_trap_night"]) for r in items], [float(r[pred_key]) for r in items])
        if rho == rho:
            timing.append(rho)
        if comparable:
            err = level_error_night([float(r[pred_key]) for r in items],
                                    [float(r["per_trap_night"]) for r in items])
            if err == err:
                signed.append(err)
                absolute.append(abs(err))
    beyond = float("nan")
    if report_beyond:
        keyed_obs, keyed_pred = {}, {}
        for row in usable:
            key = (str(row["county"]), int(row["year"]), int(row["period"]))
            keyed_obs[key] = float(row["per_trap_night"])
            keyed_pred[key] = float(row[pred_key])
        xs, ys = [], []
        for key, value in keyed_obs.items():
            county, year, period = key
            others = [k for k in keyed_obs if k[0] == county and k[2] == period and k[1] != year]
            if len(others) < 4:
                continue
            xs.append(math.log(value + 0.1) - mean([math.log(keyed_obs[k] + 0.1) for k in others]))
            ys.append(math.log(max(keyed_pred[key], 0.0) + 0.01)
                      - mean([math.log(max(keyed_pred[k], 0.0) + 0.01) for k in others]))
        if len(xs) >= 8:
            beyond = spearman(xs, ys)
    return {
        "n": float(len(usable)),
        "timing_median": median(timing) if timing else float("nan"),
        "beyond_calendar": beyond,
        "level_signed_median": median(signed) if signed else float("nan"),
        "level_abs_median": median(absolute) if absolute else float("nan"),
        "counties": float(len(timing)),
    }


def identical(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    return [r for r in rows if r.get("candidate") is not None and r.get("calendar") is not None
            and r.get("v101") is not None]


def select_candidate(train: Sequence[Dict[str, object]]) -> str:
    """Choose inside the training regions only, by inner leave-one-region-out CO2 timing."""
    regions = sorted({str(r["region"]) for r in train if r["region"]})
    scores = {name: [] for name in CANDIDATES}
    for region in regions:
        inner_train = [r for r in train if r["region"] != region]
        inner_test = [r for r in train if r["region"] == region and r["trap_type"] == "CO2"]
        if len(inner_test) < 12:
            continue
        for name in CANDIDATES:
            model = fit_candidate(name, inner_train)
            if model is None:
                continue
            preds = []
            obs = []
            for row in inner_test:
                pred = predict_candidate(model, row)
                if pred is None:
                    continue
                preds.append(pred)
                obs.append(float(row["per_trap_night"]))
            if len(obs) >= 12:
                scores[name].append(spearman(obs, preds))
    best = CANDIDATES[0]
    best_score = float("-inf")
    for name in CANDIDATES:
        vals = [v for v in scores[name] if v == v]
        score = median(vals) if vals else float("-inf")
        if score > best_score:
            best, best_score = name, score
    return best


def leave_region_out(rows: Sequence[Dict[str, object]], trap: str) -> Tuple[List[Dict[str, object]], List[str]]:
    held = []
    chosen = []
    regions = sorted({str(r["region"]) for r in rows if r["region"]})
    for region in regions:
        train = [r for r in rows if r["region"] != region]
        test = [r for r in rows if r["region"] == region and r["trap_type"] == trap]
        name = select_candidate(train)
        chosen.append(name)
        model = fit_candidate(name, train)
        if model is None:
            continue
        for row in test:
            item = dict(row)
            item["candidate"] = predict_candidate(model, row)
            item["calendar"] = training_calendar(train, row)
            item["selected"] = name
            held.append(item)
    return identical(held), chosen


def forward_holdout(rows: Sequence[Dict[str, object]], trap: str) -> Tuple[List[Dict[str, object]], str]:
    train = [r for r in rows if int(r["year"]) <= FORWARD_TRAIN_END]
    test = [r for r in rows if FORWARD_TRAIN_END < int(r["year"]) <= 2025 and r["trap_type"] == trap]
    name = select_candidate(train)
    model = fit_candidate(name, train)
    held = []
    if model is None:
        return held, name
    # Give the candidate the same county-level information the forward calendar uses:
    # each county's own training-year mean catch.
    train_obs = defaultdict(list)
    train_pred = defaultdict(list)
    for row in train:
        if row["trap_type"] != trap:
            continue
        pred = predict_candidate(model, row)
        if pred is None:
            continue
        train_obs[str(row["county"])].append(float(row["per_trap_night"]))
        train_pred[str(row["county"])].append(pred)
    scale = {}
    for county, vals in train_pred.items():
        if mean(vals) > 0:
            scale[county] = mean(train_obs[county]) / mean(vals)
    for row in test:
        item = dict(row)
        pred = predict_candidate(model, row)
        factor = scale.get(str(row["county"]))
        item["candidate"] = None if pred is None or factor is None else pred * factor
        item["calendar"] = own_calendar(train, row)
        held.append(item)
    return identical(held), name


def score_western(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Independent check. Towns are not used for fitting. Units are per trap-night."""
    from mosquitomap import openmeteo
    name = select_candidate(rows)
    model = fit_candidate(name, rows)
    irrigated = load_irrigated()
    towns = {
        "Ada County (Boise), Idaho": ("weather_Ada_County.json", 43.627125, -116.2926875, "Ada"),
        "Las Vegas, Nevada": ("weather_Las_Vegas.json", 36.287933, -115.033667, "Clark"),
        "Salt Lake City, Utah": ("weather_Salt_Lake_City.json", 40.793167, -111.965333, "Salt Lake"),
    }
    nightly = defaultdict(dict)
    with (HERE / "data" / "town_nightly.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["network"] in towns:
                nightly[row["network"]][date.fromisoformat(row["night"])] = float(row["culex"])
    out = {"selected": name}
    for town, (filename, lat, lon, place) in towns.items():
        path = HERE / "cache" / "vecdyn" / filename
        share = irrigated.get(place)
        if model is None or not path.exists() or share is None:
            out[town] = {"skipped": "fit, weather, or irrigation missing"}
            continue
        days = openmeteo.parse_daily(json.loads(path.read_text()))
        catch = packaged_catch(days, lat, lon)
        if catch is None:
            out[town] = {"skipped": "model could not score"}
            continue
        weight = dry_summer_weight(summer_precip_mm(days))
        index = {d.day: i for i, d in enumerate(days)}
        # v1.0.1 monthly mean anomaly needs the town's own model predictions.
        month_logs = defaultdict(list)
        for day, i in index.items():
            if catch["culex"][i] is not None:
                month_logs[day.month].append(math.log(per_trap_night(catch["culex"][i]) + 0.01))
        obs, base, cand = [], [], []
        for night, value in sorted(nightly[town].items()):
            i = index.get(night)
            if i is None or catch["culex"][i] is None:
                continue
            temp = window_mean_temp(days, index, night, 14)
            if temp is None:
                continue
            lag = night - timedelta(days=30)
            v101 = per_trap_night(catch["culex"][i])
            feat = {
                "county": town, "trap_type": "CO2", "series": "vectorsurv",
                "period": night.month, "month": night.month,
                "t14": temp, "t14_sq": temp * temp,
                "day_length": day_length_hours(lat, night.timetuple().tm_yday),
                "day_length_lag": day_length_hours(lat, lag.timetuple().tm_yday),
                "after_solstice": 1.0 if night.month >= 7 else 0.0,
                "irrigated": share, "v101": v101, "weight": weight,
                "v101_anom": math.log(v101 + 0.01) - mean(month_logs[night.month]),
                "per_trap_night": value,
            }
            pred = predict_candidate(model, feat)
            if pred is None:
                continue
            obs.append(value)
            base.append(v101)
            cand.append(pred)
        out[town] = {
            "n": float(len(obs)),
            "weight": weight,
            "candidate_timing": spearman(obs, cand) if len(obs) >= 8 else float("nan"),
            "v101_timing": spearman(obs, base) if len(obs) >= 8 else float("nan"),
        }
    return out


def fmt(value: object) -> str:
    if not isinstance(value, float) or value != value:
        return "—"
    return f"{value:.3f}"


def block_scores(rows: Sequence[Dict[str, object]], comparable: bool) -> Dict[str, Dict[str, float]]:
    return {
        "candidate": score_rows(rows, "candidate", comparable, True),
        "v101": score_rows(rows, "v101", comparable, True),
        "calendar": score_rows(rows, "calendar", False, False),
    }


def main() -> None:
    rows, climate = build_rows()
    report = {"climate": climate, "units": "females per trap-night", "trap_types": {}, "selection": {}}
    for trap in ("CO2", "GRAV", "NJLT", "BGS", "KERN"):
        loro, chosen = leave_region_out(rows, trap)
        forward, forward_name = forward_holdout(rows, trap)
        comparable = trap == "CO2"
        report["trap_types"][trap] = {
            "leave_one_region_out": block_scores(loro, comparable),
            "forward": block_scores(forward, comparable),
        }
        report["selection"][trap] = {"leave_one_region_out": chosen, "forward": forward_name}
    report["western_towns"] = score_western([r for r in rows if r["series"] == "vectorsurv"])
    RESULTS.write_text(json.dumps(report, indent=1, default=str) + "\n")
    co2 = report["trap_types"]["CO2"]
    lines = [
        "# Dry-summer Culex adjustment experiment",
        "",
        "Frozen v1.0.1 rescored at Census 2020 county population centers.",
        "All catches and predictions are bite-weighted females per trap-night.",
        "Leave-one-region-out calendar uses training regions only, normalized by county.",
        "Forward calendar uses each county's own training years; the candidate is scaled to that county's training-year mean.",
        "Calendar beyond-calendar scores are omitted: a seasonal mean has no anomaly skill by construction.",
        "",
        "| Check | Model | Timing median | Beyond calendar | Signed level | Absolute level |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for label, block in (("Leave-one-region-out CO2", co2["leave_one_region_out"]),
                         ("Forward holdout CO2", co2["forward"])):
        for model in ("candidate", "v101", "calendar"):
            s = block[model]
            lines.append(
                f"| {label} | {model} | {fmt(s['timing_median'])} | {fmt(s['beyond_calendar'])} | "
                f"{fmt(s['level_signed_median'])} | {fmt(s['level_abs_median'])} |"
            )
    kern = report["trap_types"]["KERN"]["leave_one_region_out"]
    for model in ("candidate", "v101", "calendar"):
        s = kern[model]
        lines.append(
            f"| Kern weekly, south valley held out | {model} | {fmt(s['timing_median'])} | "
            f"{fmt(s['beyond_calendar'])} | — | — |"
        )
    lines += ["", f"Selected candidates: {report['selection']}", "",
              "## Independent western towns", "",
              "| Town | Weight | Candidate timing | v1.0.1 timing |",
              "| --- | --- | --- | --- |"]
    for town, scored in report["western_towns"].items():
        if town == "selected":
            continue
        lines.append(
            f"| {town} | {fmt(scored.get('weight'))} | {fmt(scored.get('candidate_timing'))} | "
            f"{fmt(scored.get('v101_timing'))} |"
        )
    lines += [
        "",
        "## Acceptance criteria",
        "",
        "See the committed report for the pass/fail line on each criterion. The packaged model stays at v1.0.1 unless every criterion passes.",
        "",
        "## Attribution",
        "",
        "- VectorSurv and partner agencies, California abundance snapshot 2026-12-15, CC BY 4.0.",
        "- Kern County weekly Culex, Dryad https://doi.org/10.5061/dryad.b8gtht7qn, CC0.",
        "- County population centers: US Census Bureau, Centers of Population 2020, public domain.",
        "- Irrigated land share: USDA NASS 2017 Census of Agriculture, public domain.",
        "- Western town checks use VecDyn records already held for validation. They were not used for fitting.",
        "",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    print("selection", report["selection"])
    print(f"wrote {RESULTS.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
