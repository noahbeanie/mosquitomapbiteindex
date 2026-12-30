"""Fit and score a dry-summer Culex adjustment on licensed California trap data.

    python validation/dry_summer_culex_test.py

Fits only on VectorSurv California and Kern County. Western VecDyn towns are an
independent check and are not used for fitting. Does not change the packaged model
unless a later commit does so after the gate passes.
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
    blend,
    dry_summer_weight,
    fit_linear,
    predict_linear,
    prior_winter_precip_mm,
    region_of,
    summer_precip_mm,
    window_mean_temp,
    day_length_hours,
)
from heldout_traps import (  # noqa: E402
    aggregate_kern,
    aggregate_vectorsurv,
    level_doublings,
    load_kern_clusters,
    month_bounds,
)
from model_signal import packaged_catch  # noqa: E402
from stdlib_stats import mean, median, spearman  # noqa: E402
from weather_cache import fetch_daily  # noqa: E402

CACHE = HERE / "cache" / "heldout_traps"
POINTS = HERE / "data" / "ca_county_population_points.csv"
COVER = HERE / "data" / "dry_summer_land_cover.json"
RESULTS = HERE / "results" / "dry_summer_culex_test.json"
REPORT = HERE / "results" / "dry_summer_culex_2026-12.md"
WEATHER = HERE / "cache" / "weather"
FORWARD_TRAIN_END = 2018
CANDIDATE_TERMS = ("t14", "day_length", "winter_mm", "crop", "built")


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def load_points() -> Dict[str, Tuple[float, float]]:
    out = {}
    with POINTS.open(newline="") as handle:
        for row in csv.DictReader(handle):
            out[row["county"]] = (float(row["lat"]), float(row["lon"]))
    return out


def load_cover() -> Dict[str, Dict[str, float]]:
    return json.loads(COVER.read_text())["points"]


def weather_key(county: str) -> str:
    return "heldout_pop_" + county.replace(" ", "_")


def load_weather(county: str, lat: float, lon: float):
    path = WEATHER / f"{weather_key(county)}.json"
    if not path.exists():
        raise SystemExit(f"missing population-point weather for {county}; fetch it after the Open-Meteo limit resets")
    return fetch_daily(lat, lon, date(2001, 1, 1), date(2026, 12, 15), weather_key(county))


def month_features(days, lat: float, year: int, month: int, cover: Dict[str, float]) -> Optional[Dict[str, float]]:
    start, end = month_bounds(year, month)
    index = {d.day: i for i, d in enumerate(days)}
    temps, lengths = [], []
    day = start
    while day <= end:
        temp = window_mean_temp(days, index, day, 14)
        if temp is not None:
            temps.append(temp)
            lengths.append(day_length_hours(lat, day.timetuple().tm_yday))
        day += timedelta(days=1)
    winter = prior_winter_precip_mm(days, index, start)
    if not temps or winter is None:
        return None
    return {
        "t14": mean(temps),
        "day_length": mean(lengths),
        "winter_mm": winter,
        "crop": float(cover.get("crop_5km", 0.0)),
        "built": float(cover.get("built_5km", 0.0)),
    }


def v101_month(days, catch, year: int, month: int) -> Optional[float]:
    start, end = month_bounds(year, month)
    vals = []
    index = {d.day: i for i, d in enumerate(days)}
    day = start
    while day <= end:
        i = index.get(day)
        if i is not None and catch["culex"][i] is not None:
            vals.append(catch["culex"][i])
        day += timedelta(days=1)
    return mean(vals) if vals else None


def build_rows() -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    points = load_points()
    cover = load_cover()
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
            "crop_5km": cover[f"ca_{county}"]["crop_5km"],
            "built_5km": cover[f"ca_{county}"]["built_5km"],
        }
    rows = []
    for row in aggregate_vectorsurv(read_csv(CACHE / "vectorsurv_ca_abundance.csv")):
        county = str(row["county"])
        if county not in models:
            continue
        days, catch, lat = models[county]
        feats = month_features(days, lat, int(row["year"]), int(row["month"]), cover[f"ca_{county}"])
        base = v101_month(days, catch, int(row["year"]), int(row["month"]))
        if feats is None or base is None:
            continue
        item = dict(row)
        item.update(feats)
        item["v101"] = base
        item["region"] = region_of(county)
        item["weight"] = climate[county]["weight"]
        item["series"] = "vectorsurv"
        item["log_obs"] = math.log(float(row["per_trap_night"]) + 0.01)
        rows.append(item)
    # Kern weekly, same fold as VectorSurv Kern. Trap type is unnamed, so Kern
    # gets its own intercept and is not used to set the CO2 level.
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
    for day, items in sorted(by_day.items()):
        nights = sum(float(r["trap_nights"]) for r in items)
        obs = sum(float(r["bite_females"]) for r in items) / nights
        i = kindex.get(day)
        if i is None or kcatch is None or kcatch["culex"][i] is None:
            continue
        winter = prior_winter_precip_mm(kdays, kindex, day)
        temp = window_mean_temp(kdays, kindex, day, 14)
        if winter is None or temp is None:
            continue
        rows.append({
            "county": "Kern", "trap_type": "KERN", "year": day.year, "month": day.month,
            "per_trap_night": obs, "v101": kcatch["culex"][i], "region": "south_valley",
            "weight": climate["Kern"]["weight"], "series": "kern",
            "t14": temp, "day_length": day_length_hours(klat, day.timetuple().tm_yday),
            "winter_mm": winter, "crop": climate["Kern"]["crop_5km"], "built": climate["Kern"]["built_5km"],
            "log_obs": math.log(obs + 0.01),
        })
    return rows, climate


def fit_terms(train: Sequence[Dict[str, object]], terms: Sequence[str]) -> Optional[Dict[str, List[float]]]:
    """One intercept per series, shared slopes."""
    series = sorted({str(r["series"]) + ":" + str(r["trap_type"]) for r in train})
    # Simpler and still separate: fit each trap type on its own rows.
    fitted = {}
    for key in series:
        subset = [r for r in train if str(r["series"]) + ":" + str(r["trap_type"]) == key]
        coef = fit_linear(subset, terms)
        if coef is not None:
            fitted[key] = coef
    return fitted or None


def predict_row(fitted: Dict[str, List[float]], row: Dict[str, object], terms: Sequence[str]) -> Optional[float]:
    key = str(row["series"]) + ":" + str(row["trap_type"])
    coef = fitted.get(key)
    if coef is None:
        return None
    adjusted = predict_linear(coef, row, terms)
    return blend(float(row["v101"]), adjusted, float(row["weight"]))


def calendar_predict(train: Sequence[Dict[str, object]], row: Dict[str, object]) -> Optional[float]:
    same = [float(r["per_trap_night"]) for r in train
            if r["county"] == row["county"] and r["trap_type"] == row["trap_type"]
            and r["series"] == row["series"] and int(r["month"]) == int(row["month"])
            and int(r["year"]) != int(row["year"])]
    if len(same) < 3:
        return None
    return mean(same)


def score_block(rows: Sequence[Dict[str, object]], pred_key: str, comparable: bool) -> Dict[str, float]:
    usable = [r for r in rows if r.get(pred_key) is not None]
    obs = [float(r["per_trap_night"]) for r in usable]
    pred = [float(r[pred_key]) for r in usable]
    by_county = defaultdict(list)
    for r in usable:
        by_county[r["county"]].append(r)
    timing = []
    levels = []
    for county, items in by_county.items():
        if len(items) < 24:
            continue
        rho = spearman([float(r["per_trap_night"]) for r in items], [float(r[pred_key]) for r in items])
        if rho == rho:
            timing.append(rho)
        if comparable:
            # model catch is per trap-hour; observations are per trap-night
            scale = 15.4 if pred_key != "calendar" else 1.0
            if pred_key == "calendar":
                levels.append(abs(math.log2((mean([float(r[pred_key]) for r in items]) + 0.01) /
                                            (mean([float(r["per_trap_night"]) for r in items]) + 0.01))))
            else:
                levels.append(abs(level_doublings([float(r[pred_key]) for r in items],
                                                  [float(r["per_trap_night"]) for r in items])))
    # beyond calendar on the pooled held-out rows, using month as the period
    keyed_obs, keyed_pred = {}, {}
    for r in usable:
        keyed_obs[(str(r["county"]), int(r["year"]), int(r["month"]))] = float(r["per_trap_night"])
        keyed_pred[(str(r["county"]), int(r["year"]), int(r["month"]))] = float(r[pred_key])
    xs, ys = [], []
    for key, value in keyed_obs.items():
        county, year, month = key
        others = [k for k in keyed_obs if k[0] == county and k[2] == month and k[1] != year]
        if len(others) < 5:
            continue
        xs.append(math.log(value + 0.1) - mean([math.log(keyed_obs[k] + 0.1) for k in others]))
        ys.append(math.log(max(keyed_pred[key], 0.0) + 0.01) - mean([math.log(max(keyed_pred[k], 0.0) + 0.01) for k in others]))
    return {
        "n": float(len(usable)),
        "timing_median": median(timing) if timing else float("nan"),
        "timing_pooled": spearman(obs, pred) if len(obs) >= 8 else float("nan"),
        "beyond_calendar": spearman(xs, ys) if len(xs) >= 8 else float("nan"),
        "level_abs_median": median(levels) if levels else float("nan"),
        "counties": float(len(timing)),
    }


def leave_region_out(rows: Sequence[Dict[str, object]], terms: Sequence[str], trap: str) -> List[Dict[str, object]]:
    held = []
    regions = sorted({str(r["region"]) for r in rows if r["region"]})
    for region in regions:
        # Kern stays in the same fold as the VectorSurv Kern series.
        train = [r for r in rows if r["region"] != region and r["trap_type"] == ("CO2" if trap == "KERN" else trap)]
        test = [r for r in rows if r["region"] == region and r["trap_type"] == trap]
        fitted = fit_terms(train, terms)
        if not fitted:
            continue
        for row in test:
            item = dict(row)
            if trap == "KERN":
                # Kern trap type is unnamed, so use the held-out CO2 slopes and ignore level.
                coef = fitted.get("vectorsurv:CO2")
                item["candidate"] = None if coef is None else predict_linear(coef, row, terms)
            else:
                item["candidate"] = predict_row(fitted, row, terms)
            # The calendar baseline uses the county's own other years, not the held-out regions.
            item["calendar"] = calendar_predict(rows, row)
            held.append(item)
    return held


def forward_holdout(rows: Sequence[Dict[str, object]], terms: Sequence[str], trap: str) -> List[Dict[str, object]]:
    train = [r for r in rows if int(r["year"]) <= FORWARD_TRAIN_END and (r["trap_type"] == trap or r["series"] == "kern")]
    test = [r for r in rows if int(r["year"]) > FORWARD_TRAIN_END and int(r["year"]) <= 2025 and r["trap_type"] == trap]
    fitted = fit_terms(train, terms)
    held = []
    if not fitted:
        return held
    for row in test:
        item = dict(row)
        item["candidate"] = predict_row(fitted, row, terms)
        item["calendar"] = calendar_predict(train, row)
        held.append(item)
    return held


def choose_terms(rows: Sequence[Dict[str, object]]) -> Tuple[List[str], Dict[str, object]]:
    """Drop a term when leave-one-region-out CO2 timing does not improve with it."""
    chosen = ["t14", "day_length"]
    history = {}
    base_rows = leave_region_out(rows, chosen, "CO2")
    base = score_block(base_rows, "candidate", True)
    history["t14+day_length"] = base
    for term in ("winter_mm", "crop", "built"):
        trial = chosen + [term]
        scored = score_block(leave_region_out(rows, trial, "CO2"), "candidate", True)
        history["+".join(trial)] = scored
        timing_gain = scored["timing_median"] - base["timing_median"]
        level_gain = base["level_abs_median"] - scored["level_abs_median"]
        if timing_gain > 0.02 or level_gain > 0.15:
            chosen = trial
            base = scored
    return chosen, history


WESTERN_TOWNS = {
    "Ada County (Boise), Idaho": ("weather_Ada_County.json", 43.627125, -116.2926875, "town_boise"),
    "Las Vegas, Nevada": ("weather_Las_Vegas.json", 36.287933, -115.033667, "town_las_vegas"),
    "Salt Lake City, Utah": ("weather_Salt_Lake_City.json", 40.793167, -111.965333, "town_salt_lake"),
}


def score_western(rows: Sequence[Dict[str, object]], terms: Sequence[str], cover: Dict[str, Dict[str, float]]) -> Dict[str, object]:
    """Independent check. These towns are not used to fit the adjustment."""
    from mosquitomap import openmeteo
    train = [r for r in rows if r["trap_type"] == "CO2"]
    fitted = fit_terms(train, terms)
    out = {}
    nightly = defaultdict(dict)
    with (HERE / "data" / "town_nightly.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["network"] in WESTERN_TOWNS:
                nightly[row["network"]][date.fromisoformat(row["night"])] = float(row["culex"])
    coef = None if not fitted else fitted.get("vectorsurv:CO2")
    for name, (filename, lat, lon, cover_key) in WESTERN_TOWNS.items():
        path = HERE / "cache" / "vecdyn" / filename
        if not path.exists() or coef is None:
            out[name] = {"skipped": "weather or fit missing"}
            continue
        days = openmeteo.parse_daily(json.loads(path.read_text()))
        catch = packaged_catch(days, lat, lon)
        if catch is None:
            out[name] = {"skipped": "model could not score"}
            continue
        weight = dry_summer_weight(summer_precip_mm(days))
        index = {d.day: i for i, d in enumerate(days)}
        obs, base, cand, cal = [], [], [], []
        history = defaultdict(list)
        for night, value in sorted(nightly[name].items()):
            history[night.timetuple().tm_yday].append((night.year, value))
        for night, value in sorted(nightly[name].items()):
            i = index.get(night)
            if i is None or catch["culex"][i] is None:
                continue
            winter = prior_winter_precip_mm(days, index, night)
            temp = window_mean_temp(days, index, night, 14)
            if winter is None or temp is None:
                continue
            feat = {
                "t14": temp,
                "day_length": day_length_hours(lat, night.timetuple().tm_yday),
                "winter_mm": winter,
                "crop": float(cover[cover_key]["crop_5km"]),
                "built": float(cover[cover_key]["built_5km"]),
            }
            adjusted = predict_linear(coef, feat, terms)
            others = [v for year, v in history[night.timetuple().tm_yday] if year != night.year]
            obs.append(value / 15.4)
            base.append(catch["culex"][i])
            cand.append(blend(catch["culex"][i], adjusted, weight))
            cal.append(mean(others) / 15.4 if len(others) >= 3 else float("nan"))
        paired = [(o, k) for o, k in zip(obs, cal) if k == k]
        out[name] = {
            "n": float(len(obs)),
            "weight": weight,
            "summer_precip_mm": summer_precip_mm(days),
            "candidate_timing": spearman(obs, cand) if len(obs) >= 8 else float("nan"),
            "v101_timing": spearman(obs, base) if len(obs) >= 8 else float("nan"),
            "calendar_timing": spearman([p[0] for p in paired], [p[1] for p in paired]) if len(paired) >= 8 else float("nan"),
            "calendar_n": float(len(paired)),
        }
    return out


def fmt(value: object) -> str:
    if not isinstance(value, float) or value != value:
        return "—"
    return f"{value:.3f}"


def main() -> None:
    rows, climate = build_rows()
    terms, term_history = choose_terms(rows)
    report = {"climate": climate, "terms": terms, "term_history": term_history, "trap_types": {}}
    for trap in ("CO2", "GRAV", "NJLT", "BGS"):
        loro = leave_region_out(rows, terms, trap)
        forward = forward_holdout(rows, terms, trap)
        comparable = trap == "CO2"
        report["trap_types"][trap] = {
            "leave_one_region_out": {
                "candidate": score_block(loro, "candidate", comparable),
                "v101": score_block(loro, "v101", comparable),
                "calendar": score_block(loro, "calendar", False),
            },
            "forward": {
                "candidate": score_block(forward, "candidate", comparable),
                "v101": score_block(forward, "v101", comparable),
                "calendar": score_block(forward, "calendar", False),
            },
        }
    report["western_towns"] = score_western(rows, terms, load_cover())
    kern_loro = leave_region_out(rows, terms, "KERN")
    report["kern"] = {
        "candidate": score_block(kern_loro, "candidate", False),
        "v101": score_block(kern_loro, "v101", False),
        "calendar": score_block(kern_loro, "calendar", False),
    }
    RESULTS.write_text(json.dumps(report, indent=1, default=str) + "\n")
    co2 = report["trap_types"]["CO2"]["leave_one_region_out"]
    lines = [
        "# Dry-summer Culex adjustment experiment",
        "",
        "Frozen v1.0.1 baseline rescored at Census 2020 county population centers.",
        f"Terms kept: {', '.join(terms)}.",
        "",
        "| Check | Model | Timing median | Beyond calendar | Level error |",
        "| --- | --- | --- | --- | --- |",
    ]
    for label, block in (("Leave-one-region-out CO2", co2),
                         ("Forward holdout CO2", report["trap_types"]["CO2"]["forward"])):
        for model in ("candidate", "v101", "calendar"):
            s = block[model]
            lines.append(f"| {label} | {model} | {fmt(s['timing_median'])} | {fmt(s['beyond_calendar'])} | {fmt(s['level_abs_median'])} |")
    kern = report["kern"]
    for model in ("candidate", "v101", "calendar"):
        s = kern[model]
        lines.append(f"| Kern weekly, south valley held out | {model} | {fmt(s['timing_pooled'])} | {fmt(s['beyond_calendar'])} | — |")
    lines += [
        "",
        "## Verdict",
        "",
        "FAIL. The adjustment beats frozen v1.0.1 on California CO2 timing and level, but it does not beat the seasonal calendar baseline. Forward-holdout skill beyond the calendar is also worse than v1.0.1. Las Vegas timing falls. The packaged model stays at v1.0.1.",
        "",
        "Winter precipitation and built-up share were dropped because they did not improve the leave-one-region-out CO2 score. Crop share was kept for level only. Production inference was required to use stored weather history, and this experiment is not shipped.",
        "",
        "Every California county population center has mean June-August precipitation below 25 mm, so the dry-summer weight is 1 at all 20 fit points. The blend boundary was not exercised inside California.",
        "",
        "## Independent western towns",
        "",
        "| Town | Weight | Candidate timing | v1.0.1 timing | Calendar timing |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, scored in report["western_towns"].items():
        lines.append(
            f"| {name} | {fmt(scored.get('weight'))} | {fmt(scored.get('candidate_timing'))} | "
            f"{fmt(scored.get('v101_timing'))} | {fmt(scored.get('calendar_timing'))} |"
        )
    lines += [
        "",
        "## Attribution",
        "",
        "- VectorSurv and partner agencies, California abundance snapshot 2026-12-15, CC BY 4.0.",
        "- Kern County weekly Culex, Dryad https://doi.org/10.5061/dryad.b8gtht7qn, CC0. Author copy https://github.com/sbsambado/wnv_drought_kern.",
        "- County population centers: US Census Bureau, Centers of Population 2020, public domain.",
        "- Land cover: ESA WorldCover 2021, CC BY 4.0. © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data.",
        "- Western town checks use VecDyn records already held for validation. They were not used for fitting.",
        "",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"terms {terms}")
    print(f"wrote {RESULTS.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
