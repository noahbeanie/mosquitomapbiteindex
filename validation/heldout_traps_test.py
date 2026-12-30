"""Zero-shot score of frozen v1.0.1 on three held-out trap sources.

    python validation/fetch_heldout_traps.py
    python validation/heldout_traps_test.py

Does not retrain, refit, or change the scorecard. Writes
validation/results/heldout_traps_test.json and heldout_traps_2026-12.md.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fetch_heldout_traps import FOLDER  # noqa: E402
from heldout_traps import (  # noqa: E402
    MIN_PLACE_PERIODS,
    aggregate_kern,
    aggregate_norfolk,
    aggregate_vectorsurv,
    between_years,
    beyond_calendar,
    cluster_weather_key,
    kern_weather_points,
    level_doublings,
    load_kern_clusters,
    month_bounds,
    opposite_rain_sign,
    period_mean,
    rain_signs,
    within_season,
)
from model_signal import packaged_catch  # noqa: E402
from stdlib_stats import bootstrap_spearman, mean, median, spearman  # noqa: E402
from weather_cache import fetch_daily  # noqa: E402

from mosquitomap import learned  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402

RESULTS = HERE / "results" / "heldout_traps_test.json"
REPORT = HERE / "results" / "heldout_traps_2026-12.md"
NORFOLK_LAT, NORFOLK_LON = 36.85, -76.29


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def load_centroids() -> Dict[str, Tuple[float, float]]:
    out = {}
    with (FOLDER / "ca_county_centroids.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            out[row["county"]] = (float(row["lat"]), float(row["lon"]))
    return out


def rain_28(days, index: Dict[date, int], day: date) -> Optional[float]:
    i = index.get(day)
    if i is None or i < 27:
        return None
    return sum(days[k].precip_mm for k in range(i - 27, i + 1))


def model_at(lat: float, lon: float, key: str, start: date, end: date):
    days = fetch_daily(lat, lon, start, end, key)
    catch = packaged_catch(days, lat, lon)
    if catch is None:
        raise SystemExit(f"model could not score {key}")
    climate = learned.climate_from_days(days, lat=lat)
    index = {d.day: i for i, d in enumerate(days)}
    return days, catch, climate, index


def container_series(days, lat: float) -> List[Optional[float]]:
    water = water_balance(days, lat)
    sim = simulate_all(days, lat, water=water)
    series = learned.predict_container_hybrid(days, lat, water, sim, first=0)
    return [None if v is None else float(v) for v in series]


def score_pairs(obs: Sequence[float], pred: Sequence[float]) -> Dict[str, float]:
    rho = spearman(obs, pred) if len(obs) >= MIN_PLACE_PERIODS else float("nan")
    boot = bootstrap_spearman(obs, pred, n_boot=400, seed=17) if len(obs) >= 8 else {}
    return {
        "n": float(len(obs)),
        "timing": rho,
        "timing_ci_low": boot.get("ci_low", float("nan")),
        "timing_ci_high": boot.get("ci_high", float("nan")),
    }


def summarize_place(periods: List[Dict[str, object]], comparable_level: bool) -> Dict[str, object]:
    obs = [float(p["obs"]) for p in periods]
    pred = [float(p["pred"]) for p in periods]
    rain = [float(p["rain"]) for p in periods if p.get("rain") is not None]
    rain_obs = [float(p["obs"]) for p in periods if p.get("rain") is not None]
    rain_pred = [float(p["pred"]) for p in periods if p.get("rain") is not None]
    by_season: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    spring_obs, spring_pred = [], []
    season_obs: Dict[int, List[float]] = defaultdict(list)
    season_pred: Dict[int, List[float]] = defaultdict(list)
    keyed_obs, keyed_pred = {}, {}
    for p in periods:
        year, period = int(p["year"]), int(p["period"])
        by_season[year].append((float(p["obs"]), float(p["pred"])))
        keyed_obs[(year, period)] = float(p["obs"])
        keyed_pred[(year, period)] = float(p["pred"])
        if int(p["month"]) in (3, 4, 5):
            spring_obs.append(float(p["obs"]))
            spring_pred.append(float(p["pred"]))
        if int(p["month"]) in (6, 7, 8, 9):
            season_obs[year].append(float(p["obs"]))
            season_pred[year].append(float(p["pred"]))
    out = score_pairs(obs, pred)
    out["within_season"] = within_season(by_season)
    # Monthly spring series are short, so spring timing is one correlation over
    # every March-May period, not a median of three-point yearly ranks.
    out["spring"] = {
        "n": float(len(spring_obs)),
        "rho": spearman(spring_obs, spring_pred) if len(spring_obs) >= 12 else float("nan"),
    }
    out["between_years"] = between_years(
        {y: mean(v) for y, v in season_obs.items() if len(v) >= 2},
        {y: mean(v) for y, v in season_pred.items() if len(v) >= 2},
    )
    out["beyond_calendar"] = beyond_calendar(sorted(keyed_obs), keyed_obs, keyed_pred)
    signs = rain_signs(rain_obs, rain_pred, rain)
    signs["opposite"] = opposite_rain_sign(signs)
    out["rain"] = signs
    if comparable_level:
        out["level_doublings"] = level_doublings(pred, obs)
    else:
        out["level_doublings"] = None
        out["level_note"] = "Trap type is not the CO2 light trap the model was trained on; level is not compared."
    return out


def score_vectorsurv(centroids) -> Dict[str, object]:
    rows = aggregate_vectorsurv(read_csv(FOLDER / "vectorsurv_ca_abundance.csv"))
    models = {}
    places = {}
    needed = sorted({str(row["county"]) for row in rows})
    for county in needed:
        if county not in centroids:
            raise SystemExit(f"no centroid for {county}")
        lat, lon = centroids[county]
        print(f"  weather and model: {county}", flush=True)
        days, catch, climate, index = model_at(lat, lon, f"heldout_ca_{county.replace(' ', '_')}",
                                               date(2001, 1, 1), date(2026, 12, 15))
        models[county] = (days, catch, climate, index, lat)
    by_trap: Dict[str, Dict[str, List[Dict[str, object]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        county = str(row["county"])
        if county not in models:
            continue
        days, catch, climate, index, lat = models[county]
        start, end = month_bounds(int(row["year"]), int(row["month"]))
        pred = period_mean([d.day for d in days], catch["culex"], start, end)
        if pred is None:
            continue
        rains = [rain_28(days, index, start + timedelta(days=k))
                 for k in range((end - start).days + 1)]
        rains = [v for v in rains if v is not None]
        by_trap[str(row["trap_type"])][county].append({
            "year": row["year"], "month": row["month"], "period": row["month"],
            "obs": row["per_trap_night"], "pred": pred,
            "rain": mean(rains) if rains else None,
            "lat": lat,
            "precip": None if climate is None else climate.annual_precip_mm,
        })
    report = {"trap_types": {}, "riverside_flag": "Riverside County overlaps the VecDyn town scorecard."}
    for trap, counties in by_trap.items():
        comparable = trap == "CO2"
        place_scores = {}
        timing, level, signed_level, spring, arid_level, band_timing = [], [], [], [], [], []
        within, between, beyond = [], [], []
        rain_flags = []
        place_obs, place_pred = [], []
        for county, periods in sorted(counties.items()):
            scored = summarize_place(periods, comparable)
            scored["n_months"] = len(periods)
            scored["lat"] = periods[0]["lat"]
            scored["annual_precip_mm"] = periods[0]["precip"]
            place_scores[county] = scored
            if scored["n"] < 24:
                scored["excluded_from_medians"] = "fewer than 24 months"
                continue
            if scored["timing"] == scored["timing"]:
                timing.append(scored["timing"])
            if scored["level_doublings"] is not None and scored["level_doublings"] == scored["level_doublings"]:
                level.append(abs(scored["level_doublings"]))
                signed_level.append(scored["level_doublings"])
                if scored["annual_precip_mm"] is not None and scored["annual_precip_mm"] < 600:
                    arid_level.append(scored["level_doublings"])
            if scored["spring"]["rho"] == scored["spring"]["rho"]:
                spring.append(scored["spring"]["rho"])
            if 32.0 <= float(scored["lat"]) < 40.0 and scored["timing"] == scored["timing"]:
                band_timing.append(scored["timing"])
            if scored["within_season"]["median"] == scored["within_season"]["median"]:
                within.append(scored["within_season"]["median"])
            if scored["between_years"]["rho"] == scored["between_years"]["rho"]:
                between.append(scored["between_years"]["rho"])
            if scored["beyond_calendar"] == scored["beyond_calendar"]:
                beyond.append(scored["beyond_calendar"])
            if scored["rain"]["opposite"]:
                rain_flags.append(county)
            season = [p for p in periods if int(p["month"]) in (6, 7, 8, 9)]
            if season:
                place_obs.append(mean([float(p["obs"]) for p in season]))
                place_pred.append(mean([float(p["pred"]) for p in season]))
        no_riverside = [place_scores[c]["timing"] for c in place_scores
                        if c != "Riverside" and place_scores[c].get("timing") == place_scores[c].get("timing")
                        and place_scores[c]["n"] >= 24]
        report["trap_types"][trap] = {
            "counties": place_scores,
            "n_counties": len(timing),
            "n_counties_listed": len(place_scores),
            "timing_median": median(timing) if timing else float("nan"),
            "timing_median_without_riverside": median(no_riverside) if no_riverside else float("nan"),
            "between_places": spearman(place_obs, place_pred) if len(place_obs) >= 6 else float("nan"),
            "level_abs_median": median(level) if level else None,
            "level_signed_median": median(signed_level) if signed_level else None,
            "within_season_median": median(within) if within else float("nan"),
            "between_years_median": median(between) if between else float("nan"),
            "beyond_calendar_median": median(beyond) if beyond else float("nan"),
            "arid_level_median": median(arid_level) if arid_level else None,
            "spring_timing_median": median(spring) if spring else float("nan"),
            "timing_32_40n_median": median(band_timing) if band_timing else float("nan"),
            "opposite_rain_counties": rain_flags,
            "comparable_level": comparable,
        }
    return report


def score_kern(centroids) -> Dict[str, object]:
    clusters = load_kern_clusters(FOLDER / "trapstation_info_clean.csv")
    rows = []
    for name in ("abund_tar_full_clean.csv", "abund_quinq_full_clean.csv"):
        rows.extend(read_csv(FOLDER / name))
    weekly = aggregate_kern(rows, clusters)
    points = kern_weather_points(clusters)
    lats = sorted(lat for lat, _ in clusters.values())
    lons = sorted(lon for _, lon in clusters.values())
    lat_cut, lon_cut = lats[len(lats) // 2], lons[len(lons) // 2]
    models = {}
    for key, (lat, lon) in points.items():
        models[key] = model_at(lat, lon, f"heldout_kern_{key}", date(2008, 1, 1), date(2023, 12, 31))
    # County week: effort-weighted catch, model averaged across the weather points used that week.
    by_day: Dict[date, List[Dict[str, object]]] = defaultdict(list)
    for row in weekly:
        by_day[row["day"]].append(row)
    periods = []
    for day, items in sorted(by_day.items()):
        nights = sum(float(r["trap_nights"]) for r in items)
        obs = sum(float(r["bite_females"]) for r in items) / nights
        preds, rains = [], []
        used = set()
        for row in items:
            key = cluster_weather_key(float(row["lat"]), float(row["lon"]), lat_cut, lon_cut)
            if key in used or key not in models:
                continue
            used.add(key)
            mdays, catch, _climate, index = models[key]
            i = index.get(day)
            if i is None or catch["culex"][i] is None:
                continue
            preds.append(catch["culex"][i])
            rain = rain_28(mdays, index, day)
            if rain is not None:
                rains.append(rain)
        if not preds:
            continue
        periods.append({
            "year": day.year, "month": day.month, "period": day.isocalendar()[1],
            "obs": obs, "pred": mean(preds), "rain": mean(rains) if rains else None,
        })
    scored = summarize_place(periods, comparable_level=True)
    scored["level_note"] = ("Kern files do not name the trap type. Level uses the CO2 night-length "
                            "footing and should be read with that caveat.")
    scored["n_weeks"] = len(periods)
    scored["n_cluster_weeks"] = len(weekly)
    scored["weather_points"] = {k: {"lat": v[0], "lon": v[1]} for k, v in points.items()}
    scored["overlaps_vectorsurv_kern"] = True
    scored["annual_precip_mm"] = models[next(iter(models))][2].annual_precip_mm if models else None
    # Between weather groups.
    group_obs, group_pred = [], []
    group_scores = {}
    for key in points:
        g_periods = []
        for row in weekly:
            if cluster_weather_key(float(row["lat"]), float(row["lon"]), lat_cut, lon_cut) != key:
                continue
            mdays, catch, _c, index = models[key]
            i = index.get(row["day"])
            if i is None or catch["culex"][i] is None:
                continue
            g_periods.append({
                "year": row["year"], "month": row["month"], "period": row["day"].isocalendar()[1],
                "obs": row["per_trap_night"], "pred": catch["culex"][i],
                "rain": rain_28(mdays, index, row["day"]),
            })
        # Collapse cluster-weeks to group-weeks.
        by_week: Dict[Tuple[int, int], List[Dict[str, object]]] = defaultdict(list)
        for p in g_periods:
            by_week[(int(p["year"]), int(p["period"]))].append(p)
        collapsed = []
        for (year, week), items in sorted(by_week.items()):
            collapsed.append({
                "year": year, "month": items[0]["month"], "period": week,
                "obs": mean([float(p["obs"]) for p in items]),
                "pred": mean([float(p["pred"]) for p in items]),
                "rain": mean([float(p["rain"]) for p in items if p["rain"] is not None])
                if any(p["rain"] is not None for p in items) else None,
            })
        group_scores[key] = summarize_place(collapsed, comparable_level=True)
        if collapsed:
            group_obs.append(mean([float(p["obs"]) for p in collapsed]))
            group_pred.append(mean([float(p["pred"]) for p in collapsed]))
    scored["groups"] = group_scores
    scored["between_groups"] = spearman(group_obs, group_pred) if len(group_obs) >= 3 else float("nan")
    scored["vectorsurv_kern_centroid"] = centroids.get("Kern")
    return scored


def score_norfolk() -> Dict[str, object]:
    rows = aggregate_norfolk(read_csv(FOLDER / "norfolk_traps.csv"))
    days, catch, climate, index = model_at(NORFOLK_LAT, NORFOLK_LON, "heldout_norfolk",
                                           date(2012, 1, 1), date(2026, 11, 5))
    container = container_series(days, NORFOLK_LAT)
    report = {"lat": NORFOLK_LAT, "lon": NORFOLK_LON,
              "annual_precip_mm": None if climate is None else climate.annual_precip_mm,
              "effort_rule": ("A collection is a distinct date, coordinate rounded to 0.001 degree, "
                              "and trap type. Missing guilds on a recorded collection are zeros. "
                              "Unrecorded zero collections are absent, so level is biased."),
              "trap_types": {}}
    by_trap: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_trap[str(row["trap_type"])].append(row)
    for trap, items in by_trap.items():
        guild_scores = {}
        for guild in ("floodwater", "snowmelt", "marsh", "culex", "container"):
            periods = []
            for row in items:
                day = row["day"]
                i = index.get(day)
                if i is None:
                    continue
                if guild == "container":
                    pred = container[i]
                else:
                    pred = catch[guild][i]
                if pred is None:
                    continue
                periods.append({
                    "year": day.year, "month": day.month, "period": day.isocalendar()[1],
                    "obs": row[guild], "pred": pred, "rain": rain_28(days, index, day),
                })
            # Weekly means so a night with one collection does not dominate the rank score.
            by_week: Dict[Tuple[int, int], List[Dict[str, object]]] = defaultdict(list)
            for p in periods:
                by_week[(int(p["year"]), int(p["period"]))].append(p)
            weekly = []
            for (year, week), chunk in sorted(by_week.items()):
                weekly.append({
                    "year": year, "month": chunk[0]["month"], "period": week,
                    "obs": mean([float(p["obs"]) for p in chunk]),
                    "pred": mean([float(p["pred"]) for p in chunk]),
                    "rain": mean([float(p["rain"]) for p in chunk if p["rain"] is not None])
                    if any(p["rain"] is not None for p in chunk) else None,
                })
            comparable = trap == "CDC Light Trap" and guild != "container"
            scored = summarize_place(weekly, comparable_level=comparable)
            scored["n_weeks"] = len(weekly)
            scored["n_nights"] = len(periods)
            scored["mean_obs_per_collection"] = mean([float(p["obs"]) for p in periods]) if periods else float("nan")
            if guild == "container":
                scored["level_note"] = "Container prediction is not on the same trap-hour footing as the learned guilds."
                scored["level_doublings"] = None
            guild_scores[guild] = scored
        report["trap_types"][trap] = guild_scores
    return report


def fmt(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if value != value:
            return "—"
        return f"{value:.3f}"
    return str(value)


def write_report(blob: Dict[str, object]) -> None:
    vs = blob["vectorsurv"]["trap_types"]
    kern = blob["kern"]
    norfolk = blob["norfolk"]["trap_types"]
    lines = [
        "# Held-out trap scores for frozen v1.0.1",
        "",
        "Zero-shot scores. The model was not retrained, and the existing scorecard was not changed.",
        "Observed marsh and Culex catches are bite-weighted, as in the town tests. Level error uses 15.4 trap hours and is reported only where the trap type is comparable, or with an explicit caveat.",
        "",
        "## Results",
        "",
        "| Series | Trap type | n | Timing | Within season | Between years | Beyond calendar | Level, doublings |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for trap, block in vs.items():
        lines.append(
            f"| VectorSurv California Culex, median county | {trap} | {block['n_counties']} counties | "
            f"{fmt(block['timing_median'])} | {fmt(block.get('within_season_median'))} | "
            f"{fmt(block.get('between_years_median'))} | {fmt(block.get('beyond_calendar_median'))} | "
            f"{fmt(block.get('level_signed_median'))} |"
        )
    lines.append(
        f"| Kern County Culex, weekly | trap type not named | {kern['n_weeks']} weeks | "
        f"{fmt(kern['timing'])} | {fmt(kern['within_season']['median'])} | "
        f"{fmt(kern['between_years']['rho'])} | {fmt(kern['beyond_calendar'])} | {fmt(kern['level_doublings'])} |"
    )
    for trap, guilds in norfolk.items():
        for guild, scored in guilds.items():
            if scored["n"] < 8:
                continue
            lines.append(
                f"| Norfolk {guild} | {trap} | {int(scored['n'])} weeks | {fmt(scored['timing'])} | "
                f"{fmt(scored['within_season']['median'])} | {fmt(scored['between_years']['rho'])} | "
                f"{fmt(scored['beyond_calendar'])} | {fmt(scored['level_doublings'])} |"
            )
    lines += [
        "",
        "## Takeaways",
        "",
        "- On the comparable CO2 series, California monthly Culex timing is weak: median county Spearman 0.043, and 0.030 without Riverside. Other trap types are higher, about 0.11 to 0.25, and still modest.",
        "- The arid-level miss shows up again. CO2 counties below 600 mm/year have median level error about -5.3 doublings, so the model sits far below the traps.",
        "- The rain-sign miss shows up again. In most CO2 counties, and in Kern, observed Culex falls as 28-day rain rises while the model rises. Norfolk gravid Culex is nearly uncorrelated with rain, while the model is positive.",
        "- Kern weekly timing is negative, and the bootstrap interval includes zero. Kern between-years ranking is positive.",
        "- Norfolk Culex timing is weak on CDC light traps and gravid traps. Container Aedes timing is higher, including on BG-Sentinel traps, which are not the trap type used to train the learned guilds.",
        "- Spring timing is better than full-record CO2 timing, but the California median is still only about 0.38.",
        "",
        "## Known weaknesses",
        "",
    ]
    co2 = vs.get("CO2", {})
    lines.append(f"- Arid West levels: VectorSurv CO2 counties with annual precipitation below 600 mm have median signed level error {fmt(co2.get('arid_level_median'))} doublings. Kern level error is {fmt(kern.get('level_doublings'))} doublings, with trap type unnamed.")
    lines.append(f"- VectorSurv CO2 timing median without Riverside is {fmt(co2.get('timing_median_without_riverside'))}. Between-county ranking is {fmt(co2.get('between_places'))}.")
    lines.append(f"- Kern timing bootstrap interval is {fmt(kern.get('timing_ci_low'))} to {fmt(kern.get('timing_ci_high'))}. Kern rain correlations: observed {fmt(kern.get('rain', {}).get('obs_vs_rain'))}, model {fmt(kern.get('rain', {}).get('model_vs_rain'))}.")
    lines.append(f"- Timing at 32–40°N: VectorSurv CO2 median county timing in that band is {fmt(co2.get('timing_32_40n_median'))}. Norfolk is at 36.9°N.")
    lines.append(f"- Spring: VectorSurv CO2 median spring timing is {fmt(co2.get('spring_timing_median'))}, using every March-May month in counties with at least 12 spring months. Kern spring timing is {fmt(kern.get('spring', {}).get('rho'))}.")
    opp = co2.get("opposite_rain_counties") or []
    lines.append(f"- Opposite rain sign: VectorSurv CO2 counties where observed Culex and the model have opposite correlations with 28-day rain: {', '.join(opp) if opp else 'none meeting the 0.05 cutoff'}.")
    gravid = norfolk.get("Gravid", {}).get("culex", {})
    lines.append(f"- Norfolk gravid Culex rain signs: observed {fmt(gravid.get('rain', {}).get('obs_vs_rain'))}, model {fmt(gravid.get('rain', {}).get('model_vs_rain'))}.")
    lines += [
        "",
        "## Caveats",
        "",
        "- VectorSurv is monthly and county-level. December 2026 is dropped. Trap effort is counted once per county, month, and trap type. Riverside overlaps VecDyn; medians are also reported without Riverside.",
        "- Kern overlaps the Kern County series in VectorSurv. Rows without trap effort are dropped. Weather uses four cluster-group points, not one point per trap.",
        "- Norfolk has no trap-night field and no recorded zeros. Effort is the number of recorded collections. Level is biased high if zero-catch collections were omitted. Street addresses are not retained.",
        "- Gravid, New Jersey light, and BG-Sentinel levels are not treated as comparable to the CO2-trained model.",
        "- Bootstrap intervals in the JSON resample periods. They describe sampling noise in these tables, not a design-based survey interval.",
        "",
        "## Attribution",
        "",
        "- VectorSurv and partner agencies, California West Nile forecasting challenge abundance snapshot 2026-12-15, CC BY 4.0.",
        "- Kern County weekly Culex: Sambado and colleagues, Dryad https://doi.org/10.5061/dryad.b8gtht7qn, CC0. Author GitHub copy https://github.com/sbsambado/wnv_drought_kern. Original records from Kern Mosquito and Vector Control District.",
        "- City of Norfolk mosquito trap counts, https://data.norfolk.gov/d/wafq-k26c. The dataset page names no license; the city open-data page describes the data as reusable and redistributable.",
        "",
    ]
    REPORT.write_text("\n".join(lines))


def clean(value):
    if isinstance(value, float):
        if value != value:
            return None
        return round(value, 4)
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def main() -> None:
    needed = ["vectorsurv_ca_abundance.csv", "abund_tar_full_clean.csv", "abund_quinq_full_clean.csv",
              "trapstation_info_clean.csv", "norfolk_traps.csv", "ca_county_centroids.csv"]
    missing = [name for name in needed if not (FOLDER / name).exists()]
    if missing:
        raise SystemExit("run python validation/fetch_heldout_traps.py first; missing " + ", ".join(missing))
    centroids = load_centroids()
    print("scoring VectorSurv", flush=True)
    vectorsurv = score_vectorsurv(centroids)
    print("scoring Kern", flush=True)
    kern = score_kern(centroids)
    print("scoring Norfolk", flush=True)
    norfolk = score_norfolk()
    blob = {
        "model": "v1.0.1 frozen, zero-shot",
        "scorecard_changed": False,
        "vectorsurv": vectorsurv,
        "kern": kern,
        "norfolk": norfolk,
    }
    RESULTS.write_text(json.dumps(clean(blob), indent=1) + "\n")
    write_report(blob)
    print(f"wrote {RESULTS.relative_to(HERE.parent)}")
    print(f"wrote {REPORT.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
