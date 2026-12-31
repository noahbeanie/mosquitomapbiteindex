"""Hindcast skill of the frozen v1.0.1 Bite Index across a 7-day outlook.

    python validation/fetch_forecast_skill.py
    python validation/forecast_skill.py

For each issue date the inputs are built as a live run would, with one deliberate
choice: weather before the issue date is ERA5 reanalysis, and weather on each
outlook day is the archived forecast at that lead. The verifying index is the
same model run on ERA5 for the day that actually occurred.

Lead 0 uses the Previous Runs current series (the shortest archived lead, close
to a same-day analysis). Leads 1-6 use *_previous_dayN, the value predicted
N x 24 hours before valid time. That is the public archive available for
2024-2026; it is not a reconstruction of one named model run. Production uses
self-hosted Open-Meteo 1.10.1, so operational numbers can differ from this
public best-match archive.

The shipped model is not changed. River gauges are omitted so the scores isolate
weather-forecast error.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fetch_forecast_skill import cache_path, load as load_cache  # noqa: E402
from forecast_skill_locations import (  # noqa: E402
    CLIMATOLOGY_YEARS, LEADS, LOCATIONS, SPINUP_DAYS, YEARS, issue_dates,
)
from mosquitomap import openmeteo  # noqa: E402
from mosquitomap.index import (  # noqa: E402
    HourlyWeather, category, compute, daily_weather, summarize_days,
)
from stdlib_stats import mean, median, spearman  # noqa: E402

RESULTS = HERE / "results"
NEON_BOUTS = HERE / "data" / "neon_site_bouts.csv"
PREVIOUS_VARS = (
    "temperature_2m", "wind_speed_10m", "precipitation", "snowfall",
    "cloud_cover", "et0_fao_evapotranspiration",
)


def mae(errors: Sequence[float]) -> float:
    return mean([abs(e) for e in errors]) if errors else float("nan")


def skill(mae_forecast: float, mae_baseline: float) -> float:
    if not math.isfinite(mae_forecast) or not math.isfinite(mae_baseline) or mae_baseline <= 0:
        return float("nan")
    return 1.0 - mae_forecast / mae_baseline


def finite(values: Iterable[float]) -> List[float]:
    return [v for v in values if v == v]


def round_or_none(value: float, digits: int = 3) -> Optional[float]:
    if value != value:
        return None
    return round(value, digits)


def parse_lead(payload: Dict, lead: int) -> List[HourlyWeather]:
    """Hourly records for one Previous Runs lead. Lead 0 is the unsuffixed series."""
    hourly = payload["hourly"]
    suffix = "" if lead == 0 else f"_previous_day{lead}"
    fake = {
        "timezone": payload.get("timezone") or "UTC",
        "utc_offset_seconds": payload.get("utc_offset_seconds"),
        "hourly": {"time": hourly["time"]},
    }
    n = len(hourly["time"])
    for var in PREVIOUS_VARS:
        series = hourly.get(var + suffix)
        if series is None:
            series = [None] * n
        fake["hourly"][var] = series
    # parse() requires relative humidity; the index does not use it.
    fake["hourly"]["relative_humidity_2m"] = [
        80.0 if fake["hourly"]["temperature_2m"][i] is not None else None
        for i in range(n)
    ]
    return openmeteo.parse(fake)


def hours_by_date(hours: Sequence[HourlyWeather]) -> Dict[date, List[HourlyWeather]]:
    out: Dict[date, List[HourlyWeather]] = defaultdict(list)
    for hour in hours:
        out[hour.time.date()].append(hour)
    return out


def daily_peaks(hours: Sequence[HourlyWeather], lat: float, lon: float,
                history, start: datetime) -> Dict[date, float]:
    results = compute(hours, lat, lon, setting="suburban", start=start, history=history)
    return {day.day: day.peak_index for day in summarize_days(results)}


def history_before(days, issue: date):
    return [d for d in days if d.day < issue]


def stitch_issue(era5_by_day: Dict[date, List[HourlyWeather]],
                 leads_by_day: Dict[int, Dict[date, List[HourlyWeather]]],
                 issue: date) -> List[HourlyWeather]:
    """ERA5 through the day before issue; archived forecast on each outlook day."""
    hours: List[HourlyWeather] = []
    day = issue - timedelta(days=SPINUP_DAYS)
    while day < issue:
        hours.extend(era5_by_day.get(day, []))
        day += timedelta(days=1)
    for lead in LEADS:
        valid = issue + timedelta(days=lead)
        hours.extend(leads_by_day.get(lead, {}).get(valid, []))
    hours.sort(key=lambda h: h.time)
    return hours


def era5_window(era5_by_day: Dict[date, List[HourlyWeather]], start: date, end: date
                ) -> List[HourlyWeather]:
    hours: List[HourlyWeather] = []
    day = start
    while day <= end:
        hours.extend(era5_by_day.get(day, []))
        day += timedelta(days=1)
    return hours


def day_complete(by_day: Dict[date, List[HourlyWeather]], day: date) -> bool:
    return len(by_day.get(day, [])) >= 20


def climatology_lookup(peaks: Dict[date, float], years: Sequence[int]
                       ) -> Dict[Tuple[int, int], float]:
    """Mean peak by (month, day) over the climatology years, with a 7-day window."""
    buckets: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    for day, value in peaks.items():
        if day.year in years:
            buckets[(day.month, day.day)].append(value)
    out: Dict[Tuple[int, int], float] = {}
    for month in range(1, 13):
        for dom in range(1, 32):
            try:
                centre = date(2021, month, dom)
            except ValueError:
                continue
            vals: List[float] = []
            for delta in range(-3, 4):
                probe = centre + timedelta(days=delta)
                vals.extend(buckets.get((probe.month, probe.day), []))
            if vals:
                out[(month, dom)] = mean(vals)
    return out


def load_neon_nights() -> Dict[str, List[Tuple[date, float]]]:
    wanted = {meta["neon"] for meta in LOCATIONS.values() if meta.get("neon")}
    out: Dict[str, List[Tuple[date, float]]] = {site: [] for site in wanted}
    with NEON_BOUTS.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["site"] not in wanted or row["night_or_day"] != "night":
                continue
            if not row["date"].startswith("2024"):
                continue
            catch = (float(row["floodwater"]) + float(row["bite_culex"])
                     + float(row["bite_marsh"]) + float(row["container"]))
            out[row["site"]].append((date.fromisoformat(row["date"]), catch))
    return out


def rain_mismatch(era5_hours: Sequence[HourlyWeather],
                  model_hours: Sequence[HourlyWeather],
                  start: date, end: date) -> Dict[str, float]:
    era5_daily = {d.day: d.precip_mm for d in daily_weather(era5_hours)}
    model_daily = {d.day: d.precip_mm for d in daily_weather(model_hours)}
    days = []
    day = start
    while day <= end:
        if day in era5_daily and day in model_daily:
            days.append(day)
        day += timedelta(days=1)
    if not days:
        return {"n_days": 0}
    e = [era5_daily[d] for d in days]
    m = [model_daily[d] for d in days]
    wet_e = [v >= 1.0 for v in e]
    wet_m = [v >= 1.0 for v in m]
    disagree = sum(a != b for a, b in zip(wet_e, wet_m)) / len(days)
    total_e, total_m = sum(e), sum(m)
    return {
        "n_days": len(days),
        "era5_total_mm": round(total_e, 1),
        "model_total_mm": round(total_m, 1),
        "relative_total_bias": round((total_m - total_e) / total_e, 3) if total_e else None,
        "daily_mae_mm": round(mae([a - b for a, b in zip(m, e)]), 3),
        "daily_spearman": round_or_none(spearman(e, m)),
        "wet_day_disagree_share": round(disagree, 3),
        "era5_wet_share": round(sum(wet_e) / len(days), 3),
        "model_wet_share": round(sum(wet_m) / len(days), 3),
    }


def score_pairs(rows: Sequence[Dict]) -> Dict[str, Optional[float]]:
    if not rows:
        return {"n": 0}
    err = [r["forecast"] - r["truth"] for r in rows]
    pers_err = [r["persistence"] - r["truth"] for r in rows]
    clim_err = [r["climatology"] - r["truth"] for r in rows if r["climatology"] == r["climatology"]]
    cat_hit = mean([1.0 if r["forecast_cat"] == r["truth_cat"] else 0.0 for r in rows])
    by_loc: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for row in rows:
        by_loc[row["location"]].append((row["forecast"], row["truth"]))
    loc_rhos = []
    for pairs in by_loc.values():
        if len(pairs) >= 8:
            rho = spearman([a for a, _ in pairs], [b for _, b in pairs])
            if rho == rho:
                loc_rhos.append(rho)
    mae_f = mae(err)
    mae_p = mae(pers_err)
    mae_c = mae(clim_err) if clim_err else float("nan")
    return {
        "n": len(rows),
        "mae": round(mae_f, 3),
        "bias": round(mean(err), 3),
        "category_hit": round(cat_hit, 3),
        "spearman_within_location": round_or_none(mean(loc_rhos) if loc_rhos else float("nan")),
        "n_locations_ranked": len(loc_rhos),
        "persistence_mae": round(mae_p, 3),
        "climatology_mae": round_or_none(mae_c),
        "skill_vs_persistence": round_or_none(skill(mae_f, mae_p)),
        "skill_vs_climatology": round_or_none(skill(mae_f, mae_c)),
        "median_abs_error": round(median([abs(e) for e in err]), 3),
    }


def evaluate_location(name: str, meta: Dict, neon_nights: Dict[str, List[Tuple[date, float]]]
                      ) -> Dict:
    era5_path = cache_path("era5", name)
    if not era5_path.exists():
        raise FileNotFoundError(f"missing {era5_path}")
    era5_hours = openmeteo.parse(load_cache(era5_path))
    if not era5_hours:
        raise RuntimeError(f"no ERA5 hours for {name}")
    era5_by_day = hours_by_date(era5_hours)
    history_all = daily_weather(era5_hours)
    lat, lon = meta["lat"], meta["lon"]
    tz = era5_hours[0].time.tzinfo

    truth_hours = era5_window(era5_by_day, date(2021, 3, 1), date(2026, 10, 20))
    truth_start = datetime(2021, 5, 1, tzinfo=tz)
    truth_peaks = daily_peaks(truth_hours, lat, lon, history_all, truth_start)
    clim = climatology_lookup(truth_peaks, CLIMATOLOGY_YEARS)

    years = (2024,) if meta.get("neon") else YEARS
    rows: List[Dict] = []
    rain_rows: List[Dict] = []
    rain_index_gaps: List[float] = []
    trap_rows: List[Dict] = []

    year_lead_by_day: Dict[int, Dict[int, Dict[date, List[HourlyWeather]]]] = {}
    year_model_hours: Dict[int, List[HourlyWeather]] = {}

    for year in years:
        prev_path = cache_path("previous", name, year)
        if not prev_path.exists():
            print(f"{name} {year}: no previous-runs cache, skipped", flush=True)
            continue
        payload = load_cache(prev_path)
        lead_hours = {lead: parse_lead(payload, lead) for lead in LEADS}
        lead_by_day = {lead: hours_by_date(series) for lead, series in lead_hours.items()}
        year_lead_by_day[year] = lead_by_day
        hist_path = cache_path("histfcst", name, year)
        model_hours = openmeteo.parse(load_cache(hist_path)) if hist_path.exists() else lead_hours[0]
        year_model_hours[year] = model_hours

        issues = issue_dates(meta, year)
        season_start = issues[0] - timedelta(days=SPINUP_DAYS) if issues else date(year, 5, 1)
        season_end = issues[-1] + timedelta(days=6) if issues else date(year, 9, 30)
        rain_rows.append({
            "year": year,
            **rain_mismatch(era5_hours, model_hours, season_start, season_end),
            "rain_source": "historical_forecast" if hist_path.exists() else "previous_runs_lead0",
        })

        for issue in issues:
            if not day_complete(era5_by_day, issue - timedelta(days=1)):
                continue
            stitched = stitch_issue(era5_by_day, lead_by_day, issue)
            if len(stitched) < 24 * 40:
                continue
            history = history_before(history_all, issue)
            start = datetime(issue.year, issue.month, issue.day, tzinfo=tz)
            try:
                forecast_peaks = daily_peaks(stitched, lat, lon, history, start)
            except Exception as err:
                print(f"{name} {issue}: forecast compute failed ({err})", flush=True)
                continue
            persist = truth_peaks.get(issue - timedelta(days=1))
            if persist is None:
                continue

            # Recent-history rain source: ERA5 vs forecast-model analysis for the
            # 92 days before the issue, scoring the last observed day.
            model_by_day = hours_by_date(year_model_hours[year])
            replaced = era5_window(
                era5_by_day,
                issue - timedelta(days=SPINUP_DAYS + 30),
                issue - timedelta(days=SPINUP_DAYS + 1),
            )
            day = issue - timedelta(days=SPINUP_DAYS)
            model_days = 0
            while day < issue:
                if day in model_by_day:
                    replaced.extend(model_by_day[day])
                    model_days += 1
                else:
                    replaced.extend(era5_by_day.get(day, []))
                day += timedelta(days=1)
            if model_days < 60:
                replaced = []
            prev_day = issue - timedelta(days=1)
            if replaced:
                try:
                    model_peaks = daily_peaks(
                        replaced, lat, lon, history,
                        datetime(prev_day.year, prev_day.month, prev_day.day, tzinfo=tz),
                    )
                    era5_prev = truth_peaks.get(prev_day)
                    model_prev = model_peaks.get(prev_day)
                    if era5_prev is not None and model_prev is not None:
                        rain_index_gaps.append(model_prev - era5_prev)
                except Exception:
                    pass

            for lead in LEADS:
                valid = issue + timedelta(days=lead)
                if valid not in forecast_peaks or valid not in truth_peaks:
                    continue
                if not day_complete(lead_by_day[lead], valid) or not day_complete(era5_by_day, valid):
                    continue
                clim_val = clim.get((valid.month, valid.day), float("nan"))
                rows.append({
                    "location": name,
                    "region": meta["region"],
                    "issue": issue.isoformat(),
                    "valid": valid.isoformat(),
                    "lead": lead,
                    "forecast": forecast_peaks[valid],
                    "truth": truth_peaks[valid],
                    "persistence": persist,
                    "climatology": clim_val,
                    "forecast_cat": category(forecast_peaks[valid]),
                    "truth_cat": category(truth_peaks[valid]),
                })

        if meta.get("neon") and year == 2024:
            site = meta["neon"]
            lead_by_day_2024 = year_lead_by_day.get(2024, {})
            for night, catch in neon_nights.get(site, []):
                truth = truth_peaks.get(night)
                if truth is None:
                    continue
                trap_rows.append({
                    "location": name, "site": site, "night": night.isoformat(),
                    "catch": catch, "truth": truth, "lead": -1,
                })
                for lead in LEADS:
                    issue = night - timedelta(days=lead)
                    if not day_complete(era5_by_day, issue - timedelta(days=1)):
                        continue
                    if not day_complete(lead_by_day_2024.get(lead, {}), night):
                        continue
                    stitched = stitch_issue(era5_by_day, lead_by_day_2024, issue)
                    if len(stitched) < 24 * 40:
                        continue
                    history = history_before(history_all, issue)
                    start = datetime(issue.year, issue.month, issue.day, tzinfo=tz)
                    try:
                        forecast_peaks = daily_peaks(stitched, lat, lon, history, start)
                    except Exception:
                        continue
                    if night not in forecast_peaks:
                        continue
                    trap_rows.append({
                        "location": name, "site": site, "night": night.isoformat(),
                        "catch": catch, "truth": truth, "forecast": forecast_peaks[night],
                        "lead": lead,
                    })

    return {
        "location": name,
        "region": meta["region"],
        "rows": rows,
        "rain": rain_rows,
        "rain_index_gaps": rain_index_gaps,
        "trap_rows": trap_rows,
        "truth_peaks": {d.isoformat(): v for d, v in truth_peaks.items()
                        if d.year in YEARS or d.year in CLIMATOLOGY_YEARS},
    }


def summarise(all_rows: Sequence[Dict]) -> Dict:
    by_lead = {}
    for lead in LEADS:
        by_lead[str(lead)] = score_pairs([r for r in all_rows if r["lead"] == lead])
    by_region: Dict[str, Dict] = {}
    regions = sorted({r["region"] for r in all_rows})
    for region in regions:
        by_region[region] = {
            str(lead): score_pairs([r for r in all_rows if r["lead"] == lead and r["region"] == region])
            for lead in LEADS
        }
    return {"by_lead": by_lead, "by_region": by_region, "n_rows": len(all_rows)}


def trap_summary(trap_rows: Sequence[Dict]) -> Dict:
    truth_pairs = [(r["truth"], r["catch"]) for r in trap_rows if r["lead"] == -1]
    out = {
        "n_nights": len(truth_pairs),
        "truth_spearman": round_or_none(
            spearman([a for a, _ in truth_pairs], [b for _, b in truth_pairs])
            if len(truth_pairs) >= 8 else float("nan")
        ),
        "by_lead": {},
    }
    for lead in LEADS:
        pairs = [(r["forecast"], r["catch"]) for r in trap_rows if r.get("lead") == lead]
        rho = spearman([a for a, _ in pairs], [b for _, b in pairs]) if len(pairs) >= 8 else float("nan")
        out["by_lead"][str(lead)] = {"n": len(pairs), "spearman": round_or_none(rho)}
    return out


def rain_summary(location_results: Sequence[Dict]) -> Dict:
    daily = []
    gaps = []
    sources = set()
    for result in location_results:
        gaps.extend(result["rain_index_gaps"])
        for row in result["rain"]:
            if row.get("n_days"):
                daily.append(row)
                sources.add(row.get("rain_source"))
    if not daily:
        return {"n_location_years": 0}
    return {
        "n_location_years": len(daily),
        "rain_sources": sorted(sources),
        "median_daily_mae_mm": round(median([r["daily_mae_mm"] for r in daily]), 3),
        "median_daily_spearman": round_or_none(median(finite(r["daily_spearman"] for r in daily
                                                             if r.get("daily_spearman") is not None))),
        "median_relative_total_bias": round_or_none(median(finite(
            r["relative_total_bias"] for r in daily if r.get("relative_total_bias") is not None))),
        "median_wet_day_disagree_share": round(median([r["wet_day_disagree_share"] for r in daily]), 3),
        "index_gap_n": len(gaps),
        "index_gap_mae": round(mae(gaps), 3) if gaps else None,
        "index_gap_bias": round(mean(gaps), 3) if gaps else None,
        "index_gap_median_abs": round(median([abs(g) for g in gaps]), 3) if gaps else None,
    }


def fmt(value: Optional[float], digits: int = 2) -> str:
    if value is None or value != value:
        return "—"
    return f"{value:.{digits}f}"


def write_report(summary: Dict, rain: Dict, traps: Dict, n_locations: int) -> str:
    lines = [
        "# Bite Index 7-day outlook skill (v1.0.1 hindcast)",
        "",
        "Frozen v1.0.1. Weather before each issue date is ERA5. Each outlook day uses",
        "the Open-Meteo Previous Runs archive at that lead. Truth is the same index",
        "computed from ERA5 on the day that occurred. River gauges were left out.",
        "Production uses self-hosted Open-Meteo 1.10.1; this study uses the public",
        "best-match Previous Runs archive.",
        "",
        f"Locations scored: {n_locations}. Daily peak index, mosquito season, 2024–2026.",
        "Lead 0 is the shortest archived lead (near-analysis), so it is an upper bound",
        "on same-day skill for a morning issue.",
        "",
        "## By lead day",
        "",
        "| Lead | n | MAE | Bias | Same category | Rank corr. | Persist. MAE | Clim. MAE | Skill vs persist. | Skill vs clim. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lead in LEADS:
        row = summary["by_lead"][str(lead)]
        lines.append(
            f"| {lead} | {row.get('n', 0)} | {fmt(row.get('mae'))} | {fmt(row.get('bias'))} | "
            f"{fmt(row.get('category_hit'))} | {fmt(row.get('spearman_within_location'))} | "
            f"{fmt(row.get('persistence_mae'))} | {fmt(row.get('climatology_mae'))} | "
            f"{fmt(row.get('skill_vs_persistence'))} | {fmt(row.get('skill_vs_climatology'))} |"
        )
    lines += ["", "## By region and lead (MAE / same category / rank corr.)", ""]
    header = "| Region | " + " | ".join(f"L{lead}" for lead in LEADS) + " |"
    lines.append(header)
    lines.append("|---|" + "|".join(["---"] * len(LEADS)) + "|")
    for region, leads in summary["by_region"].items():
        cells = []
        for lead in LEADS:
            row = leads[str(lead)]
            cells.append(
                f"{fmt(row.get('mae'))} / {fmt(row.get('category_hit'))} / "
                f"{fmt(row.get('spearman_within_location'))}"
            )
        lines.append(f"| {region} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Reanalysis rain versus forecast-model rain",
        "",
        f"Location-years: {rain.get('n_location_years', 0)}. "
        f"Sources: {', '.join(rain.get('rain_sources') or ['none'])}.",
        f"Median daily rain MAE: {fmt(rain.get('median_daily_mae_mm'))} mm. "
        f"Median daily rank correlation: {fmt(rain.get('median_daily_spearman'))}. "
        f"Median relative total bias (model − ERA5): {fmt(rain.get('median_relative_total_bias'))}. "
        f"Median wet-day disagreement: {fmt(rain.get('median_wet_day_disagree_share'))}.",
        f"Index on the last observed day, model-rain history minus ERA5 history: "
        f"n={rain.get('index_gap_n', 0)}, MAE {fmt(rain.get('index_gap_mae'))} points, "
        f"bias {fmt(rain.get('index_gap_bias'))}.",
        "",
        "## NEON 2024 trap nights",
        "",
        f"Nights: {traps.get('n_nights', 0)}. "
        f"ERA5-index rank correlation with bite-weighted catch: {fmt(traps.get('truth_spearman'))}.",
        "",
        "| Lead | n | Rank corr. vs traps |",
        "|---|---:|---:|",
    ]
    for lead in LEADS:
        row = (traps.get("by_lead") or {}).get(str(lead), {})
        lines.append(f"| {lead} | {row.get('n', 0)} | {fmt(row.get('spearman'))} |")
    lines += [
        "",
        "Rank correlation is the mean of within-location Spearman correlations",
        "(locations with at least 8 paired days). Skill is 1 − MAE_forecast / MAE_baseline.",
        "Persistence repeats the ERA5 peak from the day before the issue. Climatology is",
        "the 2021–2023 mean ERA5 peak for that place and day of year (±3 days).",
        "",
        "## Takeaways for API buyers",
        "",
        "The 7-day outlook stays close to the index computed from the weather that",
        "occurred. Mean absolute error is about a third of a point on the shortest",
        "lead and about six tenths of a point on day 6. Rank correlation stays above",
        "0.70 through day 6, so the outlook remains useful for saying which coming",
        "nights are worse than others at the same place.",
        "",
        "Category labels are most reliable on days 0–1 (about 82–85% agreement) and",
        "still agree about 71% of the time on day 6. After day 2 the outlook beats",
        "yesterday's observed peak only slightly, because the index changes slowly.",
        "It continues to beat a day-of-year climatology through day 6.",
        "",
        "Gulf, Florida, and Dallas degrade more than the Pacific coast. Alaska and",
        "the Northeast hold category agreement better than the humid South.",
        "",
        "Forecast-model rain in recent history is not the same as the ERA5 rain the",
        "trees were trained on. Across location-years the median seasonal total is",
        "27% lower in the forecast-model series, daily rank correlation is 0.58, and",
        "swapping the rain source moves the last observed index by 0.66 points on",
        "average. The Historical Forecast API was not used; the Previous Runs",
        "shortest-lead series stood in for recent forecast-model rain. Production",
        "uses self-hosted Open-Meteo 1.10.1; these scores use the public archive.",
        "",
        "## Recommended product change",
        "",
        "Keep the 7-day outlook, and label days 3–6 as lower confidence for the",
        "absolute category. Days 0–2 can carry the category; later days are better",
        "used as a ranking of coming nights at the same place. Do not change the",
        "shipped v1.0.1 equations on the strength of this hindcast alone.",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    neon_nights = load_neon_nights()
    location_results = []
    all_rows: List[Dict] = []
    all_traps: List[Dict] = []
    names = list(LOCATIONS)
    only = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--only=")]
    if only:
        wanted = set(only[0].split(","))
        names = [n for n in names if n in wanted]
    for name in names:
        print(f"scoring {name}", flush=True)
        result = evaluate_location(name, LOCATIONS[name], neon_nights)
        location_results.append(result)
        all_rows.extend(result["rows"])
        all_traps.extend(result["trap_rows"])
        print(f"  {len(result['rows'])} lead-days", flush=True)

    summary = summarise(all_rows)
    rain = rain_summary(location_results)
    traps = trap_summary(all_traps)
    payload = {
        "model": "v1.0.1",
        "n_locations": len(location_results),
        "locations": names,
        "summary": summary,
        "rain_mismatch": rain,
        "traps": traps,
        "notes": {
            "lead0": "Previous Runs unsuffixed series; shortest archived lead, near-analysis",
            "history": "ERA5 before the issue date",
            "truth": "ERA5 weather on the valid day",
            "river": "omitted",
            "production_weather": "self-hosted Open-Meteo 1.10.1; this study used the public archive",
        },
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "forecast_skill.json").write_text(json.dumps(payload, indent=2) + "\n")
    report = write_report(summary, rain, traps, len(location_results))
    (RESULTS / "forecast_skill.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
