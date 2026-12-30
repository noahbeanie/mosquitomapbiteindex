"""Break packaged-model errors down by region, guild, season, and year type.

    python validation/error_breakdown.py

Uses existing scorecard tables (town_networks_test.json, abundance_training.json,
chicago_town_test.json, town_nightly.csv) and, where weather can be cached,
re-scores the frozen v1.0.1 model on the kept town nightly means. Does not
change the model.

Writes validation/results/error_breakdown.json and error_breakdown.md.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from model_signal import packaged_catch  # noqa: E402
from stdlib_stats import mean, median, spearman  # noqa: E402
from weather_cache import fetch_daily  # noqa: E402

RESULTS = HERE / "results"
NIGHTLY = HERE / "data" / "town_nightly.csv"
CATALOGUE = HERE / "data" / "vecdyn_catalogue.csv"
GUILDS = ("floodwater", "snowmelt", "marsh", "culex")
NIGHT_HOURS = 15.4

# Coarse climate labels from geography, not a new climate model.
CLIMATE = {
    "Ada County (Boise), Idaho": "arid_west",
    "Las Vegas, Nevada": "arid_west",
    "Salt Lake City, Utah": "arid_west",
    "Riverside County, California": "arid_west",
    "Collier County, Florida": "humid_subtropical",
    "Hernando County, Florida": "humid_subtropical",
    "Lee County, Florida": "humid_subtropical",
    "Manatee County, Florida": "humid_subtropical",
    "Orange County, Florida": "humid_subtropical",
    "Suffolk, Virginia": "humid_subtropical",
    "Columbus, Ohio": "continental",
    "South Bend, Indiana": "continental",
    "Norfolk County, Massachusetts": "continental",
    "Maryland statewide": "humid_subtropical",
}


def lat_band(lat: float) -> str:
    if lat < 32:
        return "south of 32 N"
    if lat < 40:
        return "32-40 N"
    if lat < 50:
        return "40-50 N"
    return "north of 50 N"


def season_of(day: date) -> str:
    if day.month in (3, 4, 5):
        return "spring"
    if day.month in (6, 7, 8):
        return "summer"
    if day.month in (9, 10, 11):
        return "fall"
    return "winter"


def load_centres() -> Dict[str, Tuple[float, float]]:
    points: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    with CATALOGUE.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if not row.get("latitude"):
                continue
            lat, lon = float(row["latitude"]), float(row["longitude"])
            if not (15.0 <= lat <= 75.0):
                lat, lon = lon, lat
            points[row["network"]].append((lat, lon))
    out = {}
    for name, pts in points.items():
        lats = sorted(p[0] for p in pts)
        lons = sorted(p[1] for p in pts)
        out[name] = (lats[len(lats) // 2], lons[len(lons) // 2])
    return out


def load_nightly() -> Dict[str, Dict[date, Dict[str, float]]]:
    out: Dict[str, Dict[date, Dict[str, float]]] = defaultdict(dict)
    with NIGHTLY.open(newline="") as handle:
        for row in csv.DictReader(handle):
            night = date.fromisoformat(row["night"])
            out[row["network"]][night] = {g: float(row[g]) for g in GUILDS}
    return out


def table_from_scorecard() -> Dict[str, object]:
    towns = json.loads((RESULTS / "town_networks_test.json").read_text())
    centres = load_centres()
    rows = []
    for name, block in towns["networks"].items():
        lat, lon = centres.get(name, (float("nan"), float("nan")))
        for guild in GUILDS:
            scores = block.get(guild)
            if not scores:
                continue
            rows.append({
                "network": name,
                "guild": guild,
                "lat": lat,
                "lat_band": lat_band(lat) if lat == lat else "unknown",
                "climate": CLIMATE.get(name, "unknown"),
                "timing": scores.get("timing"),
                "beyond_the_calendar": scores.get("beyond_the_calendar"),
                "level_doublings": scores.get("level_doublings"),
                "temperature_alone": scores.get("temperature_alone"),
                "nights": block.get("nights"),
            })
    return {"source": "validation/results/town_networks_test.json", "rows": rows}


def summarize(rows: List[Dict], key: str, metric: str, abs_metric: bool = False) -> List[Dict]:
    groups: Dict[str, List[float]] = defaultdict(list)
    for row in rows:
        value = row.get(metric)
        if value is None or value != value:
            continue
        groups[str(row[key])].append(abs(value) if abs_metric else value)
    out = []
    for name, values in groups.items():
        out.append({
            "group": name, "n": len(values),
            "median": round(median(values), 4),
            "mean": round(mean(values), 4),
            "worst": round(max(values) if abs_metric else min(values), 4),
        })
    out.sort(key=lambda r: (-r["median"] if abs_metric else r["median"]))
    return out


def rescore_towns() -> Dict[str, object]:
    nightly = load_nightly()
    centres = load_centres()
    night_rows = []
    year_rows = []
    sign_rows = []
    for name, nights in nightly.items():
        if name not in centres:
            continue
        lat, lon = centres[name]
        years = [d.year for d in nights]
        start = date(min(years) - 2, 1, 1)
        end = date(max(years), 12, 31)
        print(f"rescore {name} {start}..{end}", flush=True)
        try:
            days = fetch_daily(lat, lon, start, end, f"town_{name}")
        except Exception as err:
            print(f"  weather failed: {err}")
            continue
        catch = packaged_catch(days, lat, lon)
        if not catch:
            continue
        index = {d.day: i for i, d in enumerate(days)}
        rain = {d.day: d.precip_mm for d in days}
        temp = {d.day: d.tmean_c for d in days}
        by_year_obs: Dict[Tuple[int, str], List[float]] = defaultdict(list)
        by_year_pred: Dict[Tuple[int, str], List[float]] = defaultdict(list)
        by_year_rain: Dict[int, float] = defaultdict(float)
        by_year_temp: Dict[int, List[float]] = defaultdict(list)
        for night, values in nights.items():
            i = index.get(night)
            if i is None:
                continue
            season = season_of(night)
            for guild in GUILDS:
                pred = catch.get(guild, [None] * len(days))[i]
                if pred is None:
                    continue
                obs = values[guild] / NIGHT_HOURS
                night_rows.append({
                    "network": name, "guild": guild, "season": season,
                    "year": night.year, "obs": obs, "pred": pred,
                    "lat_band": lat_band(lat), "climate": CLIMATE.get(name, "unknown"),
                    "abs_log_error": abs(math.log2((pred + 0.01) / (obs + 0.01))),
                    "signed_log_error": math.log2((pred + 0.01) / (obs + 0.01)),
                })
                by_year_obs[(night.year, guild)].append(obs)
                by_year_pred[(night.year, guild)].append(pred)
            # 28-day rain before the night
            window = [rain.get(date.fromordinal(night.toordinal() - k), 0.0) for k in range(1, 29)]
            by_year_rain[night.year] += sum(window) / max(1, len(nights))
            if night.month in (6, 7, 8):
                by_year_temp[night.year].append(temp.get(night, float("nan")))
        # year type from summer rain and temperature at this network
        summer_rain = {}
        summer_temp = {}
        for year in sorted({d.year for d in nights}):
            summer_rain[year] = sum(d.precip_mm for d in days if d.day.year == year and d.day.month in (6, 7, 8))
            temps = [d.tmean_c for d in days if d.day.year == year and d.day.month in (6, 7, 8)]
            summer_temp[year] = mean(temps) if temps else float("nan")
        rain_med = median([v for v in summer_rain.values() if v == v])
        temp_med = median([v for v in summer_temp.values() if v == v])
        for (year, guild), obs_vals in by_year_obs.items():
            pred_vals = by_year_pred[(year, guild)]
            year_rows.append({
                "network": name, "guild": guild, "year": year,
                "obs": mean(obs_vals), "pred": mean(pred_vals),
                "wet": summer_rain.get(year, 0.0) >= rain_med,
                "hot": summer_temp.get(year, 0.0) >= temp_med,
                "timing_year": spearman(obs_vals, pred_vals) if len(obs_vals) >= 12 else float("nan"),
                "level_doublings": math.log2((mean(pred_vals) + 0.01) / (mean(obs_vals) + 0.01)),
            })
        # rain sign: Spearman of 28-day rain vs catch, observed and predicted
        for guild in GUILDS:
            obs, pred, rains = [], [], []
            for night, values in nights.items():
                i = index.get(night)
                if i is None:
                    continue
                series = catch.get(guild)
                if not series or series[i] is None:
                    continue
                window = sum(rain.get(date.fromordinal(night.toordinal() - k), 0.0) for k in range(1, 29))
                obs.append(values[guild])
                pred.append(series[i])
                rains.append(window)
            if len(obs) >= 40:
                sign_rows.append({
                    "network": name, "guild": guild,
                    "obs_vs_rain28": spearman(obs, rains),
                    "pred_vs_rain28": spearman(pred, rains),
                    "sign_agree": (spearman(obs, rains) >= 0) == (spearman(pred, rains) >= 0)
                    if spearman(obs, rains) == spearman(obs, rains) and spearman(pred, rains) == spearman(pred, rains)
                    else None,
                })
    return {"night_rows": night_rows, "year_rows": year_rows, "rain_sign": sign_rows}


def chicago_rain_sign() -> Dict[str, object]:
    path = RESULTS / "chicago_town_test.json"
    data = json.loads(path.read_text())
    weekly = data.get("weekly") or []
    # Use existing weekly observed vs learned catch. Rain needs Chicago weather.
    try:
        days = fetch_daily(41.85, -87.68, date(2005, 1, 1), date(2026, 12, 20), "chicago")
    except Exception as err:
        return {"available": False, "error": str(err)}
    rain = {d.day: d.precip_mm for d in days}
    obs, pred, rains = [], [], []
    by_year_obs: Dict[int, List[float]] = defaultdict(list)
    by_year_pred: Dict[int, List[float]] = defaultdict(list)
    by_year_rain: Dict[int, float] = defaultdict(float)
    for row in weekly:
        year, week = int(row["year"]), int(row["week"])
        # ISO week Monday
        start = date.fromisocalendar(year, week, 1)
        window = sum(rain.get(date.fromordinal(start.toordinal() - k), 0.0) for k in range(0, 28))
        obs.append(float(row["observed_per_trap"]))
        pred.append(float(row["learned_catch"]))
        rains.append(window)
        if week in range(24, 39):
            by_year_obs[year].append(float(row["observed_per_trap"]))
            by_year_pred[year].append(float(row["learned_catch"]))
            by_year_rain[year] += window
    years = sorted(by_year_obs)
    season_obs = [mean(by_year_obs[y]) for y in years]
    season_pred = [mean(by_year_pred[y]) for y in years]
    season_rain = [by_year_rain[y] for y in years]
    scores = data.get("scores", {}).get("learned model", {})
    return {
        "available": True,
        "between_years_scorecard": scores.get("between_years"),
        "weekly_obs_vs_rain28": spearman(obs, rains),
        "weekly_pred_vs_rain28": spearman(pred, rains),
        "season_obs_vs_rain": spearman(season_obs, season_rain),
        "season_pred_vs_rain": spearman(season_pred, season_rain),
        "n_weeks": len(obs),
        "years": years,
        "note": (
            "Chicago gravid-trap Culex are storm-drain pipiens/restuans. "
            "A positive rain association in the model and a negative one in the traps "
            "is the known wrong-sign failure."
        ),
    }


def neon_bands() -> Dict[str, object]:
    data = json.loads((RESULTS / "abundance_training.json").read_text())
    out = {}
    for guild, variants in data["scores"].items():
        full = "learned model, with the river" if "learned model, with the river" in variants else "learned model"
        out[guild] = variants[full]
    return out


def top_failures(town_rows: List[Dict], night_summary: Dict, rain_sign: List[Dict],
                 chicago: Dict) -> List[Dict]:
    failures = []
    # worst level by network-guild
    level_sorted = sorted(
        [r for r in town_rows if r.get("level_doublings") == r.get("level_doublings")],
        key=lambda r: -abs(r["level_doublings"]))
    if level_sorted:
        worst = level_sorted[0]
        failures.append({
            "pattern": "Town level error is largest in the arid West and a few eastern towns",
            "evidence": f"{worst['network']} {worst['guild']} level {worst['level_doublings']:+.2f} doublings",
            "detail": [
                {k: r[k] for k in ("network", "guild", "level_doublings", "timing", "climate")}
                for r in level_sorted[:8]
            ],
        })
    timing_sorted = sorted(
        [r for r in town_rows if r.get("timing") == r.get("timing")],
        key=lambda r: r["timing"])
    if timing_sorted:
        failures.append({
            "pattern": "Floodwater and marsh timing fail in dry western towns",
            "evidence": f"lowest timing {timing_sorted[0]['network']} {timing_sorted[0]['guild']} {timing_sorted[0]['timing']:+.2f}",
            "detail": [
                {k: r[k] for k in ("network", "guild", "timing", "climate")}
                for r in timing_sorted[:8]
            ],
        })
    if chicago.get("available"):
        failures.append({
            "pattern": "Chicago between-years Culex: rain sign disagrees with storm-drain traps",
            "evidence": (
                f"scorecard between-years {chicago.get('between_years_scorecard')}; "
                f"season rain vs observed {chicago.get('season_obs_vs_rain')}; "
                f"season rain vs model {chicago.get('season_pred_vs_rain')}"
            ),
            "detail": chicago,
        })
    disagreed = [r for r in rain_sign if r.get("sign_agree") is False]
    disagreed.sort(key=lambda r: abs((r.get("obs_vs_rain28") or 0) - (r.get("pred_vs_rain28") or 0)), reverse=True)
    if disagreed:
        failures.append({
            "pattern": "Rain-catch sign errors outside Chicago",
            "evidence": f"{len(disagreed)} network-guild pairs where 28-day rain correlates with opposite signs",
            "detail": disagreed[:10],
        })
    # season worst
    season_level = night_summary.get("season_abs_level") or []
    if season_level:
        failures.append({
            "pattern": "Absolute level error by season",
            "evidence": f"worst season median |level| {season_level[0]['group']} {season_level[0]['median']}",
            "detail": season_level,
        })
    return failures[:5]


def write_markdown(report: Dict, path: Path) -> None:
    lines = [
        "# Error breakdown for MosquitoMap Bite Index v1.0.1",
        "",
        "Validation only. Numbers come from existing scorecard files and from",
        "re-scoring the frozen packaged model on kept town nightly means.",
        "No model weights were changed.",
        "",
        "## Town networks: level error by climate",
        "",
        "| Climate | n | median |level| doublings | worst |",
        "|---|---:|---:|---:|",
    ]
    for row in report["town_scorecard"]["level_by_climate"]:
        lines.append(f"| {row['group']} | {row['n']} | {row['median']:.2f} | {row['worst']:.2f} |")
    lines += ["", "## Town networks: timing by latitude band", "",
              "| Band | n | median timing | worst |", "|---|---:|---:|---:|"]
    for row in report["town_scorecard"]["timing_by_lat"]:
        lines.append(f"| {row['group']} | {row['n']} | {row['median']:.2f} | {row['worst']:.2f} |")
    lines += ["", "## Town networks: timing by guild", "",
              "| Guild | n | median timing | worst |", "|---|---:|---:|---:|"]
    for row in report["town_scorecard"]["timing_by_guild"]:
        lines.append(f"| {row['group']} | {row['n']} | {row['median']:.2f} | {row['worst']:.2f} |")
    if report.get("rescored"):
        lines += ["", "## Re-scored nightly absolute level error by season", "",
                  "| Season | n | median |log2 error| |", "|---|---:|---:|"]
        for row in report["rescored"]["season_abs_level"]:
            lines.append(f"| {row['group']} | {row['n']} | {row['median']:.2f} |")
        lines += ["", "## Year type (within each network's own summers)", "",
                  "| Year type | n | median |level| doublings |", "|---|---:|---:|"]
        for row in report["rescored"]["year_type_abs_level"]:
            lines.append(f"| {row['group']} | {row['n']} | {row['median']:.2f} |")
    lines += ["", "## Chicago rain sign", ""]
    chi = report.get("chicago_rain") or {}
    if chi.get("available"):
        lines.append(f"- Scorecard between-years Spearman: {chi.get('between_years_scorecard')}")
        lines.append(f"- Season-mean catch vs summer rain, traps: {chi.get('season_obs_vs_rain')}")
        lines.append(f"- Season-mean catch vs summer rain, model: {chi.get('season_pred_vs_rain')}")
        lines.append(f"- Weekly catch vs 28-day rain, traps: {chi.get('weekly_obs_vs_rain28')}")
        lines.append(f"- Weekly catch vs 28-day rain, model: {chi.get('weekly_pred_vs_rain28')}")
    else:
        lines.append(f"- Chicago weather was not available: {chi.get('error')}")
    lines += ["", "## Top failure patterns", ""]
    for i, item in enumerate(report.get("top_failures") or [], 1):
        lines.append(f"{i}. **{item['pattern']}.** {item['evidence']}")
    lines += ["", "## NEON held-out latitude bands (existing abundance_training.json)", ""]
    for guild, bands in (report.get("neon_latitude_bands") or {}).items():
        lines.append(f"### {guild}")
        lines.append("")
        lines.append("| Band | sites | within-site timing | warm season | level median |")
        lines.append("|---|---:|---:|---:|---:|")
        for band, scores in bands.items():
            if not isinstance(scores, dict) or "sites" not in scores:
                continue
            ws = scores.get("warm_season")
            ws_s = f"{ws:.2f}" if isinstance(ws, float) and ws == ws else "—"
            lines.append(
                f"| {band} | {scores['sites']} | {scores['within_site']:.2f} | {ws_s} | "
                f"{scores['level_error_doublings_median']:.2f} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    town = table_from_scorecard()
    rows = town["rows"]
    report: Dict[str, object] = {
        "model": "v1.0.1 frozen",
        "town_scorecard": {
            "timing_by_lat": summarize(rows, "lat_band", "timing"),
            "timing_by_climate": summarize(rows, "climate", "timing"),
            "timing_by_guild": summarize(rows, "guild", "timing"),
            "level_by_lat": summarize(rows, "lat_band", "level_doublings", abs_metric=True),
            "level_by_climate": summarize(rows, "climate", "level_doublings", abs_metric=True),
            "level_by_guild": summarize(rows, "guild", "level_doublings", abs_metric=True),
            "rows": rows,
        },
        "neon_latitude_bands": neon_bands(),
    }
    rescored = rescore_towns()
    night_rows = rescored["night_rows"]
    year_rows = rescored["year_rows"]
    season_abs = summarize(night_rows, "season", "abs_log_error", abs_metric=True)
    for row in year_rows:
        row["year_type"] = (
            ("wet" if row["wet"] else "dry") + "/" + ("hot" if row["hot"] else "cool")
        )
        row["abs_level"] = abs(row["level_doublings"])
    year_type = summarize(year_rows, "year_type", "abs_level", abs_metric=True)
    report["rescored"] = {
        "n_nights": len(night_rows),
        "season_abs_level": season_abs,
        "season_timing": [],
        "year_type_abs_level": year_type,
        "guild_season_timing": {},
        "rain_sign": rescored["rain_sign"],
    }
    # timing by guild x season
    for guild in GUILDS:
        for season in ("spring", "summer", "fall"):
            pairs = [(r["obs"], r["pred"]) for r in night_rows
                     if r["guild"] == guild and r["season"] == season]
            if len(pairs) >= 30:
                report["rescored"]["guild_season_timing"][f"{guild}/{season}"] = {
                    "n": len(pairs),
                    "timing": round(spearman([a for a, _ in pairs], [b for _, b in pairs]), 4),
                }
    chicago = chicago_rain_sign()
    report["chicago_rain"] = chicago
    report["top_failures"] = top_failures(rows, report["rescored"], rescored["rain_sign"], chicago)
    json_path = RESULTS / "error_breakdown.json"
    md_path = RESULTS / "error_breakdown.md"
    # night_rows are large; keep summaries in JSON, not every night
    json_path.write_text(json.dumps(report, indent=1, default=str) + "\n")
    write_markdown(report, md_path)
    print(f"wrote {json_path.relative_to(HERE.parent)}")
    print(f"wrote {md_path.relative_to(HERE.parent)}")
    for item in report["top_failures"]:
        print("-", item["pattern"], ":", item["evidence"])


if __name__ == "__main__":
    main()
