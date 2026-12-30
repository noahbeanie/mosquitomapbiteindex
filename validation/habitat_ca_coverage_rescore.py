"""Rescore frozen v1.0.1 on VectorSurv California CO2 at county population points.

Uses the same aggregation and level/rank metrics as validation/heldout_traps.py
on the PR #6 branch, but scores the model at the 20 county population points in
validation/data/ca_county_population_points.csv rather than Census centroids.

    python validation/habitat_ca_coverage_rescore.py

Requires the public VectorSurv snapshot in validation/cache/heldout_traps/ and
cached Open-Meteo daily weather. Does not change the packaged model.
"""
from __future__ import annotations

import calendar
import csv
import json
import math
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from mosquitomap import habitat, learned  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402
from model_signal import packaged_catch  # noqa: E402
from stdlib_stats import mean, median, spearman  # noqa: E402
from taxonomy import bite_weight  # noqa: E402
from weather_cache import fetch_daily  # noqa: E402

ABUNDANCE = HERE / "cache" / "heldout_traps" / "vectorsurv_ca_abundance.csv"
POINTS = HERE / "data" / "ca_county_population_points.csv"
OUT = HERE / "results" / "habitat_ca_coverage_rescore.json"
REPORT = HERE / "results" / "habitat_ca_coverage_rescore.md"

NIGHT_HOURS = 15.4
FLOOR = 0.01
PARTIAL_MONTH = (2026, 12)
MIN_PLACE_PERIODS = 8
MIN_MONTHS = 24
START = date(2001, 1, 1)
END = date(2026, 12, 15)


def parse_float(text: object) -> Optional[float]:
    if text is None:
        return None
    raw = str(text).strip()
    if raw == "" or raw.upper() in {"NA", "NAN", "NONE"}:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def month_bounds(year: int, month: int) -> Tuple[date, date]:
    last = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last)


def period_mean(days: Sequence[date], values: Sequence[Optional[float]], start: date, end: date
                ) -> Optional[float]:
    picked = [v for d, v in zip(days, values) if v is not None and start <= d <= end]
    if not picked:
        return None
    return sum(picked) / len(picked)


def level_doublings(pred_per_hour: Sequence[float], obs_per_trap_night: Sequence[float]) -> float:
    pred = mean(pred_per_hour) * NIGHT_HOURS
    obs = mean(obs_per_trap_night)
    return math.log2((pred + FLOOR) / (obs + FLOOR))


def beyond_calendar(keys: Sequence[Tuple[int, int]], obs: Dict[Tuple[int, int], float],
                    pred: Dict[Tuple[int, int], float]) -> float:
    log_obs = {k: math.log(obs[k] + 0.1) for k in keys}
    log_pred = {k: math.log(max(pred[k], 0.0) + FLOOR) for k in keys}
    xs, ys = [], []
    for key in keys:
        year, period = key
        others = [k for k in keys if k[1] == period and k[0] != year]
        if len({k[0] for k in others}) < 5:
            continue
        xs.append(log_obs[key] - mean([log_obs[k] for k in others]))
        ys.append(log_pred[key] - mean([log_pred[k] for k in others]))
    if len(xs) < MIN_PLACE_PERIODS:
        return float("nan")
    return spearman(xs, ys)


def aggregate_vectorsurv_co2(path: Path) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, int, int], Dict[str, object]] = {}
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        for row in csv.DictReader(handle):
            if row.get("trap_type") != "CO2":
                continue
            year = int(row["year"])
            month = int(row["month"])
            if (year, month) == PARTIAL_MONTH:
                continue
            key = (row["county"], year, month)
            effort = parse_float(row.get("num_trap_nights"))
            block = groups.get(key)
            if block is None:
                block = {"county": row["county"], "year": year, "month": month,
                         "trap_nights": effort, "bite_females": 0.0}
                groups[key] = block
            elif effort is not None and block["trap_nights"] is not None and abs(effort - float(block["trap_nights"])) > 1e-6:
                raise ValueError(f"trap nights disagree within {key}")
            species = (row.get("species") or "").strip()
            count = parse_float(row.get("num_adult_females_collected")) or 0.0
            if species and species != "No Detection" and count:
                block["bite_females"] = float(block["bite_females"]) + count * bite_weight(species)
    out = []
    for block in groups.values():
        nights = block["trap_nights"]
        if nights is None or float(nights) <= 0:
            continue
        block["per_trap_night"] = float(block["bite_females"]) / float(nights)
        out.append(block)
    out.sort(key=lambda r: (str(r["county"]), int(r["year"]), int(r["month"])))
    return out


def load_points() -> Dict[str, Dict[str, float]]:
    out = {}
    with POINTS.open(newline="") as handle:
        for row in csv.DictReader(handle):
            out[row["county"]] = {"lat": float(row["lat"]), "lon": float(row["lon"]),
                                  "population": float(row["population"])}
    return out


def catch_without_habitat(days, lat: float):
    water = water_balance(days, lat)
    sim = simulate_all(days, lat, water=water)
    climate = learned.climate_from_days(days, lat=lat)
    if climate is None:
        return None, None
    catch = learned.predict_catch(days, lat, climate, water, sim, first=0)
    return catch, climate


def score_county(periods: List[Dict[str, object]]) -> Dict[str, float]:
    obs = [float(p["obs"]) for p in periods]
    pred = [float(p["pred"]) for p in periods]
    keyed_obs = {(int(p["year"]), int(p["month"])): float(p["obs"]) for p in periods}
    keyed_pred = {(int(p["year"]), int(p["month"])): float(p["pred"]) for p in periods}
    season_obs = [float(p["obs"]) for p in periods if int(p["month"]) in (6, 7, 8, 9)]
    season_pred = [float(p["pred"]) for p in periods if int(p["month"]) in (6, 7, 8, 9)]
    return {
        "n": float(len(periods)),
        "timing": spearman(obs, pred) if len(obs) >= MIN_PLACE_PERIODS else float("nan"),
        "beyond_calendar": beyond_calendar(sorted(keyed_obs), keyed_obs, keyed_pred),
        "level_doublings": level_doublings(pred, obs),
        "season_obs": mean(season_obs) if season_obs else float("nan"),
        "season_pred": mean(season_pred) if season_pred else float("nan"),
    }


def summarise(place_scores: Dict[str, Dict], counties: Sequence[str]) -> Dict[str, object]:
    timing, signed, ranking_obs, ranking_pred, beyond = [], [], [], [], []
    used = []
    for county in counties:
        s = place_scores.get(county)
        if not s or s["n"] < MIN_MONTHS:
            continue
        used.append(county)
        if s["timing"] == s["timing"]:
            timing.append(s["timing"])
        signed.append(s["level_doublings"])
        if s["beyond_calendar"] == s["beyond_calendar"]:
            beyond.append(s["beyond_calendar"])
        if s["season_obs"] == s["season_obs"] and s["season_pred"] == s["season_pred"]:
            ranking_obs.append(s["season_obs"])
            ranking_pred.append(s["season_pred"])
    return {
        "counties": used,
        "n_counties": len(used),
        "timing_median": median(timing) if timing else float("nan"),
        "level_signed_median": median(signed) if signed else float("nan"),
        "level_abs_median": median([abs(v) for v in signed]) if signed else float("nan"),
        "between_places": spearman(ranking_obs, ranking_pred) if len(ranking_obs) >= 6 else float("nan"),
        "beyond_calendar_median": median(beyond) if beyond else float("nan"),
    }


def fmt(value: object) -> str:
    if value is None or value != value:
        return "—"
    return f"{float(value):.3f}"


def main() -> None:
    if not ABUNDANCE.exists():
        raise SystemExit(f"missing {ABUNDANCE}; download the public VectorSurv snapshot first")
    points = load_points()
    rows = aggregate_vectorsurv_co2(ABUNDANCE)
    by_county: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    models = {}
    for county, meta in points.items():
        lat, lon = meta["lat"], meta["lon"]
        key = "habitat_ca_" + county.replace(" ", "_")
        print(f"model {county}", flush=True)
        days = fetch_daily(lat, lon, START, END, key)
        packed = packaged_catch(days, lat, lon)
        raw, climate = catch_without_habitat(days, lat)
        if packed is None or raw is None:
            raise SystemExit(f"model could not score {county}")
        prior = habitat.lookup(lat, lon)
        models[county] = {
            "days": days,
            "on": packed["culex"],
            "off": raw["culex"],
            "lat": lat,
            "lon": lon,
            "covered": prior is not None,
            "prior": prior,
            "precip": None if climate is None else climate.annual_precip_mm,
            "multipliers": habitat.guild_multipliers(
                lat, lon, annual_precip_mm=None if climate is None else climate.annual_precip_mm),
        }
    for row in rows:
        county = str(row["county"])
        if county not in models:
            continue
        model = models[county]
        start, end = month_bounds(int(row["year"]), int(row["month"]))
        day_list = [d.day for d in model["days"]]
        pred_on = period_mean(day_list, model["on"], start, end)
        pred_off = period_mean(day_list, model["off"], start, end)
        if pred_on is None or pred_off is None:
            continue
        by_county[county].append({
            "year": row["year"], "month": row["month"],
            "obs": row["per_trap_night"], "pred_on": pred_on, "pred_off": pred_off,
        })

    scores_on, scores_off = {}, {}
    for county, periods in by_county.items():
        on_periods = [{"year": p["year"], "month": p["month"], "obs": p["obs"], "pred": p["pred_on"]}
                      for p in periods]
        off_periods = [{"year": p["year"], "month": p["month"], "obs": p["obs"], "pred": p["pred_off"]}
                       for p in periods]
        scores_on[county] = score_county(on_periods)
        scores_off[county] = score_county(off_periods)
        scores_on[county]["covered"] = models[county]["covered"]
        scores_off[county]["covered"] = models[county]["covered"]
        scores_on[county]["culex_multiplier"] = models[county]["multipliers"]["culex"]
        scores_on[county]["annual_precip_mm"] = models[county]["precip"]

    covered = [c for c in points if models.get(c, {}).get("covered")]
    uncovered = [c for c in points if c in models and not models[c]["covered"]]
    all_counties = [c for c in points if c in scores_on]
    report = {
        "source": "VectorSurv California abundance snapshot 2026-12-15, CO2 traps, bite-weighted Culex",
        "model_points": "county population centres from PR #6 ca_county_population_points.csv",
        "metrics": "heldout_traps.py level_doublings, Spearman timing, between-places ranking",
        "coverage": {
            "covered": covered,
            "uncovered": uncovered,
            "n_covered": len(covered),
            "n_uncovered": len(uncovered),
        },
        "habitat_on": {
            "all": summarise(scores_on, all_counties),
            "covered": summarise(scores_on, covered),
            "uncovered": summarise(scores_on, uncovered),
        },
        "habitat_off": {
            "all": summarise(scores_off, all_counties),
            "covered": summarise(scores_off, covered),
            "uncovered": summarise(scores_off, uncovered),
        },
        "counties": {
            county: {
                "covered": models[county]["covered"],
                "lat": models[county]["lat"],
                "lon": models[county]["lon"],
                "annual_precip_mm": models[county]["precip"],
                "culex_multiplier": models[county]["multipliers"]["culex"],
                "on": scores_on[county],
                "off": scores_off[county],
            }
            for county in all_counties
        },
    }
    OUT.write_text(json.dumps(report, indent=1) + "\n")

    lines = [
        "# Habitat coverage and frozen v1.0.1 on VectorSurv California CO2",
        "",
        "The model is scored at the 20 county population points. Level error is the",
        "PR #6 `heldout_traps.level_doublings` definition: median predicted Culex per",
        "hour times 15.4 night hours, compared with bite-weighted females per trap-night.",
        "Negative signed level means the model sits below the traps.",
        "",
        f"Covered counties ({len(covered)}): {', '.join(covered)}.",
        f"Uncovered counties ({len(uncovered)}): {', '.join(uncovered)}.",
        "",
        "| Slice | Habitat | Counties | Timing median | Between-places rank | Signed level | Absolute level |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for slice_name, key in (("All", "all"), ("Covered", "covered"), ("Uncovered", "uncovered")):
        for hab_name, block in (("on", report["habitat_on"]), ("off", report["habitat_off"])):
            s = block[key]
            lines.append(
                f"| {slice_name} | {hab_name} | {s['n_counties']} | {fmt(s['timing_median'])} | "
                f"{fmt(s['between_places'])} | {fmt(s['level_signed_median'])} | {fmt(s['level_abs_median'])} |"
            )
    lines += ["", "## County detail", "",
              "| County | Covered | Culex multiplier | Signed level on | Signed level off | Timing on |",
              "| --- | --- | --- | --- | --- | --- |"]
    for county in all_counties:
        c = report["counties"][county]
        lines.append(
            f"| {county} | {'yes' if c['covered'] else 'no'} | {fmt(c['culex_multiplier'])} | "
            f"{fmt(c['on']['level_doublings'])} | {fmt(c['off']['level_doublings'])} | "
            f"{fmt(c['on']['timing'])} |"
        )
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"wrote {REPORT.relative_to(ROOT)}")
    for slice_name in ("all", "covered", "uncovered"):
        on = report["habitat_on"][slice_name]
        off = report["habitat_off"][slice_name]
        print(f"{slice_name}: on signed {on['level_signed_median']:.3f} abs {on['level_abs_median']:.3f} "
              f"rank {on['between_places']:.3f} | off signed {off['level_signed_median']:.3f} "
              f"abs {off['level_abs_median']:.3f} rank {off['between_places']:.3f}")


if __name__ == "__main__":
    main()
