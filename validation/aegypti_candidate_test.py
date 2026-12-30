"""Score the pre-specified aegypti_lag14_blend candidate.

    python validation/aegypti_candidate_test.py

The candidate is defined in results/aegypti_candidate_spec.md and is not fitted
on these trap series. This script does not change the package.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from container_heldout import (  # noqa: E402
    aggregate_baltimore,
    aggregate_brownsville,
    aggregate_chicago,
    aggregate_key_west,
    aggregate_marathon_bg,
    aggregate_norfolk_bg,
    period_mean,
    read_csv,
    score_series,
)
from container_heldout_test import SERIES, attach_predictions, load_periods, model_series  # noqa: E402
from fetch_container_heldout import FOLDER  # noqa: E402
from stdlib_stats import median, spearman  # noqa: E402
from weather_cache import fetch_daily  # noqa: E402

from mosquitomap import learned, ranges  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402
from mosquitomap.guilds import CONTAINER  # noqa: E402
from mosquitomap.index import _resolve_container_presence  # noqa: E402
from mosquitomap.openmeteo import parse_daily  # noqa: E402

RESULTS = HERE / "results" / "aegypti_candidate_test.json"
REPORT = HERE / "results" / "aegypti_candidate_2026-12.md"
SPEC = HERE / "results" / "aegypti_candidate_spec.md"
LAG_DAYS = 14
DEV_PEAK = CONTAINER.development.peak()
GATE = 0.02
AEGYPTI_SITES = ("key_west_bg", "marathon_bg", "brownsville_bg")
ALBO_SITES = ("norfolk_bg", "chicago_weekly", "baltimore_bg")
ST_LAT, ST_LON = 29.8947, -81.3145


def temp_index(days, i: int) -> float:
    if i < LAG_DAYS:
        return 0.0
    mean_t = sum(days[k].tmean_c for k in range(i - LAG_DAYS, i)) / LAG_DAYS
    return max(0.0, min(1.0, CONTAINER.development(mean_t) / DEV_PEAK))


def blend_aegypti(days, chain: Sequence[float]) -> List[float]:
    out = []
    for i, value in enumerate(chain):
        index = temp_index(days, i)
        if value <= 0.0 or index <= 0.0:
            out.append(0.0)
        else:
            out.append(math.sqrt(value * index))
    return out


def candidate_series(lat: float, lon: float, days) -> Dict[str, List[float]]:
    water = water_balance(days, lat)
    sim = simulate_all(days, lat, water=water)
    hybrid = learned.predict_container_hybrid(days, lat, water, sim, first=0)
    presence = _resolve_container_presence(days, lat, lon, None)
    yellow_w, tiger_w = ranges.container_mix(presence)
    blended = blend_aegypti(days, sim["container"])
    packaged = [sim["container"][i] * yellow_w + hybrid[i] * tiger_w for i in range(len(days))]
    candidate = [blended[i] * yellow_w + hybrid[i] * tiger_w for i in range(len(days))]
    return {
        "packaged": packaged,
        "candidate": candidate,
        "aegypti_chain": list(sim["container"]),
        "aegypti_blend": blended,
        "tiger_hybrid": list(hybrid),
        "yellow_weight": yellow_w,
        "tiger_weight": tiger_w,
    }


def score_periods(periods: List[Dict[str, object]], days, series: Dict[str, List[float]], key: str
                  ) -> Dict[str, object]:
    dates = [d.day for d in days]
    scored = []
    for row in periods:
        item = dict(row)
        item[key] = period_mean(dates, series[key], row["start"], row["end"])
        if item[key] is None:
            continue
        scored.append(item)
    return score_series(scored, key)


def year_slice(periods: List[Dict[str, object]], start: int, end: int) -> List[Dict[str, object]]:
    return [p for p in periods if start <= int(p["year"]) <= end]


def load_weather(spec: Dict[str, object]):
    path = HERE / "cache" / "weather" / f"{spec['weather_key']}.json"
    if path.exists():
        return parse_daily(json.loads(path.read_text()))
    return fetch_daily(float(spec["lat"]), float(spec["lon"]), spec["weather_start"], spec["weather_end"],
                       str(spec["weather_key"]))


def score_site(spec: Dict[str, object]) -> Dict[str, object]:
    periods = load_periods(str(spec["key"]))
    days = load_weather(spec)
    series = candidate_series(float(spec["lat"]), float(spec["lon"]), days)
    current = score_periods(periods, days, series, "packaged")
    candidate = score_periods(periods, days, series, "candidate")
    out = {
        "label": spec["label"],
        "current": current,
        "candidate": candidate,
        "timing_change": candidate["timing"] - current["timing"],
        "warm_season_change": candidate["warm_season"] - current["warm_season"],
        "beyond_calendar_change": (
            None if candidate["beyond_calendar"] != candidate["beyond_calendar"]
            or current["beyond_calendar"] != current["beyond_calendar"]
            else candidate["beyond_calendar"] - current["beyond_calendar"]
        ),
        "yellow_weight": series["yellow_weight"],
        "tiger_weight": series["tiger_weight"],
    }
    if spec["key"] == "key_west_bg":
        out["forward"] = {
            "early": _split(periods, days, series, 2010, 2015),
            "late": _split(periods, days, series, 2016, 2020),
        }
    if spec["key"] == "marathon_bg":
        out["forward"] = {
            "early": _split(periods, days, series, 2018, 2019),
            "late": _split(periods, days, series, 2020, 2021),
        }
    return out


def _split(periods, days, series, start: int, end: int) -> Dict[str, object]:
    chunk = year_slice(periods, start, end)
    current = score_periods(chunk, days, series, "packaged")
    candidate = score_periods(chunk, days, series, "candidate")
    return {
        "years": f"{start}-{end}",
        "current_timing": current["timing"],
        "candidate_timing": candidate["timing"],
        "timing_change": candidate["timing"] - current["timing"],
        "current_warm_season": current["warm_season"],
        "candidate_warm_season": candidate["warm_season"],
        "n": current["n"],
    }


def st_augustine_nights() -> Dict[date, float]:
    folder = HERE / "cache" / "florida_districts"
    collections: Dict[str, Dict[str, object]] = {}
    for path in sorted(folder.glob("*BG-Anastasia*")):
        with path.open(newline="", encoding="utf8", errors="replace") as handle:
            for row in csv.DictReader(handle):
                if "BG" not in (row.get("attractant") or "").upper():
                    continue
                if row.get("sex") not in ("female", ""):
                    continue
                key = row.get("collection_ID") or row.get("collection")
                block = collections.setdefault(key, {
                    "night": date.fromisoformat(row["collection_date_start"]),
                    "catch": 0.0,
                })
                try:
                    count = float(row.get("sample_count") or 0.0)
                except ValueError:
                    count = 0.0
                species = (row.get("species") or "").lower()
                if "aegypti" in species or "albopictus" in species:
                    block["catch"] = float(block["catch"]) + count
    by_night: Dict[date, List[float]] = defaultdict(list)
    for block in collections.values():
        by_night[block["night"]].append(float(block["catch"]))
    return {night: sum(vals) / len(vals) for night, vals in by_night.items() if len(vals) >= 3}


def score_st_augustine() -> Dict[str, object]:
    weather = HERE / "cache" / "weather" / "container_st_augustine.json"
    days = parse_daily(json.loads(weather.read_text()))
    series = candidate_series(ST_LAT, ST_LON, days)
    nights = st_augustine_nights()
    index = {d.day: i for i, d in enumerate(days)}
    obs, current, candidate, hybrid = [], [], [], []
    for night, value in sorted(nights.items()):
        i = index.get(night)
        if i is None:
            continue
        obs.append(value)
        current.append(series["packaged"][i])
        candidate.append(series["candidate"][i])
        hybrid.append(series["tiger_hybrid"][i])
    return {
        "nights": len(obs),
        "weather": "NASA POWER daily, because the Open-Meteo archive returned a daily limit",
        "index_mix_current": spearman(obs, current),
        "index_mix_candidate": spearman(obs, candidate),
        "tiger_hybrid": spearman(obs, hybrid),
        "timing_change": spearman(obs, candidate) - spearman(obs, current),
        "yellow_weight": series["yellow_weight"],
        "tiger_weight": series["tiger_weight"],
        "note": "The published St Augustine score uses the tiger hybrid only. The index mix is the abundance the live index uses.",
    }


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


def fmt(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if value != value:
            return "—"
        return f"{value:.3f}"
    return str(value)


def main() -> None:
    if not SPEC.exists():
        raise SystemExit("write the candidate spec before scoring")
    sites = {}
    for spec in SERIES:
        if spec["key"] not in AEGYPTI_SITES + ALBO_SITES:
            continue
        print(f"scoring {spec['key']}", flush=True)
        sites[spec["key"]] = score_site(spec)
        print(f"  timing {sites[spec['key']]['current']['timing']:.3f} -> "
              f"{sites[spec['key']]['candidate']['timing']:.3f}", flush=True)
    st = score_st_augustine()
    aegypti_changes = [sites[k]["timing_change"] for k in AEGYPTI_SITES]
    median_change = median(aegypti_changes)
    late = sites["key_west_bg"]["forward"]["late"]["timing_change"]
    albo_ok = all(sites[k]["timing_change"] >= -GATE for k in ALBO_SITES)
    st_ok = st["timing_change"] >= -GATE and abs(st["tiger_hybrid"] - st["tiger_hybrid"]) == 0
    # Tiger hybrid is unchanged by construction; compare candidate mix with current mix.
    passed = median_change > GATE and late >= -GATE and albo_ok and st["timing_change"] >= -GATE
    blob = {
        "candidate": "aegypti_lag14_blend",
        "spec": str(SPEC.relative_to(HERE.parent)),
        "fitted_on_heldout_sites": False,
        "sites": sites,
        "st_augustine": st,
        "european_cells": {
            "rescored": False,
            "reason": "The candidate does not change the tiger hybrid or the tiger chain. European albopictus scores that use those paths are unchanged by construction. Cell weather was not re-downloaded.",
        },
        "gate": {
            "median_aegypti_timing_change": median_change,
            "key_west_late_timing_change": late,
            "albopictus_not_worse_by_0_02": albo_ok,
            "st_augustine_mix_not_worse_by_0_02": st["timing_change"] >= -GATE,
            "passed": passed,
        },
        "evidence_note": "Three aegypti sites are thin evidence.",
    }
    RESULTS.write_text(json.dumps(clean(blob), indent=1) + "\n")
    lines = [
        "# Aegypti candidate test",
        "",
        "Candidate `aegypti_lag14_blend`, pre-specified in `aegypti_candidate_spec.md` before these scores.",
        "No coefficient was fitted on Key West, Marathon, or Brownsville.",
        "",
        "| Series | Current timing | Candidate timing | Change | Warm season, current | Warm season, candidate | Beyond calendar, current | Beyond calendar, candidate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, block in sites.items():
        lines.append(
            f"| {block['label']} | {fmt(block['current']['timing'])} | {fmt(block['candidate']['timing'])} | "
            f"{fmt(block['timing_change'])} | {fmt(block['current']['warm_season'])} | "
            f"{fmt(block['candidate']['warm_season'])} | {fmt(block['current']['beyond_calendar'])} | "
            f"{fmt(block['candidate']['beyond_calendar'])} |"
        )
    lines += ["", "## Forward in time", ""]
    for key in ("key_west_bg", "marathon_bg"):
        for part in ("early", "late"):
            row = sites[key]["forward"][part]
            lines.append(
                f"- {sites[key]['label']}, {row['years']}: timing {fmt(row['current_timing'])} -> "
                f"{fmt(row['candidate_timing'])} ({fmt(row['timing_change'])}), n {int(row['n'])}."
            )
    lines += [
        "",
        "## Regression checks",
        "",
        f"- St Augustine index mix: {fmt(st['index_mix_current'])} -> {fmt(st['index_mix_candidate'])} "
        f"({fmt(st['timing_change'])}) on {st['nights']} nights. Tiger hybrid alone: {fmt(st['tiger_hybrid'])}.",
        "- European cells: not rescored. The tiger path is unchanged, so those albopictus scores stay where they were.",
        "",
        "## Gate",
        "",
        f"- Median aegypti timing change: {fmt(median_change)}.",
        f"- Key West 2016-2020 timing change: {fmt(late)}.",
        f"- Passed: {passed}.",
        "- Three sites are thin evidence.",
        "",
    ]
    REPORT.write_text("\n".join(lines))
    print(f"wrote {RESULTS.relative_to(HERE.parent)}")
    print(f"passed {passed} median change {median_change:.3f}")


if __name__ == "__main__":
    main()
