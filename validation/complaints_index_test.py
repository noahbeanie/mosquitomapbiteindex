"""Weekly mosquito complaints and landing rates against the frozen v1.0.1 index.

    python validation/fetch_complaints.py
    python validation/complaints_index_test.py

The packaged hourly index is run on cached Open-Meteo weather for each city.
Nothing in the shipped model is changed. Complaints are a noisy proxy: people
report when they notice mosquitoes, when the call centre is open, and when a
city's category list lets them name mosquitoes.

Scores, all Spearman rank correlations on weekly series:
  within a season     ups and downs of one year
  between years       which summers drew more complaints
  beyond the calendar after each week's leave-one-year normal is removed
  calendar alone      the other years' mean for that week
  temperature         weekly mean temperature

Weekday-adjusted complaints divide each day by that weekday's mean reporting
rate. Holiday weeks are also scored separately. Bite-weighted output is the
weekly mean of the daily peak 0-10 index. Unweighted catch is the weekly mean
of the sum of guild trap-catch predictions, without human-biting weights.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from mosquitomap import compute, openmeteo  # noqa: E402
from mosquitomap.index import HourlyWeather, summarize_days  # noqa: E402

from complaints_common import (  # noqa: E402
    finite_or_none, holiday_set, iso_key, score_pair, season_keys, weekday_adjust,
    weekday_means, week_starts, weekly_mean, weekly_sum,
)
from fetch_common import CACHE  # noqa: E402
from fetch_complaints import FOLDER  # noqa: E402

RESULTS = HERE / "results" / "complaints_index_test.json"
WEATHER = CACHE / "complaints" / "weather"

CITIES = {
    "nyc": {
        "place": "New York City",
        "lat": 40.71, "lon": -74.01,
        "daily": FOLDER / "nyc_daily.csv",
        "setting": "urban",
        "season": (6, 9),
        "weather_start": date(2014, 1, 1),
        "score_start": date(2016, 6, 1),
        "outcome": "complaints",
    },
    "baton_rouge": {
        "place": "Baton Rouge",
        "lat": 30.45, "lon": -91.19,
        "daily": FOLDER / "baton_rouge_daily.csv",
        "setting": "suburban",
        "season": (4, 10),
        "weather_start": date(2017, 1, 1),
        "score_start": date(2019, 4, 1),
        "outcome": "complaints",
    },
    "new_orleans": {
        "place": "New Orleans",
        "lat": 29.95, "lon": -90.07,
        "daily": FOLDER / "new_orleans_daily.csv",
        "setting": "suburban",
        "season": (4, 10),
        "weather_start": date(2013, 1, 1),
        "score_start": date(2015, 4, 1),
        "outcome": "complaints",
    },
    "miami_dade_sr": {
        "place": "Miami-Dade County",
        "lat": 25.76, "lon": -80.19,
        "daily": FOLDER / "miami_dade_sr_daily.csv",
        "setting": "coastal",
        "season": (4, 11),
        "weather_start": date(2015, 1, 1),
        "score_start": date(2017, 5, 1),
        "outcome": "complaints",
    },
    "miami_dade_lrc": {
        "place": "Miami-Dade County landing rates",
        "lat": 25.76, "lon": -80.19,
        "daily": FOLDER / "miami_dade_lrc_daily.csv",
        "setting": "coastal",
        "season": (4, 11),
        "weather_start": date(2015, 1, 1),
        "score_start": date(2017, 5, 1),
        "outcome": "landing_rate",
    },
}


def load_daily(path: Path) -> Dict[date, float]:
    out: Dict[date, float] = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            out[date.fromisoformat(row["date"])] = float(row["count"])
    return out


def fill_zeros(daily: Dict[date, float], start: date, end: date) -> Dict[date, float]:
    out = {}
    day = start
    while day <= end:
        out[day] = float(daily.get(day, 0.0))
        day += timedelta(days=1)
    return out


def weather_path(key: str) -> Path:
    return WEATHER / f"{key}.json"


def fetch_hourly(key: str, lat: float, lon: float, start: date, end: date) -> List[HourlyWeather]:
    path = weather_path(key)
    if path.exists():
        return openmeteo.parse(json.loads(path.read_text()))
    params = openmeteo._common(lat, lon)
    params.update(start_date=start.isoformat(), end_date=end.isoformat())
    last_err: Optional[Exception] = None
    delay = 20.0
    for _ in range(10):
        try:
            payload = openmeteo._get(openmeteo.ARCHIVE_URL, params, retries=3, timeout=180.0)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload) + "\n")
            time.sleep(2.0)
            return openmeteo.parse(payload)
        except RuntimeError as err:
            last_err = err
            if "429" not in str(err) and "Too Many" not in str(err):
                raise
            print(f"Open-Meteo rate-limited for {key}; waiting {delay:.0f}s", flush=True)
            time.sleep(delay)
            delay = min(delay * 1.5, 120.0)
    raise RuntimeError(f"Open-Meteo failed for {key}: {last_err}")


def modelled_daily(hours: List[HourlyWeather], lat: float, lon: float, setting: str,
                   start: date) -> Dict[str, Dict[date, float]]:
    results = [r for r in compute(hours, lat, lon, setting) if r.time.date() >= start]
    days = summarize_days(results)
    peak = {d.day: d.peak_index for d in days}
    evening = {d.day: d.evening_mean for d in days}
    unweighted: Dict[date, float] = {}
    bite_pressure: Dict[date, float] = {}
    by_day: Dict[date, List] = defaultdict(list)
    for r in results:
        by_day[r.time.date()].append(r)
    temps: Dict[date, List[float]] = defaultdict(list)
    for h in hours:
        if h.time.date() >= start:
            temps[h.time.date()].append(h.temp_c)
    for day, recs in by_day.items():
        # Night catch is stored on every hour of the night; take the 20:00 value.
        evening_recs = [r for r in recs if r.time.hour == 20] or recs
        catch = evening_recs[0].catch or {}
        unweighted[day] = float(sum(v for v in catch.values() if v is not None))
        bite_pressure[day] = float(sum(r.bite_pressure for r in recs) / len(recs))
    return {
        "index_peak": peak,
        "index_evening": evening,
        "unweighted_catch": unweighted,
        "bite_pressure": bite_pressure,
        "temperature": {day: sum(vals) / len(vals) for day, vals in temps.items()},
    }


def holiday_weeks(years) -> set:
    holidays = holiday_set(years)
    return {iso_key(day) for day in holidays}


def score_city(key: str, cfg: dict, weather_end: date) -> Dict:
    daily_raw = load_daily(cfg["daily"])
    start = max(cfg["score_start"], min(daily_raw))
    end = min(weather_end, max(daily_raw))
    # Complaint series are counts: a missing day is a zero. Landing rates are
    # means of inspections that happened; a missing day is missing, not zero.
    daily = fill_zeros(daily_raw, start, end) if cfg["outcome"] == "complaints" else {
        day: value for day, value in daily_raw.items() if start <= day <= end
    }
    holidays = holiday_set(range(start.year, end.year + 1))
    adjusted = weekday_adjust(daily, holidays)
    hours = fetch_hourly(key if key != "miami_dade_lrc" else "miami_dade_sr",
                         cfg["lat"], cfg["lon"], cfg["weather_start"], weather_end)
    series = modelled_daily(hours, cfg["lat"], cfg["lon"], cfg["setting"], start)
    obs_raw = weekly_sum(daily) if cfg["outcome"] == "complaints" else weekly_mean(daily)
    obs_adj = weekly_sum(adjusted) if cfg["outcome"] == "complaints" else weekly_mean(adjusted)
    starts = week_starts(set(obs_raw) | set(obs_adj))
    season = season_keys(obs_raw, starts, cfg["season"][0], cfg["season"][1])
    predictors = {
        "index_peak": weekly_mean(series["index_peak"]),
        "index_evening": weekly_mean(series["index_evening"]),
        "bite_pressure": weekly_mean(series["bite_pressure"]),
        "unweighted_catch": weekly_mean(series["unweighted_catch"]),
        "temperature": weekly_mean(series["temperature"]),
    }
    scores = {}
    for name, pred in predictors.items():
        scores[name] = {k: finite_or_none(v) for k, v in score_pair(obs_raw, pred, season).items()}
        scores[name + "_weekday_adjusted"] = {
            k: finite_or_none(v) for k, v in score_pair(obs_adj, pred, season).items()
        }
    # Drop weeks that contain a federal holiday and rescore the index.
    holiday_week = holiday_weeks(range(start.year, end.year + 1))
    season_no_holiday = [k for k in season if k not in holiday_week]
    scores["index_peak_no_holiday_weeks"] = {
        k: finite_or_none(v)
        for k, v in score_pair(obs_raw, predictors["index_peak"], season_no_holiday).items()
    }
    wd = weekday_means(daily, holidays)
    return {
        "place": cfg["place"],
        "outcome": cfg["outcome"],
        "setting": cfg["setting"],
        "days": len(daily),
        "first": start.isoformat(),
        "last": end.isoformat(),
        "season_months": list(cfg["season"]),
        "weekday_means": {str(k): round(v, 3) for k, v in sorted(wd.items())},
        "scores": scores,
        "n_weeks_season": len(season),
    }


def miami_landing_from_rows() -> None:
    """Keep the daily mean file in sync if only the row file is present."""
    rows_path = FOLDER / "miami_dade_lrc.csv"
    daily_path = FOLDER / "miami_dade_lrc_daily.csv"
    if daily_path.exists() or not rows_path.exists():
        return
    buckets: Dict[date, List[float]] = defaultdict(list)
    with open(rows_path, newline="") as handle:
        for row in csv.DictReader(handle):
            buckets[date.fromisoformat(row["date"])].append(float(row["land_rate"]))
    with open(daily_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "count"])
        for day in sorted(buckets):
            writer.writerow([day.isoformat(), sum(buckets[day]) / len(buckets[day])])


def main() -> None:
    miami_landing_from_rows()
    weather_end = date.today() - timedelta(days=openmeteo.ARCHIVE_LAG_DAYS)
    report = {
        "model": "v1.0.1 frozen package, hourly compute()",
        "note": "Complaints are a noisy proxy for people being bothered. "
                "The model was not changed.",
        "weather_end": weather_end.isoformat(),
        "cities": {},
    }
    print(f"{'place':<28}{'predictor':<22}{'within':>8}{'years':>8}{'beyond':>8}{'all':>8}")
    for key, cfg in CITIES.items():
        if not cfg["daily"].exists():
            print(f"{cfg['place']}: missing {cfg['daily'].name}, skipped")
            continue
        print(f"scoring {cfg['place']}...", flush=True)
        city = score_city(key, cfg, weather_end)
        report["cities"][key] = city
        RESULTS.write_text(json.dumps(report, indent=1) + "\n")
        for pred in ("index_peak", "unweighted_catch", "temperature"):
            s = city["scores"][pred]
            print(f"{cfg['place']:<28}{pred:<22}"
                  f"{(s['within_season_median'] or float('nan')):>8.2f}"
                  f"{(s['between_years'] or float('nan')):>8.2f}"
                  f"{(s['beyond_the_calendar'] or float('nan')):>8.2f}"
                  f"{(s['all_weeks'] or float('nan')):>8.2f}")
        cal = city["scores"]["index_peak"]["calendar_alone"]
        print(f"{cfg['place']:<28}{'calendar alone':<22}{'':>8}{'':>8}{'':>8}"
              f"{(cal or float('nan')):>8.2f}")
    RESULTS.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {RESULTS.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
