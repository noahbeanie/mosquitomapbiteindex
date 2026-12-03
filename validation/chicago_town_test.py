"""Does the standing-water model hold up in a city? Chicago, 2007-2026.

Every abundance test so far used wildland sites. Chicago's health department has run
about 80 gravid traps across the city every summer since 2007 and publishes the
weekly Culex counts. The packaged model, which has never seen a town or a gravid
trap, is run for the city's weather and compared week by week.

Three questions, each a rank correlation between the weekly catch per trap and the
model's weekly mean for the standing-water guild:

  within a season   does it follow the ups and downs of one summer?
  between years     does it know which summers were bad?
  beyond the calendar   given the week of the year, does it know which weeks ran
                    above or below normal?  (The hard one: the calendar is removed
                    from both sides, leaving one year out when taking the normals.)

Caveats: gravid traps catch females ready to lay eggs, several days after they bit,
and almost only Culex pipiens and restuans, which breed in storm drains and
containers. The model's guild was learned from CO2 light traps in wildland. So the
level is not comparable, only the timing; a one-week lag is reported alongside.
Trap-weeks with no Culex were not recorded before 2024, so a trap missing from a
week is counted as a zero.

    pip install numpy
    python validation/fetch_chicago.py
    python validation/chicago_town_test.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import activity, learned, openmeteo  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402
from mosquitomap.guilds import CULEX  # noqa: E402

from fetch_chicago import LAT, TRAPS, WEATHER  # noqa: E402
from neon_common import spearman  # noqa: E402

CORE_WEEKS = range(24, 39)   # mid-June to late September: trapped in every year
MIN_WEEKS = 8


def observed() -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], date], Dict[str, List[float]]]:
    """Weekly Culex per active gravid trap, each week's start date, and each trap's weekly catches."""
    totals: Dict[Tuple[int, int], float] = defaultdict(float)
    starts: Dict[Tuple[int, int], date] = {}
    season_traps: Dict[int, set] = defaultdict(set)
    trap_weeks: Dict[str, Dict[Tuple[int, int], float]] = defaultdict(lambda: defaultdict(float))
    with open(TRAPS, newline="") as handle:
        for r in csv.DictReader(handle):
            if r["trap_type"] != "GRAVID":
                continue
            key = (int(r["season_year"]), int(r["week"]))
            count = float(r["number_of_mosquitoes"] or 0.0)
            totals[key] += count
            starts[key] = date.fromisoformat(r["week_start"])
            season_traps[key[0]].add(r["trap"])
            trap_weeks[r["trap"]][key] += count
    per_trap = {key: total / len(season_traps[key[0]]) for key, total in totals.items()}
    by_trap = {}
    for trap, weeks in trap_weeks.items():
        seasons = {y for y, _ in weeks}
        if len(seasons) >= 10:   # long-running traps only; missing weeks in their seasons are zeros
            by_trap[trap] = [weeks.get(key, 0.0) for key in totals if key[0] in seasons]
    return per_trap, starts, by_trap


def modelled() -> Dict[str, Dict[date, float]]:
    """Daily series for the city: learned catch, the hand-built chain, and temperature."""
    days = openmeteo.parse_daily(json.loads(WEATHER.read_text()))
    water = water_balance(days, LAT)
    sim = simulate_all(days, LAT, water=water)
    climate = learned.climate_from_days(days)
    catch = learned.predict_catch(days, LAT, climate, water, sim, first=0)["culex"]
    out: Dict[str, Dict[date, float]] = {"learned model": {}, "hand-built chain": {}, "temperature alone": {}}
    for i, d in enumerate(days):
        if catch[i] is not None:
            out["learned model"][d.day] = catch[i]
        night = 0.5 * (d.tmean_c + days[min(i + 1, len(days) - 1)].tmin_c)
        out["hand-built chain"][d.day] = sim["culex"][i] * activity.thermal_factor(CULEX, night)
        out["temperature alone"][d.day] = d.tmean_c
    return out


def weekly(series: Dict[date, float], start: date, lag_weeks: int) -> float:
    first = start - timedelta(days=7 * lag_weeks)
    values = [series[first + timedelta(days=k)] for k in range(7) if first + timedelta(days=k) in series]
    return float(np.mean(values)) if values else float("nan")


def anomalies(values: Dict[Tuple[int, int], float], log: bool = True) -> Dict[Tuple[int, int], float]:
    """Value (log value for catches) minus its mean for that week of the year in the other years."""
    logs = {k: float(np.log(v + 0.1)) if log else v for k, v in values.items()}
    out = {}
    for (year, week), v in logs.items():
        others = [w for (y, wk), w in logs.items() if wk == week and y != year]
        if len(others) >= 5:
            out[(year, week)] = v - float(np.mean(others))
    return out


def scores(obs: Dict[Tuple[int, int], float], pred: Dict[Tuple[int, int], float],
           log_pred: bool = True) -> Dict[str, float]:
    keys = sorted(k for k in obs if k in pred and np.isfinite(pred[k]))
    years = sorted({y for y, _ in keys})
    within = []
    for year in years:
        ks = [k for k in keys if k[0] == year]
        if len(ks) >= MIN_WEEKS:
            within.append(spearman([obs[k] for k in ks], [pred[k] for k in ks]))
    core = [y for y in years if all((y, w) in obs and (y, w) in pred for w in CORE_WEEKS)]
    season_obs = [np.mean([obs[(y, w)] for w in CORE_WEEKS]) for y in core]
    season_pred = [np.mean([pred[(y, w)] for w in CORE_WEEKS]) for y in core]
    a_obs = anomalies({k: obs[k] for k in keys})
    a_pred = anomalies({k: pred[k] for k in keys}, log_pred)
    shared = sorted(k for k in a_obs if k in a_pred)
    return {"weeks": len(keys), "years": len(within),
            "all_weeks": spearman([obs[k] for k in keys], [pred[k] for k in keys]),
            "within_season_median": float(np.median(within)),
            "within_season_lowest": float(np.min(within)),
            "between_years": spearman(season_obs, season_pred), "years_compared": len(core),
            "beyond_the_calendar": spearman([a_obs[k] for k in shared], [a_pred[k] for k in shared])}


def main() -> None:
    obs, starts, by_trap = observed()
    series = modelled()
    report: Dict = {"weeks": len(obs), "seasons": len({y for y, _ in obs}), "scores": {}}
    print(f"{len(obs)} weeks over {report['seasons']} seasons, gravid traps, Culex per active trap\n")
    print(f"{'':<34}{'within a season':>16}{'between years':>15}{'beyond the calendar':>21}{'all weeks':>11}")
    for lag in (0, 1):
        for name, daily in series.items():
            pred = {k: weekly(daily, starts[k], lag) for k in obs}
            s = scores(obs, pred, log_pred=name != "temperature alone")
            label = name + (", one week earlier" if lag else "")
            report["scores"][label] = s
            print(f"{label:<34}{s['within_season_median']:>+16.2f}{s['between_years']:>+15.2f}"
                  f"{s['beyond_the_calendar']:>+21.2f}{s['all_weeks']:>+11.2f}")
    # How much of the story is the calendar alone: each week scored by the other years' normal.
    logs = {k: np.log(v + 0.1) for k, v in obs.items()}
    normal = {}
    for (year, week) in obs:
        others = [w for (y, wk), w in logs.items() if wk == week and y != year]
        if len(others) >= 5:
            normal[(year, week)] = float(np.mean(others))
    s = scores({k: obs[k] for k in normal}, normal, log_pred=False)
    report["scores"]["calendar alone (other years' normal for the week)"] = s
    print(f"{'calendar alone':<34}{s['within_season_median']:>+16.2f}{'':>15}{'':>21}{s['all_weeks']:>+11.2f}")

    # What weather cannot see: the same weeks, the same city, different street corners.
    means = np.array([np.mean(v) for v in by_trap.values()])
    low, high = np.percentile(means, [10, 90])
    report["between_traps"] = {"long_running_traps": len(means), "weekly_catch_p10": float(low),
                               "weekly_catch_p90": float(high), "ratio": float(high / low)}
    print(f"\n{len(means)} long-running traps: weekly catch {low:.1f} at the 10th percentile trap, "
          f"{high:.1f} at the 90th, a ratio of {high / low:.1f}")

    report["weekly"] = [{"year": y, "week": w, "observed_per_trap": round(obs[(y, w)], 2),
                         "learned_catch": round(weekly(series["learned model"], starts[(y, w)], 0), 3)}
                        for (y, w) in sorted(obs)]
    out = HERE / "results" / "chicago_town_test.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
