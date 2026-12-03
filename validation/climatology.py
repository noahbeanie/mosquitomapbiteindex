"""Run the index hourly for many places and summarise how it behaves.

This is a behaviour check, not a validation against mosquito counts: it shows
whether the index has a sensible season, a sensible daily rhythm and a usable spread
of values. It is also where the scale's anchor is computed: index.B10 is set so that
the median June-August daily peak across the fifteen US cities is 5.0.

    python validation/fetch_weather.py                 # once, to cache weather
    python validation/climatology.py [setting]             # fifteen US cities, 2023-2025
    python validation/climatology.py [setting] --florida   # six Florida cities, 2015-2025
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import compute, openmeteo  # noqa: E402
from mosquitomap.index import CATEGORIES, HourlyWeather, summarize_days  # noqa: E402

from fetch_rivers import load_flow  # noqa: E402
from fetch_weather import NATIONAL, NATIONAL_YEARS, SITES, YEARS, cache_path  # noqa: E402

SUMMER = (6, 7, 8)


def load(site: str, years) -> List[HourlyWeather]:
    hours: List[HourlyWeather] = []
    for year in years:
        path = cache_path(site, year)
        if path.exists():
            hours.extend(openmeteo.parse(json.loads(path.read_text())))
    return hours


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    setting = args[0] if args else "suburban"
    florida = "--florida" in sys.argv
    sites, years = (SITES, YEARS) if florida else (NATIONAL, NATIONAL_YEARS)
    first_reported = date(years[0] + 1, 1, 1)   # the first year is spin-up
    report: Dict[str, Dict] = {}
    pooled_pressure: List[float] = []
    summer_peaks: List[float] = []
    summer_catch: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for site, (lat, lon) in sites.items():
        hours = load(site, years)
        if not hours:
            print(f"{site}: no cached weather, skipped")
            continue
        # The model is run as the command line runs it: with the river beside the city,
        # where fetch_rivers.py --cities found a gauge.
        river = load_flow(f"city {site}") or None
        results = [r for r in compute(hours, lat, lon, setting, river=river) if r.time.date() >= first_reported]
        for r in results:
            if r.time.hour == 20 and r.time.month in SUMMER:
                for key, value in r.catch.items():
                    summer_catch[site][key].append(value)
        days = summarize_days(results)
        by_month = defaultdict(list)
        for d in days:
            by_month[d.day.month].append(d.peak_index)
        by_hour = defaultdict(list)
        for r in results:
            if r.time.month in SUMMER:
                by_hour[r.time.hour].append(r.index)
        peaks = np.array([d.peak_index for d in days])
        edges = [0.0] + [upper for upper, _ in CATEGORIES[:-1]] + [10.01]
        shares = np.histogram(peaks, bins=edges)[0] / len(peaks)
        guild_days = defaultdict(int)
        for d in days:
            guild_days[d.dominant_guild] += 1
        worst = sorted(days, key=lambda d: -d.peak_index)[:5]
        report[site] = {
            "years": f"{first_reported.year}-{days[-1].day.year}",
            "median_summer_catch_per_trap_hour": {k: round(float(np.median(v)), 2)
                                                  for k, v in summer_catch[site].items()},
            "mean_daily_peak_by_month": {m: round(float(np.mean(v)), 2) for m, v in sorted(by_month.items())},
            "summer_mean_by_hour": {h: round(float(np.mean(v)), 2) for h, v in sorted(by_hour.items())},
            "share_of_days_by_peak_category": {
                name: round(float(s), 3) for (_, name), s in zip(CATEGORIES, shares)},
            "share_of_days_by_dominant_guild": {
                k: round(v / len(days), 3) for k, v in sorted(guild_days.items())},
            "worst_days": [{"day": d.day.isoformat(), "peak": round(d.peak_index, 1)} for d in worst],
        }
        pooled_pressure.extend(r.bite_pressure for r in results)
        summer_peaks.extend(d.peak_index for d in days if d.day.month in SUMMER)
        months = report[site]["mean_daily_peak_by_month"]
        print(f"\n{site} ({setting})")
        print("  daily peak by month: " + " ".join(f"{months[m]:4.1f}" for m in range(1, 13)))
        hours_ = report[site]["summer_mean_by_hour"]
        print("  Jun-Aug by hour:     " + " ".join(f"{hours_[h]:3.1f}" for h in range(24)))
        print("  days by peak category:", report[site]["share_of_days_by_peak_category"])
        print("  dominant guild:", report[site]["share_of_days_by_dominant_guild"])
        print("  summer catch per trap-hour:", report[site]["median_summer_catch_per_trap_hour"])
        print("  worst days:", ", ".join(f"{w['day']} ({w['peak']})" for w in report[site]["worst_days"]))
    pressure = np.array(pooled_pressure)
    quantiles = {q: float(np.quantile(pressure, q)) for q in (0.5, 0.9, 0.99, 0.999, 1.0)}
    report["bite_pressure_quantiles_all_sites"] = quantiles
    # The scale is anchored here: index.B10 is chosen so this median is 5.0 for the
    # suburban setting and the national set of cities. If it has drifted, B10 should be
    # multiplied by 2 ** (median - 5).
    report["median_summer_daily_peak_all_sites"] = float(np.median(summer_peaks))
    print(f"\nmedian June-August daily peak, all sites: {np.median(summer_peaks):.2f}")
    out = HERE / "results" / f"climatology_{setting}{'_florida' if florida else ''}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
