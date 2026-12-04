"""Command-line interface: ``python -m mosquitomap --city tampa``."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timedelta
from typing import List, Optional, Sequence
from zoneinfo import ZoneInfo

from . import openmeteo, ranges, usgs
from .guilds import ALL_GUILDS, SETTINGS
from .index import (RECOMMENDED_SPINUP_DAYS, HourlyWeather, HourResult, compute,
                    summarize_days)

CITIES = {
    "anchorage": (61.22, -149.90), "atlanta": (33.75, -84.39), "boston": (42.36, -71.06),
    "charlotte": (35.23, -80.84), "chicago": (41.88, -87.63), "dallas": (32.78, -96.80),
    "denver": (39.74, -104.99), "detroit": (42.33, -83.05), "fairbanks": (64.84, -147.72),
    "honolulu": (21.31, -157.86), "houston": (29.76, -95.37), "jacksonville": (30.33, -81.66),
    "kansas-city": (39.10, -94.58), "las-vegas": (36.17, -115.14), "los-angeles": (34.05, -118.24),
    "memphis": (35.15, -90.05), "miami": (25.77, -80.19), "minneapolis": (44.98, -93.27),
    "nashville": (36.16, -86.78), "new-orleans": (29.95, -90.07), "new-york": (40.71, -74.01),
    "orlando": (28.54, -81.38), "philadelphia": (39.95, -75.17), "phoenix": (33.45, -112.07),
    "portland": (45.52, -122.68), "salt-lake-city": (40.76, -111.89), "san-antonio": (29.42, -98.49),
    "san-francisco": (37.77, -122.42), "seattle": (47.61, -122.33), "st-louis": (38.63, -90.20),
    "tampa": (27.95, -82.46), "washington": (38.91, -77.04),
}
GUILD_NAMES = {g.key: g.label for g in ALL_GUILDS}
_BARS = " ▁▂▃▄▅▆▇█"


def read_csv(path: str, tz_name: str) -> List[HourlyWeather]:
    """Read weather from CSV with columns time,temp_c,rh_pct,wind_ms,precip_mm[,cloud_pct,et0_mm].

    ``time`` is ISO 8601 for the start of each hour; naive times are taken as ``tz_name``.
    """
    tz = ZoneInfo(tz_name)
    out: List[HourlyWeather] = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            when = datetime.fromisoformat(row["time"])
            when = when.replace(tzinfo=tz) if when.tzinfo is None else when.astimezone(tz)

            def optional(name: str) -> Optional[float]:
                value = (row.get(name) or "").strip()
                return float(value) if value else None

            out.append(HourlyWeather(when, float(row["temp_c"]), float(row["rh_pct"]),
                                     float(row["wind_ms"]), float(row["precip_mm"]),
                                     optional("cloud_pct"), optional("et0_mm")))
    return out


def _hour_label(when: datetime) -> str:
    return when.strftime("%I %p").lstrip("0")


def _bar(index: float) -> str:
    return _BARS[min(8, max(0, round(index / 10.0 * 8)))]


def _why(result: HourResult) -> str:
    top = max(result.contributions, key=result.contributions.get)  # type: ignore[arg-type]
    notes = [GUILD_NAMES[top].lower()]
    for name, value in result.factors.items():
        if value < 0.6:
            notes.append(f"{name} cuts biting {round((1 - value) * 100)}%")
    return "; ".join(notes)


def render_text(results: Sequence[HourResult], title: str, hourly_days: int) -> str:
    lines = [title, ""]
    days = summarize_days(results)
    local = any(day.usual is not None for day in days)
    lines.append(f"{'Day':<11} {'Peak':<14} {'At':<6} {'9a-5p':>5} {'6-10p':>5}  "
                 f"{'Best evening hour':<18} " + (f"{'Worse than':<14} " if local else "")
                 + "Hour by hour, midnight to 11 PM")
    for day in days:
        recs = [r for r in results if r.time.date() == day.day]
        spark = "".join(_bar(r.index) for r in recs)
        best = "-"
        if day.best_evening_hour is not None:
            score = next(r.index for r in recs if r.time == day.best_evening_hour)
            best = f"{_hour_label(day.best_evening_hour)} ({score:.1f})"
        lines.append(
            f"{day.day.strftime('%a %b %d'):<11} "
            f"{day.peak_index:>4.1f} {day.category:<9} {_hour_label(day.peak_time):<6} "
            f"{day.daytime_mean:>5.1f} {day.evening_mean:>5.1f}  {best:<18} "
            + (f"{(f'{round(day.usual * 100)}% of nights' if day.usual is not None else '-'):<14} " if local else "")
            + spark
        )
    lines.append("")
    lines.append("Scale: 0-2 minimal, 2-4 low, 4-6 moderate, 6-8 high, 8-10 severe. "
                 "Each point is roughly a doubling of bites.")
    if local:
        lines.append("Worse than: the share of past nights at this same place with fewer biting mosquitoes "
                     "about. Better tested than the 0-10 level.")
    for day in days[:hourly_days]:
        lines.append("")
        lines.append(f"{day.day.strftime('%A %B %d')} - hour by hour")
        for r in results:
            if r.time.date() != day.day:
                continue
            lines.append(f"  {_hour_label(r.time):>5}  {r.index:>4.1f} {_bar(r.index)} "
                         f"{r.category:<9} {_why(r)}")
    return "\n".join(lines)


def render_json(results: Sequence[HourResult]) -> str:
    return json.dumps([
        {
            "time": r.time.isoformat(), "index": round(r.index, 2), "category": r.category,
            "index_lo": round(r.index_lo, 2) if r.index_lo is not None else None,
            "index_hi": round(r.index_hi, 2) if r.index_hi is not None else None,
            "bite_pressure": r.bite_pressure,
            "contributions": r.contributions, "abundance": r.abundance, "factors": r.factors,
            "catch_per_trap_hour": r.catch,
            "worse_than_share_of_past_nights_here": r.usual,
        }
        for r in results
    ], indent=1)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mosquitomap",
        description="Hourly mosquito biting-pressure index (0-10) from weather.")
    where = parser.add_argument_group("location")
    where.add_argument("--city", choices=sorted(CITIES), help="a built-in US city")
    where.add_argument("--lat", type=float)
    where.add_argument("--lon", type=float)
    parser.add_argument("--setting", choices=sorted(SETTINGS), default="suburban",
                        help="local context (default: suburban)")
    parser.add_argument("--days", type=int, default=7, help="forecast days to show (max 16)")
    parser.add_argument("--hourly", type=int, default=1, metavar="N",
                        help="print the hour-by-hour table for the first N days (default 1)")
    parser.add_argument("--csv", help="read weather from a CSV file instead of Open-Meteo")
    parser.add_argument("--tz", default="America/New_York",
                        help="time zone for naive times in --csv (default America/New_York)")
    parser.add_argument("--from", dest="start",
                        help="first local date to report, YYYY-MM-DD (default: today, or all of --csv)")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    parser.add_argument("--no-history", action="store_true",
                        help="skip the multi-year history request and use the simpler mechanistic model")
    parser.add_argument("--no-river", action="store_true",
                        help="do not look for a US stream gauge near the place")
    args = parser.parse_args(argv)

    if args.city:
        lat, lon = CITIES[args.city]
        place = args.city.replace("-", " ").title()
    elif args.lat is not None and args.lon is not None:
        lat, lon = args.lat, args.lon
        place = f"{lat:.2f}, {lon:.2f}"
    else:
        parser.error("give --city, or both --lat and --lon")

    if args.csv:
        hours = read_csv(args.csv, args.tz)
    else:
        hours = openmeteo.fetch_forecast(lat, lon, forecast_days=min(16, max(1, args.days)))
    if not hours:
        print("No weather data.", file=sys.stderr)
        return 1
    tz = hours[0].time.tzinfo
    if args.start:
        start = datetime.fromisoformat(args.start).replace(tzinfo=tz)
    elif args.csv:
        start = None
    else:
        start = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)

    history = None
    if not args.csv and not args.no_history:
        try:
            history = openmeteo.fetch_daily_history(lat, lon)
        except Exception as err:  # the forecast still works without it, less accurately
            print(f"Warning: could not fetch multi-year weather history ({err}). "
                  "Falling back to the simpler mechanistic model.", file=sys.stderr)

    river = None
    if history is not None and not args.no_river:
        try:   # United States only; anywhere else, or with no gauge near, the index runs without it
            record = usgs.fetch_recent(lat, lon)
            river = record["flow"] if record else None
        except Exception as err:
            print(f"Note: no river record ({err}); flood mosquitoes are scored from weather alone.", file=sys.stderr)

    first_reported = start or hours[0].time
    spinup = (first_reported - hours[0].time) / timedelta(days=1)
    if history is None and spinup < RECOMMENDED_SPINUP_DAYS:
        print(f"Warning: only {spinup:.0f} days of weather before the first reported day; "
              f"the population model wants about {RECOMMENDED_SPINUP_DAYS}. "
              "Early values will read low.", file=sys.stderr)

    results = compute(hours, lat, lon, args.setting, start=start, history=history, local=history is not None,
                      river=river)
    if not results:
        print("No hours to report in that range.", file=sys.stderr)
        return 1
    if args.json:
        print(render_json(results))
    else:
        title = f"MosquitoMap.US - {place} ({SETTINGS[args.setting].description.lower()})"
        print(render_text(results, title, max(0, args.hourly)))
        print("\n" + ranges.describe(lat, lon))
        if not results[-1].catch:
            print("\nAbundance from the simpler mechanistic model (no multi-year history): "
                  "compare times at this place, not this place with others.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
