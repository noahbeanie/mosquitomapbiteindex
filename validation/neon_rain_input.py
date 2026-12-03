"""Would better rainfall data make the model better?

The model is normally driven by reanalysis rain, a grid-cell average that smooths
out local downpours. Each NEON site also has its own rain gauge a few hundred
metres from the mosquito traps (validation/fetch_neon_sensors.py). This script runs
the packaged model twice per site, once with reanalysis rain and once with the
gauge's daily totals substituted wherever the gauge has a complete, snow-free day,
and scores both against the same night catches.

Only trap nights whose previous 60 days are at least 80 % covered by the gauge are
scored, so the two runs differ where it matters. A weighing gauge is used where a
site has one, otherwise the tipping bucket.

    python validation/fetch_neon_weather.py
    python validation/fetch_neon_sensors.py      # needs a NEON API token
    python validation/neon_rain_input.py
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Sequence

import numpy as np

from neon_common import (CACHE, HERE, TRAP_GUILDS, load_bouts, load_sensors, load_sites,
                         load_weather, spearman)
from neon_transfer import site_scores

from mosquitomap.abundance import DailyWeather  # noqa: E402

MIN_HOURS_PER_DAY = 22
LOOKBACK_DAYS = 60
MIN_GAUGE_SHARE = 0.8
METRICS = ("model", "abundance_given_temperature", "model_in_season")


def gauge_daily(site: str, sensors: Dict) -> Dict:
    """Local-day rain totals from the site's gauge, for days with near-complete records."""
    offset_h = json.loads((CACHE / f"neon_daily_{site}.json").read_text())["utc_offset_seconds"] / 3600.0
    hours = sensors["rain_weighing"] if len(sensors["rain_weighing"]) > 24 * 365 else sensors["rain_tipping"]
    totals: Dict = {}
    for hour, mm in hours.items():
        day = (datetime.fromtimestamp(hour * 3600, timezone.utc) + timedelta(hours=offset_h)).date()
        entry = totals.setdefault(day, [0.0, 0])
        entry[0] += mm
        entry[1] += 1
    return {day: total for day, (total, n) in totals.items() if n >= MIN_HOURS_PER_DAY}


def main() -> None:
    bouts = load_bouts()
    rows: Dict[str, List[Dict[str, float]]] = {g: [] for g in TRAP_GUILDS}
    inputs: List[Dict[str, float]] = []
    per_site: Dict[str, Dict] = {}
    for site in load_sites():
        days, sensors = load_weather(site.key), load_sensors(site.key)
        if days is None or sensors is None:
            continue
        gauge = gauge_daily(site.key, sensors)
        usable = [d.day in gauge and d.snow_mm == 0.0 for d in days]
        with_gauge = [replace(d, precip_mm=gauge[d.day]) if ok else d for d, ok in zip(days, usable)]
        position = {d.day: i for i, d in enumerate(days)}
        covered = np.cumsum([0] + [1 if ok else 0 for ok in usable])
        keep = []
        for b in bouts[site.key]:
            i = position.get(b.day)
            if i is not None and i >= LOOKBACK_DAYS and \
                    (covered[i] - covered[i - LOOKBACK_DAYS]) >= MIN_GAUGE_SHARE * LOOKBACK_DAYS:
                keep.append(b)
        era = site_scores(days, keep, site.lat)
        own = site_scores(with_gauge, keep, site.lat)
        if not era:
            continue
        per_site[site.key] = {"reanalysis": era, "gauge": own}
        for g in TRAP_GUILDS:
            if g in era and g in own:
                rows[g].append({m + "_reanalysis": era[g][m] for m in METRICS}
                               | {m + "_gauge": own[g][m] for m in METRICS})
        # How different are the two rain series on days the gauge is valid?
        a = np.array([d.precip_mm for d, ok in zip(days, usable) if ok])
        b = np.array([gauge[d.day] for d, ok in zip(days, usable) if ok])
        if len(a) > 365:
            years = len(a) / 365.25
            inputs.append({
                "rank_correlation": spearman(a, b), "total_ratio": float(b.sum() / max(a.sum(), 1e-9)),
                "reanalysis_days_over_25mm_per_year": float((a >= 25).sum() / years),
                "gauge_days_over_25mm_per_year": float((b >= 25).sum() / years),
                "reanalysis_days_over_50mm_per_year": float((a >= 50).sum() / years),
                "gauge_days_over_50mm_per_year": float((b >= 50).sum() / years),
                "reanalysis_wettest_day": float(a.max()), "gauge_wettest_day": float(b.max()),
            })

    report: Dict = {"per_site": per_site, "summary": {}, "inputs": {}}
    print(f"how the two rain inputs differ, median over {len(inputs)} sites:")
    for key in inputs[0]:
        value = float(np.median([x[key] for x in inputs]))
        report["inputs"][key] = value
        print(f"  {key:<40}{value:8.2f}")
    print("\nmedian rank correlation with night catch, same trap nights, two rain inputs")
    print(f"  {'':<34}{'sites':>6}{'reanalysis':>12}{'gauge':>8}{'gauge better at':>18}")
    for g in TRAP_GUILDS:
        report["summary"][g] = {"sites": len(rows[g])}
        for m in METRICS:
            a = np.array([r[m + "_reanalysis"] for r in rows[g]])
            b = np.array([r[m + "_gauge"] for r in rows[g]])
            ok = np.isfinite(a) & np.isfinite(b)
            share = float(np.mean(b[ok] > a[ok]))
            report["summary"][g][m] = {"reanalysis": float(np.median(a[ok])), "gauge": float(np.median(b[ok])),
                                       "gauge_better_share": share, "sites": int(ok.sum())}
            print(f"  {g + ': ' + m:<34}{int(ok.sum()):>6}{np.median(a[ok]):>+12.2f}{np.median(b[ok]):>+8.2f}{share:>17.0%}")
    out = HERE / "results" / "neon_rain_input.json"
    out.write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
