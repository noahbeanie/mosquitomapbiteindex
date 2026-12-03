"""Do the time-of-day curves hold at other latitudes, and how much biting is by day?

The diel curves were fitted to hourly catches at 26 N (validation/fit_diel.py). NEON
runs a "night" trap and a "day" trap back to back at each of 47 sites from 18 N to
71 N. For every such pair, the share of the pair's catch taken by the day trap is
compared with the share the model expects, given the hours each trap actually ran.

The model's expectation integrates diel curve x hourly temperature adjustment over
each trap's window, exactly as the index does for guilds with learned abundance.
Temperature through the day is approximated from the daily minimum and maximum; wind
is left out (no hourly weather is used here).

The same data fit one number per guild: the daytime level of its curve. The hourly
trap data cannot do that for the country (they are from two southern cities), and
there are none at all for snowmelt mosquitoes.

NEON's night traps are set hours before sunset and collected after sunrise, so they
hold both twilight peaks: this tests the split between broad daylight and the rest,
not the timing of the dusk peak.

    python validation/neon_diel.py
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import timedelta
from typing import Dict, List, Sequence, Tuple

import numpy as np

from neon_common import HERE, Bout, load_bouts, load_sites, load_weather, spearman

from mosquitomap import activity  # noqa: E402
from mosquitomap.abundance import DailyWeather  # noqa: E402
from mosquitomap.guilds import Guild  # noqa: E402
from mosquitomap.learned import LEARNED_GUILDS  # noqa: E402

STEP_S = 600.0
MIN_TRAPS = 3
MIN_PAIRS = 15
MIN_CATCH = 200.0   # females per trap over all pairs, so a share means something
BANDS = (("south of 32 N", -90.0, 32.0), ("32-40 N", 32.0, 40.0),
         ("40-50 N", 40.0, 50.0), ("north of 50 N", 50.0, 90.0))
CATCH_KEY = {"floodwater": "summer_flood", "snowmelt": "snowmelt", "marsh": "marsh", "culex": "culex_genus"}
DAY_LEVELS = np.round(np.arange(0.0, 0.61, 0.01), 2)


def pairs(bouts: Sequence[Bout]) -> List[Tuple[Bout, Bout]]:
    """(day, night) bouts run back to back at a site."""
    nights = [b for b in bouts if b.period == "night" and b.n_traps >= MIN_TRAPS]
    days = [b for b in bouts if b.period == "day" and b.n_traps >= MIN_TRAPS]
    out, used = [], set()
    for night in nights:
        best = None
        for i, day in enumerate(days):
            gap = abs(day.collected_ts - night.collected_ts) / 3600.0
            if i not in used and gap <= 18.0 and (best is None or gap < best[0]):
                best = (gap, i)
        if best is not None:
            used.add(best[1])
            out.append((days[best[1]], night))
    return out


def temperature_at(ts: float, lon: float, day: DailyWeather) -> float:
    """Sinusoid through the daily minimum and maximum, warmest at 3 PM solar time."""
    solar_hour = ((ts + lon * 240.0) / 3600.0) % 24.0
    return day.tmean_c + 0.5 * (day.tmax_c - day.tmin_c) * math.cos(
        2.0 * math.pi * (solar_hour - 15.0) / 24.0)


def window_integrals(guild: Guild, bout: Bout, lat: float, lon: float,
                     by_day: Dict, use_diel: bool = True) -> Tuple[float, float]:
    """Integrals over a trap's window of (daylight share, everything else in the diel curve),
    each weighted by the hourly temperature adjustment. Expected catch is
    day_level x first + second, so the day level can be fitted without re-integrating."""
    flat = replace(guild.diel, day=0.0)
    start = bout.collected_ts - bout.trap_hours * 3600.0
    light, rest, t = 0.0, 0.0, start + STEP_S / 2.0
    while t < bout.collected_ts:
        solar_hour = ((t + lon * 240.0) / 3600.0) % 24.0
        today = bout.day if bout.period == "day" else (
            bout.day if solar_hour < 12.0 else bout.day - timedelta(days=1))
        day = by_day.get(today, by_day[bout.day])
        evening = day if solar_hour >= 6.0 else by_day.get(today - timedelta(days=1), day)
        following = by_day.get(evening.day + timedelta(days=1), evening)
        night_temp = 0.5 * (evening.tmean_c + following.tmin_c)
        weight = activity.relative_thermal(guild, temperature_at(t, lon, day), night_temp)
        if use_diel:
            daylight = activity.daylight_factor(t, lat, lon)
            light += daylight * weight
            rest += activity.diel_at(flat, t, lat, lon) * weight
        else:
            rest += weight
        t += STEP_S
    return light, rest


def day_share(integrals: np.ndarray, weights: np.ndarray, level: float) -> float:
    """Catch-weighted expected share of a site's pairs taken by the day trap."""
    day = level * integrals[:, 0] + integrals[:, 1]
    night = level * integrals[:, 2] + integrals[:, 3]
    total = day + night
    share = np.where(total > 0, day / np.where(total > 0, total, 1.0), 0.5)
    return float((share * weights).sum() / weights.sum())


def main() -> None:
    bouts = load_bouts()
    report: Dict = {"summary": {}, "per_site": {}}
    for guild in LEARNED_GUILDS:
        key = CATCH_KEY[guild.key]
        sites: List[Dict] = []
        for site in load_sites():
            weather = load_weather(site.key)
            if weather is None:
                continue
            by_day = {d.day: d for d in weather}
            site_pairs = [(d, n) for d, n in pairs(bouts[site.key]) if d.day in by_day and n.day in by_day]
            day_catch = np.array([d.catch[key] * d.trap_hours for d, _ in site_pairs])
            night_catch = np.array([n.catch[key] * n.trap_hours for _, n in site_pairs])
            total = day_catch + night_catch
            if len(site_pairs) < MIN_PAIRS or total.sum() < MIN_CATCH:
                continue
            with_curve = np.array([window_integrals(guild, d, site.lat, site.lon, by_day)
                                   + window_integrals(guild, n, site.lat, site.lon, by_day)
                                   for d, n in site_pairs])
            without = np.array([window_integrals(guild, d, site.lat, site.lon, by_day, False)
                                + window_integrals(guild, n, site.lat, site.lon, by_day, False)
                                for d, n in site_pairs])
            sites.append({"site": site.key, "latitude": site.lat, "integrals": with_curve,
                          "weights": total, "observed": float(day_catch.sum() / total.sum()),
                          "no_curve": day_share(without, total, 0.0)})
        observed = np.array([s["observed"] for s in sites])
        lats = np.array([s["latitude"] for s in sites])
        errors = [float(np.mean((observed - np.array(
            [day_share(s["integrals"], s["weights"], level) for s in sites])) ** 2)) for level in DAY_LEVELS]
        fitted = float(DAY_LEVELS[int(np.argmin(errors))])
        packaged = np.array([day_share(s["integrals"], s["weights"], guild.diel.day) for s in sites])
        refit = np.array([day_share(s["integrals"], s["weights"], fitted) for s in sites])
        no_curve = np.array([s["no_curve"] for s in sites])
        print(f"\n{guild.key}: share of a day+night pair's catch taken by the day trap, {len(sites)} sites")
        print(f"  daytime level in guilds.py {guild.diel.day:.2f}; best fit to these traps {fitted:.2f}")
        print(f"  {'':<16}{'sites':>6}{'observed':>10}{'model':>8}{'no diel curve':>15}")
        summary: Dict = {"sites": len(sites), "day_level_packaged": guild.diel.day, "day_level_fitted": fitted}
        for name, lo, hi in (("all sites", -90.0, 90.0),) + BANDS:
            m = (lats >= lo) & (lats < hi)
            if m.sum() == 0:
                continue
            summary[name] = {"sites": int(m.sum()), "observed": float(observed[m].mean()),
                             "model": float(packaged[m].mean()), "no_diel_curve": float(no_curve[m].mean())}
            print(f"  {name:<16}{int(m.sum()):>6}{observed[m].mean():>10.2f}{packaged[m].mean():>8.2f}"
                  f"{no_curve[m].mean():>15.2f}")
        summary["mean_abs_error"] = {"model": float(np.abs(observed - packaged).mean()),
                                     "refit": float(np.abs(observed - refit).mean()),
                                     "no_diel_curve": float(np.abs(observed - no_curve).mean())}
        summary["rank_correlation_across_sites"] = spearman(observed, packaged)
        e = summary["mean_abs_error"]
        print(f"  mean absolute error {e['model']:.2f} (best-fit level {e['refit']:.2f}, "
              f"no diel curve {e['no_diel_curve']:.2f})")
        report["summary"][guild.key] = summary
        report["per_site"][guild.key] = [
            {"site": s["site"], "latitude": s["latitude"], "observed": s["observed"], "model": float(p)}
            for s, p in zip(sites, packaged)]
    out = HERE / "results" / "neon_diel.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
