"""How well does the model track real trap catches across the United States?

Compares modelled adult abundance with NEON CO2-trap catches at 47 sites from Puerto
Rico to Alaska, 2014-2024 (validation/neon_prepare.py). Nothing is fitted here: the
model is run exactly as packaged, so this is a test of transfer, not of fit.

For every site and guild, the night catch per trap-hour on each collection date is
rank-correlated with:

  model        modelled abundance x the guild's temperature response at night
  temperature  the night temperature response alone (the "it's warm" baseline)
  rain 28 d    rain over the previous four weeks alone
  abundance | temperature
               modelled abundance after removing what night temperature explains
               of both. This isolates the rain -> standing water -> adults chain.

    python validation/fetch_neon_weather.py
    python validation/neon_transfer.py
"""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Dict, List, Optional, Sequence

import numpy as np

from neon_common import (HERE, TRAP_GUILDS, Bout, load_bouts, load_sites, load_weather,
                         partial_spearman, spearman)

from mosquitomap import activity  # noqa: E402
from mosquitomap.abundance import DEFAULT_HYDROLOGY, DailyWeather, Hydrology, simulate_all  # noqa: E402
from mosquitomap.guilds import GUILDS, Guild  # noqa: E402

MIN_BOUTS = 25
MIN_NONZERO = 8
MIN_TRAPS = 3
BANDS = (("south of 32 N", -90.0, 32.0), ("32-40 N", 32.0, 40.0),
         ("40-50 N", 40.0, 50.0), ("north of 50 N", 50.0, 90.0))


def night_rows(bouts: Sequence[Bout], days: Sequence[DailyWeather]):
    """(index into days, bout) for night collections that fall inside the weather record."""
    position = {d.day: i for i, d in enumerate(days)}
    return [(position[b.day], b) for b in bouts
            if b.period == "night" and b.n_traps >= MIN_TRAPS and position.get(b.day, 0) >= 60]


def night_temperature(days: Sequence[DailyWeather], i: int) -> float:
    """A night trap collected at dawn of day i ran from the previous evening."""
    return 0.5 * (days[i - 1].tmean_c + days[i].tmin_c)


def site_scores(days: Sequence[DailyWeather], bouts: Sequence[Bout], lat: float,
                hydrology: Hydrology = DEFAULT_HYDROLOGY, guilds: Sequence[Guild] = GUILDS,
                shift_days: int = 0) -> Dict[str, Dict[str, float]]:
    sim = simulate_all(days, lat, hydrology, guilds)
    rows = night_rows(bouts, days)
    rain = np.array([d.precip_mm for d in days])
    by_key = {g.key: g for g in guilds}
    out: Dict[str, Dict[str, float]] = {}
    for key in TRAP_GUILDS:
        observed = np.array([b.catch[key] for _, b in rows])
        if len(rows) < MIN_BOUTS or (observed > 0).sum() < MIN_NONZERO:
            continue
        guild = by_key[key]
        temps = np.array([night_temperature(days, i) for i, _ in rows])
        thermal = np.array([activity.thermal_factor(guild, t) for t in temps])
        abundance = np.array([sim[key][max(0, min(len(days) - 1, i - shift_days))] for i, _ in rows])
        rain28 = np.array([rain[i - 28:i].sum() for i, _ in rows])
        warm = thermal > 0.25  # the active season: is the model better than a calendar?
        out[key] = {
            "n": len(rows),
            "model": spearman(observed, abundance * thermal),
            "temperature": spearman(observed, thermal),
            "rain_28d": spearman(observed, rain28),
            "abundance_given_temperature": partial_spearman(observed, abundance, temps),
            "rain_28d_given_temperature": partial_spearman(observed, rain28, temps),
            "model_in_season": (spearman(observed[warm], (abundance * thermal)[warm])
                                if warm.sum() >= MIN_BOUTS else float("nan")),
            "temperature_in_season": (spearman(observed[warm], thermal[warm])
                                      if warm.sum() >= MIN_BOUTS else float("nan")),
            "mean_catch": float(observed.mean()),
        }
    return out


def median(values: Sequence[float]) -> float:
    values = [v for v in values if np.isfinite(v)]
    return float(np.median(values)) if values else float("nan")


def summarise(per_site: Dict[str, Dict], lats: Dict[str, float], metric: str, guild: str,
              lo: float = -90.0, hi: float = 90.0) -> Dict[str, float]:
    values = [s[guild][metric] for k, s in per_site.items()
              if guild in s and lo <= lats[k] < hi and np.isfinite(s[guild][metric])]
    return {"sites": len(values), "median": median(values),
            "share_positive": float(np.mean([v > 0 for v in values])) if values else float("nan")}


def run(hydrology: Hydrology = DEFAULT_HYDROLOGY, guilds: Sequence[Guild] = GUILDS,
        with_snow: bool = True, shift_days: int = 0,
        only: Optional[Sequence[str]] = None) -> Dict[str, Dict]:
    bouts = load_bouts()
    per_site: Dict[str, Dict] = {}
    for site in load_sites():
        if only is not None and site.key not in only:
            continue
        days = load_weather(site.key, with_snow)
        if days is None:
            continue
        per_site[site.key] = site_scores(days, bouts[site.key], site.lat, hydrology, guilds, shift_days)
    return per_site


def main() -> None:
    lats = {s.key: s.lat for s in load_sites()}
    per_site = run()
    metrics = ("model", "temperature", "rain_28d", "abundance_given_temperature",
               "rain_28d_given_temperature", "model_in_season", "temperature_in_season")
    report: Dict = {"per_site": per_site, "summary": {}, "no_snowpack": {}, "timing": {}}
    print(f"{len(per_site)} sites with weather\n")
    short = ("model", "temp", "rain28", "abund|temp", "rain28|temp", "model, warm", "temp, warm")
    for guild in TRAP_GUILDS:
        print(f"{guild}: median rank correlation with night catch")
        report["summary"][guild] = {}
        print(f"  {'':<14}{'sites':>6}" + "".join(f"{h:>13}" for h in short) + f"{'abund|temp > 0':>17}")
        for name, lo, hi in (("all sites", -90.0, 90.0),) + BANDS:
            cells = {m: summarise(per_site, lats, m, guild, lo, hi) for m in metrics}
            report["summary"][guild][name] = cells
            print(f"  {name:<14}{cells['model']['sites']:>6}"
                  + "".join(f"{cells[m]['median']:>+13.2f}" for m in metrics)
                  + f"{cells['abundance_given_temperature']['share_positive']:>16.0%}")
        print()

    no_snow = run(with_snow=False)
    for guild in TRAP_GUILDS:
        for name, lo, hi in (("all sites", -90.0, 90.0),) + BANDS[2:]:
            a = summarise(per_site, lats, "abundance_given_temperature", guild, lo, hi)["median"]
            b = summarise(no_snow, lats, "abundance_given_temperature", guild, lo, hi)["median"]
            report["no_snowpack"].setdefault(guild, {})[name] = {"with": a, "without": b}
            print(f"snowpack effect, {guild}, {name}: abundance|temperature {b:+.2f} -> {a:+.2f}")

    print("\ntiming: median model correlation if modelled abundance is shifted later by k days")
    for guild in TRAP_GUILDS:
        row = {}
        for k in (-14, -7, 0, 7, 14, 21):
            row[k] = summarise(run(shift_days=k), lats, "abundance_given_temperature", guild)["median"]
        report["timing"][guild] = row
        print(f"  {guild:<11}" + "  ".join(f"k={k:+d}: {v:+.2f}" for k, v in row.items()))

    out = HERE / "results" / "neon_transfer.json"
    out.write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
