"""Fit and cross-validate the time-of-day (diel) activity curves on hourly trap counts.

Data: Wilke et al. 2023 (PLoS Negl Trop Dis 17:e0011074, CC BY 4.0), S1 and S2
Tables. BG-Sentinel 2 traps baited with lure and CO2 were emptied every hour for 96
hours, once a month, May-November 2019, at four sites in Miami-Dade County, FL and
four in Brownsville, TX: 25,450 female mosquitoes in all.

Method: for each guild, predict the share of the catch falling in each clock hour as
the model's hourly activity (diel curve x temperature x wind x rain x moon), driven by that city's 2019 ERA5 weather. The diel-curve parameters are fitted
by maximum multinomial likelihood.

  * Cross-validation: fit on one city, score on the other, both ways.
  * Packaged curve: fit on both cities together. These are the values in guilds.py.

Caveats: the paper does not give the sampling dates within each month, so every day
from May 1 to November 30 is weighted equally; a trap is not a person; and the two
cities sit at similar latitudes and similar offsets within their time zones, so
this does not test the curves far from Florida's latitude.

    python validation/fetch_weather.py   # once, to cache weather
    python validation/fit_diel.py
"""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import activity, astro, openmeteo  # noqa: E402
from mosquitomap.abundance import simulate_all  # noqa: E402
from mosquitomap.index import daily_weather  # noqa: E402
from mosquitomap.guilds import GUILDS, SETTINGS, DielPattern, Guild  # noqa: E402
from mosquitomap.learned import LEARNED_GUILDS  # noqa: E402

LEARNED = {g.key for g in LEARNED_GUILDS}

SITES = {
    "miami-dade": (25.77, -80.19, "America/New_York", "miami_2019.json"),
    "brownsville": (25.90, -97.50, "America/Chicago", "brownsville_2019.json"),
}
SHELTER = SETTINGS["suburban"].shelter
FIRST, LAST = date(2019, 5, 1), date(2019, 11, 30)
SUBSTEPS = 4

GUILD_SPECIES = {
    "container": ("Aedes aegypti", "Aedes albopictus"),
    "floodwater": ("Aedes taeniorhynchus", "Aedes vexans", "Aedes infirmatus",
                   "Aedes sollicitans", "Aedes tortilis", "Aedes thelcter",
                   "Psorophora cyanescens", "Psorophora columbiae", "Psorophora ciliata"),
    "culex": ("Culex quinquefasciatus", "Culex nigripalpus", "Culex coronator",
              "Culex erraticus", "Culex biscaynensis", "Anopheles atropos",
              "Anopheles crucians", "Anopheles quadrimaculatus",
              "Anopheles pseudopunctipennis"),
}


def load_counts() -> Dict[Tuple[str, str], np.ndarray]:
    """Counts by (site, guild) for clock-hour labels 0..23.

    A label is the hour the bag was collected, so label h holds the catch from
    h-1 to h. (The companion paper, Mutebi et al. 2022, Sci Rep 12:5315, puts the
    Aedes aegypti evening peak at 19:00-20:00; the table's peak is the 8 PM column.)
    """
    out: Dict[Tuple[str, str], np.ndarray] = {}
    with open(HERE / "data" / "wilke2023_hourly_counts.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            for guild, species in GUILD_SPECIES.items():
                if row["species"] in species:
                    counts = np.array([int(row[f"h{h:02d}"]) for h in range(24)], float)
                    key = (row["site"], guild)
                    out[key] = out.get(key, 0) + counts
    return out


class SiteGeometry:
    """Sun-relative timing and weather multipliers for every sampled hour at a site."""

    def __init__(self, site: str, weighting: str):
        lat, lon, tz_name, cache = SITES[site]
        tz = ZoneInfo(tz_name)
        payload = json.loads((HERE / "cache" / cache).read_text())
        records = openmeteo.parse(payload)
        weather = {h.time.timestamp(): h for h in records}
        # Night temperature per day, as the index uses for guilds with learned abundance.
        daily = daily_weather(records)
        day_index = {d.day: i for i, d in enumerate(daily)}
        night_temp = [0.5 * (d.tmean_c + daily[min(k + 1, len(daily) - 1)].tmin_c)
                      for k, d in enumerate(daily)]
        n_days = (LAST - FIRST).days + 1
        # How much each sampled day counts toward the pooled catch.
        self.day_weight: Dict[str, np.ndarray] = {g.key: np.ones(n_days) for g in GUILDS}
        if weighting == "abundance":
            days = daily_weather(records)
            sim = simulate_all(days, lat)
            first = next(i for i, d in enumerate(days) if d.day == FIRST)
            for g in GUILDS:
                self.day_weight[g.key] = np.array(sim[g.key][first:first + n_days])
        shape = (n_days, 24, SUBSTEPS)
        self.daylight = np.zeros(shape)
        self.from_sunset = np.zeros(shape)
        self.from_sunrise = np.zeros(shape)
        self.weather: Dict[str, np.ndarray] = {g.key: np.zeros((n_days, 24)) for g in GUILDS}
        for d in range(n_days):
            midnight = datetime.combine(FIRST + timedelta(days=d), datetime.min.time(), tz)
            for label in range(24):
                start = (midnight + timedelta(hours=label - 1)).timestamp()
                w = weather[start]
                shared = activity.wind_factor(w.wind_ms, SHELTER) * activity.rain_factor(w.precip_mm)
                i = day_index[w.time.date()]
                night = i - 1 if w.time.hour < 6 and i > 0 else i
                for g in GUILDS:
                    # Guilds with learned abundance take temperature relative to the night.
                    thermal = (activity.relative_thermal(g, w.temp_c, night_temp[night])
                               if g.key in LEARNED else activity.thermal_factor(g, w.temp_c))
                    self.weather[g.key][d, label] = (
                        shared * thermal * activity.moon_factor(g, start, lat, lon, w.cloud_pct))
                for s in range(SUBSTEPS):
                    ts = start + (s + 0.5) * 3600.0 / SUBSTEPS
                    elev = astro.solar_elevation(ts, lat, lon)
                    self.daylight[d, label, s] = min(1.0, max(0.0, (elev + 6.0) / 12.0))
                    self.from_sunset[d, label, s] = activity._hours_from_nearest(ts, lat, lon, 1)
                    self.from_sunrise[d, label, s] = activity._hours_from_nearest(ts, lat, lon, 0)

    def level(self, theta: Sequence[float]) -> np.ndarray:
        day, night, dusk_h, dusk_c, dusk_s, dawn_h, dawn_c, dawn_s = theta
        return (self.daylight * day + (1.0 - self.daylight) * night
                + dusk_h * np.exp(-0.5 * ((self.from_sunset - dusk_c) / dusk_s) ** 2)
                + dawn_h * np.exp(-0.5 * ((self.from_sunrise - dawn_c) / dawn_s) ** 2))

    def peak_level(self, theta: Sequence[float]) -> float:
        """Highest value the diel curve reaches on a typical sampled day."""
        return float(np.median(self.level(theta).reshape(self.daylight.shape[0], -1).max(axis=1)))

    def predicted_share(self, guild_key: str, theta: Sequence[float]) -> np.ndarray:
        level = self.level(theta)
        hourly = level.mean(axis=2) * self.weather[guild_key] * self.day_weight[guild_key][:, None]
        total = hourly.sum(axis=0)
        return total / total.sum()


def theta_of(p: DielPattern) -> List[float]:
    return [p.day, p.night, *p.dusk, *p.dawn]


def pattern_of(theta: Sequence[float], geometry: "SiteGeometry") -> DielPattern:
    """Rescale so the curve's highest point over the sampled season is 1, and round."""
    day, night, dusk_h, dusk_c, dusk_s, dawn_h, dawn_c, dawn_s = theta
    top = geometry.peak_level(theta)
    r = lambda x: round(float(x), 2)  # noqa: E731
    if dawn_h / top < 0.03:  # no detectable dawn peak: drop it rather than report noise
        dawn_h, dawn_c, dawn_s = 0.0, 0.0, 1.0
    return DielPattern(day=r(day / top), night=r(night / top),
                       dusk=(r(dusk_h / top), r(dusk_c), r(dusk_s)),
                       dawn=(r(dawn_h / top), r(dawn_c), r(dawn_s)))


# Neutral starting points for the search; the best of the resulting fits is kept.
STARTS = (
    [0.2, 0.2, 1.0, 0.0, 1.0, 0.5, 0.0, 1.0],
    [0.1, 0.4, 1.0, 1.0, 0.8, 0.3, -1.0, 0.8],
    [0.3, 0.05, 1.0, -1.0, 1.2, 0.6, 1.5, 1.2],
)
LOWER = np.array([0.0, 0.0, 1.0, -3.0, 0.4, 0.0, -3.0, 0.4])  # hourly data cannot resolve sigma < 0.4 h
UPPER = np.array([3.0, 3.0, 1.0, 4.0, 3.0, 3.0, 5.0, 3.0])  # dusk height fixed at 1 (scale)


def neg_log_likelihood(share: np.ndarray, counts: np.ndarray) -> float:
    return float(-(counts * np.log(np.maximum(share, 1e-12))).sum())


def fit(training: Sequence[Tuple[SiteGeometry, np.ndarray]], guild_key: str) -> np.ndarray:
    """Maximum-likelihood diel parameters: best of several coordinate pattern searches."""

    def loss(theta: np.ndarray) -> float:
        return sum(neg_log_likelihood(g.predicted_share(guild_key, theta), c) for g, c in training)

    return min((_search(loss, start) for start in STARTS), key=loss)


def _search(loss, start: Sequence[float]) -> np.ndarray:
    theta = np.clip(np.array(start, float), LOWER, UPPER)
    best = loss(theta)
    step = np.array([0.2, 0.2, 0.0, 0.5, 0.4, 0.2, 0.5, 0.4])
    while step.max() > 1e-3:
        improved = False
        for i in range(len(theta)):
            if step[i] == 0.0:
                continue
            for sign in (1.0, -1.0):
                trial = theta.copy()
                trial[i] = np.clip(trial[i] + sign * step[i], LOWER[i], UPPER[i])
                value = loss(trial)
                if value < best - 1e-9:
                    theta, best, improved = trial, value, True
        if not improved:
            step *= 0.5
    return theta


def score(share: np.ndarray, counts: np.ndarray) -> Dict[str, float]:
    observed = counts / counts.sum()
    flat = 1.0 / len(counts)
    return {
        "n": int(counts.sum()),
        "pearson_r": float(np.corrcoef(share, observed)[0, 1]),
        # Share of the catch the prediction puts in the right hour (1 = perfect).
        "overlap": float(1.0 - 0.5 * np.abs(share - observed).sum()),
        "overlap_if_no_diel_pattern": float(1.0 - 0.5 * np.abs(flat - observed).sum()),
        "observed_peak_label": int(observed.argmax()),
        "predicted_peak_label": int(share.argmax()),
    }


def as_dict(p: DielPattern) -> Dict:
    return {"day": p.day, "night": p.night, "dusk": list(p.dusk), "dawn": list(p.dawn)}


def main() -> None:
    # "equal" weights every day May-November alike; "abundance" weights days by the
    # model's own adult abundance, as a sensitivity check on the unknown sampling dates.
    weighting = sys.argv[1] if len(sys.argv) > 1 else "equal"
    counts = load_counts()
    geometry = {site: SiteGeometry(site, weighting) for site in SITES}
    sites = list(SITES)
    report: Dict[str, Dict] = {}
    for guild in GUILDS:
        entry: Dict = {"cross_validation": {}, "packaged_curve": {}}
        print(f"\n{guild.label}")
        for train, test in ((sites[0], sites[1]), (sites[1], sites[0])):
            theta = fit([(geometry[train], counts[(train, guild.key)])], guild.key)
            pattern = pattern_of(theta, geometry[train])
            s = score(geometry[test].predicted_share(guild.key, theta_of(pattern)),
                      counts[(test, guild.key)])
            entry["cross_validation"][f"fit_{train}_test_{test}"] = {
                "pattern": as_dict(pattern), **s}
            print(f"  fit {train:<11} -> test {test:<11} n={s['n']:<5} r={s['pearson_r']:+.2f} "
                  f"overlap={s['overlap']:.2f} (flat: {s['overlap_if_no_diel_pattern']:.2f}) "
                  f"peak obs/pred={s['observed_peak_label']:02d}/{s['predicted_peak_label']:02d}")
        joint = pattern_of(fit([(geometry[x], counts[(x, guild.key)]) for x in sites], guild.key),
                           geometry[sites[0]])
        entry["packaged_curve"]["joint_fit_pattern"] = as_dict(joint)
        entry["packaged_curve"]["in_guilds_py"] = as_dict(guild.diel)
        print(f"  joint fit:    {joint}\n  in guilds.py: {guild.diel}")
        for site in sites:
            obs = counts[(site, guild.key)]
            share = geometry[site].predicted_share(guild.key, theta_of(guild.diel))
            s = score(share, obs)
            entry["packaged_curve"][site] = {
                **s,
                "observed_share": [round(float(x), 4) for x in obs / obs.sum()],
                "predicted_share": [round(float(x), 4) for x in share],
            }
            print(f"  guilds.py curve on {site:<11} (in-sample) r={s['pearson_r']:+.2f} "
                  f"overlap={s['overlap']:.2f}")
        report[guild.key] = entry
    out = HERE / "results" / ("diel_fit.json" if weighting == "equal" else f"diel_fit_{weighting}.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
