"""Do trap catches respond to wind, humidity and rain the way the model assumes?

Each NEON trap has a known start and end time, and each site has a tower with a wind
sensor near the ground (0.1-0.6 m), a humidity and temperature sensor, and rain
gauges (validation/fetch_neon_sensors.py). For every trap this script averages the
measured conditions over the hours it was open, separately for night and day traps,
and asks three things.

1. Direction. Given the model's prediction from abundance and temperature, is catch
   lower in more wind and in drier air? Partial rank correlation per site.

2. Size. Catch is expressed as doublings above or below what the model predicts for
   that site, and regressed on wind, dryness of the air and rain, pooled over sites.
   Wind is taken two ways: measured near the ground, and the 10 m reanalysis wind
   the index actually uses as input.

3. Skill. Does multiplying the model's prediction by its wind, humidity or rain
   factor track catches better than leaving the factor out?

Caveats: the wind sensor sits lower than a person's body and often inside
vegetation. A baited light trap is not a person. NEON sites are wildland, and many
are forest, far more sheltered than a yard. Moonlight is not tested: a bright moon
lowers light-trap catches by competing with the lamp.

    python validation/fetch_neon_weather.py
    python validation/fetch_neon_weather.py --hourly-wind
    python validation/fetch_neon_sensors.py      # needs a NEON API token
    python validation/neon_weather_effects.py
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from neon_common import (CACHE, HERE, TRAP_GUILDS, Bout, load_bouts, load_sensors, load_sites,
                         load_weather, partial_spearman, spearman, window_hours)

from mosquitomap import activity  # noqa: E402
from mosquitomap.abundance import DailyWeather, simulate_all  # noqa: E402
from mosquitomap.guilds import GUILDS, SETTINGS  # noqa: E402
from mosquitomap.thermal import vapor_pressure_deficit_kpa  # noqa: E402

FIRST_GUESS_SHELTER = 0.5   # what the model assumed before this test


def assumed_humidity_factor(temp_c: float, rh_pct: float) -> float:
    """The dry-air penalty the model first assumed: 1 at or below 0.4 kPa of vapour-
    pressure deficit, falling linearly to 0.3 at 2.5 kPa. Tested here and dropped."""
    vpd = vapor_pressure_deficit_kpa(temp_c, rh_pct)
    return 1.0 - 0.7 * min(1.0, max(0.0, (vpd - 0.4) / 2.1))


MIN_COVERAGE = 0.7     # share of a trap's hours that must have valid sensor data
MIN_TRAPS = 3
MIN_BOUTS = 25
MIN_NONZERO = 8
SHELTERS = (FIRST_GUESS_SHELTER, SETTINGS["suburban"].shelter, 0.1)


def load_wind10m(site: str) -> Dict[int, float]:
    path = CACHE / f"neon_wind10m_{site}.json"
    if not path.exists():
        return {}
    hourly = json.loads(path.read_text())["hourly"]
    return {int(t // 3600): float(v) for t, v in zip(hourly["time"], hourly["wind_speed_10m"])
            if v is not None}


def window_values(series: Dict[int, float], hours: range) -> Optional[List[float]]:
    values = [series[h] for h in hours if h in series]
    return values if len(values) >= MIN_COVERAGE * len(hours) else None


def trap_temperature(days: Sequence[DailyWeather], i: int, period: str) -> float:
    """Reanalysis temperature while the trap was open, from daily values."""
    if period == "night":
        return 0.5 * (days[i - 1].tmean_c + days[i].tmin_c)
    return 0.5 * (days[i].tmean_c + days[i].tmax_c)


def trap_table(days, bouts: Sequence[Bout], sensors, wind10m, period: str) -> List[Dict]:
    """One record per trap of the given period with complete sensor coverage."""
    position = {d.day: i for i, d in enumerate(days)}
    rain = sensors["rain_weighing"] or sensors["rain_tipping"]
    out = []
    for bout in bouts:
        i = position.get(bout.day, 0)
        if bout.period != period or bout.n_traps < MIN_TRAPS or i < 60:
            continue
        hours = window_hours(bout)
        wind = window_values(sensors["wind"], hours)
        both = [h for h in hours if h in sensors["rh"] and h in sensors["temp"]]
        if wind is None or len(both) < MIN_COVERAGE * len(hours):
            continue
        temps = [sensors["temp"][h] for h in both]
        rhs = [sensors["rh"][h] for h in both]
        wet = window_values(rain, hours)
        out.append({
            "i": i, "bout": bout, "wind_hours": wind, "wind10m_hours": window_values(wind10m, hours),
            "vpd": float(np.mean([vapor_pressure_deficit_kpa(t, r) for t, r in zip(temps, rhs)])),
            "humidity_factor": float(np.mean([assumed_humidity_factor(t, r) for t, r in zip(temps, rhs)])),
            "rain_factor": float(np.mean([activity.rain_factor(x) for x in wet])) if wet else 1.0,
            "rain_mm": float(np.sum(wet)) if wet else float("nan"),
        })
    return out


def pooled_fit(rows: np.ndarray, columns: Sequence[int]) -> np.ndarray:
    design = np.column_stack([np.ones(len(rows))] + [rows[:, c] for c in columns])
    return np.linalg.lstsq(design, rows[:, 1], rcond=None)[0][1:]


def with_interval(data: np.ndarray, columns: Sequence[int], rng) -> List[Tuple[float, float, float]]:
    """Pooled least-squares slopes with a 95 % interval from resampling whole sites."""
    data = data[np.all(np.isfinite(data[:, list(columns)]), axis=1)]
    estimate = pooled_fit(data, columns)
    groups = [data[data[:, 0] == s] for s in np.unique(data[:, 0])]
    boot = np.array([pooled_fit(np.vstack([groups[j] for j in rng.integers(0, len(groups), len(groups))]),
                                columns) for _ in range(400)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return [(float(e), float(a), float(b)) for e, a, b in zip(estimate, lo, hi)]


def analyse(period: str, rng) -> Dict:
    bouts = load_bouts()
    by_key = {g.key: g for g in GUILDS}
    variants = ["base", "x assumed dry-air penalty", "x rain", "x wind, measured near ground"] + [
        f"x wind, 10 m input, shelter {s}" for s in SHELTERS]
    scores = {g: {v: [] for v in variants} for g in TRAP_GUILDS}
    partials = {g: {"wind": [], "vpd": []} for g in TRAP_GUILDS}
    pooled = {g: [] for g in TRAP_GUILDS}
    heights, shelter_ratio, n_traps = [], [], 0
    for site_index, site in enumerate(load_sites()):
        days, sensors = load_weather(site.key), load_sensors(site.key)
        if days is None or sensors is None:
            continue
        table = trap_table(days, bouts[site.key], sensors, load_wind10m(site.key), period)
        if len(table) < MIN_BOUTS:
            continue
        sim = simulate_all(days, site.lat)
        heights.append(sensors["wind_height_m"])
        n_traps += len(table)
        wind = np.array([np.mean(r["wind_hours"]) for r in table])
        wind10m = np.array([np.mean(r["wind10m_hours"]) if r["wind10m_hours"] else np.nan for r in table])
        if np.isfinite(wind10m).sum() > 10:
            shelter_ratio.append(float(np.nanmean(wind) / np.nanmean(wind10m)))
        vpd = np.array([r["vpd"] for r in table])
        rain_mm = np.array([r["rain_mm"] for r in table])
        near_ground = np.array([np.mean([0.5 ** (u / activity.WIND_HALVING_MS) for u in r["wind_hours"]])
                                for r in table])
        for key in TRAP_GUILDS:
            guild = by_key[key]
            observed = np.array([r["bout"].catch[key] for r in table])
            if (observed > 0).sum() < MIN_NONZERO:
                continue
            base = np.array([sim[key][r["i"]] * activity.thermal_factor(
                guild, trap_temperature(days, r["i"], period)) for r in table])
            predictions = {
                "base": base,
                "x assumed dry-air penalty": base * np.array([r["humidity_factor"] for r in table]),
                "x rain": base * np.array([r["rain_factor"] for r in table]),
                "x wind, measured near ground": base * near_ground,
            }
            if np.all(np.isfinite(wind10m)):
                for s in SHELTERS:
                    factor = np.array([np.mean([activity.wind_factor(u, s) for u in r["wind10m_hours"]])
                                       for r in table])
                    predictions[f"x wind, 10 m input, shelter {s}"] = base * factor
            for name, pred in predictions.items():
                scores[key][name].append((spearman(observed, pred), spearman(observed, base)))
            partials[key]["wind"].append(partial_spearman(observed, wind, base))
            partials[key]["vpd"].append(partial_spearman(observed, vpd, base))
            # Doublings of catch above or below the site's own fit to the model.
            floor = 0.5 * observed[observed > 0].min()
            y = np.log2(observed + floor)
            design = np.column_stack([np.ones(len(base)), np.log2(np.maximum(base, 1e-6))])
            residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
            for k in range(len(table)):
                pooled[key].append([site_index, residual[k], wind[k], vpd[k],
                                    float(rain_mm[k] > 1.0) if np.isfinite(rain_mm[k]) else np.nan,
                                    wind10m[k]])

    result: Dict = {
        "sites": len(heights), "traps": n_traps,
        "wind_sensor_height_m": {"min": min(heights), "median": float(np.median(heights)), "max": max(heights)},
        "near_ground_wind_as_share_of_10m_wind": {
            "median": float(np.median(shelter_ratio)), "min": min(shelter_ratio), "max": max(shelter_ratio)},
        "direction": {}, "effect_sizes": {}, "skill": {},
    }
    print(f"\n=== {period} traps: {len(heights)} sites, {n_traps} site-{period}s with sensor data ===")
    print(f"wind sensor {min(heights):.2f}-{max(heights):.2f} m above ground (median "
          f"{np.median(heights):.2f}); it reads {np.median(shelter_ratio):.0%} of the 10 m reanalysis "
          f"wind at the median site ({min(shelter_ratio):.0%}-{max(shelter_ratio):.0%})")
    print("1. direction: median partial rank correlation with catch, given the model's prediction")
    for key in TRAP_GUILDS:
        result["direction"][key] = {}
        for name in ("wind", "vpd"):
            values = np.array([v for v in partials[key][name] if np.isfinite(v)])
            result["direction"][key][name] = {"median": float(np.median(values)),
                                              "share_negative": float(np.mean(values < 0)), "sites": len(values)}
            print(f"   {key:<11}{name:<6}{np.median(values):+.2f}, negative at {np.mean(values < 0):.0%} "
                  f"of {len(values)} sites")
    print("2. size: doublings of catch per unit (95 % interval from resampling sites)")
    for key in TRAP_GUILDS:
        data = np.array(pooled[key])
        ground, dry, rained = with_interval(data, (2, 3, 4), rng)
        (input_wind,) = with_interval(data, (5,), rng)[:1]
        result["effect_sizes"][key] = {
            "wind_near_ground_per_m_s": ground, "dry_air_per_kpa": dry, "rain_over_1mm": rained,
            "wind_10m_input_per_m_s": input_wind,
            "halving_m_s_near_ground": -1.0 / ground[0] if ground[0] < 0 else None,
            "halving_m_s_10m_input": -1.0 / input_wind[0] if input_wind[0] < 0 else None,
        }
        for label, (e, lo, hi) in (("wind near ground, per m/s", ground), ("dry air, per kPa", dry),
                                   ("more than 1 mm of rain", rained), ("10 m input wind, per m/s", input_wind)):
            print(f"   {key:<11}{label:<28}{e:+.2f}  ({lo:+.2f} to {hi:+.2f})")
    print("3. skill: median rank correlation with catch (share of sites where the factor helps)")
    for key in TRAP_GUILDS:
        result["skill"][key] = {}
        for name in variants:
            pairs = np.array(scores[key][name])
            if len(pairs) == 0:
                continue
            ok = np.all(np.isfinite(pairs), axis=1)
            helps = float(np.mean(pairs[ok, 0] > pairs[ok, 1] + 1e-9))
            result["skill"][key][name] = {"median": float(np.median(pairs[ok, 0])), "helps_share": helps,
                                          "sites": int(ok.sum())}
            print(f"   {key:<11}{name:<34}{np.median(pairs[ok, 0]):+.3f}"
                  + ("" if name == "base" else f"   {helps:>4.0%}"))
    return result


def main() -> None:
    rng = np.random.default_rng(0)
    report = {period: analyse(period, rng) for period in ("night", "day")}
    out = HERE / "results" / "neon_weather_effects.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
