"""Does the model hold up where people live, in the South? Three Florida districts.

Mosquito control districts trap in neighbourhoods, parks and road ends, not in
wildland. Three Florida districts have published their trap records:

  Orange County (Orlando)       CO2-baited CDC light traps, 2014-2017 used here
  Manatee County (Bradenton)    CO2-baited CDC light traps, 2014-2016 used here
  Anastasia (St Augustine)      BG-Sentinel traps, which catch container Aedes, 2014-2017

The light traps are the kind the model was trained on, so both timing and level can
be compared. For each district and guild the nightly catch per trap is compared with
the packaged model's prediction for that night:

  timing             rank correlation over all trap nights
  beyond the calendar   the same after removing each side's normal for that week of
                     the year, taken from the other years
  level              how many doublings the model sits above (+) or below (-) the traps

The BG-Sentinel series is the first US count the container guild has been compared
with. A model learned from European ovitraps (vectabundance_test.py) is tried on it
too, to see whether it carries across an ocean.

Weather is the cached record of the nearest city already downloaded: Orlando for
Orange County, Tampa for Manatee (50 km north) and Jacksonville for St Augustine
(60 km north). That is coarser than the model would use in practice.

    pip install numpy scikit-learn
    python validation/fetch_weather.py
    python validation/fetch_florida_districts.py
    python validation/florida_districts_test.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import activity, learned  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402
from mosquitomap.guilds import CONTAINER  # noqa: E402
from mosquitomap.index import daily_weather  # noqa: E402

from climatology import load  # noqa: E402
from fetch_florida_districts import FOLDER  # noqa: E402
from fetch_weather import SITES, YEARS  # noqa: E402
from neon_common import spearman  # noqa: E402
from taxonomy import bite_weight, guild5  # noqa: E402

NIGHT_HOURS = 15.4      # median NEON night trap; puts the model's per-hour catch on a per-night footing
MIN_TRAPS = 3
GUILDS = ("floodwater", "marsh", "culex")
DISTRICTS = {"Orange County (Orlando)": ("*Orange_County*", "orlando", "CO2"),
             "Manatee County (Bradenton)": ("*Manatee_County*", "tampa", "CO2")}
CONTAINER_SERIES = ("St Augustine BG-Sentinel traps", "*BG-Anastasia*", "jacksonville")


def nightly(pattern: str, need: str) -> Tuple[Dict[date, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Mean females per trap-night by guild for each night, and for each trap site with 40 or more nights."""
    collections: Dict[str, Dict] = {}
    for path in sorted(FOLDER.glob(pattern)):
        with open(path, newline="", encoding="utf8", errors="replace") as handle:
            for r in csv.DictReader(handle):
                if need not in r["attractant"].upper() or r["sex"] not in ("female", ""):
                    continue
                key = r.get("collection_ID") or r.get("collection")
                c = collections.setdefault(key, {"night": date.fromisoformat(r["collection_date_start"]),
                                                 "site": (r["GPS_lat"], r["GPS_lon"]),
                                                 "catch": defaultdict(float)})
                try:
                    count = float(r["sample_count"] or 0.0)
                except ValueError:   # a few counts are recorded as "."
                    count = 0.0
                guild = guild5(r["species"])   # marsh mosquitoes and Culex in bites, as the model counts them
                c["catch"][guild] += count * (bite_weight(r["species"]) if guild in ("marsh", "culex") else 1.0)
    by_night: Dict[date, List[Dict[str, float]]] = defaultdict(list)
    by_site: Dict[Tuple[str, str], List[Dict[str, float]]] = defaultdict(list)
    for c in collections.values():
        by_night[c["night"]].append(c["catch"])
        by_site[c["site"]].append(c["catch"])
    kinds = GUILDS + ("container",)
    nights = {night: {g: float(np.mean([c.get(g, 0.0) for c in catches])) for g in kinds}
              for night, catches in by_night.items() if len(catches) >= MIN_TRAPS}
    sites = {f"{a},{b}": {g: float(np.mean([c.get(g, 0.0) for c in catches])) for g in kinds}
             for (a, b), catches in by_site.items() if len(catches) >= 40}
    return nights, sites


def model(city: str) -> Dict[str, Dict[date, float]]:
    """The packaged model's nightly values for a city: learned catch per guild, the container chain, temperature."""
    days = daily_weather(load(city, YEARS))
    lat = SITES[city][0]
    water = water_balance(days, lat)
    sim = simulate_all(days, lat, water=water)
    climate = learned.climate_from_days(days, lat=lat)
    catch = learned.predict_catch(days, lat, climate, water, sim, first=0)
    out: Dict[str, Dict[date, float]] = {g: {} for g in GUILDS}
    out.update({"container chain": {}, "container chain, tiger": {}, "packaged container hybrid": {},
                "temperature alone": {}, "features": {}})
    hyb_tiger = learned.predict_container_hybrid(days, lat, water, sim, first=0)
    builder = learned.FeatureBuilder(days, lat, climate, water, sim)
    for i, d in enumerate(days):
        for g in GUILDS:
            if catch[g][i] is not None:
                out[g][d.day] = catch[g][i]
        night = 0.5 * (d.tmean_c + days[min(i + 1, len(days) - 1)].tmin_c)
        out["container chain"][d.day] = sim["container"][i] * activity.thermal_factor(CONTAINER, night)
        # The same chain with the tiger mosquito's photoperiodic diapause and field thermal response.
        out["container chain, tiger"][d.day] = sim["container_tiger"][i] * activity.tiger_thermal(night)
        out["packaged container hybrid"][d.day] = hyb_tiger[i] * activity.tiger_thermal(night)
        out["temperature alone"][d.day] = d.tmean_c
        out["features"][d.day] = builder.row(i)
    return out


def beyond_calendar(nights: List[date], obs: List[float], pred: List[float], log_pred: bool = True) -> float:
    """Rank correlation after removing each side's other-years mean for that week of the year."""
    a = np.log(np.array(obs) + 0.1)
    b = np.log(np.array(pred) + 0.01) if log_pred else np.array(pred)
    week = np.array([n.isocalendar()[1] for n in nights])
    year = np.array([n.year for n in nights])
    x, y = [], []
    for i in range(len(nights)):
        others = (week == week[i]) & (year != year[i])
        if len(set(year[others])) >= 2:
            x.append(a[i] - a[others].mean())
            y.append(b[i] - b[others].mean())
    return spearman(x, y) if len(x) >= 30 else float("nan")


def europe_model():
    """Trees fitted to every downloaded VectAbundance cell, to try on a Florida series."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    from fetch_vectabundance import load_cells, weather_path
    from train_abundance import SETTINGS
    from vectabundance_test import FEATURES, cell_table
    rows = [r for key, cell in load_cells().items() if weather_path(key).exists()
            for r in cell_table(cell, weather_path(key)) if r["features"] is not None]
    x = np.array([[r["features"][n] for n in FEATURES] for r in rows])
    y = np.log(np.array([r["eggs"] for r in rows]) + 1.0)
    return FEATURES, HistGradientBoostingRegressor(**SETTINGS).fit(x, y)


def main() -> None:
    container_only = "--container-only" in sys.argv
    out = HERE / "results" / "florida_districts_test.json"
    prior = json.loads(out.read_text()) if (container_only and out.exists()) else {}
    report: Dict = {"districts": prior.get("districts", {}), "container": {}, "scorecard": dict(prior.get("scorecard", {}))}
    timing_scores, level_errors = [], []
    if not container_only:
        for name, (pattern, city, need) in DISTRICTS.items():
            observed, sites = nightly(pattern, need)
            predicted = model(city)
            nights = sorted(n for n in observed if all(n in predicted[g] for g in GUILDS))
            block: Dict = {"nights": len(nights), "years": f"{nights[0].year}-{nights[-1].year}", "guilds": {}}
            print(f"\n{name}: {len(nights)} nights with {MIN_TRAPS} or more CO2 traps, {block['years']}")
            print(f"  {'':<12}{'per trap-night':>15}{'timing':>9}{'temperature alone':>19}{'beyond the calendar':>21}{'level, doublings':>18}")
            for g in GUILDS:
                obs = [observed[n][g] for n in nights]
                pred = [predicted[g][n] for n in nights]
                temp = [predicted["temperature alone"][n] for n in nights]
                level = float(np.log2((np.mean(pred) * NIGHT_HOURS + 0.01) / (np.mean(obs) + 0.01)))
                s = {"mean_per_trap_night": float(np.mean(obs)), "timing": spearman(obs, pred),
                     "temperature_alone": spearman(obs, temp),
                     "beyond_the_calendar": beyond_calendar(nights, obs, pred),
                     "level_doublings": level}
                block["guilds"][g] = s
                if s["mean_per_trap_night"] >= 1.0:   # too few to score otherwise
                    timing_scores.append(s["timing"])
                    level_errors.append(abs(level))
                print(f"  {g:<12}{s['mean_per_trap_night']:>15.1f}{s['timing']:>+9.2f}{s['temperature_alone']:>+19.2f}"
                      f"{s['beyond_the_calendar']:>+21.2f}{level:>+18.1f}")
            means = np.array([sum(v[g] for g in GUILDS) for v in sites.values()])
            if len(means) >= 5:
                low, high = np.percentile(means, [10, 90])
                block["between_traps"] = {"sites": len(means), "p10": float(low), "p90": float(high)}
                print(f"  {len(means)} trap sites: {low:.0f} a night at the 10th percentile site, {high:.0f} at the 90th "
                      f"({high / max(low, 0.01):.0f} times)")
            report["districts"][name] = block

    name, pattern, city = CONTAINER_SERIES
    observed, _ = nightly(pattern, "BG")
    st_aug_p = HERE / "cache" / "florida_districts" / "daily_st_augustine.json"
    if st_aug_p.exists() and container_only:
        from mosquitomap import openmeteo as _om
        days = _om.parse_daily(json.loads(st_aug_p.read_text()))
        lat = 29.8947
        water = water_balance(days, lat)
        sim = simulate_all(days, lat, water=water)
        climate = learned.climate_from_days(days, lat=lat)
        hyb_tiger = learned.predict_container_hybrid(days, lat, water, sim, first=0)
        builder = learned.FeatureBuilder(days, lat, climate, water, sim)
        predicted = {"container chain": {}, "container chain, tiger": {}, "packaged container hybrid": {},
                     "temperature alone": {}, "features": {}}
        for i, d in enumerate(days):
            night = 0.5 * (d.tmean_c + days[min(i + 1, len(days) - 1)].tmin_c)
            predicted["container chain"][d.day] = sim["container"][i] * activity.thermal_factor(CONTAINER, night)
            predicted["container chain, tiger"][d.day] = sim["container_tiger"][i] * activity.tiger_thermal(night)
            predicted["packaged container hybrid"][d.day] = hyb_tiger[i] * activity.tiger_thermal(night)
            predicted["temperature alone"][d.day] = d.tmean_c
            predicted["features"][d.day] = builder.row(i)
    else:
        predicted = model(city)
    nights = sorted(n for n in observed if n in predicted["container chain"] and predicted["features"][n])
    obs = [observed[n]["container"] for n in nights]
    features, trees = europe_model()
    europe = list(trees.predict(np.array([[predicted["features"][n][f] for f in features] for n in nights])))
    print(f"\n{name}: {len(nights)} nights, {np.mean(obs):.1f} container Aedes per trap-night, "
          f"{nights[0].year}-{nights[-1].year}")
    print(f"  {'':<34}{'timing':>9}{'beyond the calendar':>21}")
    for label, pred, log_pred in (("hand-built chain", [predicted["container chain"][n] for n in nights], True),
                                  ("the same, tiger's temperature curve", [predicted["container chain, tiger"][n] for n in nights], True),
                                  ("packaged container hybrid", [predicted["packaged container hybrid"][n] for n in nights], True),
                                  ("temperature alone", [predicted["temperature alone"][n] for n in nights], False),
                                  ("learned from European ovitraps", europe, False)):
        s = {"timing": spearman(obs, pred), "beyond_the_calendar": beyond_calendar(nights, obs, pred, log_pred)}
        report["container"][label] = s
        print(f"  {label:<34}{s['timing']:>+9.2f}{s['beyond_the_calendar']:>+21.2f}")
    report["container"]["nights"] = len(nights)

    if not container_only:
        report["scorecard"]["Florida districts / timing, median over guilds and districts"] = [float(np.median(timing_scores)), True]
        report["scorecard"]["Florida districts / level error, doublings (median)"] = [float(np.median(level_errors)), False]
    report["scorecard"]["St Augustine container Aedes / timing"] = [report["container"]["packaged container hybrid"]["timing"], True]
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
