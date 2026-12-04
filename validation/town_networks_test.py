"""The model against trap networks where people live, across the country.

Mosquito-control districts trap in towns. fetch_vecdyn.py downloads their records
from VecDyn, network by network. For every network that has arrived, the nightly
catch per CO2-baited trap is compared with the packaged model's prediction for that
night, as in florida_districts_test.py:

  timing               rank correlation over all trap nights
  beyond the calendar  the same after removing each side's normal for that week of
                       the year, taken from the other years
  level                doublings the model sits above (+) or below (-) the traps

Catches of marsh mosquitoes and Culex are counted in bites, as the model counts
them: each species weighted by how readily it bites people (taxonomy.bite_weight).

Where fetch_rivers.py has found a stream gauge beside the town, the model is given
the river's flow as the package would be (mosquitomap/usgs.py).

Weather is the network's own download where the weather service's daily allowance
has let it through. Otherwise it is a record already on hand from close by: a city
fetched for another test, or a NEON site (WEATHER_ON_HAND). That is coarser than the
model would use in practice.

Some networks run light traps with no bait. Those catch fewer mosquitoes and a
different mix of species, so their level cannot be compared, but which nights are
worse than others can. They are scored on timing alone.

Then the question the networks were fetched for: can the level of a town be learned?
The trees are refitted on the NEON sites plus every network but one, with a flag
marking town rows, and the network left out is predicted. Each network is left out
in turn. A network counts for about as much as one NEON site.

    pip install numpy pandas scikit-learn
    python validation/fetch_vecdyn.py
    python validation/town_networks_test.py
    python validation/town_networks_test.py --quick    # skip the refitting; saves nothing

The downloads take hours and are not kept in the repository. The nightly means per
network that this test works from are (validation/data/town_nightly.csv, and
town_nightly_light.csv for the unbaited traps), so the test can be rerun without
them, given the weather.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import activity, learned, openmeteo  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402
from mosquitomap.guilds import CULEX, FLOODWATER  # noqa: E402

import fetch_florida_districts as florida_files  # noqa: E402
from fetch_rivers import load_flow  # noqa: E402
from fetch_vecdyn import FOLDER, catalogue, centre, host_seeking, light_only, trap_site, whole_catch  # noqa: E402
from florida_districts_test import NIGHT_HOURS, beyond_calendar  # noqa: E402
from neon_common import spearman  # noqa: E402
from taxonomy import bite_weight, guild5  # noqa: E402
from train_abundance import FLOOR, SETTINGS, build_table, matrix  # noqa: E402

GUILDS = ("floodwater", "snowmelt", "marsh", "culex")
COLUMN = {"floodwater": "floodwater", "snowmelt": "snowmelt", "marsh": "bite_marsh", "culex": "bite_culex"}
MIN_TRAPS, MIN_NIGHTS, MIN_CATCH = 3, 40, 0.5
SITE_WEIGHT = 130.0   # nights a typical NEON site contributes; a network is weighted to count the same
# Weather already downloaded near a network, used until its own can be fetched.
WEATHER_ON_HAND = {"Collier County, Florida": ("city", "naples"), "Lee County, Florida": ("city", "naples"),
                   "Manatee County, Florida": ("city", "tampa"), "Orange County, Florida": ("city", "orlando"),
                   "Hernando County, Florida": ("city", "tampa"), "Volusia County, Florida": ("city", "orlando"),
                   "Maryland statewide": ("neon", "SERC"), "Fort Worth, Texas": ("neon", "CLBJ"),
                   "North Dakota statewide": ("neon", "WOOD")}


ZENODO_FILES = {"Orange County, Florida": "*Orange_County*", "Manatee County, Florida": "*Manatee_County*"}
# Where a district's own files and the database disagree about the bait. Orange County's files mark
# every trap as light only until 5 May 2015 and as light with CO2 from then on; the database calls
# every year baited. Collections before the date are scored as neither kind.
BAIT_DISPUTED_BEFORE = {"Orange County, Florida": date(2015, 5, 5)}


def weather_for(name: str):
    own = FOLDER / f"weather_{name.split(',')[0].split('(')[0].strip().replace(' ', '_')}.json"
    if own.exists():
        return openmeteo.parse_daily(json.loads(own.read_text())), "its own"
    kind, key = WEATHER_ON_HAND.get(name, (None, None))
    if kind == "city":
        from climatology import load
        from fetch_weather import YEARS

        from mosquitomap.index import daily_weather
        hours = load(key, YEARS)
        return (daily_weather(hours), f"{key.title()}'s") if hours else (None, "")
    if kind == "neon":
        from neon_common import load_weather
        return load_weather(key), f"NEON site {key}'s"
    return None, ""


NIGHTLY = HERE / "data" / "town_nightly.csv"   # nightly means per network: small enough to keep
LIGHT_NIGHTLY = HERE / "data" / "town_nightly_light.csv"   # the same for unbaited light traps


def saved_nightly(path: Path = NIGHTLY) -> Dict[str, Dict[date, Dict[str, float]]]:
    out: Dict[str, Dict[date, Dict[str, float]]] = defaultdict(dict)
    if path.exists():
        with open(path, newline="") as handle:
            for r in csv.DictReader(handle):
                out[r["network"]][date.fromisoformat(r["night"])] = {g: float(r[g]) for g in GUILDS}
    return out


def save_nightly(table: Dict[str, Dict[date, Dict[str, float]]], path: Path = NIGHTLY) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["network", "night"] + list(GUILDS))
        for name in sorted(table):
            for night in sorted(table[name]):
                writer.writerow([name, night.isoformat()] + [round(table[name][night][g], 3) for g in GUILDS])


def district_files(name: str) -> Dict[int, Path]:
    """A district's own yearly files on this machine, by year (fetch_florida_districts.py)."""
    found: Dict[int, Path] = {}
    if name in ZENODO_FILES:
        for path in sorted(florida_files.FOLDER.glob(ZENODO_FILES[name])):
            year = re.search(r"-(\d{4})-", path.name)
            if year:
                found[int(year.group(1))] = path
    return found


def collections(name: str, entries: List[Dict[str, str]],
                wanted=host_seeking) -> Iterator[Tuple[date, str, Dict[str, float]]]:
    """(evening the trap was set, trap site, catch by guild) for every collection of the wanted kind.

    The night is the collection's start date. Many datasets give one date for start
    and end. For the two districts whose own files are also on hand (Orange County
    and Anastasia, 2,783 collections in six datasets) that date is the files' start
    date in every case, with the end a day later, so it is the day the trap was set.

    Two Florida districts publish the same records as yearly files, which say for
    each collection what the trap was baited with. A year held as a file is read
    from the file and the database's copy of that year is passed over; the other
    years come from the database. The site is empty where no position was recorded.

    The database holds some seasons twice with different row counts, which the
    catalogue cannot show (Boise 2017: 1,623 and 1,860 collections on the same 75
    nights, 1,475 of them the same trap on the same night). A dataset is passed over
    when most of its collections are in a larger one of the same network.
    """
    files = district_files(name)
    disputed = BAIT_DISPUTED_BEFORE.get(name, date.min)
    seen: set = set()   # the collections already read from this network's larger datasets
    for e in sorted(entries, key=lambda e: -int(e["collections"] or 0)):
        path = FOLDER / f"{e['dataset']}.csv"
        if not path.exists() or not whole_catch(e["dataset"], wanted) or all(int(y) in files for y in e["years"].split()):
            continue
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        mine = {(r["start"], r["latitude"], r["longitude"], r["method"]) for r in rows}
        if len(mine & seen) > len(mine) / 2:   # a smaller upload of a season already read
            continue
        seen |= mine
        for r in rows:
            night = date.fromisoformat(r["start"])
            if not wanted(r["method"]) or night < disputed:
                continue
            site = trap_site(r["latitude"], r["longitude"]) if r["latitude"] and r["longitude"] else ""
            yield night, site, {g: float(r[COLUMN[g]]) for g in GUILDS}
    if wanted is not host_seeking:
        return
    traps: Dict[str, Dict] = {}
    for year, path in files.items():
        with open(path, newline="", encoding="utf8", errors="replace") as handle:
            for r in csv.DictReader(handle):
                if "CO2" not in r["attractant"].upper() or r["sex"] not in ("female", ""):
                    continue
                if abs(int(r["collection_date_start"][:4]) - year) > 1:   # misdated: 11 in Manatee's 2013 file say 2002
                    continue
                c = traps.setdefault(r.get("collection_ID") or r.get("collection"),
                                     {"night": date.fromisoformat(r["collection_date_start"]),
                                      "site": trap_site(r["GPS_lat"], r["GPS_lon"]) if r["GPS_lat"] and r["GPS_lon"] else "",
                                      "catch": defaultdict(float)})
                try:
                    count = float(r["sample_count"] or 0.0)
                except ValueError:   # a few counts are recorded as "."
                    count = 0.0
                guild = guild5(r["species"])   # marsh mosquitoes and Culex in bites, as the model counts them
                c["catch"][guild] += count * (bite_weight(r["species"]) if guild in ("marsh", "culex") else 1.0)
    for c in traps.values():
        if c["night"] >= disputed:
            yield c["night"], c["site"], {g: c["catch"].get(g, 0.0) for g in GUILDS}


def nightly(name: str, entries: List[Dict[str, str]], wanted=host_seeking) -> Dict[date, Dict[str, float]]:
    """Mean catch per trap by guild, for each night with MIN_TRAPS or more traps of the wanted kind."""
    by_night: Dict[date, List[Dict[str, float]]] = defaultdict(list)
    for night, _, catch in collections(name, entries, wanted):
        by_night[night].append(catch)
    return {night: {g: float(np.mean([c[g] for c in catches])) for g in GUILDS}
            for night, catches in by_night.items() if len(catches) >= MIN_TRAPS}


def network_frame(name: str, entries: List[Dict[str, str]], kept: Dict, wanted=host_seeking,
                  with_river: bool = True) -> pd.DataFrame:
    """One row per trap night: the model's features, its packaged prediction and the catch, by guild.

    ``with_river=False`` runs the model as it is where no river record exists.
    """
    observed = nightly(name, entries, wanted)
    if len(observed) < len(kept.get(name, {})):   # the download is not on this machine: use the kept means
        observed = kept[name]
    if observed:
        kept[name] = observed
    days, source = weather_for(name)
    if not days or len(observed) < MIN_NIGHTS:
        return pd.DataFrame()
    lat, lon = centre(entries)
    water = water_balance(days, lat)
    sim = simulate_all(days, lat, water=water)
    climate = learned.climate_from_days(days, lat=lat)
    river = load_flow(name) if with_river else {}   # the river beside the town, where fetch_rivers.py found a gauge
    catch = learned.predict_catch(days, lat, climate, water, sim, first=0, river=river)
    from mosquitomap import habitat as mm_habitat
    h_mults = mm_habitat.guild_multipliers(lat, lon, annual_precip_mm=climate.annual_precip_mm)
    for g, mult in h_mults.items():
        if mult != 1.0 and catch.get(g) is not None:
            catch[g] = [v * mult if v is not None else None for v in catch[g]]
    builder = learned.FeatureBuilder(days, lat, climate, water, sim, learned.flow_ranks(river))
    index = {d.day: i for i, d in enumerate(days)}
    records = []
    for night, values in sorted(observed.items()):
        i = index.get(night)
        row = builder.row(i) if i is not None else None
        if row is None or any(catch[g][i] is None for g in GUILDS):
            continue
        row.update(site=name, night=night, town=1.0, temperature=days[i].tmean_c, weather=source)
        for g in GUILDS:
            row[g] = values[g] / NIGHT_HOURS            # per trap-hour, the unit the model is trained in
            row[f"packaged_{g}"] = catch[g][i]
            curve = FLOODWATER if g in ("floodwater", "snowmelt") else CULEX
            row[f"thermal_{g}"] = round(activity.thermal_factor(curve, row["t_night"]), 6)
        records.append(row)
    return pd.DataFrame.from_records(records)


def scores(frame: pd.DataFrame, guild: str, prediction: np.ndarray) -> Dict[str, float]:
    obs = frame[guild].to_numpy()
    nights = list(frame["night"])
    return {"timing": spearman(obs, prediction),
            "beyond_the_calendar": beyond_calendar(nights, list(obs * NIGHT_HOURS), list(prediction)),
            "level_doublings": float(np.log2((prediction.mean() + FLOOR) / (obs.mean() + FLOOR)))}


def main() -> None:
    by_network: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for e in catalogue():
        by_network[e["network"]].append(e)
    kept = saved_nightly()
    frames = {name: network_frame(name, entries, kept) for name, entries in by_network.items()}
    save_nightly(kept)
    frames = {name: f for name, f in frames.items() if len(f) >= MIN_NIGHTS}
    report: Dict = {"networks": {}, "learned_from_towns": {}, "scorecard": {}}
    print(f"{len(frames)} networks with weather and {MIN_NIGHTS} or more nights of {MIN_TRAPS}+ CO2 traps\n")
    print("A. The packaged model, which has seen none of them\n")
    print(f"{'':<32}{'':<12}{'nights':>7}{'per trap-night':>15}{'timing':>8}{'temperature alone':>19}"
          f"{'beyond the calendar':>21}{'level':>7}")
    timing, level = [], []
    for name, frame in frames.items():
        report["networks"][name] = {"nights": len(frame), "weather": frame["weather"].iloc[0],
                                    "years": f"{frame['night'].min().year}-{frame['night'].max().year}"}
        for g in GUILDS:
            if frame[g].mean() * NIGHT_HOURS < MIN_CATCH:
                continue
            s = scores(frame, g, frame[f"packaged_{g}"].to_numpy())
            s["temperature_alone"] = spearman(frame[g].to_numpy(), frame["temperature"].to_numpy())
            s["per_trap_night"] = float(frame[g].mean() * NIGHT_HOURS)
            report["networks"][name][g] = s
            timing.append(s["timing"])
            level.append(abs(s["level_doublings"]))
            print(f"{name:<32}{g:<12}{len(frame):>7}{s['per_trap_night']:>15.1f}{s['timing']:>+8.2f}"
                  f"{s['temperature_alone']:>+19.2f}{s['beyond_the_calendar']:>+21.2f}{s['level_doublings']:>+7.1f}")
    if timing:
        print(f"\nmedian timing {np.median(timing):+.2f}; median size of the level error {np.median(level):.1f} doublings")
        report["scorecard"] = {"town networks / timing, median over guilds and networks": [float(np.median(timing)), True],
                               "town networks / level error, doublings (median)": [float(np.median(level)), False]}

    kept = saved_nightly(LIGHT_NIGHTLY)
    lit = {name: network_frame(name, entries, kept, light_only) for name, entries in by_network.items()}
    save_nightly(kept, LIGHT_NIGHTLY)
    lit = {name: f for name, f in lit.items() if len(f) >= MIN_NIGHTS}
    if lit:
        print(f"\nB. Timing on unbaited light traps, {len(lit)} networks. They catch fewer mosquitoes and a different mix, "
              "so level is not compared\n")
        print(f"{'':<32}{'':<12}{'nights':>7}{'per trap-night':>15}{'timing':>8}{'temperature alone':>19}{'beyond the calendar':>21}")
        report["light_traps"], timing = {}, []
        for name, frame in lit.items():
            report["light_traps"][name] = {"nights": len(frame), "weather": frame["weather"].iloc[0],
                                           "years": f"{frame['night'].min().year}-{frame['night'].max().year}"}
            for g in GUILDS:
                if frame[g].mean() * NIGHT_HOURS < MIN_CATCH:
                    continue
                s = scores(frame, g, frame[f"packaged_{g}"].to_numpy())
                del s["level_doublings"]
                s["temperature_alone"] = spearman(frame[g].to_numpy(), frame["temperature"].to_numpy())
                s["per_trap_night"] = float(frame[g].mean() * NIGHT_HOURS)
                report["light_traps"][name][g] = s
                timing.append(s["timing"])
                print(f"{name:<32}{g:<12}{len(frame):>7}{s['per_trap_night']:>15.1f}{s['timing']:>+8.2f}"
                      f"{s['temperature_alone']:>+19.2f}{s['beyond_the_calendar']:>+21.2f}")
        if timing:
            print(f"\nmedian timing {np.median(timing):+.2f}")
            report["scorecard"]["town networks / timing on unbaited light traps, median"] = [float(np.median(timing)), True]

    if "--quick" in sys.argv:   # parts A and B only, and the saved results are left alone
        return
    out = HERE / "results" / "town_networks_test.json"
    if "--save-packaged" in sys.argv:   # save Parts A and B, preserving prior Part C if present
        if out.exists():
            prior = json.loads(out.read_text())
            if prior.get("learned_from_towns"):
                report["learned_from_towns"] = prior["learned_from_towns"]
        out.write_text(json.dumps(report, indent=1) + "\n")
        print(f"\nwrote {out.relative_to(HERE.parent)} (packaged Parts A & B)")
        return
    if len(frames) >= 3:
        neon = build_table().assign(town=0.0, weight=1.0)
        print("\nC. Level learned from the other towns: each network predicted by trees that never saw it\n")
        print(f"{'':<32}{'':<12}{'timing':>8}{'was':>7}{'level':>8}{'was':>7}")
        learned_level, packaged_level = [], []
        for name, frame in frames.items():
            others = [f.assign(weight=min(1.0, SITE_WEIGHT / len(f))) for n, f in frames.items() if n != name]
            report["learned_from_towns"][name] = {}
            for g in GUILDS:
                if g not in report["networks"][name]:
                    continue
                train = pd.concat([neon] + others, ignore_index=True)
                target = np.log(train[g].to_numpy() + FLOOR)
                values = []
                for member in learned.GUILD_MEMBERS[g]:
                    names = list(member) + ["town"]
                    trees = HistGradientBoostingRegressor(**SETTINGS).fit(
                        matrix(train, g, names), target, sample_weight=train["weight"].to_numpy())
                    values.append(trees.predict(matrix(frame, g, names)))
                prediction = np.exp(np.mean(values, axis=0)) - FLOOR
                s, was = scores(frame, g, prediction), report["networks"][name][g]
                report["learned_from_towns"][name][g] = s
                learned_level.append(abs(s["level_doublings"]))
                packaged_level.append(abs(was["level_doublings"]))
                print(f"{name:<32}{g:<12}{s['timing']:>+8.2f}{was['timing']:>+7.2f}"
                      f"{s['level_doublings']:>+8.1f}{was['level_doublings']:>+7.1f}")
        print(f"\nmedian size of the level error: {np.median(learned_level):.1f} doublings learned from the other towns, "
              f"{np.median(packaged_level):.1f} packaged")
        report["learned_from_towns"]["median_level_error"] = {"learned": float(np.median(learned_level)),
                                                              "packaged": float(np.median(packaged_level))}
    out = HERE / "results" / "town_networks_test.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
