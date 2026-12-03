"""Do tides explain salt-marsh mosquitoes, counted on their own? Two Florida districts.

water_source_test.py asked whether the tide says anything about the flood guild's
catch that the model and the calendar do not, at nine coastal networks, and found
nothing. But the flood guild is a mixture. Only the salt-marsh Aedes (Ae.
taeniorhynchus and Ae. sollicitans) lay their eggs on marsh mud that the highest
tides of the month flood; the Psorophora and woodland Aedes beside them in the
same guild wait for rain. A tide signal in one part of the guild could be lost in
the whole.

Two districts' own files name the species in every collection
(fetch_florida_districts.py):

  Manatee County            CO2 light traps on Tampa Bay, 2012-2016
  Anastasia (St Augustine)  light traps with octenol on the Atlantic coast, 2013-2015

For each, the nightly catch of salt-marsh Aedes per trap is set against the same
test as before. Small trees predict the night's catch from the packaged model's
flood value and the day of the year, fitted on some years and scored on the others;
then the same with the tide added, as the highest water in each of three stretches
before the night (the week before, the one to three weeks before in which a brood
grows up, and the weeks before that). The rain-fed mosquitoes of the same guild in
the same traps are the control: a real tide effect should show in the salt-marsh
species and not in them.

  timing    rank correlation with the catch on the years held out
  gain      timing with the tide, less timing without
  range     nine in ten of 400 redraws of the months, for the gain
  dummy     the gain from the same tide read a year earlier, which has the same
            seasons and the same fortnightly rhythm but not this year's water

The tide is the highest water of each day at the nearest gauge on open tidal water,
measured and as predicted from astronomy alone (NOAA CO-OPS): Port Manatee for
Manatee County, and Mayport, at the mouth of the St Johns, for St Augustine.

    python validation/fetch_florida_districts.py
    python validation/fetch_weather.py
    python validation/salt_marsh_tide_test.py
"""
from __future__ import annotations

import csv
import json
import sys
import urllib.error
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import learned  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402
from mosquitomap.index import daily_weather  # noqa: E402

from climatology import load  # noqa: E402
from fetch_florida_districts import FOLDER  # noqa: E402
from fetch_tides import FOLDER as TIDES, daily_highs  # noqa: E402
from fetch_weather import SITES  # noqa: E402
from florida_districts_test import MIN_TRAPS, beyond_calendar  # noqa: E402
from neon_common import spearman  # noqa: E402
from taxonomy import guild5  # noqa: E402
from water_source_test import DUMMY_SHIFT, FLOOR, MIN_YEARS, gain_range, held_out, summaries  # noqa: E402

SALT_MARSH = ("Aedes taeniorhynchus", "Aedes sollicitans")
# district: files, the city whose weather the model is run on, tide gauge, first and last year
DISTRICTS = {"Manatee County": ("*Manatee_County*", "tampa", "8726384", 2012, 2016),
             "St Augustine": ("VectorBase-201[345]-Anastasia*", "jacksonville", "8720218", 2013, 2015)}
KINDS = ("salt-marsh Aedes", "rain-fed flood mosquitoes")
TIDES_USED = {"tide, measured": "measured_m", "tide, predicted": "predicted_m"}


def nightly(pattern: str, first: int, last: int) -> Dict[date, Dict[str, float]]:
    """Mean females per trap for each night with enough traps, salt-marsh Aedes and the rest of the flood guild."""
    collections: Dict[str, Dict] = {}
    for path in sorted(FOLDER.glob(pattern)):
        with open(path, newline="", encoding="utf8", errors="replace") as handle:
            for r in csv.DictReader(handle):
                if r["sex"] not in ("female", ""):
                    continue
                night = date.fromisoformat(r["collection_date_start"])
                if not first <= night.year <= last:      # a few collections carry another year's date
                    continue
                c = collections.setdefault(r.get("collection_ID") or r.get("collection"),
                                           {"night": night, "catch": defaultdict(float)})
                try:
                    count = float(r["sample_count"] or 0.0)
                except ValueError:
                    count = 0.0
                if r["species"] in SALT_MARSH:
                    c["catch"][KINDS[0]] += count
                elif guild5(r["species"]) == "floodwater":
                    c["catch"][KINDS[1]] += count
    by_night: Dict[date, List[Dict[str, float]]] = defaultdict(list)
    for c in collections.values():
        by_night[c["night"]].append(c["catch"])
    return {night: {k: float(np.mean([c.get(k, 0.0) for c in catches])) for k in KINDS}
            for night, catches in by_night.items() if len(catches) >= MIN_TRAPS}


def flood_value(city: str, first: int, last: int) -> Dict[date, float]:
    """The packaged model's nightly flood-guild value, run on weather from two years before the first catch."""
    days = daily_weather(load(city, range(first - 2, last + 1)))
    lat = SITES[city][0]
    water = water_balance(days, lat)
    sim = simulate_all(days, lat, water=water)
    catch = learned.predict_catch(days, lat, learned.climate_from_days(days), water, sim, first=0)["floodwater"]
    return {d.day: catch[i] for i, d in enumerate(days) if catch[i] is not None}


def tides(name: str, gauge: str, first: int, last: int) -> Dict[str, Dict[date, float]]:
    """Daily highest water at a gauge, measured and predicted, fetched once and kept."""
    path = TIDES / f"salt_marsh_{gauge}.csv"
    if not path.exists():
        measured: Dict[date, float] = {}
        predicted: Dict[date, float] = {}
        for year in range(first - 2, last + 1):
            try:
                measured.update(daily_highs(gauge, "high_low", date(year, 1, 1), date(year, 12, 31)))
            except urllib.error.HTTPError:
                pass   # a year the gauge was out
            predicted.update(daily_highs(gauge, "predictions", date(year, 1, 1), date(year, 12, 31)))
        TIDES.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["day", "measured_m", "predicted_m"])
            for day in sorted(set(measured) | set(predicted)):
                writer.writerow([day.isoformat(), measured.get(day, ""), predicted.get(day, "")])
        print(f"fetched tides for {name}: {len(measured)} days measured, {len(predicted)} predicted")
    out: Dict[str, Dict[date, float]] = {label: {} for label in TIDES_USED}
    with open(path, newline="") as handle:
        for r in csv.DictReader(handle):
            for label, column in TIDES_USED.items():
                if r[column] != "":
                    out[label][date.fromisoformat(r["day"])] = float(r[column])
    return out


def main() -> None:
    report: Dict = {}
    print(f"{'':<16}{'':<27}{'nights':>7}{'per trap':>10}{'timing':>8}{'beyond':>8}   input            "
          f"{'gain':>6}{'range':>17}{'dummy':>7}{'beyond gain':>13}")
    verdicts: List[Tuple[str, str, str, float, float, float]] = []
    for name, (pattern, city, gauge, first, last) in DISTRICTS.items():
        observed = nightly(pattern, first, last)
        predicted = flood_value(city, first, last)
        water = tides(name, gauge, first, last)
        nights = sorted(n for n in observed if n in predicted)
        years = np.array([n.year for n in nights])
        if len(set(years)) < MIN_YEARS:
            continue
        months = np.array([n.year * 12 + n.month for n in nights])
        doy = np.array([n.timetuple().tm_yday for n in nights], dtype=float)
        plain = np.column_stack([np.log(np.array([predicted[n] for n in nights]) + FLOOR), doy])
        report[name] = {"nights": len(nights), "years": sorted(set(int(y) for y in years))}
        for kind in KINDS:
            obs = np.array([observed[n][kind] for n in nights])
            y = np.log(obs + FLOOR)
            base = held_out(plain, y, years)
            row = {"per_trap_night": float(obs.mean()), "timing": spearman(obs, base),
                   "beyond_the_calendar": beyond_calendar(nights, list(obs), list(np.exp(base)))}
            first_line = True
            for label, values in water.items():
                real, dummy = summaries(values, nights), summaries(values, nights, DUMMY_SHIFT)
                if real is None or dummy is None:
                    continue
                with_tide = held_out(np.column_stack([plain, real]), y, years)
                with_dummy = held_out(np.column_stack([plain, dummy]), y, years)
                gain = spearman(obs, with_tide) - row["timing"]
                low, high = gain_range(obs, base, with_tide, months)
                dummy_gain = spearman(obs, with_dummy) - row["timing"]
                beyond = beyond_calendar(nights, list(obs), list(np.exp(with_tide))) - row["beyond_the_calendar"]
                row[label] = {"gain": gain, "range": [low, high], "dummy": dummy_gain, "beyond_gain": beyond}
                verdicts.append((name, kind, label, gain, low, dummy_gain))
                lead = (f"{name:<16}{kind:<27}{len(nights):>7}{obs.mean():>10.1f}{row['timing']:>+8.2f}"
                        f"{row['beyond_the_calendar']:>+8.2f}" if first_line else " " * 76)
                print(f"{lead}   {label:<17}{gain:>+6.2f}{f'{low:+.2f} to {high:+.2f}':>17}{dummy_gain:>+7.2f}{beyond:>+13.2f}")
                first_line = False
            report[name][kind] = row
    # A tide effect worth having: the gain is above 0.02, its range stays above zero and it beats its dummy.
    real = [v for v in verdicts if v[1] == KINDS[0] and v[3] > 0.02 and v[4] > 0.0 and v[3] - v[5] > 0.02]
    report["passes"] = [list(v[:3]) for v in real]
    print(f"\nsalt-marsh rows where the tide passes (gain above 0.02, range above zero, better than its dummy): {len(real)} of "
          f"{sum(1 for v in verdicts if v[1] == KINDS[0])}")
    out = HERE / "results" / "salt_marsh_tide_test.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
