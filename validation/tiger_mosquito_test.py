"""The Asian tiger mosquito counted on people: when it bites, and where it is the backyard mosquito.

The container guild's time-of-day curve was fitted to hourly trap catches in Miami
and Brownsville (fit_diel.py), nine in ten of them Aedes aegypti, the yellow fever
mosquito. Over most of the eastern United States the backyard day biter is a
different species, Aedes albopictus, the Asian tiger mosquito. Two studies counted
it on people round the clock (validation/data/human_biting.csv):

  Unlu et al. 2021   yards in Trenton, New Jersey and Edgewater, Florida: mosquitoes
                     swept from around a standing person at sunrise, solar noon,
                     sunset and solar midnight
  Yin et al. 2019    parks and yards in Guangzhou, China: mosquitoes coming to a
                     person inside a double net, a quarter of every hour

A. When. Each curve is scored by overlap: the share of the catch it puts in the right
   time slot, where 1 is perfect. The curve is multiplied by a response to each
   hour's temperature, and for traps by the wind and rain terms, exactly as in the
   index. Compared:

     the yellow fever curve   the container curve in guilds.py, from the two-city traps
     no curve                 the same activity at every hour
     fitted elsewhere         a curve fitted to the people of one study and scored on
                              the other, both ways round
     the tiger curve          guilds.TIGER_DIEL, a fit to the people of both studies,
                              scored on four series it was not fitted to: New Jersey
                              in autumn, a rotating trap in the same yards, the tiger
                              mosquito in the Brownsville traps, and bites reported
                              through a phone app in Catalonia

   Two temperature responses are compared throughout: the laboratory biting-rate
   curve of Ae. aegypti, which the container guild uses, and the response Yin et
   al. measured on people in the field, which peaks at 26.5 C and falls away in
   heat (activity.tiger_thermal).

B. Where. The published county table of where each species is established
   (ranges.py; Monaghan et al. 2019) is compared with what the town trap networks
   caught (fetch_vecdyn.py keeps species totals for every dataset): does the table
   say which networks catch container Aedes at all, and which of the two species?

    python validation/fetch_weather.py     # once, for the hourly weather
    python validation/tiger_mosquito_test.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import activity, astro, openmeteo, ranges  # noqa: E402
from mosquitomap.guilds import CONTAINER, SETTINGS, TIGER_DIEL, DielPattern  # noqa: E402

import fit_diel  # noqa: E402
from human_biting_test import load  # noqa: E402
from neon_common import spearman  # noqa: E402

SHELTER = SETTINGS["suburban"].shelter
PLACES = {"trenton": (40.22, -74.76, "America/New_York"), "edgewater": (28.99, -80.90, "America/New_York"),
          "guangzhou": (23.19, 113.33, "Asia/Shanghai"), "barcelona": (41.39, 2.17, "Europe/Madrid"),
          "brownsville": (25.90, -97.50, "America/Chicago")}
TIMES = ("sunrise", "noon", "sunset", "midnight")
SIX_HOURS = (range(5, 11), range(11, 17), range(17, 23), (23, 0, 1, 2, 3, 4))      # the rotating trap's periods
WORDS = {"Morning": range(6, 12), "Midday": range(12, 15), "Afternoon": range(15, 21),
         "Night": tuple(range(21, 24)) + tuple(range(0, 6))}                      # our guess at the app's words
TRAP_SHAPES = (CONTAINER.diel.dusk[1], CONTAINER.diel.dusk[2], CONTAINER.diel.dawn[1], CONTAINER.diel.dawn[2])
NJ_PEAK_MOSQUITOES = 700    # about how many of New Jersey's 808 were caught in the peak season
MIN_CAUGHT = 20000          # part B: a network with fewer mosquitoes on record is left out
CAUGHT = 10                 # a network "caught container Aedes" with at least this many on record
SPECIES_MIN = 20            # and its split between the two species is scored with at least this many


def lab(temp: np.ndarray) -> np.ndarray:
    """The container guild's laboratory biting-rate curve (Ae. aegypti), by hour."""
    return np.array([activity.thermal_factor(CONTAINER, float(t)) for t in temp])


def field(temp: np.ndarray) -> np.ndarray:
    """The response measured on people in Guangzhou."""
    return np.array([activity.tiger_thermal(float(t)) for t in temp])


THERMAL: Dict[str, Callable[[np.ndarray], np.ndarray]] = {"laboratory curve": lab, "measured on people": field}

_weather: Dict[Tuple[str, int], Dict[float, object]] = {}


def weather(place: str, year: int) -> Dict[float, object]:
    if (place, year) not in _weather:
        path = HERE / "cache" / f"{place}_{year}.json"
        _weather[(place, year)] = {h.time.timestamp(): h for h in openmeteo.parse(json.loads(path.read_text()))}
    return _weather[(place, year)]


class Samples:
    """The instants a study sampled, each in a time slot, with what a curve needs at each."""

    def __init__(self, place: str, trap: bool):
        self.place, self.trap = place, trap
        self._rows: List[Tuple[float, ...]] = []

    def add(self, slot: int, ts: float, weight: float = 1.0) -> None:
        lat, lon, _ = PLACES[self.place]
        hour = weather(self.place, datetime.fromtimestamp(ts, timezone.utc).year).get(ts - ts % 3600.0)
        if hour is None:
            return
        elevation = astro.solar_elevation(ts, lat, lon)
        shared = activity.wind_factor(hour.wind_ms, SHELTER) * activity.rain_factor(hour.precip_mm) if self.trap else 1.0
        self._rows.append((slot, min(1.0, max(0.0, (elevation + 6.0) / 12.0)),
                           activity._hours_from_nearest(ts, lat, lon, 1), activity._hours_from_nearest(ts, lat, lon, 0),
                           hour.temp_c, shared * weight))

    def done(self) -> "Samples":
        table = np.array(self._rows)
        self.slot = table[:, 0].astype(int)
        self.daylight, self.from_sunset, self.from_sunrise, self.temp, self.weight = table[:, 1:].T
        self.slots = int(self.slot.max()) + 1
        self._thermal: Dict[str, np.ndarray] = {}
        return self

    def share(self, theta: Sequence[float], thermal: str) -> np.ndarray:
        """Share of the catch a curve puts in each slot."""
        if thermal not in self._thermal:
            self._thermal[thermal] = THERMAL[thermal](self.temp) if thermal in THERMAL else np.ones_like(self.temp)
        day, night, dusk_h, dusk_c, dusk_s, dawn_h, dawn_c, dawn_s = theta
        level = (self.daylight * day + (1.0 - self.daylight) * night
                 + dusk_h * np.exp(-0.5 * ((self.from_sunset - dusk_c) / dusk_s) ** 2)
                 + dawn_h * np.exp(-0.5 * ((self.from_sunrise - dawn_c) / dawn_s) ** 2))
        total = np.bincount(self.slot, weights=level * self._thermal[thermal] * self.weight, minlength=self.slots)
        return total / total.sum()


def days(first: date, last: date) -> List[date]:
    return [first + timedelta(days=k) for k in range((last - first).days + 1)]


def by_the_sun(place: str, first: date, last: date) -> Samples:
    """The hour centred on sunrise, solar noon, sunset and twelve hours after solar noon, every day."""
    lat, lon, _ = PLACES[place]
    out = Samples(place, trap=False)
    for day in days(first, last):
        noon = datetime(day.year, day.month, day.day, 12, tzinfo=timezone.utc).timestamp() - lon / 15.0 * 3600.0
        rise, sset = astro.sun_events(astro.solar_day_index(noon, lon), lat, lon)
        for slot, centre in enumerate((rise, 0.5 * (rise + sset), sset, 0.5 * (rise + sset) + 12 * 3600.0)):
            for minutes in (-22.5, -7.5, 7.5, 22.5):
                out.add(slot, centre + minutes * 60.0)
    return out.done()


def by_the_clock(place: str, which: Sequence[date], slots: Sequence[Sequence[int]], trap: bool,
                 minutes: Sequence[float] = (7.5, 22.5, 37.5, 52.5),
                 weight: Optional[Callable[[date], float]] = None) -> Samples:
    """Lists of local clock hours, every day; ``minutes`` are the instants sampled inside each hour."""
    tz = ZoneInfo(PLACES[place][2])
    out = Samples(place, trap)
    for day in which:
        w = 1.0 if weight is None else weight(day)
        for slot, hours in enumerate(slots):
            for hour in hours:
                start = (datetime.combine(day, datetime.min.time(), tz) + timedelta(hours=hour)).timestamp()
                for m in minutes:
                    out.add(slot, start + m * 60.0, w)
    return out.done()


def catalonia() -> Optional[np.ndarray]:
    """Bites reported outdoors, June to September, weighted by the chance each was a tiger mosquito."""
    path = HERE / "cache" / "mosquito_alert" / "bites.csv"
    if not path.exists():
        return None
    bites = {w: 0.0 for w in WORDS}
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as handle:
        for r in csv.DictReader(handle, delimiter=";"):
            if r["b_location"] == "Outdoors" and r["date"][3:5] in ("06", "07", "08", "09") and r["b_time"] in bites:
                bites[r["b_time"]] += float(r["b_count"] or 1.0) * float((r["prob_tiger"] or "0").replace(",", "."))
    return np.array([bites[w] for w in WORDS])


def series() -> Dict[str, Tuple[Samples, np.ndarray, str]]:
    """Every series: its samples, its counts by slot, and whether it is people, a trap or reports."""
    data = load()
    unlu, yin = data["unlu2021"], data["yin2019"]
    four = lambda name: np.array([unlu[name][t] for t in TIMES])  # noqa: E731
    hourly = lambda name: np.array([yin[name][str(h)] for h in range(24)])  # noqa: E731
    caught_2017 = {m: yin["guangzhou_2017_day"][str(m)] + yin["guangzhou_2017_night"][str(m)] for m in range(4, 12)}
    caught_2018 = sum(yin["guangzhou_2018_day"].values()) + sum(yin["guangzhou_2018_night"].values())
    quarter = (2.5, 7.5, 12.5)     # the first quarter of each hour
    every_hour = [[h] for h in range(24)]
    sites, months = hourly("guangzhou_sites_2018"), hourly("guangzhou_months_2017")
    peak = four("nj_people_peak")
    out = {
        "Guangzhou people, June-July": (
            by_the_clock("guangzhou", days(date(2018, 6, 1), date(2018, 7, 31)), every_hour, False, quarter),
            sites / sites.sum() * caught_2018, "people"),
        "Guangzhou people, April-November": (
            by_the_clock("guangzhou", days(date(2017, 4, 1), date(2017, 11, 30)), every_hour, False, quarter,
                         weight=lambda day: caught_2017[day.month]),
            months / months.sum() * sum(caught_2017.values()), "people"),
        "New Jersey people, summer": (by_the_sun("trenton", date(2013, 7, 25), date(2013, 9, 19)),
                                      peak / peak.sum() * NJ_PEAK_MOSQUITOES, "people"),
        "Florida people": (by_the_sun("edgewater", date(2013, 7, 15), date(2013, 9, 30)), four("fl_people"), "people"),
        "New Jersey people, autumn": (by_the_sun("trenton", date(2013, 9, 22), date(2013, 10, 22)),
                                      four("nj_people_late"), "people"),
        "New Jersey rotating trap": (by_the_clock("trenton", days(date(2013, 7, 3), date(2013, 10, 22)), SIX_HOURS, True, (30.0,)),
                                     four("nj_rotator"), "trap"),
    }
    with open(HERE / "data" / "wilke2023_hourly_counts.csv", newline="") as handle:
        tiger = next(np.array([float(r[f"h{h:02d}"]) for h in range(24)]) for r in csv.DictReader(handle)
                     if r["site"] == "brownsville" and r["species"] == "Aedes albopictus")
    # A label in that table is the hour the bag was collected, so label h holds the catch from h-1 to h.
    out["Brownsville traps, tiger mosquito"] = (
        by_the_clock("brownsville", days(fit_diel.FIRST, fit_diel.LAST), [[h - 1] for h in range(24)], True), tiger, "trap")
    reports = catalonia()
    if reports is not None:
        out["Catalonia, bites reported"] = (
            by_the_clock("barcelona", days(date(2023, 6, 1), date(2023, 9, 30)), list(WORDS.values()), False, (30.0,)),
            reports, "reports")
    return out


FITTED_ON = ("Guangzhou people, June-July", "Guangzhou people, April-November", "New Jersey people, summer", "Florida people")
HELD_OUT = ("New Jersey people, autumn", "New Jersey rotating trap", "Brownsville traps, tiger mosquito",
            "Catalonia, bites reported")


def overlap(share: np.ndarray, counts: np.ndarray) -> float:
    return float(1.0 - 0.5 * np.abs(share - counts / counts.sum()).sum())


FLAT = [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]


def fit(training: Sequence[Tuple[Samples, np.ndarray]], thermal: str) -> List[float]:
    """All eight numbers of a curve, by maximum likelihood (fit_diel's search)."""
    def loss(theta: np.ndarray) -> float:
        return sum(fit_diel.neg_log_likelihood(s.share(theta, thermal), c) for s, c in training)
    return list(min((fit_diel._search(loss, start) for start in fit_diel.STARTS), key=loss))


def fit_levels(training: Sequence[Tuple[Samples, np.ndarray]], thermal: str) -> List[float]:
    """Day, night and morning levels only, where four times of day cannot place the peaks.

    The evening peak's height is the scale; where the two peaks sit and how wide they
    are is taken from the two-city traps.
    """
    dusk_c, dusk_s, dawn_c, dawn_s = TRAP_SHAPES

    def full(p: np.ndarray) -> List[float]:
        return [p[0], p[1], 1.0, dusk_c, dusk_s, p[2], dawn_c, dawn_s]

    def loss(p: np.ndarray) -> float:
        return sum(fit_diel.neg_log_likelihood(s.share(full(p), thermal), c) for s, c in training)

    best: Optional[Tuple[float, np.ndarray]] = None
    for start in ([0.3, 0.3, 0.5], [1.0, 0.5, 1.0], [0.1, 0.1, 0.3], [2.0, 1.0, 2.0]):
        p, step = np.array(start), np.full(3, 0.2)
        value = loss(p)
        while step.max() > 1e-3:
            improved = False
            for i in range(3):
                for sign in (1.0, -1.0):
                    trial = p.copy()
                    trial[i] = min(20.0, max(0.0, trial[i] + sign * step[i]))
                    v = loss(trial)
                    if v < value - 1e-9:
                        p, value, improved = trial, v, True
            if not improved:
                step *= 0.5
        if best is None or value < best[0]:
            best = (value, p)
    return full(best[1])


def reference_day() -> np.ndarray:
    """Instants through one midsummer day at 38 N, every six minutes."""
    start = datetime(2023, 7, 1, 5, tzinfo=timezone.utc).timestamp()   # about local midnight at 77 W
    return start + np.arange(240) * 360.0


def levels(pattern: DielPattern) -> np.ndarray:
    return np.array([activity.diel_at(pattern, float(ts), 38.0, -77.0) for ts in reference_day()])


def as_pattern(theta: Sequence[float]) -> DielPattern:
    """Scaled so the curve's highest point on a midsummer day is 1, and rounded."""
    raw = DielPattern(theta[0], theta[1], tuple(theta[2:5]), tuple(theta[5:8]))
    top = float(levels(raw).max())
    r = lambda x: round(float(x), 2)  # noqa: E731
    return DielPattern(day=r(theta[0] / top), night=r(theta[1] / top), dusk=(r(theta[2] / top), r(theta[3]), r(theta[4])),
                       dawn=(r(theta[5] / top), r(theta[6]), r(theta[7])))


def score_all(data: Dict, theta: Sequence[float], thermal: str) -> Dict[str, float]:
    return {name: overlap(s.share(theta, thermal), counts) for name, (s, counts, _) in data.items()}


def show(data: Dict, rows: Sequence[Tuple[str, Dict[str, float]]], names: Sequence[str]) -> None:
    print(f"   {'':<36}" + "".join(f"{label:>20}" for label, _ in rows))
    for name in names:
        if name in data:
            print(f"   {name:<36}" + "".join(f"{scores[name]:>20.2f}" for _, scores in rows))


def when(report: Dict) -> None:
    data = series()
    yellow = fit_diel.theta_of(CONTAINER.diel)
    tiger = fit_diel.theta_of(TIGER_DIEL)
    guangzhou = [n for n in FITTED_ON if n.startswith("Guangzhou")]
    american = [n for n in FITTED_ON if not n.startswith("Guangzhou")]
    block: Dict = {"mosquitoes": {n: float(c.sum()) for n, (_, c, _) in data.items() if n not in ("New Jersey people, autumn", "New Jersey rotating trap")}}

    print("A. When the tiger mosquito comes to people: overlap, 1 is perfect\n")
    print("1. The yellow fever curve, which the whole guild used before, against no curve at all (temperature: laboratory curve)\n")
    rows = [("yellow fever curve", score_all(data, yellow, "laboratory curve")), ("no curve", score_all(data, FLAT, "laboratory curve"))]
    show(data, rows, list(data))
    block["in_use"] = {label: scores for label, scores in rows}

    print("\n2. A curve fitted to the people of one study and scored on the people of the other\n")
    block["fitted_elsewhere"] = {}
    for thermal in THERMAL:
        there = fit([data[n][:2] for n in guangzhou], thermal)
        here = fit_levels([data[n][:2] for n in american], thermal)
        nj = fit_levels([data["New Jersey people, summer"][:2]], thermal)
        fl = fit_levels([data["Florida people"][:2]], thermal)
        got = {"Guangzhou people, June-July": overlap(data["Guangzhou people, June-July"][0].share(here, thermal), data["Guangzhou people, June-July"][1]),
               "Guangzhou people, April-November": overlap(data["Guangzhou people, April-November"][0].share(here, thermal),
                                                           data["Guangzhou people, April-November"][1]),
               "New Jersey people, summer": overlap(data["New Jersey people, summer"][0].share(there, thermal), data["New Jersey people, summer"][1]),
               "Florida people": overlap(data["Florida people"][0].share(there, thermal), data["Florida people"][1])}
        between = {"New Jersey people, summer": overlap(data["New Jersey people, summer"][0].share(fl, thermal), data["New Jersey people, summer"][1]),
                   "Florida people": overlap(data["Florida people"][0].share(nj, thermal), data["Florida people"][1])}
        block["fitted_elsewhere"][thermal] = {"other_continent": got, "other_state": between,
                                             "curve_from_guangzhou": fit_diel.as_dict(as_pattern(there)),
                                             "curve_from_the_two_states": fit_diel.as_dict(as_pattern(here))}
        print(f"   temperature: {thermal}")
        for name in FITTED_ON:
            tail = f"   from the other state alone {between[name]:.2f}" if name in between else ""
            print(f"     {name:<36} fitted on the other continent {got[name]:.2f}{tail}")
    base = block["in_use"]["yellow fever curve"]
    best = block["fitted_elsewhere"]["measured on people"]["other_continent"]
    print("\n   gain over the yellow fever curve, fitted on the other continent: "
          + ", ".join(f"{best[n] - base[n]:+.2f}" for n in FITTED_ON))

    print("\n3. The tiger curve: fitted to the people of both studies, scored on series it was not fitted to\n")
    block["tiger_curve"] = {}
    for thermal in THERMAL:
        joint = as_pattern(fit([data[n][:2] for n in FITTED_ON], thermal))
        block["tiger_curve"][thermal] = {"fit": fit_diel.as_dict(joint), "scores": score_all(data, fit_diel.theta_of(joint), thermal)}
        print(f"   fit, temperature {thermal}: {joint}")
    print(f"   in guilds.py:                              {TIGER_DIEL}\n")
    rows = [("yellow fever, lab", score_all(data, yellow, "laboratory curve")), ("no curve", score_all(data, FLAT, "measured on people")),
            ("tiger, lab", score_all(data, fit_diel.theta_of(as_pattern(fit([data[n][:2] for n in FITTED_ON], "laboratory curve"))), "laboratory curve")),
            ("tiger, on people", score_all(data, tiger, "measured on people"))]
    print("   fitted to:")
    show(data, rows, FITTED_ON)
    print("   not fitted to:")
    show(data, rows, HELD_OUT)
    block["packaged"] = {label: scores for label, scores in rows}

    # How the two curves spread a mosquito's day. Both peak at 1 (guilds.py), so the
    # tiger mosquito, nearly as busy all day as at its peak, bites more in a day.
    ratio = float(levels(TIGER_DIEL).sum() / levels(CONTAINER.diel).sum())
    block["daily_total_tiger_over_yellow_fever"] = ratio
    print(f"\n   with both curves peaking at 1, a midsummer day's total under the tiger curve is {ratio:.1f} times the yellow fever curve's")
    for label, pattern in (("yellow fever", CONTAINER.diel), ("tiger", TIGER_DIEL)):
        lv = levels(pattern)
        # the day starts near 01:00 local: the first two hours are the small hours, 13:00 to 15:00 spans solar noon
        block[f"levels_{label}"] = {"midday": float(lv[120:140].mean()), "small_hours": float(lv[:20].mean()), "peak": float(lv.max())}
        print(f"   {label:<13} level at midday {lv[120:140].mean():.2f}, in the small hours {lv[:20].mean():.2f}, at its peak {lv.max():.2f}")

    night = load()["yin2019"]
    seen = sum(night["guangzhou_2018_night"].values()) / (sum(night["guangzhou_2018_night"].values()) + sum(night["guangzhou_2018_day"].values()))
    block["guangzhou_share_caught_at_night"] = float(seen)
    print(f"\n   share of Guangzhou's females caught between sunset and sunrise, June-July: {seen:.0%}")

    held = [n for n in HELD_OUT if n in data]
    report["when"] = block
    report["scorecard"] = {
        "tiger mosquito on people, curve fitted on the other continent / overlap (median of 4)": [
            float(np.median([best[n] for n in FITTED_ON])), True],
        "tiger mosquito, series not fitted to / overlap (median)": [
            float(np.median([block["packaged"]["tiger, on people"][n] for n in held])), True],
        "tiger mosquito on people in a New Jersey autumn / overlap": [
            block["packaged"]["tiger, on people"]["New Jersey people, autumn"], True],
    }
    report["before"] = {
        "tiger mosquito on people, yellow fever curve / overlap (median of 4)": float(np.median([base[n] for n in FITTED_ON])),
        "tiger mosquito, series not fitted to, yellow fever curve / overlap (median)": float(np.median([base[n] for n in held])),
    }


def where(report: Dict) -> None:
    """The county table against what the town networks caught."""
    from fetch_vecdyn import FOLDER, catalogue
    from town_networks_test import centre

    caught: Dict[str, Counter] = defaultdict(Counter)
    entries: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for e in catalogue():
        path = FOLDER / f"{e['dataset']}_species.csv"
        if not path.exists():
            continue
        entries[e["network"]].append(e)
        with open(path, newline="") as handle:
            for r in csv.DictReader(handle):
                name = r["species"].lower()
                kind = "tiger" if "albopictus" in name else "yellow fever" if "aegypti" in name else "other"
                caught[e["network"]][kind] += float(r["total"] or 0.0)
    rows = []
    for name, counts in sorted(caught.items()):
        total = sum(counts.values())
        if total < MIN_CAUGHT:
            continue
        lat, lon = centre(entries[name])
        found = ranges.container_presence(lat, lon)
        if found is None:
            continue
        both = counts["tiger"] + counts["yellow fever"]
        rows.append({"network": name, "caught": total, "container": both, "share_container": both / total,
                     "share_tiger": counts["tiger"] / both if both >= SPECIES_MIN else None,
                     "table_yellow_fever": found[0], "table_tiger": found[1]})
    if not rows:
        print("\nB. Where: no network records on disk (fetch_vecdyn.py)")
        return
    print("\nB. Where: the county table against what the town trap networks caught\n")
    print(f"   {'network':<32}{'container Aedes on record':>27}{'of them tiger':>15}   table: {'yellow fever':>13}{'tiger':>7}{'tiger share':>13}")
    for r in rows:
        either = 1.0 - (1.0 - r["table_yellow_fever"]) * (1.0 - r["table_tiger"])
        r["table_either"] = either
        r["table_share_tiger"] = ranges.tiger_share(r["table_yellow_fever"], r["table_tiger"])
        tiger = "" if r["share_tiger"] is None else f"{r['share_tiger']:.0%}"
        print(f"   {r['network'][:31]:<32}{r['container']:>27,.0f}{tiger:>15}          {r['table_yellow_fever']:>13.2f}"
              f"{r['table_tiger']:>7.2f}{r['table_share_tiger']:>13.2f}")
    present = [r for r in rows if r["container"] >= CAUGHT]
    absent = [r for r in rows if r["container"] < CAUGHT]
    with_both = [r for r in rows if r["share_tiger"] is not None]
    block = {
        "networks": len(rows),
        "caught_container_aedes": len(present),
        "table_either_where_caught": float(np.median([r["table_either"] for r in present])) if present else None,
        "table_either_where_not": float(np.median([r["table_either"] for r in absent])) if absent else None,
        "presence_rank_correlation": spearman([r["share_container"] for r in rows], [r["table_either"] for r in rows]),
        "species_networks": len(with_both),
        "species_rank_correlation": spearman([r["share_tiger"] for r in with_both], [r["table_share_tiger"] for r in with_both])
        if len(with_both) >= 5 else None,
        "species_mean_error": float(np.mean([abs(r["share_tiger"] - r["table_share_tiger"]) for r in with_both])) if with_both else None,
        "rows": [{k: v for k, v in r.items() if k not in ("caught", "container")} for r in rows],
    }
    right = sum(1 for r in present if r["table_either"] >= 0.5) + sum(1 for r in absent if r["table_either"] < 0.5)
    block["presence_right"] = right
    print(f"\n   {len(present)} of {len(rows)} networks caught container Aedes. The table's chance that either species is established:"
          f" median {block['table_either_where_caught']:.2f} where they were caught, "
          + (f"{block['table_either_where_not']:.2f} where they were not" if absent else "no network without them"))
    print(f"   the table calls {right} of {len(rows)} networks correctly at an even chance; "
          f"rank correlation with the share of the catch {block['presence_rank_correlation']:+.2f}")
    if block["species_rank_correlation"] is not None:
        print(f"   which species, {len(with_both)} networks: rank correlation {block['species_rank_correlation']:+.2f}, "
              f"mean error in the tiger share {block['species_mean_error']:.2f}")
    report["where"] = block
    report["scorecard"]["container Aedes present or not, county table against network catches / share right"] = [
        right / len(rows), True]


def main() -> None:
    report: Dict = {}
    when(report)
    where(report)
    out = HERE / "results" / "tiger_mosquito_test.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
