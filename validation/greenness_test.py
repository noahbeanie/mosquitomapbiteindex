"""Does green land in a dry climate say where the mosquitoes are? Satellite greenness as an input.

The model is furthest below the traps in dry places whose water comes from somewhere
else. Land that stays green through a dry summer is being watered, so greenness seen
from a satellite (fetch_greenness.py) might stand in for the irrigation the weather
cannot show. Two ways it could help are tested, each as an addition to the packaged
design and each scored only at places left out of training:

  where    how green a place is in summer, one number per place (the mean of the
           vegetation index over a square 10 km across, June to September, five
           summers), given to the set of trees that sees the climate normals. It
           could raise the level of a green place in a dry climate. A second number,
           the share of the square that is well vegetated, is tried beside it.
  when     how green it is now, how that has changed over a month and how it compares
           with the same weeks of other years, given to the weather-only trees as the
           river is. It could time the mosquitoes that follow irrigation.

Tests:

  A  wildland   NEON sites, a fifth held out at a time
  B  towns      trees fitted on every NEON site, run on town networks they never saw
  C  towns      "when" alone, town by town with years held out, as water_source_test.py
                screens an input: small trees on the weather-only model's value and
                the day of the year, with and without greenness night by night, and
                with the same greenness read a year earlier as a dummy

"When" needs every place's full record, which takes hours to fetch. A and B test it
only if the NEON sites' records are on disk; C needs the towns' records alone, and
is the cheaper first look. It found nothing, so the NEON records were not fetched.

What came of it: nothing was adopted. Greenness did not do what it was fetched for:
the dry towns are not green, and their level did not move. It did help the flood
guild rank held-out NEON sites, and it brought the flood guild's level closer to
the traps in 10 town networks of 13, though much of that was a shift most towns
shared. Counting the whole catch and setting the shared shift aside, a network sat
about a fifth of a doubling closer to the others (part B); single trap sites did
not (trap_level_test.py, tried with greenness packaged). That is too little, on one
measure of two, to add an outside service to every run; docs/SCIENCE.md 5.18 has
the reasoning.

    python validation/fetch_greenness.py --summers    # enough for "where"
    python validation/fetch_greenness.py              # the towns' full records, for C
    python validation/greenness_test.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import learned  # noqa: E402

from fetch_greenness import load, saved  # noqa: E402
from florida_districts_test import NIGHT_HOURS  # noqa: E402
from neon_common import load_sites  # noqa: E402
from river_input_test import town_frames  # noqa: E402
from town_networks_test import GUILDS, MIN_CATCH, scores  # noqa: E402
from train_abundance import FLOOR, SETTINGS, build_table, evaluate, matrix  # noqa: E402

WHERE = ["green_summer"]           # the mean alone
SHARE = "green_summer_share"       # tried beside it
WHEN = ["green_now", "green_change", "green_against_normal"]
SUMMER_MONTHS = (6, 7, 8, 9)
COMPOSITE_DAYS = 16     # a composite is the best view of the 16 days from its date
MISSING = -9.0
MIN_COMPOSITES = 15     # a year with fewer is not a full record
WHOLE_FLOOR = 0.5       # mosquitoes per trap-night added to both sides of a whole-catch ratio, as in trap_level_test.py


def nightly(record: Dict[date, Dict[str, float]], nights: Sequence[date]) -> np.ndarray:
    """Greenness as known on each night: the last composite that had finished, its change, and its departure from normal."""
    days = sorted(record)
    by_year: Dict[int, int] = defaultdict(int)
    for day in days:
        by_year[day.year] += 1
    full = {year for year, n in by_year.items() if n >= MIN_COMPOSITES}
    normal: Dict[int, List[float]] = defaultdict(list)   # by position in the year
    for day in days:
        if day.year in full:
            normal[(day.timetuple().tm_yday - 1) // COMPOSITE_DAYS].append((day.year, record[day]["mean"]))
    out = np.full((len(nights), len(WHEN)), MISSING)
    for i, night in enumerate(nights):
        finished = [d for d in days if d + timedelta(days=COMPOSITE_DAYS) <= night and (night - d).days <= 3 * COMPOSITE_DAYS]
        if not finished:
            continue
        last = finished[-1]
        out[i, 0] = record[last]["mean"]
        before = [d for d in days if 24 <= (last - d).days <= 40]
        if before:
            out[i, 1] = record[last]["mean"] - record[before[-1]]["mean"]
        others = [v for year, v in normal[(last.timetuple().tm_yday - 1) // COMPOSITE_DAYS] if year != last.year]
        if len(others) >= 2:
            out[i, 2] = record[last]["mean"] - float(np.mean(others))
    return out


def add_columns(table: pd.DataFrame, places: Sequence[str], nights: Sequence[date]) -> pd.DataFrame:
    """The greenness columns for each row: the place's summer mean and share, and greenness night by night.

    MISSING where there is none. The summer numbers are read from the kept tables
    (validation/data/), the nightly ones from the fetched records.
    """
    static = WHERE + [SHARE]
    values = np.full((len(table), len(static) + len(WHEN)), MISSING)
    places, nights = np.array(places), list(nights)
    summers = {**{f"neon {k}": v for k, v in saved("neon").items()}, **saved("town")}
    for place in sorted(set(places)):
        rows = np.flatnonzero(places == place)
        for j, name in enumerate(static):
            values[rows, j] = summers.get(place, {}).get(name, MISSING)
        values[rows, len(static):] = nightly(load(place), [nights[i] for i in rows])
    return table.assign(**{name: values[:, j] for j, name in enumerate(static + WHEN)})


def base_lists(guild: str) -> List[List[str]]:
    """The packaged design, which greenness is added to: the river goes with the flood guild's weather-only trees."""
    return learned.river_members(guild) if guild in learned.RIVER_GUILDS else [list(m) for m in learned.GUILD_MEMBERS[guild]]


def predict(train: pd.DataFrame, test: pd.DataFrame, guild: str, weather: Sequence[str] = (),
            climate: Sequence[str] = ()) -> np.ndarray:
    """Catch at the test rows: the mean of the weather-only trees (plus `weather`) and the climate trees (plus `climate`)."""
    first, second = base_lists(guild)
    logs = []
    for names in (first + list(weather), second + list(climate)):
        trees = HistGradientBoostingRegressor(**SETTINGS).fit(matrix(train, guild, names), np.log(train[guild].to_numpy() + FLOOR))
        logs.append(trees.predict(matrix(test, guild, names)))
    return np.exp(np.mean(logs, axis=0)) - FLOOR


def held_out_sites(table: pd.DataFrame, guild: str, **extra) -> np.ndarray:
    out = np.zeros(len(table))
    for train, test in GroupKFold(n_splits=5).split(table, groups=table["site"].to_numpy()):
        out[test] = np.log(predict(table.iloc[train], table.iloc[test], guild, **extra) + FLOOR)
    return out


def town_by_town(report: Dict) -> None:
    """C. Does greenness night by night say anything the weather-only model and the calendar do not?"""
    from water_source_test import FLOOR as SMALL, MIN_YEARS, frames, gain_range, held_out
    from neon_common import spearman

    report["when_town_by_town"] = {}
    gains: Dict[str, List] = defaultdict(list)
    print("\nC. When, town by town, years held out\n")
    print(f"{'':<30}{'':<11}{'nights':>7}{'timing':>8}{'gain':>7}{'range':>17}{'dummy':>7}")
    for name, frame in frames().items():
        nights = list(frame["night"])
        years = np.array([n.year for n in nights])
        record = load(name)
        real = nightly(record, nights)
        dummy = nightly(record, [n - timedelta(days=364) for n in nights])
        if len(set(years)) < MIN_YEARS or (real == MISSING).any(axis=1).mean() > 0.2 or (dummy == MISSING).any(axis=1).mean() > 0.2:
            continue
        months = np.array([n.year * 12 + n.month for n in nights])
        doy = np.array([n.timetuple().tm_yday for n in nights], dtype=float)
        report["when_town_by_town"][name] = {}
        for g in GUILDS:
            if frame[g].mean() * NIGHT_HOURS < MIN_CATCH:
                continue
            obs = frame[g].to_numpy()
            y = np.log(obs + SMALL)
            plain = np.column_stack([np.log(frame[f"packaged_{g}"].to_numpy() + SMALL), doy])
            base = held_out(plain, y, years)
            with_input = held_out(np.column_stack([plain, real]), y, years)
            with_dummy = held_out(np.column_stack([plain, dummy]), y, years)
            timing = spearman(obs, base)
            gain, fake = spearman(obs, with_input) - timing, spearman(obs, with_dummy) - timing
            low, high = gain_range(obs, base, with_input, months)
            report["when_town_by_town"][name][g] = {"nights": len(frame), "timing": timing, "gain": gain,
                                                    "range": [low, high], "dummy": fake}
            gains[g].append((gain, fake))
            print(f"{name[:29]:<30}{g:<11}{len(frame):>7}{timing:>+8.2f}{gain:>+7.2f}{f'{low:+.2f} to {high:+.2f}':>17}{fake:>+7.2f}")
    if not gains:
        print("the towns' full records are not on disk")
        return
    print()
    for g, pairs in gains.items():
        real, fake = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        block = {"networks": len(pairs), "median_gain": float(np.median(real)), "median_dummy": float(np.median(fake)),
                 "beat_dummy": int((real - fake > 0.02).sum())}
        report["summary"][f"when, town by town / {g}"] = block
        print(f"{g:<11}{len(pairs):>3} networks   median gain {block['median_gain']:+.3f}   dummy {block['median_dummy']:+.3f}   "
              f"beat it in {block['beat_dummy']}")


def main() -> None:
    report: Dict = {"wildland": {}, "towns": {}, "summary": {}}
    neon = build_table()
    neon = add_columns(neon, [f"neon {s}" for s in neon["site"]],
                       [date.fromisoformat(d) - timedelta(days=1) for d in neon["date"]])
    lats = {s.key: s.lat for s in load_sites()}
    has_where = neon["green_summer"] != MISSING
    has_when = (neon["green_now"] != MISSING) & (neon["green_against_normal"] != MISSING)
    variants = {"without": {}}
    if has_where.mean() > 0.9:
        variants["where: the mean"] = {"climate": WHERE}
        variants["where: mean and share"] = {"climate": WHERE + [SHARE]}
    if has_when.mean() > 0.8:
        variants["when: greenness now"] = {"weather": WHEN}
        variants["where and when"] = {"weather": WHEN, "climate": WHERE}
    print(f"{len(neon)} NEON site-nights; summer greenness for {int(neon.loc[has_where, 'site'].nunique())} of "
          f"{neon['site'].nunique()} sites; greenness night by night for {has_when.mean():.0%} of nights")
    if has_when.mean() <= 0.8:
        print('the NEON sites\' full records are not on disk, so "when" is not tested here')

    print("\nA. Wildland: NEON sites held out\n")
    print(f"{'':<12}{'':<26}{'within site':>12}{'warm season':>13}{'between sites':>15}{'level, median':>15}{'worst tenth':>13}")
    for g in GUILDS:
        report["wildland"][g] = {}
        for label, extra in variants.items():
            s = evaluate(neon, g, held_out_sites(neon, g, **extra), lats)
            report["wildland"][g][label] = s
            print(f"{g:<12}{label:<26}{s['within_site']:>+12.2f}{s['warm_season']:>+13.2f}{s['between_sites']:>+15.2f}"
                  f"{s['level_error_doublings_median']:>15.2f}{s['level_error_doublings_p90']:>13.2f}")

    towns = town_frames()
    print("\nB. Towns, by trees fitted on NEON alone\n")
    print(f"{'':<30}{'':<6}{'':<11}{'':<26}{'timing':>8}{'beyond':>8}{'level':>7}")
    gaps: Dict[str, List[float]] = defaultdict(list)
    timing: Dict[str, List[float]] = defaultdict(list)
    whole: Dict[str, Dict[str, float]] = {}   # per CO2 network: the whole catch, and the model's with and without
    candidate = list(variants)[1] if len(variants) > 1 else None   # the mean alone, for the flood guild
    for kind, frames in towns.items():
        for name, frame in frames.items():
            frame = add_columns(frame, [name] * len(frame), list(frame["night"]))
            report["towns"].setdefault(name, {})
            for g in GUILDS:
                wanted = frame[g].mean() * NIGHT_HOURS >= MIN_CATCH
                for label, extra in variants.items():
                    if any(((frame[n] == MISSING).mean() > 0.2) for names in extra.values() for n in names):
                        continue
                    counts = kind == "CO2 traps" and (label == "without" or (label == candidate and g == "floodwater"))
                    if not wanted and not counts:
                        continue
                    prediction = predict(neon, frame, g, **extra)
                    if counts:
                        totals = whole.setdefault(name, defaultdict(float))
                        if label == "without":
                            totals["traps"] += float(frame[g].mean()) * NIGHT_HOURS
                            totals["without"] += float(prediction.mean()) * NIGHT_HOURS
                            if g != "floodwater":
                                totals["with"] += float(prediction.mean()) * NIGHT_HOURS
                        else:
                            totals["with"] += float(prediction.mean()) * NIGHT_HOURS
                    if not wanted:
                        continue
                    s = scores(frame, g, prediction)
                    report["towns"][name][f"{g}, {kind}, {label}"] = s
                    timing[f"{g} / {label}"].append(s["timing"])
                    if kind == "CO2 traps":
                        gaps[f"{g} / {label}"].append(abs(s["level_doublings"]))
                    level = f"{s['level_doublings']:>+7.1f}" if kind == "CO2 traps" else ""
                    print(f"{name[:29]:<30}{kind[:5]:<6}{g:<11}{label:<26}{s['timing']:>+8.2f}{s['beyond_the_calendar']:>+8.2f}{level}")
    print("\nOver the towns: median timing, and the mean and median size of the level error on CO2 networks\n")
    for key in sorted(timing):
        t, lv = np.array(timing[key]), np.array(gaps.get(key, [np.nan]))
        report["summary"][key] = {"series": int(len(t)), "timing_median": float(np.median(t)),
                                  "level_error_mean": float(np.mean(lv)), "level_error_median": float(np.median(lv))}
        print(f"{key:<40}{len(t):>3} series   timing {np.median(t):+.3f}   level error {np.mean(lv):.2f} mean, {np.median(lv):.2f} median")

    print("\nNetwork by network, CO2 traps: the level error with summer greenness against without.\n"
          "The range holds nine redraws of the networks in ten; the spread is about the networks\' median gap,\n"
          "which is what is left once an offset shared by every town is set aside.\n")
    rng = np.random.default_rng(0)
    for g in GUILDS:
        for label in list(variants)[1:]:
            pairs = [(d[f"{g}, CO2 traps, without"]["level_doublings"], d[f"{g}, CO2 traps, {label}"]["level_doublings"])
                     for d in report["towns"].values() if f"{g}, CO2 traps, {label}" in d]
            if len(pairs) < 4:
                continue
            was, now = np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])
            change = np.abs(now) - np.abs(was)
            redraws = [change[rng.integers(0, len(change), len(change))].mean() for _ in range(4000)]
            spread = lambda v: float(np.mean(np.abs(v - np.median(v))))   # noqa: E731
            block = {"networks": len(pairs), "level_error_was": float(np.abs(was).mean()), "level_error_now": float(np.abs(now).mean()),
                     "change": float(change.mean()), "range": [float(np.percentile(redraws, 5)), float(np.percentile(redraws, 95))],
                     "closer": int((change < -0.1).sum()), "further": int((change > 0.1).sum()),
                     "spread_was": spread(was), "spread_now": spread(now)}
            report["summary"][f"{g} / {label} / network by network"] = block
            print(f"{g:<11}{label:<26}{len(pairs):>3} networks   {block['level_error_was']:.2f} to {block['level_error_now']:.2f} "
                  f"({block['change']:+.2f}; {block['range'][0]:+.2f} to {block['range'][1]:+.2f})   closer in {block['closer']}, "
                  f"further in {block['further']}   spread {block['spread_was']:.2f} to {block['spread_now']:.2f}")
    if candidate and whole:
        print("\nThe whole catch, CO2 networks: all four guilds together, with summer greenness given to the flood\n"
              "guild alone. \"Against the other towns\" is how far a network's gap is from the other networks' median gap.\n")
        names = sorted(whole)
        gap = {key: np.array([np.log2((whole[n][key] + WHOLE_FLOOR) / (whole[n]["traps"] + WHOLE_FLOOR)) for n in names])
               for key in ("without", "with")}
        apart = {key: np.array([abs(v[i] - np.median(np.delete(v, i))) for i in range(len(v))]) for key, v in gap.items()}
        change = apart["with"] - apart["without"]
        redraws = [change[rng.integers(0, len(change), len(change))].mean() for _ in range(4000)]
        block = {"networks": len(names), "gap_size_without": float(np.abs(gap["without"]).mean()),
                 "gap_size_with": float(np.abs(gap["with"]).mean()),
                 "against_other_towns_without": float(apart["without"].mean()), "against_other_towns_with": float(apart["with"].mean()),
                 "change": float(change.mean()), "range": [float(np.percentile(redraws, 5)), float(np.percentile(redraws, 95))],
                 "closer": int((change < -0.1).sum()), "further": int((change > 0.1).sum()),
                 "by_network": {n: [float(gap["without"][i]), float(gap["with"][i])] for i, n in enumerate(names)}}
        report["summary"]["whole catch"] = block
        print(f"size of the gap {block['gap_size_without']:.2f} to {block['gap_size_with']:.2f};   against the other towns "
              f"{block['against_other_towns_without']:.2f} to {block['against_other_towns_with']:.2f} "
              f"({block['change']:+.2f}; {block['range'][0]:+.2f} to {block['range'][1]:+.2f})   closer in {block['closer']}, "
              f"further in {block['further']}")
        print("   " + "  ".join(f"{n.split(',')[0][:10]} {a:+.1f}>{b:+.1f}" for n, (a, b) in block["by_network"].items()))
    town_by_town(report)
    out = HERE / "results" / "greenness_test.json"
    out.write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
