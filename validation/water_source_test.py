"""Do tides and river levels explain what local weather misses? Town trap networks.

The model reads its water from the rain that fell on the spot. Two kinds of water
do not come that way: the tide over a salt marsh, and a river carrying snowmelt,
storm runoff or irrigation from somewhere else. This asks, for every town trap
network (town_networks_test.py), whether the daily record of either says anything
about the catch that the packaged model and the calendar do not already say.

Inputs, each summarised over three stretches before the night (the week before, the
one to three weeks before in which a brood grows up, and the weeks before that):

  tide, measured    highest water of the day at the nearest gauge (fetch_tides.py)
  tide, predicted   the same from the astronomical tide alone, known years ahead
  river, gauged     daily flow of the nearest large river (fetch_rivers.py), as its
                    rank in that river's own record, so that rivers can be compared
  river, modelled   the same from the global flood model, which a map could use
                    anywhere and which is forecast ahead

The test, network by network and guild by guild. Small trees predict the night's
catch from the packaged model's value and the day of the year, fitted on some years
and scored on the others. Then the same with one input added. The packaged model
is run here without its own river input, which this test led to (river_input_test.py),
so that the question stays what the weather alone leaves unexplained. Reported:

  timing            rank correlation with the catch on the years held out
  beyond calendar   the same after removing each side's normal for the week
  gain              timing with the input, less timing without
  range             nine in ten of 400 redraws of the months, for the gain
  dummy             the gain from the same input read a year earlier: it has the
                    same seasons and the same wobble, but cannot know this year's
                    tides or floods. A real effect beats its dummy.

This is a test of whether the signal is there at one place, with that place's own
catches to learn from. Carrying it to a place with no traps is a second question.

    python validation/fetch_tides.py
    python validation/fetch_rivers.py
    python validation/water_source_test.py
"""
from __future__ import annotations

import csv
import json
import sys
from bisect import bisect_right
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fetch_tides import slug  # noqa: E402
from fetch_vecdyn import catalogue, light_only  # noqa: E402
from florida_districts_test import NIGHT_HOURS, beyond_calendar  # noqa: E402
from neon_common import spearman  # noqa: E402
from town_networks_test import GUILDS, LIGHT_NIGHTLY, MIN_CATCH, MIN_NIGHTS, network_frame, saved_nightly  # noqa: E402

FLOOR = 0.01
STRETCHES = ((0, 6), (7, 21), (22, 49))   # days before the night: this week, the brood's weeks, before that
SOURCES = {"tide, measured": ("tides", "measured_m", False), "tide, predicted": ("tides", "predicted_m", False),
           "river, gauged": ("rivers", "gauged_m3s", True), "river, modelled": ("rivers", "modelled_m3s", True)}
SETTINGS = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=6, min_samples_leaf=15, l2_regularization=1.0,
                random_state=0)
MIN_YEARS = 3
REDRAWS = 400
DUMMY_SHIFT = 364   # days: a year earlier, to the same weekday


def series(folder: str, name: str, column: str) -> Dict[date, float]:
    path = HERE / "cache" / folder / f"{slug(name)}.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as handle:
        return {date.fromisoformat(r["day"]): float(r[column]) for r in csv.DictReader(handle) if r[column] != ""}


def as_rank(values: Dict[date, float]) -> Dict[date, float]:
    """Each day's flow as its rank in the whole record, 0 to 1."""
    ordered = sorted(values.values())
    return {day: bisect_right(ordered, v) / len(ordered) for day, v in values.items()}


def summaries(values: Dict[date, float], nights: List[date], shift: int = 0) -> Optional[np.ndarray]:
    """The highest value in each stretch before each night; None if the record misses most nights."""
    out = np.full((len(nights), len(STRETCHES)), np.nan)
    for i, night in enumerate(nights):
        for j, (near, far) in enumerate(STRETCHES):
            seen = [values[d] for k in range(near, far + 1)
                    if (d := night - timedelta(days=k + shift)) in values]
            if len(seen) >= 0.6 * (far - near + 1):
                out[i, j] = max(seen)
    return out if np.isfinite(out).all(axis=1).mean() >= 0.8 else None


def held_out(x: np.ndarray, y: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Predictions for each night from trees fitted on other years."""
    out = np.zeros(len(y))
    for train, test in GroupKFold(n_splits=min(len(set(years)), 5)).split(x, groups=years):
        out[test] = HistGradientBoostingRegressor(**SETTINGS).fit(x[train], y[train]).predict(x[test])
    return out


def gain_range(obs: np.ndarray, base: np.ndarray, with_input: np.ndarray, months: np.ndarray) -> Tuple[float, float]:
    """Where the gain in timing falls in nine redraws of the months in ten."""
    rng = np.random.default_rng(0)
    blocks = [np.flatnonzero(months == m) for m in np.unique(months)]
    gains = []
    for _ in range(REDRAWS):
        pick = np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))])
        gains.append(spearman(obs[pick], with_input[pick]) - spearman(obs[pick], base[pick]))
    return float(np.percentile(gains, 5)), float(np.percentile(gains, 95))


def frames() -> Dict[str, pd.DataFrame]:
    """Every scored network's nights: CO2 traps where it has them, unbaited light traps otherwise."""
    by_network: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for e in catalogue():
        by_network[e["network"]].append(e)
    baited, unbaited = saved_nightly(), saved_nightly(LIGHT_NIGHTLY)
    out = {}
    for name, entries in sorted(by_network.items()):
        frame = network_frame(name, entries, baited, with_river=False)
        if len(frame) < MIN_NIGHTS:
            frame = network_frame(name, entries, unbaited, light_only, with_river=False)
        if len(frame) >= MIN_NIGHTS:
            out[name] = frame
    return out


def main() -> None:
    report: Dict = {"networks": {}, "summary": {}}
    gains: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
    print(f"{'':<30}{'':<11}{'nights':>7}{'timing':>8}{'beyond':>8}   input              "
          f"{'gain':>6}{'range':>17}{'dummy':>7}{'beyond gain':>13}")
    for name, frame in frames().items():
        nights = list(frame["night"])
        years = np.array([n.year for n in nights])
        if len(set(years)) < MIN_YEARS:
            continue
        months = np.array([n.year * 12 + n.month for n in nights])
        doy = np.array([n.timetuple().tm_yday for n in nights], dtype=float)
        inputs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for label, (folder, column, ranked) in SOURCES.items():
            values = series(folder, name, column)
            if not values:
                continue
            values = as_rank(values) if ranked else values
            real, dummy = summaries(values, nights), summaries(values, nights, DUMMY_SHIFT)
            if real is not None and dummy is not None:
                inputs[label] = (real, dummy)
        if not inputs:
            continue
        report["networks"][name] = {}
        for g in GUILDS:
            if frame[g].mean() * NIGHT_HOURS < MIN_CATCH:
                continue
            obs = frame[g].to_numpy()
            y = np.log(obs + FLOOR)
            plain = np.column_stack([np.log(frame[f"packaged_{g}"].to_numpy() + FLOOR), doy])
            base = held_out(plain, y, years)
            row = {"nights": len(frame), "timing": spearman(obs, base),
                   "beyond_the_calendar": beyond_calendar(nights, list(obs * NIGHT_HOURS), list(np.exp(base)))}
            first = True
            for label, (real, dummy) in inputs.items():
                with_input = held_out(np.column_stack([plain, real]), y, years)
                with_dummy = held_out(np.column_stack([plain, dummy]), y, years)
                gain = spearman(obs, with_input) - row["timing"]
                low, high = gain_range(obs, base, with_input, months)
                beyond = beyond_calendar(nights, list(obs * NIGHT_HOURS), list(np.exp(with_input))) - row["beyond_the_calendar"]
                row[label] = {"gain": gain, "range": [low, high], "dummy": spearman(obs, with_dummy) - row["timing"],
                              "beyond_gain": beyond}
                gains[(label, g)].append((gain, row[label]["dummy"]))
                lead = (f"{name[:29]:<30}{g:<11}{len(frame):>7}{row['timing']:>+8.2f}{row['beyond_the_calendar']:>+8.2f}"
                        if first else " " * 64)
                print(f"{lead}   {label:<18}{gain:>+6.2f}{f'{low:+.2f} to {high:+.2f}':>17}"
                      f"{row[label]['dummy']:>+7.2f}{beyond:>+13.2f}")
                first = False
            report["networks"][name][g] = row
    print("\nOver all networks: median gain in timing, the dummy's, and how many networks beat their dummy by 0.02\n")
    for (label, g), pairs in sorted(gains.items()):
        real, dummy = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        beat = int((real - dummy > 0.02).sum())
        report["summary"][f"{label} / {g}"] = {"networks": len(pairs), "median_gain": float(np.median(real)),
                                               "median_dummy": float(np.median(dummy)), "beat_dummy": beat}
        print(f"{label:<18}{g:<11}{len(pairs):>3} networks   gain {np.median(real):+.3f}   dummy {np.median(dummy):+.3f}   "
              f"beat it in {beat}")
    out = HERE / "results" / "water_source_test.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
