"""Would the flow of the nearest river make the model better at places it has not seen?

water_source_test.py found that where a town sits on a river, the catch of flood
mosquitoes follows the river's flow one to four weeks earlier, beyond anything the
model and the calendar say. That was shown with each town's own catches to learn
from. A map has no catches to learn from, so this asks the harder question: do
trees that are given the river's flow do better at places left out of training?

The input is three numbers for each night: the highest flow in the week before, in
the one to three weeks before, and in the three to seven weeks before, each as its
rank (0 to 1) in that river's own record, so that a creek and the Maumee are on one
scale. Where no gauge is near enough they are -1. Flow is the daily mean at the US
Geological Survey gauge chosen by fetch_rivers.py. The three numbers are built by
the package itself (learned.FeatureBuilder), as they are when the index runs.

Each guild is predicted by the mean of two sets of trees: one that sees only
weather and one that also sees the climate normals (learned.GUILD_MEMBERS). "With
the river" gives the three numbers to the weather-only set and leaves the other
alone. Giving them to both was tried first: timing was the same, but held-out NEON
sites were ranked a little worse and the worst of them placed further off.

The result decided what the package does: the flood guild's weather-only trees
have a twin that reads the river (learned.RIVER_GUILDS). This test fits its own
trees for every guild, with and without, so it shows what was adopted and what was
left out and why.

Three tests, each run with and without the input:

  A  wildland   the NEON sites, a fifth of the sites held out at a time, as the
                packaged model is scored (train_abundance.py)
  B  towns      trees fitted on every NEON site, as the packaged model is, then
                run on the town networks, which they have never seen
  C  towns      the same with the other towns' CO2 traps added to training and a
                flag for town rows; each network left out in turn. Networks with
                unbaited light traps are never trained on: they are predicted by
                trees fitted on NEON and every CO2 network. Flood mosquitoes only.

Timing is the rank correlation with the catch over all nights; "beyond" the same
after removing each side's normal for the week of the year.

    python validation/fetch_rivers.py
    python validation/fetch_rivers.py --neon
    python validation/river_input_test.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import learned  # noqa: E402

from fetch_vecdyn import catalogue, light_only  # noqa: E402
from florida_districts_test import NIGHT_HOURS  # noqa: E402
from neon_common import load_sites  # noqa: E402
from town_networks_test import (GUILDS, LIGHT_NIGHTLY, MIN_CATCH, MIN_NIGHTS, SITE_WEIGHT, network_frame,  # noqa: E402
                                saved_nightly, scores)
from train_abundance import FLOOR, SETTINGS, build_table, evaluate, matrix  # noqa: E402

RIVER = learned.RIVER_FEATURES
MISSING = learned.NO_RIVER


def fit(train: pd.DataFrame, guild: str, names: Sequence[str]) -> HistGradientBoostingRegressor:
    weight = train["weight"].to_numpy() if "weight" in train else None
    return HistGradientBoostingRegressor(**SETTINGS).fit(matrix(train, guild, names), np.log(train[guild].to_numpy() + FLOOR),
                                                         sample_weight=weight)


def predict(train: pd.DataFrame, test: pd.DataFrame, guild: str, extra: Sequence[str]) -> np.ndarray:
    """Catch at the test rows from the packaged design: the mean of the guild's two sets of trees.

    Every name in `extra` but the river's is added to both sets; the river's go to the weather-only set alone.
    """
    shared = [name for name in extra if name not in RIVER]
    river = [name for name in extra if name in RIVER]
    lists = [list(member) + shared + (river if k == 0 else []) for k, member in enumerate(learned.GUILD_MEMBERS[guild])]
    logs = [fit(train, guild, names).predict(matrix(test, guild, names)) for names in lists]
    return np.exp(np.mean(logs, axis=0)) - FLOOR


def held_out_sites(table: pd.DataFrame, guild: str, extra: Sequence[str]) -> np.ndarray:
    out = np.zeros(len(table))
    folds = GroupKFold(n_splits=5).split(table, groups=table["site"].to_numpy())
    for train, test in folds:
        out[test] = np.log(predict(table.iloc[train], table.iloc[test], guild, extra) + FLOOR)
    return out


def town_frames() -> Dict[str, Dict[str, pd.DataFrame]]:
    by_network: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for e in catalogue():
        by_network[e["network"]].append(e)
    baited, unbaited = saved_nightly(), saved_nightly(LIGHT_NIGHTLY)
    out: Dict[str, Dict[str, pd.DataFrame]] = {"CO2 traps": {}, "light traps": {}}
    for name, entries in sorted(by_network.items()):
        for kind, kept, wanted in (("CO2 traps", baited, None), ("light traps", unbaited, light_only)):
            frame = network_frame(name, entries, kept) if wanted is None else network_frame(name, entries, kept, wanted)
            if len(frame) >= MIN_NIGHTS:
                out[kind][name] = frame
    return out


def has_river(frame: pd.DataFrame) -> bool:
    return bool((frame[RIVER[1]] != MISSING).mean() > 0.8)


def main() -> None:
    report: Dict = {"wildland": {}, "towns_neon_trained": {}, "towns_town_trained": {}, "summary": {}}
    neon = build_table()
    covered = sorted(set(neon["site"][neon[RIVER[1]] != MISSING]))
    print(f"{len(neon)} NEON site-nights at {neon['site'].nunique()} sites; {len(covered)} sites have a river gauge nearby\n")
    lats = {s.key: s.lat for s in load_sites()}

    print("A. Wildland: NEON sites held out\n")
    print(f"{'':<12}{'':<16}{'within site':>12}{'warm season':>13}{'between sites':>15}")
    for g in GUILDS:
        report["wildland"][g] = {}
        for label, extra in (("without", []), ("with the river", RIVER)):
            s = evaluate(neon, g, held_out_sites(neon, g, extra), lats)
            report["wildland"][g][label] = s
            print(f"{g:<12}{label:<16}{s['within_site']:>+12.2f}{s['warm_season']:>+13.2f}{s['between_sites']:>+15.2f}")

    towns = town_frames()
    neon = neon.assign(town=0.0, weight=1.0)
    gains: Dict[str, List[float]] = defaultdict(list)

    def line(part: str, kind: str, name: str, g: str, frame: pd.DataFrame, plain: np.ndarray, river: np.ndarray) -> None:
        a, b = scores(frame, g, plain), scores(frame, g, river)
        report[part].setdefault(name, {})[f"{g}, {kind}"] = {"nights": len(frame), "without": a, "with_river": b}
        gains[f"{part} / {g}"].append(b["timing"] - a["timing"])
        gains[f"{part} / {g} / beyond"].append(b["beyond_the_calendar"] - a["beyond_the_calendar"])
        level = f"{a['level_doublings']:>+8.1f}{b['level_doublings']:>+6.1f}" if kind == "CO2 traps" else ""
        print(f"{name[:29]:<30}{kind[:5]:<6}{g:<11}{len(frame):>6}{a['timing']:>+8.2f}{b['timing']:>+6.2f}"
              f"{a['beyond_the_calendar']:>+9.2f}{b['beyond_the_calendar']:>+6.2f}{level}")

    header = (f"{'':<30}{'':<6}{'':<11}{'nights':>6}{'timing':>8}{'with':>6}{'beyond':>9}{'with':>6}{'level':>8}{'with':>6}")
    print("\nB. Towns, by trees fitted on NEON alone. Networks with a river gauge only\n\n" + header)
    for kind, frames in towns.items():
        for name, frame in frames.items():
            if not has_river(frame):
                continue
            for g in GUILDS:
                if frame[g].mean() * NIGHT_HOURS >= MIN_CATCH:
                    line("towns_neon_trained", kind, name, g, frame, predict(neon, frame, g, []), predict(neon, frame, g, RIVER))

    print("\nC. Towns, with the other towns' CO2 traps in training. Networks with a river gauge only\n\n" + header)
    baited = towns["CO2 traps"]
    weighted = {n: f.assign(weight=min(1.0, SITE_WEIGHT / len(f))) for n, f in baited.items()}
    for name, frame in baited.items():
        if not has_river(frame):
            continue
        train = pd.concat([neon] + [f for n, f in weighted.items() if n != name], ignore_index=True)
        for g in learned.RIVER_GUILDS:
            if frame[g].mean() * NIGHT_HOURS >= MIN_CATCH:
                line("towns_town_trained", "CO2 traps", name, g, frame,
                     predict(train, frame, g, ["town"]), predict(train, frame, g, ["town"] + RIVER))
    everything = pd.concat([neon] + list(weighted.values()), ignore_index=True)
    for name, frame in towns["light traps"].items():
        if not has_river(frame) or name in baited:
            continue
        for g in learned.RIVER_GUILDS:
            if frame[g].mean() * NIGHT_HOURS >= MIN_CATCH:
                line("towns_town_trained", "light traps", name, g, frame,
                     predict(everything, frame, g, ["town"]), predict(everything, frame, g, ["town"] + RIVER))

    print("\nMedian change in timing when the river is added (networks and trap kinds counted once each)\n")
    for key in sorted(gains):
        values = np.array(gains[key])
        values = values[np.isfinite(values)]
        report["summary"][key] = {"cases": int(len(values)), "median": float(np.median(values)),
                                  "better_by_0.02": int((values > 0.02).sum()), "worse_by_0.02": int((values < -0.02).sum())}
        print(f"{key:<48}{len(values):>3} cases   median {np.median(values):+.3f}   "
              f"better in {(values > 0.02).sum()}, worse in {(values < -0.02).sum()}")
    out = HERE / "results" / "river_input_test.json"
    out.write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
