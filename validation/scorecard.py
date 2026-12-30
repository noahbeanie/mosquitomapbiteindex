"""One table of every headline score, and whether the last change made the model better.

Each validation script writes its own results file. This gathers the numbers that
matter into one scorecard, keeps a history of them, and compares the current state
with the last saved one. The rule for any change to the model: rerun the validation
scripts it could touch, then run this. A change is kept only if nothing it was meant
to leave alone gets worse by more than the tolerance.

    python validation/scorecard.py                  # print the scorecard and the change since the last entry
    python validation/scorecard.py --save "label"   # also append it to the history

All abundance scores are rank correlations on sites, or years, the model did not
see while it was being fitted (1 is perfect). Errors are lower-is-better.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

RESULTS = Path(__file__).resolve().parent / "results"
HISTORY = RESULTS / "scorecard_history.json"
TOLERANCE = 0.02   # a drop smaller than this is noise at the number of sites we have

Metric = Tuple[str, bool]   # name, higher is better


def load(name: str) -> Optional[Dict]:
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def abundance(out: Dict[str, Tuple[float, bool]]) -> None:
    data = load("abundance_training.json")
    if not data:
        return
    for guild, variants in data["scores"].items():
        # Where a guild has trees that read the river, those are the model as it runs
        # with all its inputs. The trees without are kept on the card beside them:
        # they are what runs where there is no river record.
        full = "learned model, with the river" if "learned model, with the river" in variants else "learned model"
        s = variants[full]["all sites"]
        out[f"abundance / {guild} / timing over the year"] = (s["within_site"], True)
        out[f"abundance / {guild} / timing in the warm season"] = (s["warm_season"], True)
        out[f"abundance / {guild} / ranking places"] = (s["between_sites"], True)
        out[f"abundance / {guild} / level error, doublings (median site)"] = (
            s["level_error_doublings_median"], False)
        out[f"abundance / {guild} / level error, doublings (worst tenth)"] = (
            s["level_error_doublings_p90"], False)
        for band, scores in variants[full].items():
            if band != "all sites" and scores["sites"] >= 4:
                out[f"abundance / {guild} / timing, {band}"] = (scores["within_site"], True)
        if full != "learned model":
            s = variants["learned model"]["all sites"]
            out[f"abundance / {guild} / timing over the year, no river record"] = (s["within_site"], True)
            out[f"abundance / {guild} / timing in the warm season, no river record"] = (s["warm_season"], True)
            out[f"abundance / {guild} / ranking places, no river record"] = (s["between_sites"], True)
    for guild, s in (data.get("domain_cv") or {}).items():
        out[f"domain CV / {guild} / timing over the year"] = (s["within_site"], True)
        out[f"domain CV / {guild} / ranking places"] = (s["between_sites"], True)
        out[f"domain CV / {guild} / level error, doublings (median site)"] = (s["level_error_doublings_median"], False)
    unc = data.get("uncertainty") or {}
    if "conformal_q80_index" in unc:
        out["uncertainty / 80% conformal PI half-width (0-10 index)"] = (unc["conformal_q80_index"], False)
        out["uncertainty / 80% conformal LODO coverage"] = (unc["domain_lodo_coverage_80"], True)


def time_of_day(out: Dict[str, Tuple[float, bool]]) -> None:
    data = load("diel_fit.json")
    if data:
        for guild, block in data.items():
            scores = [v["pearson_r"] for v in block["cross_validation"].values()]
            out[f"time of day / {guild} / hourly shape, other city (lower of two)"] = (min(scores), True)
    data = load("neon_diel.json")
    if data:
        for guild, s in data["summary"].items():
            out[f"time of day / {guild} / day-share error per site"] = (s["mean_abs_error"]["model"], False)
            for band, row in s.items():
                if isinstance(row, dict) and "observed" in row and band.startswith("north"):
                    out[f"time of day / {guild} / day-share error, {band}"] = (
                        abs(row["observed"] - row["model"]), False)


def towns(out: Dict[str, Tuple[float, bool]]) -> None:
    data = load("chicago_town_test.json")
    if not data:
        return
    scores = data["scores"]
    key = "packaged model, years held out" if "packaged model, years held out" in scores else "learned model"
    s = scores[key]
    out["towns / Chicago / within a season"] = (s["within_season_median"], True)
    out["towns / Chicago / between years"] = (s["between_years"], True)
    out["towns / Chicago / beyond the calendar"] = (s["beyond_the_calendar"], True)
    calendar = [v for k, v in scores.items() if k.startswith("calendar alone")]
    if calendar:
        out["towns / Chicago / within a season, minus the calendar alone"] = (
            s["within_season_median"] - calendar[0]["within_season_median"], True)


# Tests of the packaged model. Experiments on candidate inputs (land cover, extra weather,
# town training) are not here: they score something the package does not contain.
EXTRA = (("human_biting_test.json", "bites on people"), ("florida_districts_test.json", "towns"),
         ("town_networks_test.json", "towns"), ("trap_level_test.json", "towns"),
         ("northern_diel_test.json", "time of day"), ("vectabundance_test.json", "container Aedes"),
         ("tiger_mosquito_test.json", "container Aedes"),
         ("arbonet_culex_test.json", "ArboNET"),
         ("independent_cohorts_test.json", "independent cohorts"))


def other_tests(out: Dict[str, Tuple[float, bool]]) -> None:
    """Tests that write their own headline numbers under "scorecard": name -> [value, higher is better]."""
    for name, prefix in EXTRA:
        data = load(name)
        for label, (value, higher) in (data or {}).get("scorecard", {}).items():
            out[f"{prefix} / {label}"] = (value, higher)
    data = load("climatology_suburban.json")
    if data:
        out["scale / distance of the anchor from 5.0"] = (
            abs(data["median_summer_daily_peak_all_sites"] - 5.0), False)


SECTIONS: List[Callable[[Dict[str, Tuple[float, bool]]], None]] = [abundance, time_of_day, towns, other_tests]


def current() -> Dict[str, Tuple[float, bool]]:
    out: Dict[str, Tuple[float, bool]] = {}
    for section in SECTIONS:
        section(out)
    return {k: v for k, v in out.items() if v[0] == v[0]}   # drop NaN


def main() -> None:
    now = current()
    history = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
    previous = history[-1] if history else None
    better = worse = 0
    print(f"{'':<74}{'now':>8}{'before':>9}{'change':>9}")
    for name, (value, higher) in now.items():
        line = f"{name:<74}{value:>8.2f}"
        if previous and name in previous["scores"]:
            before = previous["scores"][name]
            gain = (value - before) if higher else (before - value)
            flag = "  better" if gain > TOLERANCE else "  WORSE" if gain < -TOLERANCE else ""
            better += gain > TOLERANCE
            worse += gain < -TOLERANCE
            line += f"{before:>9.2f}{value - before:>+9.2f}{flag}"
        elif previous:
            line += f"{'new':>9}"
        print(line)
    if previous:
        gone = [k for k in previous["scores"] if k not in now]
        print(f"\nagainst \"{previous['label']}\": {better} better, {worse} worse by more than {TOLERANCE}, "
              f"{len(now) - better - worse} unchanged or new" + (f"; no longer reported: {len(gone)}" if gone else ""))
    if "--save" in sys.argv:
        label = sys.argv[sys.argv.index("--save") + 1]
        history.append({"label": label, "date": date.today().isoformat(),
                        "scores": {k: round(v[0], 4) for k, v in now.items()}})
        HISTORY.write_text(json.dumps(history, indent=1) + "\n")
        print(f"saved as \"{label}\" ({len(history)} entries in {HISTORY.name})")


if __name__ == "__main__":
    main()
