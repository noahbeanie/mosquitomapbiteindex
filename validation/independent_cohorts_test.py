"""Zero-shot score of v1.0.1 on independent trap cohorts that are truly public.

    python validation/fetch_independent_florida.py
    python validation/independent_cohorts_test.py

The new cohort is the Florida Keys Marathon-area series (Murray 2022, CC0),
2018-2021. It is not one of the 14 town networks. The model is never trained
on it.

CDC light traps baited with CO2 and light are scored like the other town tests:
timing (Spearman of nightly catch vs packaged catch), beyond-the-calendar, and
level in doublings. Catches of marsh mosquitoes and Culex are counted in bites.

MMCD and VectorSurv are recorded in the availability block. They are not scored
here: MMCD has no automatic trap-night download, and VectorSurv abundance needs
an account.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fetch_independent_florida import FOLDER, KEYS_DOI  # noqa: E402
from model_signal import packaged_catch  # noqa: E402
from stdlib_stats import mean, spearman  # noqa: E402
from taxonomy import bite_weight, guild5  # noqa: E402
from weather_cache import fetch_daily  # noqa: E402

RESULTS = HERE / "results" / "independent_cohorts_test.json"
KEYS_CSV = FOLDER / "marathon_area_trap_data_2018_2021.csv"
LAT, LON = 24.726, -80.935   # middle of the published Marathon-area traps
NIGHT_HOURS = 18.0           # paper: traps ran about 18-20 hours
MIN_TRAPS = 3
GUILDS = ("floodwater", "snowmelt", "marsh", "culex", "container")
ABBREV = {
    "Ae": "Aedes", "An": "Anopheles", "Cx": "Culex", "Cs": "Culiseta",
    "Cq": "Coquillettidia", "De": "Deinocerites", "Ps": "Psorophora",
    "Ma": "Mansonia", "Ur": "Uranotaenia", "Or": "Orthopodomyia",
}


def parse_day(text: str) -> Optional[date]:
    text = (text or "").strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def species_name(raw: str) -> str:
    text = " ".join((raw or "").replace("_", " ").split())
    if not text:
        return ""
    parts = text.split()
    genus = ABBREV.get(parts[0], parts[0])
    rest = " ".join(parts[1:]).strip()
    if rest.lower() in {"species", "spp", "spp."}:
        rest = "spp"
    return f"{genus} {rest}".strip()


def load_keys() -> Tuple[Dict[date, Dict[str, float]], Dict[str, object]]:
    if not KEYS_CSV.exists():
        raise SystemExit("run python validation/fetch_independent_florida.py first")
    with KEYS_CSV.open(newline="", encoding="utf-8", errors="replace") as handle:
        rows = list(csv.reader(handle))
    species_row, header = rows[0], rows[1]
    # Female columns: header repeats M, F, Total under each species.
    female_cols: List[Tuple[int, str]] = []
    for i, label in enumerate(header):
        if label.strip() == "F" and i < len(species_row):
            name = species_name(species_row[i] or species_row[i - 1] or species_row[i - 2])
            if name:
                female_cols.append((i, name))
    by_night: Dict[date, List[Dict[str, float]]] = defaultdict(list)
    traps = set()
    years = set()
    skipped = 0
    for raw in rows[2:]:
        if len(raw) < 9:
            continue
        trap_type = raw[5]
        attractant = raw[6]
        if "CDC" not in trap_type.upper():
            continue
        if "CO2" not in attractant.upper() and "CO₂" not in attractant.upper():
            continue
        night = parse_day(raw[7])
        if night is None:
            skipped += 1
            continue
        catch = {g: 0.0 for g in GUILDS}
        for idx, name in female_cols:
            if idx >= len(raw):
                continue
            try:
                count = float(raw[idx] or 0.0)
            except ValueError:
                count = 0.0
            guild = guild5(name)
            if guild not in catch:
                continue
            weight = bite_weight(name) if guild in ("marsh", "culex") else 1.0
            catch[guild] += count * weight
        by_night[night].append(catch)
        traps.add(raw[0])
        years.add(night.year)
    nightly = {}
    for night, catches in by_night.items():
        if len(catches) < MIN_TRAPS:
            continue
        nightly[night] = {g: mean([c[g] for c in catches]) for g in GUILDS}
    meta = {
        "collections_used_nights": len(nightly),
        "trap_locations": len(traps),
        "years": sorted(years),
        "skipped_bad_dates": skipped,
        "female_columns": len(female_cols),
    }
    return nightly, meta


def beyond_calendar(nights: List[date], obs: List[float], pred: List[float]) -> float:
    week = [n.isocalendar()[1] for n in nights]
    year = [n.year for n in nights]
    x, y = [], []
    log_obs = [__import__("math").log(v + 0.1) for v in obs]
    log_pred = [__import__("math").log(v + 0.01) for v in pred]
    for i in range(len(nights)):
        others = [j for j in range(len(nights)) if week[j] == week[i] and year[j] != year[i]]
        if len({year[j] for j in others}) >= 2:
            x.append(log_obs[i] - mean([log_obs[j] for j in others]))
            y.append(log_pred[i] - mean([log_pred[j] for j in others]))
    return spearman(x, y) if len(x) >= 30 else float("nan")


def score_guild(nights: List[date], obs: List[float], pred: List[float]) -> Dict[str, float]:
    floor = 0.01
    return {
        "nights": float(len(nights)),
        "timing": spearman(obs, pred),
        "beyond_the_calendar": beyond_calendar(nights, obs, pred),
        "level_doublings": __import__("math").log2((mean(pred) + floor) / (mean(obs) / NIGHT_HOURS + floor)),
        "mean_per_trap_night": mean(obs),
        "temperature_alone": float("nan"),
    }


def availability_block() -> Dict[str, object]:
    out = {}
    for name, path in {
        "mmcd": HERE / "cache" / "mmcd" / "availability.json",
        "vectorsurv": HERE / "cache" / "vectorsurv" / "availability.json",
        "florida": FOLDER / "availability.json",
    }.items():
        if path.exists():
            out[name] = json.loads(path.read_text())
    return out


def main() -> None:
    nightly, meta = load_keys()
    days = fetch_daily(LAT, LON, date(2016, 1, 1), date(2021, 12, 31), "keys_marathon")
    catch = packaged_catch(days, LAT, LON)
    if not catch:
        raise SystemExit("model could not score Keys weather")
    index = {d.day: i for i, d in enumerate(days)}
    temps = {d.day: d.tmean_c for d in days}
    report: Dict[str, object] = {
        "model": "v1.0.1 packaged, zero-shot, never trained on this cohort",
        "cohort": "Florida Keys MCD Marathon area CDC light traps, Murray 2022",
        "doi": KEYS_DOI,
        "license": "CC0",
        "meta": meta,
        "guilds": {},
        "availability": availability_block(),
        "not_scored": {
            "MMCD Twin Cities": "No automatic public trap-night download; maps prohibit scraping.",
            "California VectorSurv": "Trap export needs an agency account; open-data portal needs registration and email verification.",
            "Lee / Manatee / Orange / Anastasia": "Already on existing scorecards; not reused as a new cohort.",
        },
        "scorecard": {},
    }
    timing_vals = []
    level_vals = []
    print(f"Keys nights with >={MIN_TRAPS} CO2 light traps: {len(nightly)}")
    for guild in ("floodwater", "marsh", "culex", "container"):
        nights, obs, pred, temp = [], [], [], []
        series = catch.get(guild if guild != "container" else "culex")
        # container guild is not in the learned catch dict; skip learned score
        if guild == "container":
            continue
        if series is None:
            continue
        for night, values in sorted(nightly.items()):
            i = index.get(night)
            if i is None or series[i] is None:
                continue
            if values[guild] < 0:
                continue
            nights.append(night)
            obs.append(values[guild])
            pred.append(series[i])
            temp.append(temps.get(night, float("nan")))
        if len(nights) < 40:
            continue
        scores = score_guild(nights, obs, pred)
        scores["temperature_alone"] = spearman(obs, temp)
        report["guilds"][guild] = {k: (round(v, 4) if isinstance(v, float) and v == v else v)
                                   for k, v in scores.items()}
        timing_vals.append(scores["timing"])
        level_vals.append(abs(scores["level_doublings"]))
        print(f"  {guild:<12} timing {scores['timing']:+.2f}  beyond cal {scores['beyond_the_calendar']:+.2f}  "
              f"level {scores['level_doublings']:+.2f} d  temp {scores['temperature_alone']:+.2f}")
    if timing_vals:
        report["scorecard"] = {
            "independent Keys / timing, median over guilds": [sorted(timing_vals)[len(timing_vals) // 2], True],
            "independent Keys / level error, doublings (median)": [sorted(level_vals)[len(level_vals) // 2], False],
        }
    RESULTS.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {RESULTS.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
