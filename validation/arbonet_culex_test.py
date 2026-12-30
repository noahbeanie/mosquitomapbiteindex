"""Does the packaged Culex signal track West Nile incidence across years and places?

    python validation/fetch_arbonet.py
    python validation/arbonet_culex_test.py

The outcome is CDC ArboNET neuroinvasive West Nile incidence. Neuroinvasive
cases are the comparable human endpoint; CDC warns that non-neuroinvasive
counts should not be used to compare places or years.

Predictors, June-September means at a representative point:
  packaged Culex catch per trap-hour (v1.0.1, frozen trees)
  mean temperature alone

State analysis: every contiguous state plus DC, weather at a fixed interior
point, incidence = neuroinvasive cases / 2024 Census state population.

County analysis: a documented sample, not every US county. Weather is fetched
for (a) the most populous county in each state and (b) every county with 2024
gazetteer coverage whose cumulative file population is at least 250,000.
County-years with no row in the CDC yearly file are treated as zero reported
cases. Maryland reports some years at state level only; those notes are kept.

Spearman correlations use a percentile bootstrap interval (1,000 resamples).
Nothing here is used to train the model.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fetch_arbonet import FOLDER, fetch_all, load_csv  # noqa: E402
from model_signal import packaged_catch, season_mean, season_temp  # noqa: E402
from stdlib_stats import bootstrap_spearman, median, spearman_pairs  # noqa: E402
from signal_cache import load as load_signal, save as save_signal  # noqa: E402
from weather_cache import fetch_daily  # noqa: E402

RESULTS = HERE / "results" / "arbonet_culex_test.json"
START, END = date(2002, 1, 1), date(2025, 12, 31)
FIRST_SCORE_YEAR = 2004   # two years of climate history after 2002
POP_MIN = 250_000

# Interior points, not state capitals on a coast. Used only as a weather sample
# for a statewide incidence rate.
STATE_POINTS: Dict[str, Tuple[float, float, str]] = {
    "AL": (32.8, -86.8, "Alabama"), "AZ": (34.3, -111.7, "Arizona"),
    "AR": (34.9, -92.4, "Arkansas"), "CA": (37.2, -119.5, "California"),
    "CO": (39.0, -105.5, "Colorado"), "CT": (41.6, -72.7, "Connecticut"),
    "DE": (39.0, -75.5, "Delaware"), "DC": (38.91, -77.04, "District of Columbia"),
    "FL": (28.6, -82.4, "Florida"), "GA": (32.7, -83.4, "Georgia"),
    "ID": (44.4, -114.6, "Idaho"), "IL": (40.0, -89.2, "Illinois"),
    "IN": (39.9, -86.3, "Indiana"), "IA": (42.1, -93.5, "Iowa"),
    "KS": (38.5, -98.4, "Kansas"), "KY": (37.5, -85.3, "Kentucky"),
    "LA": (31.1, -92.0, "Louisiana"), "ME": (45.4, -69.2, "Maine"),
    "MD": (39.0, -76.8, "Maryland"), "MA": (42.3, -71.8, "Massachusetts"),
    "MI": (44.3, -85.4, "Michigan"), "MN": (46.3, -94.3, "Minnesota"),
    "MS": (32.7, -89.7, "Mississippi"), "MO": (38.4, -92.5, "Missouri"),
    "MT": (47.0, -109.6, "Montana"), "NE": (41.5, -99.8, "Nebraska"),
    "NV": (39.3, -116.6, "Nevada"), "NH": (43.7, -71.6, "New Hampshire"),
    "NJ": (40.2, -74.7, "New Jersey"), "NM": (34.4, -106.1, "New Mexico"),
    "NY": (42.9, -75.5, "New York"), "NC": (35.6, -79.4, "North Carolina"),
    "ND": (47.4, -100.5, "North Dakota"), "OH": (40.3, -82.8, "Ohio"),
    "OK": (35.6, -97.5, "Oklahoma"), "OR": (43.9, -120.6, "Oregon"),
    "PA": (40.9, -77.8, "Pennsylvania"), "RI": (41.7, -71.6, "Rhode Island"),
    "SC": (33.9, -80.9, "South Carolina"), "SD": (44.4, -100.2, "South Dakota"),
    "TN": (35.8, -86.4, "Tennessee"), "TX": (31.5, -99.3, "Texas"),
    "UT": (39.3, -111.7, "Utah"), "VT": (44.1, -72.7, "Vermont"),
    "VA": (37.5, -78.6, "Virginia"), "WA": (47.4, -120.5, "Washington"),
    "WV": (38.6, -80.6, "West Virginia"), "WI": (44.6, -90.0, "Wisconsin"),
    "WY": (43.0, -107.6, "Wyoming"),
}
FIPS_STATE = {
    "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO",
    "09": "CT", "10": "DE", "11": "DC", "12": "FL", "13": "GA", "15": "HI",
    "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS", "21": "KY",
    "22": "LA", "23": "ME", "24": "MD", "25": "MA", "26": "MI", "27": "MN",
    "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH",
    "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND", "39": "OH",
    "40": "OK", "41": "OR", "42": "PA", "44": "RI", "45": "SC", "46": "SD",
    "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA",
    "54": "WV", "55": "WI", "56": "WY",
}
STATE_FIPS = {v: k for k, v in FIPS_STATE.items()}


def as_int(value: object) -> int:
    text = str(value or "").strip().replace(",", "")
    if not text or text in {".", "-", "NA"}:
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


def load_state_cases() -> Dict[Tuple[str, int], int]:
    rows = load_csv(FOLDER / "wnv_hum_historic_-_Historic_Sta.csv")
    out: Dict[Tuple[str, int], int] = {}
    for row in rows:
        if row.get("Type") != "Neuroinvasive disease cases":
            continue
        year = row.get("Year") or ""
        if not year.isdigit():
            continue
        state = (row.get("State") or "").strip()
        if state in STATE_POINTS:
            out[(state, int(year))] = as_int(row.get("Reported Cases"))
    return out


def load_state_population() -> Dict[str, int]:
    path = FOLDER / "state_population.csv"
    pop: Dict[str, int] = {}
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        for row in csv.DictReader(handle):
            if row.get("SUMLEV") != "040":
                continue
            fips = (row.get("STATE") or "").zfill(2)
            abbr = FIPS_STATE.get(fips)
            if not abbr:
                continue
            pop[abbr] = as_int(row.get("POPESTIMATE2024") or row.get("POPESTIMATE2020"))
    return pop


def load_centroids() -> Dict[str, Tuple[float, float, str]]:
    out = {}
    with (FOLDER / "county_centroids.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            out[row["fips"]] = (float(row["lat"]), float(row["lon"]), row["name"])
    return out


def load_county_population() -> Dict[str, int]:
    rows = load_csv(FOLDER / "wnv_hum_historic_County_Inc.csv")
    pop = {}
    for row in rows:
        fips = (row.get("County") or "").zfill(5)
        pop[fips] = as_int(row.get("Population"))
    return pop


def load_county_yearly() -> Dict[Tuple[str, int], Dict[str, object]]:
    rows = load_csv(FOLDER / "wnv_hist_hum_nonhum_yearly.csv")
    out = {}
    for row in rows:
        year = row.get("Year") or ""
        if not year.isdigit():
            continue
        fips = (row.get("County") or "").zfill(5)
        out[(fips, int(year))] = {
            "human": as_int(row.get("Reported human cases")),
            "neuro": as_int(row.get("Neuroinvasive disease cases")),
            "activity": row.get("Activity") or "",
            "notes": row.get("Notes") or "",
            "nonhuman": "non-human" in (row.get("Activity") or "").lower(),
        }
    return out


def county_sample(centroids: Dict[str, Tuple[float, float, str]],
                  population: Dict[str, int]) -> List[str]:
    by_state: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    chosen = set()
    for fips, pop in population.items():
        if fips not in centroids:
            continue
        state = fips[:2]
        if FIPS_STATE.get(state) not in STATE_POINTS:
            continue
        by_state[state].append((pop, fips))
        if pop >= POP_MIN:
            chosen.add(fips)
    for state, items in by_state.items():
        items.sort(reverse=True)
        if items:
            chosen.add(items[0][1])
    return sorted(chosen)


def score_place(lat: float, lon: float, key: str) -> Optional[Dict[int, Dict[str, float]]]:
    cached = load_signal(key)
    if cached:
        return cached
    days = fetch_daily(lat, lon, START, END, key)
    catch = packaged_catch(days, lat, lon)
    if not catch or catch.get("culex") is None:
        return None
    out: Dict[int, Dict[str, float]] = {}
    for year in range(FIRST_SCORE_YEAR, 2026):
        culex = season_mean(days, catch["culex"], year)
        temp = season_temp(days, year)
        if culex is None or temp is None:
            continue
        out[year] = {"culex": culex, "temperature": temp}
    save_signal(key, out)
    return out


def correlate(rows: List[Dict[str, float]], x_key: str, y_key: str) -> Dict[str, float]:
    x = [r[x_key] for r in rows]
    y = [r[y_key] for r in rows]
    stats = bootstrap_spearman(x, y, n_boot=1000, seed=17)
    return {k: (round(v, 4) if isinstance(v, float) and v == v else v) for k, v in stats.items()}


def within_place_median(rows: List[Dict[str, float]], place_key: str,
                        x_key: str, y_key: str) -> Dict[str, float]:
    by: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    for row in rows:
        by[str(row[place_key])].append(row)
    rhos = []
    for group in by.values():
        if len(group) < 8:
            continue
        rho = spearman_pairs([(r[x_key], r[y_key]) for r in group])
        if rho == rho:
            rhos.append(rho)
    return {"places": float(len(rhos)), "median_rho": round(median(rhos), 4) if rhos else float("nan")}


def main() -> None:
    fetch_all()
    state_cases = load_state_cases()
    state_pop = load_state_population()
    print(f"state-year neuroinvasive rows: {len(state_cases)}; populations: {len(state_pop)}")

    state_rows: List[Dict[str, float]] = []
    for abbr, (lat, lon, name) in STATE_POINTS.items():
        print(f"weather {abbr} {name}", flush=True)
        scored = score_place(lat, lon, f"state_{abbr}")
        if not scored:
            print(f"  skip {abbr}: model could not score")
            continue
        pop = state_pop.get(abbr) or 0
        for year, signal in scored.items():
            cases = state_cases.get((abbr, year))
            if cases is None or pop <= 0:
                continue
            state_rows.append({
                "place": abbr, "year": float(year),
                "incidence": 1.0e5 * cases / pop,
                "cases": float(cases),
                "culex": signal["culex"],
                "temperature": signal["temperature"],
            })

    centroids = load_centroids()
    county_pop = load_county_population()
    sample = county_sample(centroids, county_pop)
    county_obs = load_county_yearly()
    print(f"county sample: {len(sample)} counties")
    county_rows: List[Dict[str, float]] = []
    for i, fips in enumerate(sample, 1):
        lat, lon, name = centroids[fips]
        print(f"weather county {i}/{len(sample)} {fips} {name}", flush=True)
        scored = score_place(lat, lon, f"county_{fips}")
        if not scored:
            continue
        pop = county_pop.get(fips) or 0
        if pop <= 0:
            continue
        for year, signal in scored.items():
            rec = county_obs.get((fips, year), {"neuro": 0, "human": 0, "nonhuman": False})
            county_rows.append({
                "place": fips, "year": float(year),
                "incidence": 1.0e5 * int(rec["neuro"]) / pop,
                "cases": float(rec["neuro"]),
                "human": float(rec["human"]),
                "nonhuman": 1.0 if rec["nonhuman"] else 0.0,
                "culex": signal["culex"],
                "temperature": signal["temperature"],
            })

    def block(rows: List[Dict[str, float]], place_key: str) -> Dict[str, object]:
        return {
            "n": len(rows),
            "places": len({r[place_key] for r in rows}),
            "years": sorted({int(r["year"]) for r in rows}),
            "pooled_culex": correlate(rows, "culex", "incidence"),
            "pooled_temperature": correlate(rows, "temperature", "incidence"),
            "within_place_culex": within_place_median(rows, place_key, "culex", "incidence"),
            "within_place_temperature": within_place_median(rows, place_key, "temperature", "incidence"),
            "between_place_culex": correlate(
                [{"culex": sum(r["culex"] for r in group) / len(group),
                  "incidence": sum(r["incidence"] for r in group) / len(group)}
                 for group in _groups(rows, place_key)],
                "culex", "incidence"),
            "between_place_temperature": correlate(
                [{"temperature": sum(r["temperature"] for r in group) / len(group),
                  "incidence": sum(r["incidence"] for r in group) / len(group)}
                 for group in _groups(rows, place_key)],
                "temperature", "incidence"),
        }

    report = {
        "model": "MosquitoMap Bite Index v1.0.1 packaged Culex catch, June-September mean",
        "outcome": "CDC ArboNET neuroinvasive West Nile incidence per 100,000, using 2024 state population or the CDC county incidence-file population",
        "nonhuman": "Public county files flag non-human activity; they do not publish mosquito, bird, or veterinary counts.",
        "limitations": [
            "Cases are by county of residence, not exposure.",
            "Non-neuroinvasive counts are not used.",
            "A single weather point stands in for a state or county.",
            "County-years missing from the CDC yearly file are treated as zero reported cases.",
            "The county analysis is a sample, not every US county.",
        ],
        "state": block(state_rows, "place"),
        "county": block(county_rows, "place"),
        "county_sample_rule": {
            "min_population": POP_MIN,
            "also": "most populous county in each contiguous state and DC",
            "n_counties": len(sample),
        },
        "scorecard": {},
    }
    state_c = report["state"]["pooled_culex"]["rho"]  # type: ignore[index]
    state_t = report["state"]["pooled_temperature"]["rho"]  # type: ignore[index]
    county_c = report["county"]["pooled_culex"]["rho"]  # type: ignore[index]
    county_t = report["county"]["pooled_temperature"]["rho"]  # type: ignore[index]
    report["scorecard"] = {
        "state incidence vs Culex, Spearman": [state_c, True],
        "state incidence vs temperature, Spearman": [state_t, True],
        "county sample incidence vs Culex, Spearman": [county_c, True],
        "county sample incidence vs temperature, Spearman": [county_t, True],
    }
    RESULTS.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("state", "county", "scorecard")}, indent=1))
    print(f"wrote {RESULTS.relative_to(HERE.parent)}")


def _groups(rows: List[Dict[str, float]], key: str) -> List[List[Dict[str, float]]]:
    by: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    for row in rows:
        by[str(row[key])].append(row)
    return [g for g in by.values() if g]


if __name__ == "__main__":
    main()
