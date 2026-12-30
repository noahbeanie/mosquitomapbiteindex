"""Zero-shot score of the v1.0.1 container-Aedes model on held-out US trap series.

    python validation/fetch_container_heldout.py
    python validation/container_heldout_test.py

Does not retrain or change the scorecard. Primary prediction is the packaged
container abundance the index uses: yellow-fever chain and tiger hybrid, mixed by
the county table. Temperature and a leave-one-year-out calendar are the baselines.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from container_heldout import (  # noqa: E402
    aggregate_baltimore,
    aggregate_brownsville,
    aggregate_chicago,
    aggregate_key_west,
    aggregate_marathon_bg,
    aggregate_norfolk_bg,
    period_mean,
    read_csv,
    score_calendar,
    score_series,
)
from fetch_container_heldout import FOLDER  # noqa: E402
from weather_cache import fetch_daily  # noqa: E402

from mosquitomap import activity, learned, ranges  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402
from mosquitomap.guilds import CONTAINER  # noqa: E402
from mosquitomap.index import _resolve_container_presence  # noqa: E402

RESULTS = HERE / "results" / "container_heldout_test.json"
REPORT = HERE / "results" / "container_heldout_2026-12.md"

# Pre-specified before scoring. A later candidate, if any, is written only after
# these zero-shot numbers are in hand.
PRIMARY = "packaged"

SERIES = (
    {
        "key": "norfolk_bg",
        "label": "Norfolk VA BG-Sentinel Ae. albopictus",
        "lat": 36.85,
        "lon": -76.29,
        "weather_key": "container_norfolk",
        "weather_start": date(2013, 1, 1),
        "weather_end": date(2026, 11, 5),
        "species": "albopictus",
        "commercial": True,
        "license": "Norfolk open data: reusable without restriction or cost",
    },
    {
        "key": "chicago_weekly",
        "label": "Chicago weekly Ae. albopictus females",
        "lat": 41.85,
        "lon": -87.68,
        "weather_key": "container_chicago",
        "weather_start": date(2014, 1, 1),
        "weather_end": date(2026, 10, 3),
        "species": "albopictus",
        "commercial": True,
        "license": "City of Chicago terms: commercial use allowed with the required disclaimer",
    },
    {
        "key": "key_west_bg",
        "label": "Key West BG-Sentinel Ae. aegypti",
        "lat": 24.555,
        "lon": -81.790,
        "weather_key": "container_key_west",
        "weather_start": date(2008, 1, 1),
        "weather_end": date(2020, 12, 31),
        "species": "aegypti",
        "commercial": True,
        "license": "CC BY 4.0, Pruszynski 2022",
    },
    {
        "key": "marathon_bg",
        "label": "Marathon area BG traps Ae. aegypti",
        "lat": 24.726,
        "lon": -80.935,
        "weather_key": "container_marathon",
        "weather_start": date(2016, 1, 1),
        "weather_end": date(2021, 12, 31),
        "species": "aegypti",
        "commercial": True,
        "license": "CC0, Murray 2022",
    },
    {
        "key": "brownsville_bg",
        "label": "Brownsville 2017 BG-Sentinel container Aedes",
        "lat": 25.90,
        "lon": -97.50,
        "weather_key": "container_brownsville",
        "weather_start": date(2015, 1, 1),
        "weather_end": date(2017, 12, 31),
        "species": "mixed",
        "commercial": True,
        "license": "US EPA public domain",
    },
    {
        "key": "baltimore_bg",
        "label": "Baltimore BG-Sentinel Ae. albopictus",
        "lat": 39.30,
        "lon": -76.62,
        "weather_key": "container_baltimore",
        "weather_start": date(2011, 1, 1),
        "weather_end": date(2017, 12, 31),
        "species": "albopictus",
        "commercial": True,
        "license": "CC BY 4.0, Cary Institute",
    },
)

PRED_KEYS = (
    "packaged",
    "species_matched",
    "tiger_hybrid",
    "tiger_hybrid_thermal",
    "aegypti_chain",
    "tiger_chain",
    "temperature",
)


def load_periods(key: str) -> List[Dict[str, object]]:
    if key == "norfolk_bg":
        return aggregate_norfolk_bg(read_csv(FOLDER / "norfolk_traps.csv"))
    if key == "chicago_weekly":
        return aggregate_chicago(read_csv(FOLDER / "chicago_albopictus.csv"))
    if key == "key_west_bg":
        return aggregate_key_west(FOLDER / "keywest.xlsx")
    if key == "marathon_bg":
        return aggregate_marathon_bg(FOLDER / "marathon_traps.csv")
    if key == "brownsville_bg":
        return aggregate_brownsville(read_csv(FOLDER / "brownsville_2017.csv"))
    if key == "baltimore_bg":
        return aggregate_baltimore(FOLDER / "baltimore_adult.xlsx")
    raise KeyError(key)


def model_series(lat: float, lon: float, days) -> Dict[str, List[Optional[float]]]:
    water = water_balance(days, lat)
    sim = simulate_all(days, lat, water=water)
    hybrid = learned.predict_container_hybrid(days, lat, water, sim, first=0)
    presence = _resolve_container_presence(days, lat, lon, None)
    yellow_w, tiger_w = ranges.container_mix(presence)
    packaged, matched_alb, matched_aeg, hybrid_th, aeg_th, tiger_th, temp = [], [], [], [], [], [], []
    for i, day in enumerate(days):
        night = 0.5 * (day.tmean_c + days[min(i + 1, len(days) - 1)].tmin_c)
        yellow = sim["container"][i]
        tiger_chain = sim.get("container_tiger", sim["container"])[i]
        tiger = hybrid[i]
        packaged.append(yellow * yellow_w + tiger * tiger_w)
        matched_alb.append(tiger)
        matched_aeg.append(yellow)
        hybrid_th.append(tiger * activity.tiger_thermal(night))
        aeg_th.append(yellow * activity.thermal_factor(CONTAINER, night))
        tiger_th.append(tiger_chain * activity.tiger_thermal(night))
        temp.append(day.tmean_c)
    raw = ranges.container_presence(lat, lon)
    return {
        "packaged": packaged,
        "tiger_hybrid": matched_alb,
        "aegypti_chain": matched_aeg,
        "tiger_hybrid_thermal": hybrid_th,
        "aegypti_chain_thermal": aeg_th,
        "tiger_chain_thermal": tiger_th,
        "tiger_chain": [sim.get("container_tiger", sim["container"])[i] for i in range(len(days))],
        "temperature": temp,
        "yellow_weight": yellow_w,
        "tiger_weight": tiger_w,
        "presence_raw": raw,
        "presence_used": presence,
    }


def attach_predictions(periods: List[Dict[str, object]], days, model: Dict[str, object],
                       species: str) -> List[Dict[str, object]]:
    dates = [d.day for d in days]
    out = []
    for row in periods:
        start, end = row["start"], row["end"]
        item = dict(row)
        for key in ("packaged", "tiger_hybrid", "aegypti_chain", "tiger_hybrid_thermal",
                    "aegypti_chain_thermal", "tiger_chain", "tiger_chain_thermal", "temperature"):
            item[key] = period_mean(dates, model[key], start, end)
        if species == "albopictus":
            item["species_matched"] = item["tiger_hybrid"]
        elif species == "aegypti":
            item["species_matched"] = item["aegypti_chain"]
        else:
            item["species_matched"] = item["packaged"]
        if item["packaged"] is None or item["temperature"] is None:
            continue
        out.append(item)
    return out


def observed_species(key: str, periods: Sequence[Dict[str, object]]) -> Dict[str, object]:
    if not periods:
        return {}
    if key == "norfolk_bg":
        alb = sum(float(p["obs"]) for p in periods)
        aeg = sum(float(p.get("aegypti") or 0.0) for p in periods)
    elif key == "brownsville_bg":
        aeg = sum(float(p["aegypti"]) for p in periods)
        alb = sum(float(p["albopictus"]) for p in periods)
    elif key == "marathon_bg":
        aeg = sum(float(p["obs"]) for p in periods)
        alb = sum(float(p.get("albopictus") or 0.0) for p in periods)
    elif key == "key_west_bg":
        aeg = sum(float(p["obs"]) for p in periods)
        alb = 0.0
    elif key in ("chicago_weekly", "baltimore_bg"):
        return {"albopictus_only": True, "tiger_share": 1.0}
    else:
        return {}
    total = aeg + alb
    return {
        "aegypti_sum": aeg,
        "albopictus_sum": alb,
        "tiger_share": (alb / total) if total else None,
    }


def score_one(spec: Dict[str, object]) -> Dict[str, object]:
    periods = load_periods(str(spec["key"]))
    print(f"  weather {spec['key']}", flush=True)
    days = fetch_daily(float(spec["lat"]), float(spec["lon"]), spec["weather_start"], spec["weather_end"],
                       str(spec["weather_key"]))
    model = model_series(float(spec["lat"]), float(spec["lon"]), days)
    scored_periods = attach_predictions(periods, days, model, str(spec["species"]))
    scores = {key: score_series(scored_periods, key) for key in PRED_KEYS}
    scores["calendar"] = score_calendar(scored_periods)
    obs_species = observed_species(str(spec["key"]), scored_periods)
    return {
        "label": spec["label"],
        "species": spec["species"],
        "license": spec["license"],
        "commercial": spec["commercial"],
        "lat": spec["lat"],
        "lon": spec["lon"],
        "n_periods_loaded": len(periods),
        "n_periods_scored": len(scored_periods),
        "years": sorted({int(p["year"]) for p in scored_periods}),
        "table_yellow": None if model["presence_raw"] is None else model["presence_raw"][0],
        "table_tiger": None if model["presence_raw"] is None else model["presence_raw"][1],
        "used_yellow": None if model["presence_used"] is None else model["presence_used"][0],
        "used_tiger": None if model["presence_used"] is None else model["presence_used"][1],
        "mix_yellow": model["yellow_weight"],
        "mix_tiger": model["tiger_weight"],
        "observed_species": obs_species,
        "scores": scores,
    }


def northern_edge_check() -> Dict[str, object]:
    """CDC challenge monthly BG counts at the northern edge. Not used for fitting."""
    files = sorted(FOLDER.glob("cdc2020_aedes_collections_*.csv"))
    rows_out = []
    for path in files:
        by_county: Dict[Tuple[str, str], Dict[str, float]] = {}
        for row in read_csv(path):
            if (row.get("trap_type") or "").upper() not in {"BGS", "BG", "BG-SENTINEL", "BGSENTINEL"}:
                # Keep other trap types too, but record the trap type set.
                pass
            key = (row.get("state") or "", row.get("county") or "")
            block = by_county.setdefault(key, {
                "trap_nights": 0.0, "aegypti": 0.0, "albopictus": 0.0, "months": 0.0,
                "trap_types": set(),
            })
            nights = parse_nights(row.get("num_trap_nights"))
            if nights is None or nights <= 0:
                continue
            block["trap_nights"] += nights
            block["aegypti"] += parse_nights(row.get("num_aegypti_collected")) or 0.0
            block["albopictus"] += parse_nights(row.get("num_albopictus_collected")) or 0.0
            block["months"] += 1
            block["trap_types"].add(row.get("trap_type") or "")
        for (state, county), block in sorted(by_county.items()):
            fips = None
            table = lookup_county(state, county)
            rows_out.append({
                "state": state,
                "county": county,
                "trap_nights": block["trap_nights"],
                "aegypti": block["aegypti"],
                "albopictus": block["albopictus"],
                "albopictus_per_trap_night": (block["albopictus"] / block["trap_nights"]) if block["trap_nights"] else None,
                "trap_types": sorted(t for t in block["trap_types"] if t),
                "table_tiger": None if table is None else table[1],
                "table_yellow": None if table is None else table[0],
                "fips": fips,
            })
    return {
        "license": "CDC challenge asks for acknowledgment; no named commercial license. Not used for fitting.",
        "counties": rows_out,
    }


def parse_nights(text: object) -> Optional[float]:
    from container_heldout import parse_float
    return parse_float(text)


def lookup_county(state: str, county: str) -> Optional[Tuple[float, float]]:
    """Packaged county weight, including the post-2016 updates, at the county centre."""
    needle = f"{state}, {county}".lower()
    table = Path(__file__).resolve().parents[1] / "mosquitomap" / "data" / "container_ranges.csv"
    import csv
    with table.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["county"].lower() == needle:
                return ranges.container_presence(float(row["lat"]), float(row["lon"]))
    return None


def fmt(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if value != value:
            return "—"
        return f"{value:.3f}"
    return str(value)


def clean(value):
    if isinstance(value, float):
        if value != value:
            return None
        return round(value, 4)
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, set):
        return sorted(value)
    return value


def write_report(blob: Dict[str, object]) -> None:
    lines = [
        "# Held-out container Aedes scores for frozen v1.0.1",
        "",
        "Zero-shot scores. The model was not retrained. Primary prediction is the packaged container abundance used by the index.",
        "Temperature is the period mean of daily mean temperature. Calendar is the leave-one-year-out mean catch for the same week.",
        "",
        "| Series | n | Packaged timing | Warm season | Beyond calendar | Between years | Temperature | Calendar | Species-matched |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, block in blob["series"].items():
        scores = block["scores"]
        lines.append(
            f"| {block['label']} | {int(scores['packaged']['n'])} | {fmt(scores['packaged']['timing'])} | "
            f"{fmt(scores['packaged']['warm_season'])} | {fmt(scores['packaged']['beyond_calendar'])} | "
            f"{fmt(scores['packaged']['between_years'])} | {fmt(scores['temperature']['timing'])} | "
            f"{fmt(scores['calendar']['timing'])} | {fmt(scores['species_matched']['timing'])} |"
        )
    lines += ["", "## Range and species mix", ""]
    for key, block in blob["series"].items():
        obs = block.get("observed_species") or {}
        lines.append(
            f"- {block['label']}: table yellow {fmt(block['table_yellow'])}, tiger {fmt(block['table_tiger'])}; "
            f"used after winter taper yellow {fmt(block['used_yellow'])}, tiger {fmt(block['used_tiger'])}; "
            f"mix weights {fmt(block['mix_yellow'])} / {fmt(block['mix_tiger'])}; "
            f"observed tiger share {fmt(obs.get('tiger_share'))}."
        )
    lines += ["", "## Northern-edge CDC counties", ""]
    for row in blob["northern_edge"]["counties"]:
        lines.append(
            f"- {row['state']} {row['county']}: table tiger {fmt(row['table_tiger'])}, "
            f"albopictus {fmt(row['albopictus'])} in {fmt(row['trap_nights'])} trap-nights "
            f"({fmt(row['albopictus_per_trap_night'])} per trap-night)."
        )
    lines += [
        "",
        "## Caveats",
        "",
        "- St Augustine BG-Sentinel and European ovitraps were used to train or choose the packaged hybrid, so they are not scored here.",
        "- Chicago counts have no trap-effort field. The city describes the Mosquito Counts dataset as all identified mosquitoes; BG-Sentinel is the trap CDPH uses for Aedes.",
        "- Norfolk records no zero collections. Catch per recorded collection is biased high if empty traps were omitted.",
        "- Brownsville 2017 is one year, so between-years and beyond-calendar are not scored. Hourly Brownsville traps from 2019 were used for time-of-day curves, not for this abundance series.",
        "- Baltimore traps ran in short summer bouts, so the series is thinner than a weekly network.",
        "- Container predictions are relative abundance, not females per trap, so level error is not reported.",
        "- Norfolk, Chicago, Key West, and Marathon use Open-Meteo daily weather. Brownsville and Baltimore use NASA POWER daily weather because the Open-Meteo free archive returned a daily request limit.",
        "- CDC challenge files are used only for the northern-edge presence check. They are not used for fitting.",
        "- No model change was made. The aegypti chain, already computed as a diagnostic, does not beat the packaged mix on Key West and still loses to temperature on the aegypti series.",
        "",
        "## Attribution",
        "",
        "- City of Norfolk mosquito trap counts, https://data.norfolk.gov/d/wafq-k26c.",
        "- City of Chicago Mosquito Counts, https://data.cityofchicago.org/d/gtpa-7bvk. This site provides applications using data that has been modified for use from its original source, www.cityofchicago.org, the official website of the City of Chicago. The City of Chicago makes no claims as to the content, accuracy, timeliness, or completeness of any of the data provided at this site. The data provided at this site is subject to change at any time. It is understood that the data provided at this site is being used at one's own risk.",
        "- Pruszynski CA (2022) Data in Brief 41:107907, CC BY 4.0.",
        "- Murray HL (2022) Research Ideas and Outcomes 8:e96714, CC0.",
        "- Myer et al. Brownsville trap data, EPA dataset 10.23719/1503723, public domain.",
        "- LaDeau et al. Baltimore adult trap archive, Cary Institute figshare, CC BY 4.0.",
        "- CDC Epidemic Prediction Initiative Aedes Forecasting Challenge 2020 county files, acknowledgment requested.",
        "",
    ]
    REPORT.write_text("\n".join(lines))


def main() -> None:
    needed = ["norfolk_traps.csv", "chicago_albopictus.csv", "marathon_traps.csv",
              "brownsville_2017.csv", "keywest.xlsx", "baltimore_adult.xlsx"]
    missing = [name for name in needed if not (FOLDER / name).exists()]
    if missing:
        raise SystemExit("run python validation/fetch_container_heldout.py first; missing " + ", ".join(missing))
    series = {}
    for spec in SERIES:
        print(f"scoring {spec['key']}", flush=True)
        series[spec["key"]] = score_one(spec)
        packaged = series[spec["key"]]["scores"]["packaged"]
        print(f"  packaged timing {packaged['timing']:.3f}  temp {series[spec['key']]['scores']['temperature']['timing']:.3f}  "
              f"calendar {series[spec['key']]['scores']['calendar']['timing']:.3f}", flush=True)
    blob = {
        "model": "v1.0.1 frozen, zero-shot",
        "primary": PRIMARY,
        "scorecard_changed": False,
        "series": series,
        "northern_edge": northern_edge_check(),
        "excluded": {
            "St Augustine BG-Sentinel": "Used to choose the packaged hybrid.",
            "European VectAbundance ovitraps": "Training data for container_trees.json.",
            "VecDyn town networks": "Already used for the county-table test; VectorByte presumes CC-BY-NC.",
            "CDC Aedes challenge California": "CalSurv permission is required for commercial use.",
        },
    }
    RESULTS.write_text(json.dumps(clean(blob), indent=1) + "\n")
    write_report(blob)
    print(f"wrote {RESULTS.relative_to(HERE.parent)}")
    print(f"wrote {REPORT.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
