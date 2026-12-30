"""Parse the three held-out trap sources and score them with the repo's rank metrics.

Standard library only. The frozen model is applied by heldout_traps_test.py.
Raw downloads stay in validation/cache/, which is not committed.
"""
from __future__ import annotations

import calendar
import csv
import math
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from stdlib_stats import mean, median, spearman
from taxonomy import bite_weight, guild5

NIGHT_HOURS = 15.4  # same footing as florida_districts_test.py
FLOOR = 0.01
PARTIAL_MONTH = (2026, 12)
MIN_SEASON_PERIODS = 6
MIN_YEARS = 6
MIN_PLACE_PERIODS = 8

# Western Culex in these files. Bite weights follow taxonomy.bite_weight.
KERN_SPECIES = {
    "Cx. tarsalis": "Culex tarsalis",
    "Cx. quinquefasciatus": "Culex quinquefasciatus",
}


def parse_day(text: str) -> Optional[date]:
    text = (text or "").strip()
    if not text or text.upper() in {"NA", "NAN"}:
        return None
    text = text.replace("T", " ")[:10]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def parse_float(text: object) -> Optional[float]:
    if text is None:
        return None
    raw = str(text).strip()
    if raw == "" or raw.upper() in {"NA", "NAN", "NONE"}:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def observed_weight(guild: str, species: str) -> float:
    """Town tests count marsh and Culex in bites, and other guilds as females."""
    if guild in ("culex", "marsh"):
        return bite_weight(species)
    return 1.0


def drop_partial_month(year: int, month: int) -> bool:
    return (year, month) == PARTIAL_MONTH


def aggregate_vectorsurv(rows: Iterable[Dict[str, str]]) -> List[Dict[str, object]]:
    """One row per county, trap type, year, and month.

    Effort is repeated on every species row, including ``No Detection``. It is
    taken once. December 2026 is dropped because that snapshot month is partial.
    """
    groups: Dict[Tuple[str, str, int, int], Dict[str, object]] = {}
    for row in rows:
        year = int(row["year"])
        month = int(row["month"])
        if drop_partial_month(year, month):
            continue
        key = (row["county"], row["trap_type"], year, month)
        effort = parse_float(row.get("num_trap_nights"))
        block = groups.get(key)
        if block is None:
            block = {
                "county": row["county"],
                "trap_type": row["trap_type"],
                "year": year,
                "month": month,
                "trap_nights": effort,
                "females": 0.0,
                "bite_females": 0.0,
                "riverside_overlap": row["county"] == "Riverside",
            }
            groups[key] = block
        elif effort is not None and block["trap_nights"] is not None and abs(effort - float(block["trap_nights"])) > 1e-6:
            raise ValueError(f"trap nights disagree within {key}")
        species = (row.get("species") or "").strip()
        count = parse_float(row.get("num_adult_females_collected")) or 0.0
        if species and species != "No Detection" and count:
            block["females"] = float(block["females"]) + count
            block["bite_females"] = float(block["bite_females"]) + count * observed_weight("culex", species)
    out = []
    for block in groups.values():
        nights = block["trap_nights"]
        if nights is None or float(nights) <= 0:
            continue
        block["per_trap_night"] = float(block["bite_females"]) / float(nights)
        block["raw_per_trap_night"] = float(block["females"]) / float(nights)
        out.append(block)
    out.sort(key=lambda r: (str(r["trap_type"]), str(r["county"]), int(r["year"]), int(r["month"])))
    return out


def load_kern_clusters(path: Path) -> Dict[str, Tuple[float, float]]:
    """Mean station coordinate for each Kern trap cluster."""
    buckets: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            lat, lon = parse_float(row.get("lat")), parse_float(row.get("lon"))
            if lat is None or lon is None:
                continue
            buckets[str(row["clust"])].append((lat, lon))
    return {clust: (mean([p[0] for p in pts]), mean([p[1] for p in pts])) for clust, pts in buckets.items()}


def kern_weather_points(clusters: Dict[str, Tuple[float, float]], n_lat: int = 2, n_lon: int = 2
                        ) -> Dict[str, Tuple[float, float]]:
    """Assign clusters to a few weather points by latitude and longitude halves."""
    if not clusters:
        return {}
    lats = sorted(lat for lat, _ in clusters.values())
    lons = sorted(lon for _, lon in clusters.values())
    lat_cut = lats[len(lats) // 2]
    lon_cut = lons[len(lons) // 2]
    groups: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for lat, lon in clusters.values():
        key = f"{'N' if lat >= lat_cut else 'S'}{'E' if lon >= lon_cut else 'W'}"
        groups[key].append((lat, lon))
    return {key: (mean([p[0] for p in pts]), mean([p[1] for p in pts])) for key, pts in groups.items()}


def cluster_weather_key(lat: float, lon: float, lat_cut: float, lon_cut: float) -> str:
    return f"{'N' if lat >= lat_cut else 'S'}{'E' if lon >= lon_cut else 'W'}"


def aggregate_kern(species_rows: Sequence[Dict[str, str]], clusters: Dict[str, Tuple[float, float]]
                   ) -> List[Dict[str, object]]:
    """Weekly cluster catches. Rows without positive trap effort are dropped."""
    buckets: Dict[Tuple[str, date], Dict[str, float]] = {}
    for row in species_rows:
        effort = parse_float(row.get("trap_nights"))
        day = parse_day(row.get("collection_date") or "")
        if effort is None or effort <= 0 or day is None:
            continue
        clust = str(row["clust"])
        if clust not in clusters:
            continue
        key = (clust, day)
        block = buckets.setdefault(key, {"trap_nights": 0.0, "females": 0.0, "bite_females": 0.0})
        # Each species file repeats the same cluster effort. Count effort once per species file
        # by taking the maximum rather than summing the two species rows.
        block["trap_nights"] = max(block["trap_nights"], effort)
        count = parse_float(row.get("total_mosquitoes")) or 0.0
        species = KERN_SPECIES.get((row.get("species") or "").strip(), (row.get("species") or "").strip())
        block["females"] += count
        block["bite_females"] += count * observed_weight("culex", species)
    out = []
    for (clust, day), block in buckets.items():
        lat, lon = clusters[clust]
        nights = block["trap_nights"]
        out.append({
            "clust": clust,
            "day": day,
            "year": day.year,
            "month": day.month,
            "lat": lat,
            "lon": lon,
            "trap_nights": nights,
            "females": block["females"],
            "bite_females": block["bite_females"],
            "per_trap_night": block["bite_females"] / nights,
            "raw_per_trap_night": block["females"] / nights,
        })
    out.sort(key=lambda r: (str(r["clust"]), r["day"]))
    return out


def normalize_trap_type(label: str) -> str:
    text = " ".join((label or "").strip().split())
    if text.lower() == "bg sentinel":
        return "BG Sentinel"
    return text


def norfolk_location(lat: float, lon: float) -> str:
    """Coarse location key. Street addresses are not kept."""
    return f"{lat:.3f},{lon:.3f}"


def norfolk_species_name(label: str) -> str:
    text = " ".join((label or "").replace("/", " ").split())
    if text.lower() in {"males", "mutilated", ""}:
        return ""
    return text


def aggregate_norfolk(rows: Iterable[Dict[str, str]]) -> List[Dict[str, object]]:
    """Nightly guild catch per recorded collection, by trap type.

    Norfolk records no trap-night field and no zero collections. A collection is a
    distinct date, rounded coordinate, and trap type that appears in the file.
    A guild missing from that collection is scored as zero. Collections that caught
    nothing are invisible, so effort is a lower bound and catch per collection is
    biased high. Street addresses are dropped.
    """
    collections: Dict[Tuple[date, str, str], Dict[str, float]] = {}
    for row in rows:
        day = parse_day(row.get("date") or "")
        trap = normalize_trap_type(row.get("trap_type") or "")
        lat, lon = parse_float(row.get("latitude")), parse_float(row.get("longitude"))
        if day is None or not trap or lat is None or lon is None:
            continue
        if day.year < 2014:
            continue
        key = (day, norfolk_location(lat, lon), trap)
        block = collections.setdefault(key, defaultdict(float))
        species = norfolk_species_name(row.get("mosquito_species") or "")
        count = parse_float(row.get("number_of_mosquitos_collected")) or 0.0
        if not species or count <= 0:
            continue
        guild = guild5(species)
        if guild in ("none", "other"):
            continue
        block[guild] += count * observed_weight(guild, species)
        block["collections_marker"] = 1.0
    # Night and trap type: mean guild catch across collections recorded that night.
    nights: Dict[Tuple[date, str], Dict[str, object]] = {}
    for (day, _loc, trap), guilds in collections.items():
        key = (day, trap)
        block = nights.get(key)
        if block is None:
            block = {"day": day, "trap_type": trap, "collections": 0, "guilds": defaultdict(float)}
            nights[key] = block
        block["collections"] = int(block["collections"]) + 1
        for guild, value in guilds.items():
            if guild == "collections_marker":
                continue
            block["guilds"][guild] += value
    out = []
    for block in nights.values():
        n = int(block["collections"])
        row = {"day": block["day"], "year": block["day"].year, "trap_type": block["trap_type"],
               "collections": n}
        for guild in ("floodwater", "snowmelt", "marsh", "culex", "container"):
            row[guild] = float(block["guilds"].get(guild, 0.0)) / n
        out.append(row)
    out.sort(key=lambda r: (str(r["trap_type"]), r["day"]))
    return out


def period_mean(days: Sequence[date], values: Sequence[Optional[float]], start: date, end: date
                ) -> Optional[float]:
    picked = [v for d, v in zip(days, values) if v is not None and start <= d <= end]
    if not picked:
        return None
    return sum(picked) / len(picked)


def month_bounds(year: int, month: int) -> Tuple[date, date]:
    last = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last)


def level_doublings(pred_per_hour: Sequence[float], obs_per_trap_night: Sequence[float]) -> float:
    if not pred_per_hour or not obs_per_trap_night:
        return float("nan")
    pred = mean(pred_per_hour) * NIGHT_HOURS
    obs = mean(obs_per_trap_night)
    return math.log2((pred + FLOOR) / (obs + FLOOR))


def within_season(groups: Dict[object, List[Tuple[float, float]]], min_periods: int = MIN_SEASON_PERIODS
                  ) -> Dict[str, float]:
    rhos = []
    for pairs in groups.values():
        if len(pairs) < min_periods:
            continue
        rho = spearman([a for a, _ in pairs], [b for _, b in pairs])
        if rho == rho:
            rhos.append(rho)
    return {"groups": float(len(rhos)), "median": median(rhos) if rhos else float("nan"),
            "lowest": min(rhos) if rhos else float("nan")}


def between_years(season_obs: Dict[int, float], season_pred: Dict[int, float]) -> Dict[str, float]:
    years = sorted(y for y in season_obs if y in season_pred)
    if len(years) < MIN_YEARS:
        return {"years": float(len(years)), "rho": float("nan")}
    rho = spearman([season_obs[y] for y in years], [season_pred[y] for y in years])
    return {"years": float(len(years)), "rho": rho}


def beyond_calendar(keys: Sequence[Tuple[int, int]], obs: Dict[Tuple[int, int], float],
                    pred: Dict[Tuple[int, int], float]) -> float:
    """Rank correlation after removing each series' mean for that period in the other years."""
    log_obs = {k: math.log(obs[k] + 0.1) for k in keys}
    log_pred = {k: math.log(max(pred[k], 0.0) + FLOOR) for k in keys}
    xs, ys = [], []
    for key in keys:
        year, period = key
        others = [k for k in keys if k[1] == period and k[0] != year]
        if len({k[0] for k in others}) < 5:
            continue
        xs.append(log_obs[key] - mean([log_obs[k] for k in others]))
        ys.append(log_pred[key] - mean([log_pred[k] for k in others]))
    if len(xs) < MIN_PLACE_PERIODS:
        return float("nan")
    return spearman(xs, ys)


def rain_signs(obs: Sequence[float], pred: Sequence[float], rain: Sequence[float]) -> Dict[str, float]:
    return {
        "obs_vs_rain": spearman(obs, rain) if len(obs) >= MIN_PLACE_PERIODS else float("nan"),
        "model_vs_rain": spearman(pred, rain) if len(pred) >= MIN_PLACE_PERIODS else float("nan"),
        "n": float(len(obs)),
    }


def opposite_rain_sign(signs: Dict[str, float]) -> bool:
    a, b = signs.get("obs_vs_rain"), signs.get("model_vs_rain")
    if a is None or b is None or a != a or b != b:
        return False
    return a * b < 0 and abs(a) >= 0.05 and abs(b) >= 0.05
