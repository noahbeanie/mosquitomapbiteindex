"""Shared loaders and statistics for the NEON validation scripts."""
from __future__ import annotations

import csv
import gzip
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import openmeteo  # noqa: E402
from mosquitomap.abundance import DailyWeather  # noqa: E402

CACHE = HERE / "cache"
TRAP_GUILDS = ("floodwater", "culex")  # CO2 light traps barely catch container Aedes

# Official NEON Eco-Climatic Domains (D01-D20) for all 47 terrestrial NEON sites.
# Used for leak-free spatial block cross-validation (Roberts et al. 2017, Ecography).
NEON_DOMAIN: Dict[str, str] = {
    "HARV": "D01", "BART": "D01",
    "SCBI": "D02", "SERC": "D02", "BLAN": "D02",
    "OSBS": "D03", "DSNY": "D03", "JERC": "D03",
    "GUAN": "D04", "LAJA": "D04",
    "UNDE": "D05", "STEI": "D05", "TREE": "D05",
    "KONZ": "D06", "KONA": "D06", "UKFS": "D06",
    "ORNL": "D07", "GRSM": "D07", "MLBS": "D07",
    "TALL": "D08", "DELA": "D08", "LENO": "D08",
    "WOOD": "D09", "DCFS": "D09", "NOGP": "D09",
    "CPER": "D10", "STER": "D10",
    "CLBJ": "D11", "OAES": "D11",
    "YELL": "D12",
    "NIWO": "D13", "RMNP": "D13", "MOAB": "D13",
    "SRER": "D14", "JORN": "D14",
    "ONAQ": "D15",
    "WREF": "D16", "ABBY": "D16",
    "SJER": "D17", "SOAP": "D17", "TEAK": "D17",
    "TOOL": "D18", "BARR": "D18",
    "BONA": "D19", "DEJU": "D19", "HEAL": "D19",
    "PUUM": "D20",
}


class Site(NamedTuple):
    key: str
    lat: float
    lon: float


class Bout(NamedTuple):
    day: date
    period: str          # "night" or "day"
    n_traps: int
    trap_hours: float
    catch: Dict[str, float]  # females per trap-hour: floodwater (all flood-type species) and
                             # its two parts snowmelt and summer_flood; culex (all standing-water
                             # genera) and its two parts culex_genus and marsh; container
    collected_ts: float      # mean collection time, Unix seconds; traps ran trap_hours before it


def load_sites() -> List[Site]:
    with open(HERE / "data" / "neon_sites.csv", newline="") as handle:
        return [Site(r["site"], float(r["latitude"]), float(r["longitude"]))
                for r in csv.DictReader(handle)]


def load_bouts() -> Dict[str, List[Bout]]:
    out: Dict[str, List[Bout]] = {}
    with open(HERE / "data" / "neon_site_bouts.csv", newline="") as handle:
        for r in csv.DictReader(handle):
            out.setdefault(r["site"], []).append(Bout(
                date.fromisoformat(r["date"]), r["night_or_day"], int(r["n_traps"]),
                float(r["trap_hours"]),
                {"floodwater": float(r["floodwater"]), "snowmelt": float(r["snowmelt"]),
                 "summer_flood": float(r["floodwater"]) - float(r["snowmelt"]),
                 "culex": float(r["culex"]), "culex_genus": float(r["culex_genus"]),
                 "marsh": float(r["culex"]) - float(r["culex_genus"]),
                 # the same two, each species weighted by how readily it bites people
                 "bite_culex": float(r["bite_culex"]), "bite_marsh": float(r["bite_marsh"]),
                 "container": float(r["container"])},
                datetime.fromisoformat(r["collected_utc"]).replace(tzinfo=timezone.utc).timestamp()))
    return out


def load_weather(site: str, with_snow: bool = True) -> Optional[List[DailyWeather]]:
    """Daily weather for a NEON site from the cache; gaps are filled by persistence."""
    path = CACHE / f"neon_daily_{site}.json"
    if not path.exists():
        return None
    return openmeteo.parse_daily(json.loads(path.read_text()), with_snow)


def load_sensors(site: str) -> Optional[Dict[str, Dict]]:
    """On-site sensor records from fetch_neon_sensors.py: variable -> {hour: value}.

    Hours are whole hours since the Unix epoch (UTC). Also returns the height of the
    wind sensor in metres under "wind_height_m".
    """
    path = CACHE / f"neon_sensors_{site}.json.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt") as handle:
        raw = json.load(handle)
    out: Dict[str, Dict] = {k: {int(h): float(v) for h, v in raw[k]["hours"]}
                            for k in ("wind", "rh", "temp", "rain_tipping", "rain_weighing")}
    out["wind_height_m"] = raw["wind"]["height_m"]
    return out


def window_hours(bout: Bout) -> range:
    """Whole UTC hours a trap was open."""
    start = bout.collected_ts - bout.trap_hours * 3600.0
    return range(int(start // 3600), int(bout.collected_ts // 3600) + 1)


def ranks(x: Sequence[float]) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    for value in np.unique(x):
        tied = x == value
        if tied.sum() > 1:
            r[tied] = r[tied].mean()
    return r


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0.0 or ry.std() == 0.0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def partial_spearman(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> float:
    """Rank correlation of x and y after removing what z explains of each."""
    rxy, rxz, ryz = spearman(x, y), spearman(x, z), spearman(y, z)
    denom = np.sqrt((1.0 - rxz ** 2) * (1.0 - ryz ** 2))
    if not np.isfinite(denom) or denom < 1e-9:
        return float("nan")
    return float((rxy - rxz * ryz) / denom)
