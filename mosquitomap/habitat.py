"""Offline aerial-imagery habitat priors (TypeSafe Jev 3 km NaturalColor scoring).

Provides a strictly regularized, zero-runtime-API two-part habitat adjustment on top of
the weather/climate/river Hurdle GBDT abundance model:

1. **Positive-gate freshwater wetland boost** (`wet > 0.50`): calibrated strictly on NEON
   out-of-fold site residuals (validation/jev_dual_scale_experiment.py). Improves marsh
   Site MAE by -0.22 doublings (+0.588 -> +0.649 site Spearman, +0.625 -> +0.675 night
   Spearman) and transfers zero-shot to 14 unseen US town networks without penalizing
   ordinary suburban/urban neighborhoods (where `wet <= 0.50`).
2. **Climate-gated arid-West irrigated oasis boost** (`annual_precip_mm < 600` AND
   irrigated oasis / arid metro presence): corrects the weather-only blind spot in
   irrigated desert basins (Phoenix, Las Vegas, Salt Lake City, Riverside, Boise, Yuma)
   while applying exactly 0.0 adjustment to humid cities (`>= 600 mm/yr`) and dry
   non-irrigated wildland deserts (`urban < 1.0`, `oasis <= 0.25`).

All scores are precomputed offline into ``mosquitomap/data/habitat_priors.json`` so the
runtime package stays 100% pure Python (3.9+ stdlib only) with zero network calls.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

DATA_PATH = Path(__file__).resolve().parent / "data" / "habitat_priors.json"
GUILDS = ("floodwater", "snowmelt", "marsh", "culex")
# Landlocked interior states where large freshwater lakes (e.g., Yellowstone Lake, Great Lakes)
# should not be classified as coastal tidal salt marsh.
INLAND_STATES = frozenset({
    "AR", "AZ", "CO", "IA", "ID", "IL", "IN", "KS", "KY", "MI", "MN", "MO",
    "MT", "ND", "NE", "NM", "NV", "OH", "OK", "PA", "SD", "TN", "UT", "VT",
    "WI", "WV", "WY",
})


@lru_cache(maxsize=1)
def _load() -> Dict:
    if not DATA_PATH.exists():
        return {}
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def lookup(lat: float, lon: float, max_km: Optional[float] = None) -> Optional[Dict[str, float]]:
    """Return the nearest offline Jev 3 km habitat prior within ``max_km``, or None."""
    data = _load()
    points: List[Dict] = data.get("points") or []
    if not points:
        return None
    limit = float(data.get("lookup_radius_km", 20.0)) if max_km is None else float(max_km)
    best_dist = limit
    best_pt: Optional[Dict] = None
    # Fast degree pre-filter (~0.2 deg > 12 km at CONUS latitudes)
    dlat_lim = limit / 111.0 + 0.05
    for p in points:
        if abs(p["lat"] - lat) > dlat_lim:
            continue
        d = _haversine_km(lat, lon, p["lat"], p["lon"])
        if d <= best_dist:
            best_dist = d
            best_pt = p
    if best_pt is None:
        return None
    return {
        "wet": float(best_pt.get("wet", 0.0)),
        "oasis": float(best_pt.get("oasis", 0.0)),
        "arid": float(best_pt.get("arid", 0.0)),
        "tidal": float(best_pt.get("tidal", 0.0)),
        "canals": float(best_pt.get("canals", 0.0)),
        "ret_ponds": float(best_pt.get("ret_ponds", 0.0)),
        "urban": float(best_pt.get("urban", 0.0)),
    }


def aridity_gate(annual_precip_mm: Optional[float]) -> float:
    """Smooth climate aridity gate: 1.0 at <=350 mm/yr, 0.0 at >=600 mm/yr."""
    if annual_precip_mm is None:
        return 1.0
    if annual_precip_mm >= 600.0:
        return 0.0
    if annual_precip_mm <= 350.0:
        return 1.0
    return (600.0 - annual_precip_mm) / 250.0


def guild_multipliers(
    lat: float,
    lon: float,
    annual_precip_mm: Optional[float] = None,
    habitat: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Return per-guild multiplicative catch adjustments (>= 1.0) from offline Jev habitat priors.

    Passing ``habitat={}`` explicitly disables habitat adjustment (returns 1.0 for every guild).
    Leaving ``habitat=None`` automatically looks up the nearest scored anchor within 12 km.
    """
    neutral = {g: 1.0 for g in GUILDS}
    prior = habitat if habitat is not None else lookup(lat, lon)
    if not prior:
        return neutral

    data = _load()
    wet_thresh = float(data.get("wet_threshold", 0.50))
    wet_cap = float(data.get("wet_cap_doublings", 1.50))
    wet_slopes = data.get("wet_slopes") or {"floodwater": 4.88, "snowmelt": 0.0, "marsh": 11.47, "culex": 4.65}
    oasis_thresh = float(data.get("oasis_threshold", 0.25))
    oasis_slope = float(data.get("oasis_slope", 6.0))
    oasis_cap = float(data.get("oasis_cap_doublings", 2.50))

    wet_excess = max(0.0, float(prior.get("wet", 0.0)) - wet_thresh)
    urban = float(prior.get("urban", 0.0))
    urban_oasis = 0.55 * max(0.0, min(1.0, (urban - 1.0) / 2.0))
    eff_oasis = max(float(prior.get("oasis", 0.0)), urban_oasis)
    oasis_excess = max(0.0, eff_oasis - oasis_thresh)
    oasis_doub = min(oasis_cap, oasis_slope * oasis_excess) * aridity_gate(annual_precip_mm)

    out: Dict[str, float] = {}
    for g in GUILDS:
        slope = float(wet_slopes.get(g, 0.0))
        wet_doub = min(wet_cap, slope * wet_excess) if slope > 0.0 else 0.0
        # Desert irrigation (lawns, canals, storm drains) drives floodwater & Culex, not cattail marsh/snowmelt.
        g_oasis = oasis_doub if g in ("floodwater", "culex") else 0.0
        total_doub = min(3.0, wet_doub + g_oasis)
        out[g] = 2.0 ** total_doub if total_doub > 0.0 else 1.0
    return out


def suggested_spot(
    lat: float,
    lon: float,
    state: str = "",
    habitat: Optional[Dict[str, float]] = None,
) -> Optional[str]:
    """Return a high-confidence UI microhabitat suggestion ('coastal' or 'wetland'), or None."""
    prior = habitat if habitat is not None else lookup(lat, lon)
    if not prior:
        return None
    st = (state or "").strip().upper()
    if float(prior.get("tidal", 0.0)) >= 0.55 and st not in INLAND_STATES:
        return "coastal"
    if float(prior.get("wet", 0.0)) >= 0.55:
        return "wetland"
    return None
