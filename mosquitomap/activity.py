"""Fast component: what fraction of the adults present are biting this hour.

Each factor is a multiplier between 0 and 1 (moonlight can exceed 1 slightly).
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

from . import astro
from .guilds import TIGER_TEMP_PEAK_C, TIGER_TEMP_WIDTH_C, DielPattern, Guild

# Wind: suction-trap catches of Florida mosquitoes fell ~50 % at 0.5 m/s and ~75 %
# at 1.0 m/s, with no threshold below which wind had no effect (Bidlingmayer, Day &
# Evans 1995, J Am Mosq Control Assoc 11:295). That is a halving per 0.5 m/s at the
# trap. [field] How much of the forecast wind reaches the mosquitoes is set by each
# setting's ``shelter`` (guilds.py), which is calibrated against trap catches.
WIND_HALVING_MS = 0.5
# Weather-service wind is measured at 10 m; FAO-56 eq. 47 converts to 2 m.
WIND_10M_TO_2M = 4.87 / math.log(67.8 * 10.0 - 5.42)

RAIN_HALVING_MM_PER_H = 4.0  # [assume] biting halves in 4 mm/h rain

_SUBSTEPS = 4  # diel pattern is averaged over the hour


def wind_factor(wind_10m_ms: float, shelter: float) -> float:
    """Fraction of biting that survives the wind at the height and place people stand."""
    local = max(0.0, wind_10m_ms) * WIND_10M_TO_2M * shelter
    return 0.5 ** (local / WIND_HALVING_MS)


def rain_factor(precip_mm_per_h: float) -> float:
    return 1.0 / (1.0 + max(0.0, precip_mm_per_h) / RAIN_HALVING_MM_PER_H)


@lru_cache(maxsize=None)
def _bite_peak(guild_key: str, q: float, tmin: float, tmax: float) -> float:
    from .thermal import Briere
    return Briere(q, tmin, tmax).peak()


def thermal_factor(guild: Guild, temp_c: float) -> float:
    """Biting-rate thermal response, scaled so the guild's optimum temperature = 1."""
    b = guild.bite_rate
    return b(temp_c) / _bite_peak(guild.key, b.q, b.tmin, b.tmax)


def tiger_thermal(temp_c: float) -> float:
    """How readily the Asian tiger mosquito comes to people at this temperature, 0 to 1.

    Measured on people in the field, where the yellow fever mosquito's curve is a
    laboratory biting rate: it peaks cooler and falls away in heat (guilds.py).
    """
    return math.exp(-0.5 * ((temp_c - TIGER_TEMP_PEAK_C) / TIGER_TEMP_WIDTH_C) ** 2)


SNOWMELT_COLD_ZERO_C = 4.0   # below 4 C spring/woodland Aedes are immobilized
SNOWMELT_COLD_FULL_C = 10.0  # at/above 10 C snowmelt biting uses its night catch unscaled
SNOWMELT_HEAT_FULL_C = 34.0  # above 34 C cold-adapted snowmelt Aedes cease host-seeking
SNOWMELT_HEAT_ZERO_C = 40.0  # lethal upper bound for snowmelt biting
THERMAL_GATE_REF = 0.05      # relative thermal_factor below which physiological shutdown tapers to 0


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if x <= edge0:
        return 0.0
    if x >= edge1:
        return 1.0
    t = (x - edge0) / (edge1 - edge0)
    return t * t * (3.0 - 2.0 * t)


def relative_thermal(guild: Guild, temp_c: float, night_temp_c: float) -> float:
    """How this hour's temperature shifts biting relative to the night as a whole.

    Used where abundance is a learned night catch, which already carries the night's
    temperature: applying the full thermal curve again would count it twice and
    push cold places far too low. Inside active temperatures (``thermal_factor >= 0.05``)
    the ratio is held between a half and two. Near or beyond the published Brière
    physiological limits (``Tmin`` / ``Tmax``), a smooth gate shuts activity down to 0
    so freezing or lethal-heat hours do not read at 0.5. Guilds with
    ``hourly_thermal=False`` (snowmelt) stay at 1.0 between 10 C and 34 C with smooth
    cold (4-10 C) and heat (34-40 C) cutoffs.
    """
    if not guild.hourly_thermal:
        if temp_c <= SNOWMELT_COLD_ZERO_C or temp_c >= SNOWMELT_HEAT_ZERO_C:
            return 0.0
        if temp_c < SNOWMELT_COLD_FULL_C:
            return _smoothstep(SNOWMELT_COLD_ZERO_C, SNOWMELT_COLD_FULL_C, temp_c)
        if temp_c > SNOWMELT_HEAT_FULL_C:
            return 1.0 - _smoothstep(SNOWMELT_HEAT_FULL_C, SNOWMELT_HEAT_ZERO_C, temp_c)
        return 1.0
    tf = thermal_factor(guild, temp_c)
    if tf <= 0.0:
        return 0.0
    reference = max(thermal_factor(guild, night_temp_c), THERMAL_GATE_REF)
    rel = min(2.0, max(0.5, tf / reference))
    if tf < THERMAL_GATE_REF:
        rel *= _smoothstep(0.0, THERMAL_GATE_REF, tf)
    return rel


@lru_cache(maxsize=4096)
def _events(day_index: int, lat: float, lon: float):
    return astro.sun_events(day_index, lat, lon)


@lru_cache(maxsize=4096)
def _solar_extremes(day_index: int, lat: float, lon: float):
    """(midnight_elevation_deg, noon_elevation_deg) for a solar day."""
    midnight = day_index * 86400.0 - lon * 240.0
    noon = midnight + 43200.0
    return astro.solar_elevation(midnight, lat, lon), astro.solar_elevation(noon, lat, lon)


def _hours_from_nearest(ts: float, lat: float, lon: float, which: int) -> Optional[float]:
    """Signed hours since the nearest sunrise (which=0) or sunset (which=1).

    During Arctic polar day (midnight sun, when ``sun_events`` returns ``(None, None)``
    while noon elevation is positive), sunset and sunrise coalesce continuously at solar
    midnight so crepuscular activity peaks during the daily solar-elevation trough instead
    of vanishing discontinuously at the Arctic Circle.
    """
    k = astro.solar_day_index(ts, lon)
    best: Optional[float] = None
    for day in (k - 1, k, k + 1):
        event = _events(day, lat, lon)[which]
        if event is None:
            _, noon_elev = _solar_extremes(day, lat, lon)
            if noon_elev > 0.0:
                event = (day + (1 if which == 1 else 0)) * 86400.0 - lon * 240.0
            else:
                continue
        delta = (ts - event) / 3600.0
        if best is None or abs(delta) < abs(best):
            best = delta
    return best


def daylight_factor(ts: float, lat: float, lon: float) -> float:
    """Daylight fraction (0 = dark/twilight trough, 1 = full bright daylight).

    Normally ramps linearly from civil twilight (-6 deg) to +6 deg solar elevation.
    When the sun never dips below -6 deg (sub-Arctic summer twilight and polar day,
    north of ~60.5 N), elevation is measured relative to the daily minimum so the
    midnight solar trough still registers as twilight/night rather than midday glare.
    """
    elevation = astro.solar_elevation(ts, lat, lon)
    if abs(lat) > 55.0:
        min_elev, _ = _solar_extremes(astro.solar_day_index(ts, lon), lat, lon)
        if min_elev > -6.0:
            elevation -= min_elev + 6.0
    return min(1.0, max(0.0, (elevation + 6.0) / 12.0))


def _bump(hours: Optional[float], height: float, centre: float, sigma: float) -> float:
    if hours is None:
        return 0.0
    return height * math.exp(-0.5 * ((hours - centre) / sigma) ** 2)


def northern_diel_pattern(guild: Guild, lat: float) -> DielPattern:
    """Latitude-adjusted diel pattern for nocturnal standing-water guilds.

    The base Culex/marsh curves were fitted to subtropical catches at ~26 N (Miami-Dade and
    Brownsville), where Culex nigripalpus produces a sharp sunset spike. North of 32 N the
    assemblage shifts to nocturnal temperate species (Cx. pipiens, Cx. tarsalis, Anopheles),
    which rise into full darkness (~1 h after sunset) without a strong pre-sunset spike
    (Mitchell 1982 at 41.6 N; Uelmen et al. 2023 at 42.0 N). Leaves <= 32 N unchanged and
    preserves the two-hour post-sunset share at 42 N (Vaidyanathan & Edman 1997).
    """
    alat = abs(lat)
    if guild.key not in ("culex", "marsh") or alat <= 32.0:
        return guild.diel
    t = 1.0 if alat >= 42.0 else ((alat - 32.0) / 10.0)
    s = t * t * (3.0 - 2.0 * t)
    d = guild.diel
    dusk_h, dusk_c, dusk_s = d.dusk
    return DielPattern(
        day=d.day,
        night=d.night,
        dusk=(dusk_h * (1.0 - 0.65 * s), dusk_c + 1.25 * s, dusk_s),
        dawn=d.dawn,
    )


def diel_at(pattern: DielPattern, ts: float, lat: float, lon: float) -> float:
    """Diel activity at an instant."""
    daylight = daylight_factor(ts, lat, lon)
    level = daylight * pattern.day + (1.0 - daylight) * pattern.night
    # Above 50 N, summer twilight lengthens sharply as the sun grazes the horizon;
    # widen the crepuscular dusk Gaussian proportionally while leaving <= 50 N untouched.
    twilight_scale = 1.0 + 2.0 * min(1.0, max(0.0, (abs(lat) - 50.0) / 20.0))
    dh, dc, ds = pattern.dusk
    level += _bump(_hours_from_nearest(ts, lat, lon, 1), dh, dc, ds * twilight_scale)
    level += _bump(_hours_from_nearest(ts, lat, lon, 0), *pattern.dawn)
    return level


def diel_factor(pattern: DielPattern, hour_start_ts: float, lat: float, lon: float) -> float:
    """Diel activity averaged over the hour beginning at ``hour_start_ts``."""
    step = 3600.0 / _SUBSTEPS
    return sum(
        diel_at(pattern, hour_start_ts + (i + 0.5) * step, lat, lon) for i in range(_SUBSTEPS)
    ) / _SUBSTEPS


def moon_factor(guild: Guild, hour_start_ts: float, lat: float, lon: float,
                cloud_pct: Optional[float]) -> float:
    """Boost to night flight under moonlight.

    Vehicle-mounted (non-attractant) trap catches of Gulf Coast mosquitoes fell
    during a lunar eclipse and recovered when the full moon reappeared (Janousek &
    Olson 1994, J Am Mosq Control Assoc 10). Direction is established; the size
    of the boost is [assume].
    """
    if guild.moon_gain <= 0.0:
        return 1.0
    mid = hour_start_ts + 1800.0
    if astro.solar_elevation(mid, lat, lon) > -6.0:
        return 1.0
    return 1.0 + guild.moon_gain * astro.moonlight(mid, lat, lon, cloud_pct)
