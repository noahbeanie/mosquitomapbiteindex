"""Slow component: how many adult mosquitoes are on the wing each day.

Daily weather drives a snowpack and three water stores (soil, ground ponding and
rain-filled containers). Standing water recruits immatures, which develop at a
temperature-dependent rate and emerge as adults days later; adults then die off at
a temperature-dependent rate. This is a reduced form of the weather-driven
stage-structured models in the literature (Cailly et al. 2012, Ecol Model 227:7;
Tran et al. 2013, IJERPH 10:1698).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Sequence

from .guilds import CONTAINER_TIGER, FIELD_MORTALITY_PER_DAY, GUILDS, REFERENCE_TEMP_C, Guild

MAX_DEVELOPMENT_DAYS = 120


@dataclass(frozen=True)
class Hydrology:
    """Water-balance constants.

    [neon-fit] values were fitted to night trap catches at 24 NEON sites across the
    United States and checked on 23 others (validation/neon_calibrate.py). They
    describe wildland sites; towns may differ. The rest are [assume].
    """

    soil_capacity_mm: float = 20.0        # rain the ground absorbs before water ponds.
                                          # [neon-fit]; the starting guess was 60
    pond_drain_per_day: float = 0.06      # seepage from ponded water once the soil below
                                          # starts to dry. [neon-fit]; was 0.10
    pond_evap_fraction: float = 0.10      # share of reference evaporation lost by breeding
                                          # pools, which are shaded and fed by run-on.
                                          # [neon-fit], at the lower bound of the search; was 0.6
    pond_reference_mm: float = 160.0      # ponding treated as "all habitat flooded".
                                          # [neon-fit]; was 100
    pond_capacity_mm: float = 240.0       # beyond this, extra water runs off. [assume]
    container_capacity_mm: float = 40.0   # [assume]
    container_evap_fraction: float = 0.5  # shaded containers lose water slowly. [assume]
    flood_memory_days: int = 2            # a rise above the high-water mark of this many
                                          # previous days hatches a new brood. [neon-fit]; was 10
    stranding_depth_mm: float = 12.0      # mean ponded depth below which broods start to
                                          # strand; survival falls linearly to zero.
                                          # [neon-fit]; was 10
    melt_mm_per_degree_day: float = 3.0   # snowmelt per degree above freezing, a mid-range
                                          # degree-day factor. [assume]


DEFAULT_HYDROLOGY = Hydrology()


@dataclass(frozen=True)
class DailyWeather:
    day: date
    tmean_c: float
    tmin_c: float
    tmax_c: float
    precip_mm: float                   # rain plus the water equivalent of snow
    et0_mm: Optional[float] = None
    snow_mm: float = 0.0               # water equivalent of the part that fell as snow


def hargreaves_et0(day: date, lat: float, tmean: float, tmin: float, tmax: float) -> float:
    """Reference evapotranspiration (mm/day), Hargreaves & Samani 1985 as in FAO-56 eq. 52.

    Used when the weather source does not supply ET0.
    """
    j = day.timetuple().tm_yday
    phi = math.radians(lat)
    dr = 1.0 + 0.033 * math.cos(2.0 * math.pi * j / 365.0)
    decl = 0.409 * math.sin(2.0 * math.pi * j / 365.0 - 1.39)
    ws = math.acos(max(-1.0, min(1.0, -math.tan(phi) * math.tan(decl))))
    ra = (24.0 * 60.0 / math.pi) * 0.0820 * dr * (
        ws * math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.sin(ws)
    )  # MJ m-2 day-1
    return max(0.0, 0.0023 * 0.408 * ra * (tmean + 17.8) * math.sqrt(max(0.0, tmax - tmin)))


@dataclass(frozen=True)
class WaterState:
    soil_mm: float
    pond_mm: float
    container_mm: float
    snowpack_mm: float = 0.0


def water_balance(days: Sequence[DailyWeather], lat: float,
                  hydrology: Hydrology = DEFAULT_HYDROLOGY) -> List[WaterState]:
    """Daily snowpack, soil moisture, surface ponding and container water.

    Snow accumulates and melts by degree-days. Rain and melt first refill the soil;
    only the excess over soil capacity ponds on the surface (saturation-excess).
    That is why a shower on dry ground breeds nothing while the same shower in a
    wet week, or a spring thaw, floods ditches and woodland pools.
    """
    h = hydrology
    soil = pond = container = snowpack = 0.0
    out: List[WaterState] = []
    for d in days:
        et0 = d.et0_mm if d.et0_mm is not None else hargreaves_et0(
            d.day, lat, d.tmean_c, d.tmin_c, d.tmax_c)
        snow = min(max(0.0, d.snow_mm), d.precip_mm)
        snowpack += snow
        melt = min(snowpack, h.melt_mm_per_degree_day * max(0.0, d.tmean_c))
        snowpack -= melt
        liquid = d.precip_mm - snow + melt

        soil += liquid
        excess = max(0.0, soil - h.soil_capacity_mm)
        soil -= excess
        soil = max(0.0, soil - et0 * min(1.0, soil / (0.5 * h.soil_capacity_mm)))
        # Ponded water evaporates and, as the soil beneath it dries, seeps away
        # (a high wet-season water table holds water up).
        pond = min(h.pond_capacity_mm, pond + excess)
        seepage = h.pond_drain_per_day * pond * (1.0 - soil / h.soil_capacity_mm)
        pond = max(0.0, pond - h.pond_evap_fraction * et0 - seepage)
        container = min(h.container_capacity_mm, container + liquid)
        container = max(0.0, container - h.container_evap_fraction * et0)
        out.append(WaterState(soil, pond, container, snowpack))
    return out


def flood_pulses(water: Sequence[WaterState],
                 hydrology: Hydrology = DEFAULT_HYDROLOGY) -> List[float]:
    """Newly inundated ground each day, as a fraction of a full-scale flood.

    Floodwater Aedes and Psorophora lay eggs on damp ground above the waterline;
    they hatch when water rises over ground that has been exposed for a while.
    """
    out: List[float] = []
    for i, w in enumerate(water):
        recent = max((x.pond_mm for x in water[max(0, i - hydrology.flood_memory_days):i]),
                     default=0.0)
        out.append(min(1.5, max(0.0, w.pond_mm - recent) / hydrology.pond_reference_mm))
    return out


def wet_habitat(guild: Guild, w: WaterState, hydrology: Hydrology = DEFAULT_HYDROLOGY) -> float:
    """Fraction of a continuous breeder's larval habitat holding water (0-1)."""
    if guild.key in ("container", "container_tiger"):
        wet = w.container_mm / hydrology.container_capacity_mm
    else:
        wet = min(1.0, w.pond_mm / hydrology.pond_reference_mm)
    return guild.baseline_habitat + (1.0 - guild.baseline_habitat) * wet


def adult_mortality(guild: Guild, temp_c: float) -> float:
    """Daily adult mortality rate in the field.

    Laboratory lifespans (weeks) far exceed field survival, so the lab curve supplies
    only the *shape* of the temperature response; its level is pinned to field
    mortality at the reference temperature.
    """
    ref = guild.lifespan(REFERENCE_TEMP_C)
    life = guild.lifespan(temp_c)
    if life <= 0.0:
        return 3.0
    return min(3.0, FIELD_MORTALITY_PER_DAY * ref / life)


def reference_abundance(guild: Guild) -> float:
    """Adult abundance under ideal conditions, used to express abundance as 0-1.

    Continuous breeders: steady state with all habitat wet at the reference
    temperature. Flood-pulse breeders: the brood from one full-scale flood.
    """
    surv = guild.immature_survival(REFERENCE_TEMP_C)
    if guild.recruitment == "pulse":
        return surv
    return surv / (1.0 - math.exp(-adult_mortality(guild, REFERENCE_TEMP_C)))


def _day_length_hours(lat: float, day_of_year: int) -> float:
    """Hours between sunrise and sunset (FAO-56 eq. 34)."""
    decl = 0.409 * math.sin(2.0 * math.pi * day_of_year / 365.0 - 1.39)
    x = -math.tan(math.radians(lat)) * math.tan(decl)
    return 24.0 / math.pi * math.acos(max(-1.0, min(1.0, x)))


def _civil_day_length_hours(lat: float, day_of_year: int) -> float:
    """Hours between morning and evening civil twilight (solar depression -6 deg).

    Photoperiodic insects sense civil twilight rather than geometric sunrise/sunset,
    aligning laboratory critical photoperiods (Urbanski et al. 2012; Mushegian et al. 2021)
    with observed field diapause dates (Tran et al. 2013).
    """
    decl = 0.409 * math.sin(2.0 * math.pi * day_of_year / 365.0 - 1.39)
    lat_r = math.radians(lat)
    denom = max(1e-6, math.cos(lat_r) * math.cos(decl))
    x = (math.sin(math.radians(-6.0)) - math.sin(lat_r) * math.sin(decl)) / denom
    return 24.0 / math.pi * math.acos(max(-1.0, min(1.0, x)))


def tiger_diapause_gate(lat: float, day_of_year: int) -> float:
    """Asymmetric photoperiodic egg-diapause activity fraction (0-1) for Aedes albopictus.

    Separates spring diapause termination from autumn maternal induction:
    - Tropical populations (|lat| <= 25 deg) do not enter photoperiodic diapause (1.0).
    - Maximum diapause incidence increases with latitude from 0% at 25 deg to ~50% at
      30 deg and 98% at >=35 deg (Lounibos et al. 2003; Urbanski et al. 2012).
    - Autumn (shortening days after summer solstice): maternal egg diapause is induced
      around the latitudinal critical photoperiod cline (11.2 + 0.055 * |lat| h in civil
      twilight; Urbanski et al. 2012; Mushegian et al. 2021), hitting 50% around Sep 11-13
      and 90% by late September at 40-44 N (Tran et al. 2013).
    - Spring (lengthening days before summer solstice): overwintered eggs terminate
      diapause once winter chilling completes and civil photoperiod crosses ~12.3 h
      (early March at 40-44 N; Tran et al. 2013), rather than waiting for autumn's CPP.
    """
    alat = abs(lat)
    max_diapause = 0.98 * min(1.0, max(0.0, (alat - 25.0) / 10.0))
    if max_diapause <= 0.0:
        return 1.0
    hem_doy = day_of_year if lat >= 0.0 else ((day_of_year + 182 - 1) % 365) + 1
    dl = _civil_day_length_hours(lat, day_of_year)
    if hem_doy <= 172:
        cpp = 12.3
    else:
        cpp = 11.2 + 0.055 * min(45.0, max(25.0, alat))
    active = 1.0 / (1.0 + math.exp(-3.0 * (dl - cpp)))
    return (1.0 - max_diapause) + max_diapause * active


def microclimate_temp(guild: Guild, tmean_c: float) -> float:
    """Shaded urban microclimate refuge temperature for container Aedes aegypti in extreme heat.

    Peridomestic Aedes aegypti rest inside homes, shaded patios, irrigated vegetation,
    and storm drains that stay 3-6 C cooler than open-air 2 m airport stations during
    desert heatwaves. Buffering above 31 C prevents unphysical 95 %/day die-offs in
    Phoenix and Las Vegas while leaving <= 31 C climates untouched. Exophilic
    Ae. albopictus (container_tiger) does not receive desert indoor buffering.
    """
    if guild.key != "container" or tmean_c <= 31.0:
        return tmean_c
    return 31.0 + 4.5 * math.tanh((tmean_c - 31.0) / 5.5)


def simulate_adults(guild: Guild, days: Sequence[DailyWeather], water: Sequence[WaterState],
                    hydrology: Hydrology = DEFAULT_HYDROLOGY,
                    diapause_lat: Optional[float] = None) -> List[float]:
    """Relative adult abundance per day (1.0 = the guild's reference abundance)."""
    pulses = flood_pulses(water, hydrology) if guild.recruitment == "pulse" else None
    ref = reference_abundance(guild)
    cohorts: List[List[float]] = []  # [size, progress, temp_sum, n_days, min_pond, can_strand]
    adults = 0.0
    out: List[float] = []
    exp = math.exp
    dev_scale = guild.dev_scale
    dev_fn = guild.development
    surv_fn = guild.immature_survival
    life_fn = guild.lifespan
    ref_life = life_fn(REFERENCE_TEMP_C)
    strand_depth = hydrology.stranding_depth_mm
    is_aegypti = guild.key == "container"
    use_diapause = guild.key in ("container", "container_tiger") and diapause_lat is not None
    for i, (d, w) in enumerate(zip(days, water)):
        tmean = microclimate_temp(guild, d.tmean_c) if is_aegypti else d.tmean_c
        life = life_fn(tmean)
        mort = 3.0 if life <= 0.0 else min(3.0, FIELD_MORTALITY_PER_DAY * ref_life / life)
        adults *= exp(-mort)
        dev_step = dev_scale * dev_fn(tmean)
        pond_mm = w.pond_mm
        still_developing: List[List[float]] = []
        for c in cohorts:
            c[1] += dev_step
            c[2] += tmean
            c[3] += 1
            if pond_mm < c[4]:
                c[4] = pond_mm
            if c[1] >= 1.0:
                survival = surv_fn(c[2] / c[3])
                if c[5]:
                    s_ratio = c[4] / strand_depth
                    if s_ratio < 1.0:
                        survival *= s_ratio
                adults += c[0] * survival
            elif c[3] < MAX_DEVELOPMENT_DAYS:
                still_developing.append(c)
        cohorts = still_developing
        if pulses is None:
            steady, pulse = wet_habitat(guild, w, hydrology), 0.0
            if use_diapause:
                steady *= tiger_diapause_gate(diapause_lat, d.day.timetuple().tm_yday)  # type: ignore[arg-type]
        else:
            steady, pulse = guild.baseline_habitat, pulses[i]
        if steady > 0.0:
            cohorts.append([steady, 0.0, 0.0, 0, math.inf, 0.0])
        if pulse > 0.0:
            cohorts.append([pulse, 0.0, 0.0, 0, math.inf, 1.0])
        out.append(adults / ref)
    return out


def simulate_all(days: Sequence[DailyWeather], lat: float,
                 hydrology: Hydrology = DEFAULT_HYDROLOGY,
                 guilds: Sequence[Guild] = GUILDS,
                 water: Optional[Sequence[WaterState]] = None) -> Dict[str, List[float]]:
    """Relative adult abundance per day for every guild, plus the water stores."""
    if water is None:
        water = water_balance(days, lat, hydrology)
    result: Dict[str, List[float]] = {
        g.key: simulate_adults(g, days, water, hydrology) for g in guilds}
    for g in guilds:
        if g.key == "container":
            result["container_tiger"] = simulate_adults(
                CONTAINER_TIGER, days, water, hydrology, diapause_lat=lat)
            break
    result["pond_mm"] = [w.pond_mm for w in water]
    result["container_mm"] = [w.container_mm for w in water]
    result["snowpack_mm"] = [w.snowpack_mm for w in water]
    return result
