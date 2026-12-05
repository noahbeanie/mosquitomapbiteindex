"""The MosquitoMap.US score: combine abundance and activity into an hourly 0-10 score.

    bite pressure  B = sum over guilds of  weight x abundance x activity
    index          I = clamp(10 + log2(B / B10), 0, 10)

The scale is logarithmic because bite pressure spans orders of magnitude: each
index point is a doubling. B10 is the pressure that scores 10; it is set so that a
typical summer evening across fifteen US cities peaks at 5.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, tzinfo
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from . import activity, habitat as habitat_mod, learned, ranges
from .abundance import DailyWeather, simulate_all, water_balance
from .guilds import ALL_GUILDS, SETTINGS, TIGER_DIEL, Setting

# Bite pressure that maps to index 10. The scale is anchored in the middle, not at
# the top: this value makes the median June-August daily peak across fifteen US cities
# (suburban setting, 2023-2025) come out at 5.0, so "5" means a typical summer evening
# in a US city and each point doubles or halves from there.
# validation/climatology.py reports that median; re-anchor if the model changes.
B10 = 1.07
RECOMMENDED_SPINUP_DAYS = 45

CATEGORIES = (
    (2.0, "Minimal"),
    (4.0, "Low"),
    (6.0, "Moderate"),
    (8.0, "High"),
    (math.inf, "Severe"),
)


@dataclass(frozen=True)
class HourlyWeather:
    """Weather for the hour beginning at ``time`` (timezone-aware)."""

    time: datetime
    temp_c: float
    rh_pct: float                     # recorded but not used: trap catches at 45 sites showed
                                      # no drop in dry air (docs/SCIENCE.md 5.5)
    wind_ms: float                    # sustained wind speed at 10 m
    precip_mm: float                  # rain falling during this hour
    cloud_pct: Optional[float] = None
    et0_mm: Optional[float] = None    # reference evapotranspiration during this hour
    snow_mm: float = 0.0              # water equivalent of the part of precip_mm that was snow


@dataclass(frozen=True)
class HourResult:
    time: datetime
    index: float
    category: str
    bite_pressure: float
    contributions: Dict[str, float]   # bite pressure by guild
    abundance: Dict[str, float]       # relative adult abundance by guild
    factors: Dict[str, float] = field(default_factory=dict)  # shared weather multipliers
    catch: Dict[str, float] = field(default_factory=dict)    # learned night catch per trap-hour,
                                                             # for guilds where it was used
    usual: Optional[float] = None     # share of nights in this place's own record with fewer biting
                                      # mosquitoes about than tonight (compute(..., local=True))
    index_lo: Optional[float] = None  # lower bound of calibrated 80% split-conformal PI (0-10)
    index_hi: Optional[float] = None  # upper bound of calibrated 80% split-conformal PI (0-10)


def category(index: float) -> str:
    index = round(index, 1)  # so a displayed 6.0 is never labelled "Moderate"
    for upper, name in CATEGORIES:
        if index < upper:
            return name
    return CATEGORIES[-1][1]


def to_index(bite_pressure: float) -> float:
    if bite_pressure <= 0.0:
        return 0.0
    return min(10.0, max(0.0, 10.0 + math.log2(bite_pressure / B10)))


def daily_weather(hours: Sequence[HourlyWeather]) -> List[DailyWeather]:
    """Aggregate hourly records to local calendar days (gaps are filled by persistence)."""
    by_day: Dict[date, List[HourlyWeather]] = {}
    for h in hours:
        by_day.setdefault(h.time.date(), []).append(h)
    out: List[DailyWeather] = []
    day = min(by_day)
    last = max(by_day)
    previous: Optional[DailyWeather] = None
    while day <= last:
        recs = by_day.get(day)
        if recs:
            temps = [r.temp_c for r in recs]
            et0 = None
            if all(r.et0_mm is not None for r in recs) and len(recs) >= 20:
                et0 = sum(r.et0_mm for r in recs)  # type: ignore[misc]
            previous = DailyWeather(day, sum(temps) / len(temps), min(temps), max(temps),
                                    sum(r.precip_mm for r in recs), et0,
                                    sum(r.snow_mm for r in recs))
            out.append(previous)
        elif previous is not None:
            out.append(DailyWeather(day, previous.tmean_c, previous.tmin_c, previous.tmax_c, 0.0, None))
        day += timedelta(days=1)
    return out


def merge_days(history: Sequence[DailyWeather], recent: Sequence[DailyWeather],
               partial: Iterable[date] = ()) -> List[DailyWeather]:
    """One continuous daily record from a long history and the days built from hourly data.

    Hourly-derived days win where both exist, except days listed in ``partial`` (too
    few hours to trust), where the history wins if it has that day. Gaps are filled
    by carrying the previous day's temperature forward with no rain.
    """
    by_day = {d.day: d for d in history}
    skip = set(partial)
    for d in recent:
        if d.day not in skip or d.day not in by_day:
            by_day[d.day] = d
    out: List[DailyWeather] = []
    day, last = min(by_day), max(by_day)
    while day <= last:
        if day in by_day:
            out.append(by_day[day])
        else:
            p = out[-1]
            out.append(DailyWeather(day, p.tmean_c, p.tmin_c, p.tmax_c, 0.0, None))
        day += timedelta(days=1)
    return out


def _resolve_container_presence(
    days: Sequence[DailyWeather],
    lat: float,
    lon: float,
    container: Optional[Tuple[float, float]],
) -> Optional[Tuple[float, float]]:
    """County/regional container presence with climatological winter-freeze taper for Ae. albopictus."""
    raw = container if container is not None else ranges.container_presence(lat, lon)
    if container is None and raw is not None and len(days) >= 365 and raw[1] > 0.0:
        by_month: Dict[int, List[float]] = {}
        for d in days:
            by_month.setdefault(d.day.month, []).append(d.tmean_c)
        if len(by_month) >= 12:
            coldest_month = min(sum(v) / len(v) for v in by_month.values())
            raw = (raw[0], raw[1] * ranges.tiger_winter_factor(coldest_month))
    return raw


def _apply_habitat_priors(
    catch: Optional[Dict[str, List[Optional[float]]]],
    lat: float,
    lon: float,
    annual_precip_mm: Optional[float],
    habitat: Optional[Dict[str, float]],
) -> None:
    if catch is None:
        return
    mults = habitat_mod.guild_multipliers(lat, lon, annual_precip_mm=annual_precip_mm, habitat=habitat)
    for g, mult in mults.items():
        if mult == 1.0:
            continue
        series = catch.get(g)
        if series is None:
            continue
        for k, v in enumerate(series):
            if v is not None:
                series[k] = v * mult


def compute(hours: Iterable[HourlyWeather], lat: float, lon: float,
            setting: Union[str, Setting] = "suburban",
            start: Optional[datetime] = None,
            history: Optional[Sequence[DailyWeather]] = None,
            local: bool = False,
            river: Optional[Dict[date, float]] = None,
            container: Optional[Tuple[float, float]] = None,
            habitat: Optional[Dict[str, float]] = None) -> List[HourResult]:
    """Compute the hourly mosquito score.

    ``hours`` is the hourly weather for the period of interest plus what precedes it.
    ``history`` is an optional multi-year daily record for the same place. With at
    least two years of daily weather in total, reaching back to 1 January of the
    year being scored, abundance for the flood and standing-water guilds comes from
    the learned model (learned.py), which is the more accurate path. Without it the
    mechanistic chain is used alone and needs about 45 days of antecedent weather.

    ``river`` is an optional record of the daily flow of the river beside the place,
    by day, at least three years long (usgs.py). With it the learned model also
    reads how high the river has run over the last seven weeks.

    ``container`` is the chance that each of the two container mosquitoes is
    established at the place: (yellow fever mosquito, tiger mosquito), each 0 to 1.
    Left out, it is looked up in the county table (ranges.py). The guild's abundance
    is scaled by the chance that either is there, and its hours are a blend of the
    two species' habits.

    Results are returned for hours at or after ``start`` (default: all).
    """
    hours = sorted(hours, key=lambda h: h.time)
    if not hours:
        return []
    cfg = SETTINGS[setting] if isinstance(setting, str) else setting
    per_day: Dict[date, int] = {}
    for h in hours:
        per_day[h.time.date()] = per_day.get(h.time.date(), 0) + 1
    days = merge_days(history or [], daily_weather(hours),
                      partial=[d for d, n in per_day.items() if n < 20])
    water = water_balance(days, lat)
    sim = simulate_all(days, lat, water=water)
    day_pos = {d.day: i for i, d in enumerate(days)}

    # The container guild: how much of a full population is each species here.
    raw_presence = _resolve_container_presence(days, lat, lon, container)
    yellow, tiger = ranges.container_mix(raw_presence)
    present = {g.key: yellow + tiger if g.key == "container" else 1.0 for g in ALL_GUILDS}

    first_day = (start or hours[0].time).date()
    tiger_series = (
        learned.predict_container_hybrid(
            days, lat, water, sim,
            first=0 if local else max(0, day_pos.get(first_day, 0) - 1),
        )
        if tiger > 0.0
        else sim.get("container_tiger", sim["container"])
    )
    catch = None
    climate = learned.climate_from_days(days, lat=lat)
    if climate is not None:
        catch = learned.predict_catch(days, lat, climate, water, sim,
                                      first=0 if local else max(0, day_pos.get(first_day, 0) - 1), river=river)
        _apply_habitat_priors(catch, lat, lon, climate.annual_precip_mm, habitat)

    # How tonight compares with this place's own past. The level of a place is the
    # model's weakest part and its timing the strongest (docs/SCIENCE.md 5.12), so the
    # rank of a night among the nights before it at the same place is worth more than
    # the number itself. Needs a year of scored nights before the period asked for.
    def about(k: int) -> Optional[float]:
        total = 0.0
        for g in ALL_GUILDS:
            if g.key == "container":
                a = sim["container"][k] * yellow + tiger_series[k] * tiger
            elif g.mechanistic and (catch is None or catch.get(g.key) is None):
                a = sim[g.key][k] * present[g.key]
            elif catch is not None and catch.get(g.key) is not None and catch[g.key][k] is not None:
                a = catch[g.key][k] / learned.CATCH_REFERENCE[g.key]
            elif catch is not None and catch.get(g.key) is not None:
                return None
            else:
                a = 0.0
            total += cfg.weights.get(g.key, 0.0) * a
        return total

    past: List[float] = []
    if local and catch is not None:
        past = sorted(v for v in (about(k) for k in range(day_pos.get(first_day, 0))) if v is not None)

    night_temp = [0.5 * (d.tmean_c + days[min(k + 1, len(days) - 1)].tmin_c) for k, d in enumerate(days)]
    q80 = learned.conformal_halfwidth("q80") if catch is not None else None

    results: List[HourResult] = []
    for h in hours:
        if start is not None and h.time < start:
            continue
        ts = h.time.timestamp()
        i = day_pos[h.time.date()]
        # A learned value describes the night that begins on a given evening, so the
        # small hours belong to the previous day's night.
        night = i - 1 if h.time.hour < 6 and i > 0 else i
        wind = activity.wind_factor(h.wind_ms, cfg.shelter)
        rain = activity.rain_factor(h.precip_mm)
        shared = wind * rain
        contributions: Dict[str, float] = {}
        abundance: Dict[str, float] = {}
        caught: Dict[str, float] = {}
        for g in ALL_GUILDS:
            a = sim[g.key][i] if g.mechanistic else 0.0
            thermal = activity.thermal_factor(g, h.temp_c)
            if catch is not None and catch.get(g.key) is not None and catch[g.key][night] is not None:
                caught[g.key] = catch[g.key][night]
                a = caught[g.key] / learned.CATCH_REFERENCE[g.key]
                # The learned catch already reflects that night's temperature, so the
                # hour only shifts it by how much warmer or colder it is than the night.
                thermal = activity.relative_thermal(g, h.temp_c, night_temp[night])
            diel_pat = activity.northern_diel_pattern(g, lat)
            act = (
                activity.diel_factor(diel_pat, ts, lat, lon)
                * thermal
                * activity.moon_factor(g, ts, lat, lon, h.cloud_pct)
                * shared
            )
            if g.key == "container":
                # Two species with different seasonality and hours: tropical yellow fever keeps
                # continuous recruitment and its dusk/dawn curve, while temperate Asian tiger uses
                # the latitude-invariant Hurdle hybrid (diapause + weather) and its all-day curve.
                a_yellow = sim["container"][i] * yellow
                a_tiger = tiger_series[i] * tiger
                a = a_yellow + a_tiger
                if a > 0.0 and a_tiger > 0.0:
                    as_tiger = activity.diel_factor(TIGER_DIEL, ts, lat, lon) * activity.tiger_thermal(h.temp_c) * shared
                    act = (a_yellow * act + a_tiger * as_tiger) / a
            abundance[g.key] = a
            contributions[g.key] = cfg.weights.get(g.key, 0.0) * a * act
        pressure = sum(contributions.values())
        score = to_index(pressure)
        index_lo = index_hi = None
        if q80 is not None and caught:
            if pressure <= 0.0:
                index_lo = index_hi = 0.0
            else:
                half = learned.conformal_halfwidth("q80", score=score)
                index_lo = max(0.0, score - half)
                index_hi = min(10.0, score + half)
        usual = None
        if len(past) >= 365:
            tonight = about(night)
            if tonight is not None:
                usual = bisect.bisect_left(past, tonight) / len(past)
        results.append(HourResult(
            time=h.time, index=score, category=category(score), bite_pressure=pressure,
            contributions=contributions, abundance=abundance,
            factors={"wind": wind, "rain": rain}, catch=caught, usual=usual,
            index_lo=index_lo, index_hi=index_hi,
        ))
    return results


def compute_multi(hours: Iterable[HourlyWeather], lat: float, lon: float,
                  settings: Sequence[str] = ("suburban", "urban", "wetland", "coastal"),
                  start: Optional[datetime] = None,
                  history: Optional[Sequence[DailyWeather]] = None,
                  local: bool = False,
                  river: Optional[Dict[date, float]] = None,
                  container: Optional[Tuple[float, float]] = None,
                  habitat: Optional[Dict[str, float]] = None,
                  past_by_setting: Optional[Dict[str, Sequence[float]]] = None) -> Dict[str, List[HourResult]]:
    """Compute hourly scores for multiple habitat settings while sharing hydrology and GBDTs once."""
    hours = sorted(hours, key=lambda h: h.time)
    if not hours:
        return {s: [] for s in settings}
    per_day: Dict[date, int] = {}
    for h in hours:
        per_day[h.time.date()] = per_day.get(h.time.date(), 0) + 1
    days = merge_days(history or [], daily_weather(hours),
                      partial=[d for d, n in per_day.items() if n < 20])
    water = water_balance(days, lat)
    sim = simulate_all(days, lat, water=water)
    day_pos = {d.day: i for i, d in enumerate(days)}

    raw_presence = _resolve_container_presence(days, lat, lon, container)
    yellow, tiger = ranges.container_mix(raw_presence)
    present = {g.key: yellow + tiger if g.key == "container" else 1.0 for g in ALL_GUILDS}

    first_day = (start or hours[0].time).date()
    use_precomputed_past = (
        local
        and past_by_setting is not None
        and all(len(past_by_setting.get(s) or ()) >= 50 for s in settings)
    )
    tiger_series = (
        learned.predict_container_hybrid(
            days, lat, water, sim,
            first=0 if (local and not use_precomputed_past) else max(0, day_pos.get(first_day, 0) - 1),
        )
        if tiger > 0.0
        else sim.get("container_tiger", sim["container"])
    )
    catch = None
    climate = learned.climate_from_days(days, lat=lat)
    if climate is not None:
        catch = learned.predict_catch(
            days, lat, climate, water, sim,
            first=0 if (local and not use_precomputed_past) else max(0, day_pos.get(first_day, 0) - 1),
            river=river,
        )
        _apply_habitat_priors(catch, lat, lon, climate.annual_precip_mm, habitat)

    cfgs = {s: SETTINGS[s] for s in settings}
    past_by_s: Dict[str, List[float]] = {s: [] for s in settings}
    if use_precomputed_past and past_by_setting is not None:
        for s in settings:
            past_by_s[s] = list(past_by_setting[s])
    elif local and catch is not None:
        cut = day_pos.get(first_day, 0)
        for s, cfg in cfgs.items():
            vals: List[float] = []
            for k in range(cut):
                total = 0.0
                valid = True
                for g in ALL_GUILDS:
                    if g.key == "container":
                        a = sim["container"][k] * yellow + tiger_series[k] * tiger
                    elif g.mechanistic and catch.get(g.key) is None:
                        a = sim[g.key][k] * present[g.key]
                    elif catch.get(g.key) is not None and catch[g.key][k] is not None:
                        a = catch[g.key][k] / learned.CATCH_REFERENCE[g.key]
                    elif catch.get(g.key) is not None:
                        valid = False
                        break
                    else:
                        a = 0.0
                    total += cfg.weights.get(g.key, 0.0) * a
                if valid:
                    vals.append(total)
            past_by_s[s] = sorted(vals)

    night_temp = [0.5 * (d.tmean_c + days[min(k + 1, len(days) - 1)].tmin_c) for k, d in enumerate(days)]
    q80 = learned.conformal_halfwidth("q80") if catch is not None else None
    out: Dict[str, List[HourResult]] = {s: [] for s in settings}
    diel_by_guild = {g.key: activity.northern_diel_pattern(g, lat) for g in ALL_GUILDS}

    for h in hours:
        if start is not None and h.time < start:
            continue
        ts = h.time.timestamp()
        i = day_pos[h.time.date()]
        night = i - 1 if h.time.hour < 6 and i > 0 else i
        rain = activity.rain_factor(h.precip_mm)
        wind_by_s = {s: activity.wind_factor(h.wind_ms, cfg.shelter) for s, cfg in cfgs.items()}

        abundance: Dict[str, float] = {}
        caught: Dict[str, float] = {}
        base_act: Dict[str, float] = {}
        for g in ALL_GUILDS:
            a = sim[g.key][i] if g.mechanistic else 0.0
            thermal = activity.thermal_factor(g, h.temp_c)
            if catch is not None and catch.get(g.key) is not None and catch[g.key][night] is not None:
                caught[g.key] = catch[g.key][night]
                a = caught[g.key] / learned.CATCH_REFERENCE[g.key]
                thermal = activity.relative_thermal(g, h.temp_c, night_temp[night])
            act = (
                activity.diel_factor(diel_by_guild[g.key], ts, lat, lon)
                * thermal
                * activity.moon_factor(g, ts, lat, lon, h.cloud_pct)
                * rain
            )
            if g.key == "container":
                a_yellow = sim["container"][i] * yellow
                a_tiger = tiger_series[i] * tiger
                a = a_yellow + a_tiger
                if a > 0.0 and a_tiger > 0.0:
                    as_tiger = activity.diel_factor(TIGER_DIEL, ts, lat, lon) * activity.tiger_thermal(h.temp_c) * rain
                    act = (a_yellow * act + a_tiger * as_tiger) / a
            abundance[g.key] = a
            base_act[g.key] = act

        for s, cfg in cfgs.items():
            wind = wind_by_s[s]
            contributions = {g.key: cfg.weights.get(g.key, 0.0) * abundance[g.key] * base_act[g.key] * wind for g in ALL_GUILDS}
            pressure = sum(contributions.values())
            score = to_index(pressure)
            index_lo = index_hi = None
            if q80 is not None and caught:
                if pressure <= 0.0:
                    index_lo = index_hi = 0.0
                else:
                    half = learned.conformal_halfwidth("q80", score=score)
                    index_lo = max(0.0, score - half)
                    index_hi = min(10.0, score + half)
            usual = None
            past = past_by_s[s]
            min_past = 50 if use_precomputed_past else 365
            if len(past) >= min_past and catch is not None:
                tonight = 0.0
                for g in ALL_GUILDS:
                    if g.key == "container":
                        a_n = sim["container"][night] * yellow + tiger_series[night] * tiger
                    else:
                        a_n = abundance[g.key]
                    tonight += cfg.weights.get(g.key, 0.0) * a_n
                usual = bisect.bisect_left(past, tonight) / len(past)
            out[s].append(HourResult(
                time=h.time, index=score, category=category(score), bite_pressure=pressure,
                contributions=contributions, abundance=abundance,
                factors={"wind": wind, "rain": rain}, catch=caught, usual=usual,
                index_lo=index_lo, index_hi=index_hi,
            ))
    return out


@dataclass(frozen=True)
class DaySummary:
    day: date
    peak_index: float
    peak_time: datetime
    category: str
    daytime_mean: float     # 9 AM - 5 PM local
    evening_mean: float     # 6 PM - 10 PM local
    best_evening_hour: Optional[datetime]
    dominant_guild: str
    usual: Optional[float] = None   # share of past nights here with fewer biting mosquitoes about
    peak_lo: Optional[float] = None
    peak_hi: Optional[float] = None


def summarize_days(results: Sequence[HourResult]) -> List[DaySummary]:
    by_day: Dict[date, List[HourResult]] = {}
    for r in results:
        by_day.setdefault(r.time.date(), []).append(r)
    out: List[DaySummary] = []
    for day in sorted(by_day):
        recs = by_day[day]
        peak = max(recs, key=lambda r: r.index)
        daytime = [r.index for r in recs if 9 <= r.time.hour < 17]
        evening = [r for r in recs if 18 <= r.time.hour < 22]
        totals = {g.key: sum(r.contributions[g.key] for r in recs) for g in ALL_GUILDS}
        out.append(DaySummary(
            day=day, peak_index=peak.index, peak_time=peak.time, category=category(peak.index),
            daytime_mean=sum(daytime) / len(daytime) if daytime else float("nan"),
            evening_mean=sum(r.index for r in evening) / len(evening) if evening else float("nan"),
            best_evening_hour=min(evening, key=lambda r: r.index).time if evening else None,
            dominant_guild=max(totals, key=totals.get),  # type: ignore[arg-type]
            usual=peak.usual,
            peak_lo=peak.index_lo,
            peak_hi=peak.index_hi,
        ))
    return out
