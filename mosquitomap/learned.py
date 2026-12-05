"""Learned abundance: how many mosquitoes a place has today, from weather and climate.

The mechanistic chain in abundance.py tracks ups and downs at one place but cannot
tell a place with many mosquitoes from a place with few, and it barely beats a naive
rain rule. Gradient-boosted trees trained on 6,078 site-nights of NEON trap catches
at 46 sites do better on sites held out of training (validation/train_abundance.py):
they follow the season more closely, work in the mountains and the far north, and
rank places.

For each day and each of the two trappable guilds the trees predict the catch a
CO2-baited trap would take that night, in females per trap-hour. Inputs are plain
weather summaries, the site's climate normals and, for the flood guild, the outputs
of the mechanistic chain, which add skill after heavy rain.

The flood guild's weather-only trees have a twin that also reads the flow of the
nearest river over the seven weeks before. Flood mosquitoes hatch on ground a
rising river covers, and the river rises with rain and snowmelt far upstream, which
the weather at the place does not show. Where a flow record is supplied the twin
is used; where it is not, nothing changes (usgs.py fetches the record for places in
the United States; validation/river_input_test.py is the evidence).

This module is pure Python: the trees are stored as JSON and walked directly.
"""
from __future__ import annotations

import json
import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import activity
from .abundance import DailyWeather, WaterState, hargreaves_et0, tiger_diapause_gate
from .guilds import CULEX, FLOODWATER, MARSH, SNOWMELT

MODEL_PATH = Path(__file__).resolve().parent / "data" / "abundance_trees.json"
CONTAINER_MODEL_PATH = Path(__file__).resolve().parent / "data" / "container_trees.json"
# Catch (females per trap-hour) that counts as relative abundance 1.0. One value for
# every guild, because the learned catch is already in bites and de-biased via out-of-fold
# Duan smearing (train_abundance.py): before training, each species in a trap is weighted
# by how readily it bites people relative to an Aedes (validation/taxonomy.py). A cattail
# mosquito counts 0.93 and Culex salinarius 1.2, both measured against a person collecting
# beside a CO2 trap; northern house Culex count 0.03 and bird- or frog-feeding species
# nothing, from host records; the rest of the Culex count 0.31, which is assumed.
# Scaled from 16.3 by the mean active-night Duan smearing factor (~3.6x) so the four
# learned guilds keep their calibrated share alongside the mechanistic container guild,
# while predicted catches match arithmetic females per trap-hour. [assume]
CATCH_REFERENCE: Dict[str, float] = {"floodwater": 58.7, "snowmelt": 58.7, "marsh": 58.7, "culex": 58.7}
LEARNED_GUILDS = (FLOODWATER, SNOWMELT, MARSH, CULEX)
HISTORY_DAYS = 90            # days of weather needed before a day can be scored
MIN_CLIMATE_DAYS = 2 * 365   # record needed to compute climate normals
TEMPERATURE_WINDOWS = (3, 7, 14, 30, 60)
RAIN_WINDOWS = (3, 7, 14, 28, 56, 90)

WEATHER_FEATURES = (
    ["t_night", "gdd10", "wet_days_28", "since_5mm", "since_25mm", "since_snow", "snowpack",
     "snow_90", "et0_28", "day_length", "day_length_change"]
    + [f"t_{n}" for n in TEMPERATURE_WINDOWS] + [f"p_{n}" for n in RAIN_WINDOWS] + ["balance_28"]
)
# Three smooth climate normals. Latitude, elevation, warmest-month temperature and
# snowfall were tried too: they added nothing on held-out sites and, with only 46
# sites to learn from, let the trees split on small elevation differences, which gave
# neighbouring cities implausibly different readings.
CLIMATE_FEATURES = ["normal_temp", "normal_precip", "normal_aridity"]
MECHANISTIC_FEATURES = ["model_floodwater", "model_culex", "model_pond", "thermal"]
# Guild-specific ecological timing feature validated on 46 NEON sites + Chicago (validation/marsh_culex_features_test.py):
# - culex: count of warm dry days (precip < 3 mm, tmean >= 18 C) in prior 21 days (catch-basin/ditch concentration;
#   NEON warm-season +0.022, Chicago between-years +0.034, beyond-calendar +0.022, zero regressions).
CULEX_EXTRA = ["dry_warm_21"]
# Each guild is predicted by the average of two sets of trees. One sees only weather,
# so nearby places with similar weather get similar values. The other also sees the
# climate normals, which sharpens the timing but, with so few sites to learn from,
# can make neighbouring places jump apart. Averaging keeps most of both benefits.
# The flood guild also gains from the mechanistic outputs; the others do not.
GUILD_MEMBERS: Dict[str, List[List[str]]] = {
    "floodwater": [WEATHER_FEATURES + MECHANISTIC_FEATURES,
                   WEATHER_FEATURES + MECHANISTIC_FEATURES + CLIMATE_FEATURES],
    "snowmelt": [WEATHER_FEATURES, WEATHER_FEATURES + CLIMATE_FEATURES],
    "marsh": [WEATHER_FEATURES, WEATHER_FEATURES + CLIMATE_FEATURES],
    "culex": [WEATHER_FEATURES + CULEX_EXTRA, WEATHER_FEATURES + CULEX_EXTRA + CLIMATE_FEATURES],
}
# The river: the highest flow in each of three stretches before the night, as its
# rank (0 to 1) in that river's own record, so a creek and a big river are on one
# scale. The stretches are the week before, the one to three weeks before in which
# a brood grows up, and the three to seven weeks before that.
RIVER_STRETCHES = ((0, 6), (7, 21), (22, 49))
RIVER_FEATURES = ["river_week", "river_brood", "river_before"]
NO_RIVER = -1.0              # the value of a river feature where there is no record for the stretch
MIN_RIVER_DAYS = 3 * 365     # record needed before a day's flow can be ranked against what is normal
MAX_RIVER_FORECAST_DAYS = 7  # persist/recede observed river rank up to this many forecast days past last gauge obs
RIVER_RECESSION_PER_DAY = 0.90  # daily recession toward median rank (0.5) on unobserved future forecast days
# Guilds with trees that also read the river. On NEON sites held out of training it
# lifted the flood guild's warm-season timing from 0.43 to 0.52; it did nothing for
# snowmelt mosquitoes and made marsh mosquitoes worse.
RIVER_GUILDS = ("floodwater",)


def river_members(guild_key: str) -> List[List[str]]:
    """The feature lists used where there is a river record: the river joins the weather-only member.

    The member that sees the climate normals is left as it is. It is what holds a
    place at its level; given the river as well, held-out sites were ranked no
    better and the worst of them were placed further off.
    """
    members = GUILD_MEMBERS[guild_key]
    return [list(members[0]) + RIVER_FEATURES] + [list(m) for m in members[1:]]


def flow_ranks(flow: Dict[date, float]) -> Dict[date, float]:
    """Each day's river flow as its rank in the whole record, 0 to 1. Empty if the record is too short."""
    if len(flow) < MIN_RIVER_DAYS:
        return {}
    ordered = sorted(flow.values())
    return {day: bisect_right(ordered, value) / len(ordered) for day, value in flow.items()}


@dataclass(frozen=True)
class Climate:
    """Long-term normals for a location, computed from a multi-year daily record."""

    mean_temp_c: float
    annual_precip_mm: float
    aridity: float            # precipitation divided by reference evapotranspiration

    def as_features(self) -> Dict[str, float]:
        return {"normal_temp": self.mean_temp_c, "normal_precip": self.annual_precip_mm,
                "normal_aridity": self.aridity}


def climate_from_days(days: Sequence[DailyWeather], lat: Optional[float] = None) -> Optional[Climate]:
    """Climate normals from a daily record, or None if it is shorter than two years."""
    if len(days) < MIN_CLIMATE_DAYS:
        return None
    years = len(days) / 365.25
    rain = sum(d.precip_mm for d in days)
    et0 = sum(
        d.et0_mm if d.et0_mm is not None else (
            hargreaves_et0(d.day, lat, d.tmean_c, d.tmin_c, d.tmax_c) if lat is not None else 0.0
        )
        for d in days
    )
    return Climate(mean_temp_c=sum(d.tmean_c for d in days) / len(days),
                   annual_precip_mm=rain / years, aridity=rain / max(et0, 1.0))


def day_length(lat: float, day_of_year: int) -> float:
    """Hours between sunrise and sunset (FAO-56 eq. 34)."""
    decl = 0.409 * math.sin(2.0 * math.pi * day_of_year / 365.0 - 1.39)
    x = -math.tan(math.radians(lat)) * math.tan(decl)
    return 24.0 / math.pi * math.acos(max(-1.0, min(1.0, x)))


class FeatureBuilder:
    """Weather summaries for the night that begins on each day of a daily record.

    A row for day ``d`` describes the evening of ``d`` through dawn of ``d + 1``: its
    windows cover the days up to and including ``d``. Rows exist once 90 days of
    weather precede the day and the record reaches back to 1 January of that year.
    """

    def __init__(self, days: Sequence[DailyWeather], lat: float, climate: Climate,
                 water: Sequence[WaterState], sim: Dict[str, List[float]],
                 river: Optional[Dict[date, float]] = None):
        self.days, self.lat, self.water, self.sim = days, lat, water, sim
        self.river = river or {}   # flow ranks by day (flow_ranks); empty where there is no river record
        self._river_ord: Dict[int, float] = {d.toordinal(): v for d, v in self.river.items()}
        self._river_last_ord: Optional[int] = max(self._river_ord) if self._river_ord else None
        self._river_last_val: float = self._river_ord[self._river_last_ord] if self._river_last_ord is not None else 0.5
        self._day_len: Dict[int, float] = {doy: day_length(lat, doy) for doy in range(-14, 368)}
        self.static = climate.as_features()
        self._static_rounded = {k: round(v, 6) for k, v in self.static.items()}
        self._doy = [d.day.timetuple().tm_yday for d in days]
        self._tmean = [d.tmean_c for d in days]
        self._tmin = [d.tmin_c for d in days]
        self._ord = [d.day.toordinal() for d in days]
        n = len(days)
        self._temp = self._cumulative([d.tmean_c for d in days])
        self._rain = self._cumulative([d.precip_mm for d in days])
        self._snow = self._cumulative([d.snow_mm for d in days])
        self._et0 = self._cumulative([
            d.et0_mm if d.et0_mm is not None else hargreaves_et0(d.day, lat, d.tmean_c, d.tmin_c, d.tmax_c)
            for d in days
        ])
        self._wet = self._cumulative([1.0 if d.precip_mm >= 1.0 else 0.0 for d in days])
        self._dry_warm = self._cumulative([1.0 if d.precip_mm < 3.0 and d.tmean_c >= 18.0 else 0.0 for d in days])
        self._since_soak, self._since_storm, self._since_snow = [0] * n, [0] * n, [0] * n
        self._gdd: List[Optional[float]] = [None] * n
        soak = storm = snow = 400
        total: Optional[float] = None
        for k, d in enumerate(days):
            soak = 0 if d.precip_mm >= 5.0 else soak + 1
            storm = 0 if d.precip_mm >= 25.0 else storm + 1
            snow = 0 if water[k].snowpack_mm > 1.0 else snow + 1
            self._since_soak[k], self._since_storm[k] = min(soak, 120), min(storm, 120)
            self._since_snow[k] = min(snow, 240)
            if (d.day.month, d.day.day) == (1, 1):
                total = 0.0
            if total is not None:   # degree-days are undefined until the record reaches a 1 January
                total += max(0.0, d.tmean_c - 10.0)
            self._gdd[k] = total

    @staticmethod
    def _cumulative(values: Sequence[float]) -> List[float]:
        out, total = [0.0], 0.0
        for v in values:
            total += v
            out.append(total)
        return out

    def _window(self, cumulative: List[float], d: int, n: int) -> float:
        return cumulative[d + 1] - cumulative[d + 1 - n]

    def _river_at(self, o: int, allow_forecast: bool) -> Optional[float]:
        v = self._river_ord.get(o)
        if v is not None:
            return v
        if allow_forecast and self._river_last_ord is not None:
            dt = o - self._river_last_ord
            if 0 < dt <= MAX_RIVER_FORECAST_DAYS:
                decay = RIVER_RECESSION_PER_DAY ** dt
                return self._river_last_val * decay + 0.5 * (1.0 - decay)
        return None

    def river_features(self, d: int) -> Dict[str, float]:
        """The highest flow rank in each stretch before the night of day ``d``; NO_RIVER where the record is thin."""
        if not self._river_ord:
            return {name: NO_RIVER for name in RIVER_FEATURES}
        night_ord = self._ord[d]
        # For 1-7 day forecasts past the last observed gauge day, gently recede the last observed
        # flow rank toward median so observed river_brood (7-21d) and river_before (22-49d) do not
        # drop out mid-week on forecast Day +3.
        allow_fc = (
            self._river_last_ord is not None
            and 0 < night_ord - self._river_last_ord <= MAX_RIVER_FORECAST_DAYS
            and sum(1 for o in range(self._river_last_ord - 21, self._river_last_ord - 6) if o in self._river_ord) >= 9
        )
        out = {}
        for name, (near, far) in zip(RIVER_FEATURES, RIVER_STRETCHES):
            count = 0
            best = -1.0
            for o in range(night_ord - far, night_ord - near + 1):
                v = self._river_at(o, allow_fc and name == "river_week")
                if v is not None:
                    count += 1
                    if v > best:
                        best = v
            out[name] = best if count >= 0.6 * (far - near + 1) else NO_RIVER
        return out

    def night_temperature(self, d: int) -> float:
        following = self.days[min(d + 1, len(self.days) - 1)]
        return 0.5 * (self.days[d].tmean_c + following.tmin_c)

    def row(self, d: int) -> Optional[Dict[str, float]]:
        gdd = self._gdd[d]
        if d + 1 < HISTORY_DAYS or gdd is None:
            return None
        n_days = len(self.days)
        nxt = d + 1 if d + 1 < n_days else n_days - 1
        doy = self._doy[nxt]
        d1 = d + 1
        temp = self._temp
        rain = self._rain
        et0 = self._et0
        wet = self._wet
        snow = self._snow
        dl = self._day_len
        dl_doy = dl[doy]
        t_night = 0.5 * (self._tmean[d] + self._tmin[nxt])
        et0_28 = et0[d1] - et0[d1 - 28]
        p_28 = rain[d1] - rain[d1 - 28]
        rnd = round
        row = dict(self._static_rounded)
        row["t_night"] = rnd(t_night, 6)
        row["gdd10"] = rnd(gdd, 6)
        row["wet_days_28"] = rnd(wet[d1] - wet[d1 - 28], 6)
        row["since_5mm"] = self._since_soak[d]
        row["since_25mm"] = self._since_storm[d]
        row["since_snow"] = self._since_snow[d]
        row["snowpack"] = rnd(self.water[d].snowpack_mm, 6)
        row["snow_90"] = rnd(snow[d1] - snow[d1 - 90], 6)
        row["et0_28"] = rnd(et0_28, 6)
        row["day_length"] = rnd(dl_doy, 6)
        row["day_length_change"] = rnd(dl_doy - dl[doy - 14], 6)
        row["model_floodwater"] = rnd(self.sim["floodwater"][nxt], 6)
        row["model_culex"] = rnd(self.sim["culex"][nxt], 6)
        row["model_pond"] = rnd(self.sim["pond_mm"][nxt], 6)
        t_d1 = temp[d1]
        row["t_3"] = rnd((t_d1 - temp[d1 - 3]) / 3, 6)
        row["t_7"] = rnd((t_d1 - temp[d1 - 7]) / 7, 6)
        row["t_14"] = rnd((t_d1 - temp[d1 - 14]) / 14, 6)
        row["t_30"] = rnd((t_d1 - temp[d1 - 30]) / 30, 6)
        row["t_60"] = rnd((t_d1 - temp[d1 - 60]) / 60, 6)
        r_d1 = rain[d1]
        row["p_3"] = rnd(r_d1 - rain[d1 - 3], 6)
        row["p_7"] = rnd(r_d1 - rain[d1 - 7], 6)
        row["p_14"] = rnd(r_d1 - rain[d1 - 14], 6)
        row["p_28"] = rnd(p_28, 6)
        row["p_56"] = rnd(r_d1 - rain[d1 - 56], 6)
        row["p_90"] = rnd(r_d1 - rain[d1 - 90], 6)
        row["dry_warm_21"] = rnd(self._dry_warm[d1] - self._dry_warm[d1 - 21], 6)
        row["balance_28"] = rnd(p_28 - et0_28, 6)
        if self._river_ord:
            rfeats = self.river_features(d)
            for name in RIVER_FEATURES:
                val = rfeats[name]
                row[name] = rnd(val, 6) if val != NO_RIVER else NO_RIVER
        else:
            row["river_week"] = NO_RIVER
            row["river_brood"] = NO_RIVER
            row["river_before"] = NO_RIVER
        return row

    def named(self, d: int, guild_key: str) -> Optional[Dict[str, float]]:
        """Every feature for one guild and one day, by name."""
        row = self.row(d)
        if row is None:
            return None
        guild = CULEX if guild_key in ("culex", "marsh") else FLOODWATER
        row["thermal"] = round(activity.thermal_factor(guild, row["t_night"]), 6)
        return row


def _compile_tree_expr(tree: Dict, node: int = 0) -> str:
    f = tree["f"][node]
    if f < 0:
        return repr(tree["v"][node])
    left = _compile_tree_expr(tree, tree["l"][node])
    right = _compile_tree_expr(tree, tree["r"][node])
    return f"({left} if x[{f}]<={tree['t'][node]!r} else {right})"


def _compile_ensemble(baseline: float, trees: List[Dict]):
    lines = ["def _predict(x):", f"    s = {baseline!r}"]
    for i in range(0, len(trees), 30):
        expr = " + ".join(_compile_tree_expr(t) for t in trees[i:i + 30])
        lines.append(f"    s += {expr}")
    lines.append("    return s")
    ns: Dict = {}
    exec("\n".join(lines), ns)
    return ns["_predict"]


def _sigmoid(z: float) -> float:
    if z >= 30.0:
        return 1.0
    if z <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


class Trees:
    """A gradient-boosted tree ensemble stored as parallel arrays.

    Supports both legacy log(catch + floor) L2 ensembles and two-stage Hurdle
    ensembles (``clf_trees`` predicting P(catch > 0 | x) via logistic link, paired
    with ``trees`` predicting log(catch | catch > 0, x)).
    """

    def __init__(self, spec: Dict):
        self.features: List[str] = spec["features"]
        self.baseline: float = spec["baseline"]
        self.floor: float = spec["floor"]
        self.smear: float = float(spec.get("smear", 1.0))
        self.trees = spec["trees"]   # each: {"f": [...], "t": [...], "l": [...], "r": [...], "v": [...]}
        self._compiled = _compile_ensemble(self.baseline, self.trees)
        self.is_hurdle: bool = "clf_trees" in spec
        self.clf_baseline: Optional[float] = spec.get("clf_baseline")
        self.clf_trees = spec.get("clf_trees")
        self._clf_compiled = (
            _compile_ensemble(self.clf_baseline, self.clf_trees)
            if self.is_hurdle and self.clf_baseline is not None and self.clf_trees is not None
            else None
        )

    def predict(self, x: Sequence[float]) -> float:
        return self._compiled(x)

    def prob(self, x: Sequence[float]) -> float:
        """Predicted probability of non-zero catch P(catch > 0 | x)."""
        if self._clf_compiled is None:
            return 1.0
        return _sigmoid(self._clf_compiled(x))

    def catch(self, x: Sequence[float]) -> float:
        """Predicted females per trap-hour."""
        if self.is_hurdle:
            return self.prob(x) * self.smear * math.exp(self._compiled(x))
        raw = math.exp(self._compiled(x)) - self.floor
        return self.smear * raw if raw > 0.0 else 0.0


# Default out-of-domain 80% split-conformal half-width on the 0-10 MosquitoMap Index scale,
# calibrated via nested leave-one-domain-out CV across all 20 NEON eco-climatic domains
# (4,310 active site-nights; empirical LODO coverage = 81.9%). Overridden by metadata stored
# inside abundance_trees.json when present.
DEFAULT_CONFORMAL_Q80_INDEX = 4.06
DEFAULT_ADAPTIVE_Q80_BINS = (
    (2.0, 1.88),
    (4.0, 3.36),
    (6.0, 4.42),
    (10.1, 5.50),
)


@lru_cache(maxsize=1)
def load_model() -> Optional[Dict]:
    """The packaged trees and their metadata, or None if the file is absent."""
    if not MODEL_PATH.exists():
        return None
    spec = json.loads(MODEL_PATH.read_text())
    for key, members in GUILD_MEMBERS.items():
        if [m["features"] for m in spec["guilds"][key]["members"]] != members:
            raise ValueError(f"packaged trees for {key} were trained on different feature lists")
    spec["trees"] = {key: [Trees(m) for m in g["members"]] for key, g in spec["guilds"].items()}
    spec["smear"] = {key: float(g.get("smear", 1.0)) for key, g in spec["guilds"].items()}
    spec["river_trees"] = {}
    spec["river_smear"] = {}
    for key, g in spec["guilds"].items():
        if "river_member" in g:   # the weather-only member refitted with the river; the other members are shared
            if g["river_member"]["features"] != river_members(key)[0]:
                raise ValueError(f"packaged river trees for {key} were trained on a different feature list")
            spec["river_trees"][key] = [Trees(g["river_member"])] + spec["trees"][key][1:]
            spec["river_smear"][key] = float(g.get("river_smear", g.get("smear", 1.0)))
    return spec


def conformal_adaptive_bins() -> List[List[float]]:
    """Regime-stratified Mondrian 80% conformal half-widths [[upper_score, halfwidth], ...]."""
    model = load_model()
    unc = (model or {}).get("uncertainty") or {}
    raw = unc.get("adaptive_q80")
    if isinstance(raw, list) and raw:
        return [[float(u), float(q)] for u, q in raw]
    return [[float(u), float(q)] for u, q in DEFAULT_ADAPTIVE_Q80_BINS]


def conformal_halfwidth(level: str = "q80", score: Optional[float] = None) -> float:
    """Out-of-domain split-conformal half-width (in 0-10 index points) for learned predictions.

    When ``level == 'q80'`` and ``score`` is provided, returns the Mondrian regime-adaptive
    half-width calibrated via nested 20-Domain LODO CV (improving Winkler-80 from 9.77 to 9.15
    while tightening minimal-day intervals from +-4.06 to +-1.88 pts).
    """
    if level == "q80" and score is not None:
        for upper, half in conformal_adaptive_bins():
            if score < upper:
                return half
        return conformal_adaptive_bins()[-1][1]
    model = load_model()
    unc = (model or {}).get("uncertainty") or {}
    key = f"conformal_{level}_index"
    if key in unc:
        return float(unc[key])
    return DEFAULT_CONFORMAL_Q80_INDEX


def ensemble_catch(members: Sequence[Trees], row: Dict[str, float], smear: Optional[float] = None) -> float:
    """Females per trap-hour from the ensemble members (supports legacy log-L2 and 2-stage Hurdle)."""
    factor = members[0].smear if smear is None else smear
    if members[0].is_hurdle:
        n = len(members)
        vecs = [[row[name] for name in m.features] for m in members]
        p = sum(m.prob(v) for m, v in zip(members, vecs)) / n
        lp = sum(m.predict(v) for m, v in zip(members, vecs)) / n
        return p * factor * math.exp(lp)
    mean = sum(m.predict([row[name] for name in m.features]) for m in members) / len(members)
    raw = math.exp(mean) - members[0].floor
    return factor * raw if raw > 0.0 else 0.0


def predict_catch(days: Sequence[DailyWeather], lat: float, climate: Climate,
                  water: Sequence[WaterState], sim: Dict[str, List[float]],
                  first: int = 0, river: Optional[Dict[date, float]] = None
                  ) -> Optional[Dict[str, List[Optional[float]]]]:
    """Predicted night catch per trap-hour for each learned guild and each day from ``first``.

    ``river`` is the daily flow of the river beside the place, by day, in any unit
    (usgs.py). Nights with a full seven weeks of it behind them are scored by the
    trees that read the river, for the guilds that have them; all others by the
    trees that do not. Entries are None where there is not yet enough weather history.
    """
    model = load_model()
    if model is None:
        return None
    builder = FeatureBuilder(days, lat, climate, water, sim, flow_ranks(river) if river else None)
    out: Dict[str, List[Optional[float]]] = {g.key: [None] * len(days) for g in LEARNED_GUILDS}
    guild_trees = model["trees"]
    guild_smear = model["smear"]
    river_trees = model["river_trees"]
    river_smear = model["river_smear"]
    exp = math.exp
    # Pre-bind per-member compiled functions and deduplicated feature tuples.
    feat_ids: Dict[tuple, int] = {}
    def _bind(ms):
        bound = []
        for m in ms:
            ft = tuple(m.features)
            if "thermal" in ft:
                fid = -1
            else:
                fid = feat_ids.setdefault(ft, len(feat_ids))
            bound.append((m._compiled, m._clf_compiled, ft, fid))
        return bound

    guild_specs = []
    for guild in LEARNED_GUILDS:
        gk = guild.key
        base_ms = _bind(guild_trees[gk])
        base_floor = guild_trees[gk][0].floor
        base_sm = guild_smear.get(gk, 1.0)
        base_hurdle = guild_trees[gk][0].is_hurdle
        riv_ms = _bind(river_trees[gk]) if gk in river_trees else None
        riv_floor = river_trees[gk][0].floor if gk in river_trees else base_floor
        riv_sm = river_smear.get(gk, base_sm)
        riv_hurdle = river_trees[gk][0].is_hurdle if gk in river_trees else base_hurdle
        needs_thermal = any(fid < 0 for _, _, _, fid in base_ms) or (
            riv_ms is not None and any(fid < 0 for _, _, _, fid in riv_ms)
        )
        thermal_guild = CULEX if gk in ("culex", "marsh") else FLOODWATER
        guild_specs.append((gk, base_ms, base_floor, base_sm, base_hurdle,
                            riv_ms, riv_floor, riv_sm, riv_hurdle, needs_thermal, thermal_guild))

    for d in range(first, len(days)):
        row = builder.row(d)
        if row is None:
            continue
        has_river = (
            row["river_week"] != NO_RIVER
            and row["river_brood"] != NO_RIVER
            and row["river_before"] != NO_RIVER
        )
        vec_cache: Dict[int, List[float]] = {}
        for (gk, base_ms, base_floor, base_sm, base_hurdle,
             riv_ms, riv_floor, riv_sm, riv_hurdle, needs_thermal, thermal_guild) in guild_specs:
            if needs_thermal:
                row["thermal"] = round(activity.thermal_factor(thermal_guild, row["t_night"]), 6)
            if riv_ms is not None and has_river:
                ms, floor, sm, is_hurdle = riv_ms, riv_floor, riv_sm, riv_hurdle
            else:
                ms, floor, sm, is_hurdle = base_ms, base_floor, base_sm, base_hurdle
            total = 0.0
            prob_total = 0.0
            for pred, clf_pred, feats, fid in ms:
                if fid < 0:
                    vec = [row[name] for name in feats]
                else:
                    vec = vec_cache.get(fid)
                    if vec is None:
                        vec = [row[name] for name in feats]
                        vec_cache[fid] = vec
                total += pred(vec)
                if is_hurdle and clf_pred is not None:
                    prob_total += _sigmoid(clf_pred(vec))
            n = len(ms)
            if is_hurdle:
                out[gk][d] = (prob_total / n) * sm * exp(total / n)
            else:
                raw = exp(total / n) - floor
                out[gk][d] = sm * raw if raw > 0.0 else 0.0
    return out


@lru_cache(maxsize=1)
def load_container_model() -> Optional[Dict]:
    """Load the packaged latitude-invariant Hurdle Container Aedes trees, or None if absent."""
    if not CONTAINER_MODEL_PATH.exists():
        return None
    raw = json.loads(CONTAINER_MODEL_PATH.read_text(encoding="utf-8"))
    return {
        "egg_scale": float(raw["egg_scale"]),
        "tree": Trees(raw["member"]),
    }


def predict_container_hybrid(
    days: Sequence[DailyWeather],
    lat: float,
    water: Sequence[WaterState],
    sim: Dict[str, List[float]],
    first: int = 0,
) -> List[float]:
    """Hybrid mechanistic x latitude-invariant Hurdle GBDT abundance for container_tiger (Ae. albopictus).

    Blends the European-trained latitude-invariant Hurdle GBDT (normalized to the mechanistic
    warm-season amplitude via ``egg_scale``) geometrically 50/50 with ``sim['container_tiger']``.
    Falls back seamlessly to ``sim['container_tiger']`` for days with <60 days of prior weather
    or if ``container_trees.json`` is unavailable.
    """
    sim_tiger = sim.get("container_tiger", sim["container"])
    sim_yellow = sim["container"]
    out = list(sim_tiger)
    model = load_container_model()
    if model is None or len(days) < 60:
        return out

    tree: Trees = model["tree"]
    egg_scale: float = model["egg_scale"]
    feats = tuple(tree.features)
    pred_fn = tree._compiled
    clf_fn = tree._clf_compiled
    if clf_fn is None:
        return out

    n = len(days)
    tmean = [d.tmean_c for d in days]
    tmin = [d.tmin_c for d in days]
    doy_arr = [d.day.timetuple().tm_yday for d in days]
    dl = {doy: day_length(lat, doy) for doy in range(-14, 368)}
    temp_c = FeatureBuilder._cumulative(tmean)
    rain_c = FeatureBuilder._cumulative([d.precip_mm for d in days])
    et0_c = FeatureBuilder._cumulative([
        d.et0_mm if d.et0_mm is not None else hargreaves_et0(d.day, lat, d.tmean_c, d.tmin_c, d.tmax_c)
        for d in days
    ])
    wet_c = FeatureBuilder._cumulative([1.0 if d.precip_mm >= 1.0 else 0.0 for d in days])
    since_soak = [0] * n
    soak = 400
    for k, d in enumerate(days):
        soak = 0 if d.precip_mm >= 5.0 else soak + 1
        since_soak[k] = min(soak, 120)

    exp = math.exp
    sqrt = math.sqrt
    rnd = round
    start_i = max(first, 59)
    for d in range(start_i, n):
        st = sim_tiger[d]
        if st <= 0.0:
            out[d] = 0.0
            continue
        nxt = d + 1 if d + 1 < n else n - 1
        d1 = d + 1
        doy_n = doy_arr[nxt]
        doy_d = doy_arr[d]
        t_night = 0.5 * (tmean[d] + tmin[nxt])
        et0_28 = et0_c[d1] - et0_c[d1 - 28]
        p_28 = rain_c[d1] - rain_c[d1 - 28]
        t_d1 = temp_c[d1]
        r_d1 = rain_c[d1]
        row = {
            "t_night": rnd(t_night, 6),
            "t_3": rnd((t_d1 - temp_c[d1 - 3]) / 3, 6),
            "t_7": rnd((t_d1 - temp_c[d1 - 7]) / 7, 6),
            "t_14": rnd((t_d1 - temp_c[d1 - 14]) / 14, 6),
            "t_30": rnd((t_d1 - temp_c[d1 - 30]) / 30, 6),
            "t_60": rnd((t_d1 - temp_c[d1 - 60]) / 60, 6),
            "p_3": rnd(r_d1 - rain_c[d1 - 3], 6),
            "p_7": rnd(r_d1 - rain_c[d1 - 7], 6),
            "p_14": rnd(r_d1 - rain_c[d1 - 14], 6),
            "p_28": rnd(p_28, 6),
            "p_56": rnd(r_d1 - rain_c[d1 - 56], 6),
            "wet_days_28": rnd(wet_c[d1] - wet_c[d1 - 28], 6),
            "since_5mm": since_soak[d],
            "et0_28": rnd(et0_28, 6),
            "balance_28": rnd(p_28 - et0_28, 6),
            "day_length_change": rnd(dl[doy_n] - dl[doy_n - 14], 6),
            "diapause_gate": rnd(tiger_diapause_gate(lat, doy_d), 6),
            "tiger_thermal": rnd(activity.tiger_thermal(t_night), 6),
            "sim_container": rnd(sim_yellow[d], 6),
            "sim_container_tiger": rnd(st, 6),
            "container_water": rnd(water[d].container_mm, 4),
        }
        vec = [row[name] for name in feats]
        raw = _sigmoid(clf_fn(vec)) * exp(pred_fn(vec))
        out[d] = sqrt(max(0.0, raw / egg_scale) * st)
    return out
