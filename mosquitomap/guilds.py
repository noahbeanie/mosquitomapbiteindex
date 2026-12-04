"""Mosquito guilds and site settings.

The United States has about 200 mosquito species; for nuisance biting they fall into
five guilds that respond to weather differently, so each is modelled separately.

Every number here is tagged with where it comes from:

  [fit]       coefficient from a published fit to laboratory data (see thermal.py)
  [field]     value reported from field observation in the cited paper
  [diel-fit]  fitted in this repository (validation/fit_diel.py) to 25,450 hourly
              trap catches from Miami-Dade, FL and Brownsville, TX (Wilke et al.
              2023, PLoS Negl Trop Dis 17:e0011074)
  [neon-fit]  fitted in this repository to NEON trap catches at sites across the
              United States (validation/neon_*.py)
  [assume]    our own judgement; shape supported by the literature but not the value
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Tuple

from .thermal import Briere, LinearLifespan, Quadratic


@dataclass(frozen=True)
class DielPattern:
    """Fraction of the host-seeking population active, by time relative to the sun.

    ``day``/``night`` are baseline levels; ``dusk``/``dawn`` are Gaussian bumps given
    as (height, centre in hours after sunset or sunrise, width sigma in hours).
    Levels are scaled so the highest point of the curve is about 1.
    """

    day: float
    night: float
    dusk: Tuple[float, float, float]
    dawn: Tuple[float, float, float]


@dataclass(frozen=True)
class Guild:
    key: str
    label: str
    species: str
    bite_rate: Briere                 # thermal response of biting rate
    development: Briere               # immature development rate (1/day)
    immature_survival: Quadratic      # probability of surviving to adulthood
    lifespan: Callable[[float], float]  # laboratory adult lifespan (days) vs temperature
    diel: DielPattern
    recruitment: str                  # "pulse" (flood-hatched eggs) or "continuous"
    dev_scale: float = 1.0            # field development speed relative to the lab curve
    # Continuous breeders: fraction of habitat that is wet with no recent rain.
    # Pulse breeders: daily trickle of hatching, as a fraction of a full flood.
    baseline_habitat: float = 0.0
    moon_gain: float = 0.0            # fractional boost to night activity under a full moon
    mechanistic: bool = True          # False: abundance comes only from the learned model
    hourly_thermal: bool = True       # False: no hour-by-hour temperature adjustment


# Field adult mortality at the reference temperature. Shaman & Day 2007 (PLoS ONE
# 2:e331) use 10 %/day for Culex nigripalpus in Florida; Tran et al. 2013 (IJERPH
# 10:1698) use 0.044 + 0.0022*T = 0.10 /day at 25 C for Aedes albopictus. [field]
FIELD_MORTALITY_PER_DAY = 0.10
REFERENCE_TEMP_C = 25.0

FLOODWATER = Guild(
    key="floodwater",
    label="Floodwater & salt-marsh mosquitoes",
    species="Aedes taeniorhynchus, Ae. sollicitans, Ae. vexans, Psorophora spp.",
    # Shocket 2020 has no biting-rate data for Ae. taeniorhynchus and substitutes
    # Cx. pipiens; we follow that substitution. [fit]
    bite_rate=Briere(1.70e-4, 9.4, 39.6),
    # Ae. vexans is the only floodwater Aedes with fitted immature traits. [fit]
    development=Briere(4.33e-5, 1.9, 38.2),
    immature_survival=Quadratic(3.29e-3, 9.1, 40.8, cap=1.0),
    lifespan=LinearLifespan(m=2.02, z=85.9),   # Ae. taeniorhynchus (Nayar 1972). [fit]
    # Peak about half an hour after sunset, then biting on through the night.
    # [diel-fit] The daytime level is from NEON day and night traps. [neon-fit]
    diel=DielPattern(day=0.05, night=0.26, dusk=(0.75, 0.56, 0.48), dawn=(0.0, 0.0, 1.0)),
    recruitment="pulse",
    # Lab curve gives ~10 days at 28-30 C; Florida salt-marsh and floodwater broods
    # emerge in roughly 5-7 days in summer, in shallow sun-warmed pools. [assume]
    dev_scale=1.5,
    # Flooding the weather grid cannot see: local downpours, tides, irrigation.
    # Sized so this guild supplies roughly a tenth of suburban bite pressure
    # between floods. [assume]
    baseline_habitat=0.003,
    moon_gain=0.25,
)

CULEX = Guild(
    key="culex",
    label="Culex night biters",
    # Genus Culex only. Until the marsh guild below was split off, this guild also held
    # Coquillettidia, Anopheles and Mansonia, which were two thirds of its trap catch
    # and nearly all of it north of 40 N (docs/SCIENCE.md 5.11).
    species="Culex nigripalpus, Cx. erraticus, Cx. quinquefasciatus, Cx. pipiens, Cx. tarsalis",
    bite_rate=Briere(7.28e-5, 3.1, 39.3),          # Cx. quinquefasciatus. [fit]
    development=Briere(4.14e-5, 0.1, 38.6),        # Cx. quinquefasciatus. [fit]
    immature_survival=Quadratic(4.26e-3, 8.9, 37.7, cap=1.0),  # [fit]
    lifespan=LinearLifespan(m=3.80, z=136.3),      # Cx. quinquefasciatus. [fit]
    # Nocturnal: rises around sunset and holds at about a third of its peak through
    # the night. [diel-fit] The small daytime level is from NEON traps. [neon-fit]
    diel=DielPattern(day=0.02, night=0.39, dusk=(0.83, -0.16, 0.4), dawn=(0.0, 0.0, 1.0)),
    recruitment="continuous",
    # Cx. nigripalpus goes egg-to-adult in ~6 days in freshly flooded Florida
    # habitats (Shaman & Day 2007); the lab curve gives ~9. [field]
    dev_scale=1.5,
    baseline_habitat=0.15,   # permanent water: ponds, canals, swamps. [assume]
    moon_gain=0.25,
)

MARSH = Guild(
    key="marsh",
    label="Marsh and pond mosquitoes",
    species="Coquillettidia perturbans, Anopheles, Mansonia, Culiseta",
    # Half of this guild's trap catch is one species, the cattail mosquito
    # Coquillettidia perturbans: one generation a year, on the wing in early summer.
    # The hand-built chain does not model them, so their numbers come only from the
    # learned model. No thermal curves or hourly catches exist for them here: the
    # curves and the night and dusk shape are the Culex guild's [assume], and the
    # day level is fitted to NEON day and night traps (validation/neon_diel.py).
    bite_rate=CULEX.bite_rate,
    development=CULEX.development,
    immature_survival=CULEX.immature_survival,
    lifespan=CULEX.lifespan,
    diel=DielPattern(day=0.03, night=0.39, dusk=(0.83, -0.16, 0.4), dawn=(0.0, 0.0, 1.0)),
    recruitment="continuous",
    mechanistic=False,
    moon_gain=0.25,
)

CONTAINER = Guild(
    key="container",
    label="Container-breeding day biters",
    species="Aedes aegypti, Ae. albopictus",
    bite_rate=Briere(2.02e-4, 13.35, 40.08),       # Ae. aegypti. [fit]
    development=Briere(7.86e-5, 11.36, 39.17),     # egg-to-adult. [fit]
    immature_survival=Quadratic(5.99e-3, 13.56, 38.29, cap=1.0),  # [fit]
    lifespan=Quadratic(1.48e-1, 9.16, 37.73),      # [fit]
    # Active round the clock at a low level, with a sharp peak in the hour before
    # sunset and a broader, smaller one in the hours after sunrise. [diel-fit]
    diel=DielPattern(day=0.06, night=0.05, dusk=(0.95, -0.74, 0.8), dawn=(0.38, 0.92, 1.33)),
    recruitment="continuous",
    dev_scale=1.0,
    # Tran et al. 2013 let rainfall at most double larval carrying capacity,
    # because people keep containers wet regardless of rain. [field]
    baseline_habitat=0.5,
    moon_gain=0.0,
)

# The Asian tiger mosquito, Aedes albopictus, is the container mosquito of most of the
# eastern United States, and on people it does not keep the yellow fever mosquito's
# hours. Counted on people in New Jersey, Florida and Guangzhou it comes all day and a
# good part of the night, with a broad rise through the afternoon to about two hours
# before sunset and a second one at sunrise. Fitted to those counts and tested on
# others (validation/tiger_mosquito_test.py, docs/SCIENCE.md 5.19). [diel-fit]
TIGER_DIEL = DielPattern(day=0.34, night=0.26, dusk=(0.66, -2.05, 0.88), dawn=(0.38, 0.34, 1.44))
# Both curves peak at 1, so at the same abundance the two species are taken to bite
# equally at their evening peaks, and the tiger mosquito's day and night come on top.
# That gives a tiger mosquito more than twice the yellow fever mosquito's bites in a
# day. The other choice, equal bites in a day, would cut the tiger's evening peak by
# more than half. Nothing measured decides between them; this one leaves the evening,
# which the scale is anchored on, where it was. [assume]
# How the tiger mosquito's coming to people changes with the hour's temperature: a
# peak at 26.5 C, falling away on both sides, measured on people in Guangzhou (Yin et
# al. 2019, Parasites & Vectors 12:474, Fig. 5a; the width is read from that figure).
TIGER_TEMP_PEAK_C = 26.5
TIGER_TEMP_WIDTH_C = 5.0

# Species-specific thermal life-history curves for Aedes albopictus, verbatim from
# Mordecai et al. (2017, PLoS Negl Trop Dis 11:e0005568, S2 Text Table A). [fit]
# Compared with Ae. aegypti (CONTAINER), Ae. albopictus develops and survives ~3-4.5 C
# cooler (T0 = 8.60 / 9.04 C vs 11.36 / 13.56 C) and has a narrower adult upper thermal
# limit (Tm = 31.51 C vs 37.73 C), matching its temperate eastern-US dominance and desert
# Southwest absence.
CONTAINER_TIGER = Guild(
    key="container_tiger",
    label="Asian tiger mosquito (container day biter)",
    species="Aedes albopictus",
    bite_rate=Briere(1.93e-4, 10.25, 38.32),                 # Mordecai 2017 Table A [fit]
    development=Briere(6.38e-5, 8.60, 39.66),                # Mordecai 2017 Table A [fit]
    immature_survival=Quadratic(3.61e-3, 9.04, 39.33, cap=1.0),  # Mordecai 2017 Table A [fit]
    lifespan=Quadratic(1.43, 13.41, 31.51),                  # Mordecai 2017 Table A [fit]
    diel=TIGER_DIEL,
    recruitment="continuous",
    dev_scale=1.0,
    baseline_habitat=0.5,
    moon_gain=0.0,
)

SNOWMELT = Guild(
    key="snowmelt",
    label="Snowmelt & spring woodland mosquitoes",
    species="Aedes communis, Ae. punctor, Ae. excrucians, Ae. stimulans, Ae. canadensis and kin",
    # One generation a year, hatched by snowmelt and spring rain; half of the flood-type
    # catch at NEON sites nationally, peaking in June. There are no fitted thermal
    # curves for them and the hand-built chain does not model them, so their numbers
    # come only from the learned model and they get no hourly temperature adjustment.
    # The curves below are the flood guild's, kept only to satisfy the type. [assume]
    bite_rate=FLOODWATER.bite_rate,
    development=FLOODWATER.development,
    immature_survival=FLOODWATER.immature_survival,
    lifespan=FLOODWATER.lifespan,
    # They bite by day far more than warm-climate species: day traps take 27 % of
    # their catch, against 14 % for summer flood mosquitoes. The dusk bump is the
    # flood guild's; the day level is fitted to NEON day and night traps
    # (validation/neon_diel.py). [neon-fit]
    diel=DielPattern(day=0.17, night=0.26, dusk=(0.75, 0.56, 0.48), dawn=(0.0, 0.0, 1.0)),
    recruitment="pulse",
    mechanistic=False,
    hourly_thermal=False,
)

# Guilds the hand-built chain can simulate, and all guilds the index adds up.
GUILDS: Tuple[Guild, ...] = (FLOODWATER, CULEX, CONTAINER)
ALL_GUILDS: Tuple[Guild, ...] = (FLOODWATER, SNOWMELT, MARSH, CULEX, CONTAINER)


@dataclass(frozen=True)
class Setting:
    """Local context the weather cannot tell us.

    ``weights`` give each guild's biting potential at full abundance, relative to a
    coastal salt-marsh brood (= 1.0). They are [assume] and are the model's main
    local-calibration knob.

    ``shelter`` is the share of open-terrain wind at 2 m that reaches the mosquitoes.
    The suburban value is [neon-fit]: 0.2 reproduces the drop in night trap catches
    with forecast wind measured at 45 NEON sites, 0.30 doublings per m/s of 10 m
    wind (validation/neon_weather_effects.py). The first guess was 0.5. The other
    settings keep their first-guess ratios to it. [assume]
    """

    key: str
    description: str
    weights: Dict[str, float] = field(default_factory=dict)
    shelter: float = 0.2


SETTINGS: Dict[str, Setting] = {
    s.key: s
    for s in (
        Setting("coastal", "Within a few miles of salt marsh or mangrove",
                {"floodwater": 1.0, "snowmelt": 0.35, "marsh": 0.35, "culex": 0.35, "container": 0.12},
                shelter=0.25),
        Setting("suburban", "Typical inland or suburban neighbourhood",
                {"floodwater": 0.35, "snowmelt": 0.35, "marsh": 0.35, "culex": 0.35, "container": 0.12},
                shelter=0.2),
        Setting("urban", "Dense, built-up area with little standing water",
                {"floodwater": 0.08, "snowmelt": 0.08, "marsh": 0.08, "culex": 0.20, "container": 0.15},
                shelter=0.15),
        Setting("wetland", "Near freshwater swamp, pasture or flooded farmland",
                {"floodwater": 0.70, "snowmelt": 0.70, "marsh": 0.60, "culex": 0.60, "container": 0.08},
                shelter=0.2),
    )
}
