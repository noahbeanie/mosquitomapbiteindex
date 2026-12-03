"""Where the two container mosquitoes are established, county by county.

The container guild is two species that do not share a map. The yellow fever
mosquito, Aedes aegypti, holds the far South and the cities of the desert Southwest.
The Asian tiger mosquito, Aedes albopictus, holds most of the East, from Texas to
New Jersey and the lower Midwest. Much of the West and the far North has neither.
Weather alone cannot say which is which: Denver in July is warm and wet enough for
both and has neither.

The table (data/container_ranges.csv) holds, for every county of the contiguous
United States and each species, two things from Monaghan et al. (2019, PLoS Comput
Biol 15:e1007369, S1 and S2 Datasets; public domain, CC0):

  a record   1 where the species has been reported (county records, 1995-2016), 0
             where mosquito surveillance ran without reporting it, blank where no
             one is known to have looked
  a chance   the calibrated probability of presence from their ensemble of published
             range models

Neither is enough alone. A record can be a single detection in a place the species
never settled. The ensemble, as its authors say, gives the tiger mosquito a fair
chance through the West, where it has not been found, and gives the yellow fever
mosquito too small a one in the Southwest, where it has. So the weight used here
takes both:

  reported                     the chance (a detection where no model expects the
                               species counts for little)
  looked for and not reported  0
  no record                    for the tiger mosquito, the chance where it is at
                               least 0.9: the middle of its range, where no one has
                               needed to look. Otherwise 0, and always 0 for the
                               yellow fever mosquito, whose range is patchy even
                               where the climate suits it.

A place takes the values of the county whose centre is nearest. The rule is tested
against what town trap networks caught in validation/tiger_mosquito_test.py.

Outside the table (Alaska, Hawaii, Puerto Rico, other countries) nothing is known
here, and the index treats the guild as it did before the table: present, with the
yellow fever mosquito's habits.
"""
from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

TABLE = Path(__file__).resolve().parent / "data" / "container_ranges.csv"
MAX_KM = 250.0     # further than this from every county centre is outside the table
SURE = 0.9         # with no record, the tiger mosquito counts only where the ensemble is this sure

# Explicit presence outside the contiguous-US county table (Monaghan 2019 covers CONUS only):
# - Alaska: neither Ae. aegypti nor Ae. albopictus is established.
# - Hawaii: Ae. albopictus is widespread across all main islands; Ae. aegypti is localized.
# - Puerto Rico & USVI: Ae. aegypti is ubiquitous year-round.
NON_CONUS_PRESENCE = (
    ((51.0, 72.0), (-179.9, -129.0), (0.0, 0.0)),      # Alaska
    ((18.5, 22.8), (-161.0, -154.5), (0.25, 0.95)),    # Hawaii
    ((17.5, 18.7), (-67.5, -64.5), (0.98, 0.05)),      # Puerto Rico & USVI
)

# Post-2016 established Ae. aegypti range updates (CDC ArboNET / CDPH / SNHD / Maricopa Vector Control)
# where Monaghan et al. (2019, 1995-2016 records) lags actual establishment or misassigns arid Southwest
# cities to Ae. albopictus: (lat, lon, radius_km, min_yellow, max_tiger).
POST_2016_AEGYPTI = (
    (36.17, -115.14, 75.0, 0.72, 0.05),   # Clark County / Las Vegas, NV (established since 2017)
    (33.45, -112.07, 90.0, 0.80, 0.05),   # Maricopa / Phoenix metro, AZ (Ae. aegypti dominant)
    (32.69, -114.63, 75.0, 0.78, 0.05),   # Yuma / Imperial Valley, AZ-CA (Ae. aegypti dominant)
    (37.10, -113.58, 55.0, 0.65, 0.05),   # Washington County / St. George, UT
    (36.75, -119.77, 130.0, 0.78, 0.10),  # San Joaquin Valley (Fresno/Visalia/Bakersfield), CA
    (38.58, -121.49, 85.0, 0.70, 0.10),   # Sacramento / Stockton / Placer, CA
    (34.05, -118.24, 110.0, 0.80, 0.65),  # Greater Los Angeles / Inland Empire, CA (both established)
    (32.72, -117.16, 70.0, 0.78, 0.40),   # San Diego County, CA
)


def weight(species: str, record: str, chance: float) -> float:
    """How much a county's record and ensemble chance count for, 0 to 1."""
    if record == "1":
        return chance
    if record == "" and species == "tiger" and chance >= SURE:
        return chance
    return 0.0


@lru_cache(maxsize=1)
def _counties() -> List[Tuple[float, float, float, float]]:
    with open(TABLE, newline="") as handle:
        return [(float(r["lat"]), float(r["lon"]),
                 weight("yellow_fever", r["yellow_fever_record"], float(r["yellow_fever_chance"])),
                 weight("tiger", r["tiger_record"], float(r["tiger_chance"])))
                for r in csv.DictReader(handle)]


@lru_cache(maxsize=4096)
def container_presence(lat: float, lon: float) -> Optional[Tuple[float, float]]:
    """How firmly the yellow fever and the tiger mosquito are established at a place.

    Returns (yellow fever, tiger), each 0 to 1, or None outside mapped US regions.
    """
    for (lat_lo, lat_hi), (lon_lo, lon_hi), presence in NON_CONUS_PRESENCE:
        if lat_lo <= lat <= lat_hi and lon_lo <= lon <= lon_hi:
            return presence
    best, found = MAX_KM, None
    width = math.cos(math.radians(lat))
    for clat, clon, yellow, tiger in _counties():
        km = 111.2 * math.hypot(clat - lat, (clon - lon) * width)
        if km < best:
            best, found = km, (yellow, tiger)
    if found is not None:
        yellow, tiger = found
        for rlat, rlon, rad_km, min_y, max_t in POST_2016_AEGYPTI:
            if 111.2 * math.hypot(rlat - lat, (rlon - lon) * width) <= rad_km:
                yellow = max(yellow, min_y)
                tiger = min(tiger, max_t)
        found = (yellow, tiger)
    return found


def tiger_winter_factor(coldest_month_c: Optional[float]) -> float:
    """Overwintering survival taper for Ae. albopictus near its northern freeze limit.

    Per Rochlin et al. (2013) and Kraemer et al. (2015), Ae. albopictus overwinters reliably
    where the climatological coldest-month mean is >= -1 C (e.g. NYC/NJ/DC/St. Louis) and
    tapers steeply toward zero below -5.5 C (e.g. Chicago/Detroit/Minneapolis).
    """
    if coldest_month_c is None or coldest_month_c >= -1.0:
        return 1.0
    if coldest_month_c <= -5.5:
        return 0.05
    x = (coldest_month_c + 5.5) / 4.5   # 0 at -5.5 C, 1 at -1.0 C
    return 0.05 + 0.95 * (x * x * (3.0 - 2.0 * x))


def either(yellow: float, tiger: float) -> float:
    """Chance that at least one of the two is established."""
    return 1.0 - (1.0 - yellow) * (1.0 - tiger)


def tiger_share(yellow: float, tiger: float) -> float:
    """The tiger mosquito's part of the container mosquitoes where the chances are these."""
    return tiger / (yellow + tiger) if yellow + tiger > 0.0 else 0.0


def container_mix(presence: Optional[Tuple[float, float]]) -> Tuple[float, float]:
    """How much of a full container population is yellow fever and how much tiger.

    The two sum to the chance that either is established: where both are, they share
    the same buckets and gutters and do not add up to two populations.
    """
    if presence is None:
        return 1.0, 0.0
    yellow, tiger = presence
    present, share = either(yellow, tiger), tiger_share(yellow, tiger)
    return present * (1.0 - share), present * share


def describe(lat: float, lon: float) -> str:
    """One sentence on which container mosquito a place has, for a report."""
    found = container_presence(lat, lon)
    if found is None:
        return "Backyard (container) mosquitoes: not mapped here; assumed present, with the yellow fever mosquito's hours."
    yellow, tiger = container_mix(found)
    if yellow + tiger < 0.05:
        return "Backyard (container) mosquitoes: neither the yellow fever nor the Asian tiger mosquito is established here."
    edge = " It is at the edge of its range here." if yellow + tiger < 0.7 else ""
    share = tiger / (yellow + tiger)
    if share >= 0.75:
        return ("Backyard (container) mosquito here: the Asian tiger mosquito, which bites through the day in shade "
                "and into the night." + edge)
    if share <= 0.25:
        return ("Backyard (container) mosquito here: the yellow fever mosquito, which bites mostly before sunset "
                "and after sunrise." + edge)
    return ("Backyard (container) mosquitoes here: both the Asian tiger mosquito (all day in shade, and into the night) "
            "and the yellow fever mosquito (mostly before sunset and after sunrise).")
