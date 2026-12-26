# MosquitoMap.US Bite Index

[![Tests](https://github.com/noahbeanie/mosquitomapbiteindex/actions/workflows/tests.yml/badge.svg)](https://github.com/noahbeanie/mosquitomapbiteindex/actions/workflows/tests.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-2e8b57)](#30-second-quickstart)
[![Live Forecast](https://img.shields.io/badge/live%20map-mosquitomap.us-12372b)](https://mosquitomap.us/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25647452.svg)](https://doi.org/10.5281/zenodo.25647452)

An open-source, pure-Python hourly **0–10 mosquito biting index** built from ordinary weather data (temperature, wind, rain, snow), USGS stream gauges, county species ranges, and offline aerial habitat priors. Powers the live US forecast map at **[mosquitomap.us](https://mosquitomap.us/)**.

Trained on 6,078 trap nights across 46 US NEON wildland sites (Puerto Rico to Alaska) and 14,367 weekly European ovitrap records, and validated strictly out-of-sample against 22 US municipal mosquito-control trap networks and real human biting counts.

## 30-Second Quickstart

Zero third-party dependencies and zero API keys required (Python 3.9+ standard library only):

```bash
git clone https://github.com/noahbeanie/mosquitomapbiteindex.git
cd mosquitomapbiteindex
python3 -m mosquitomap --city minneapolis --days 5 --hourly 0
```

Or install in editable mode: `pip install -e .` and call `mosquitomap` from Python or CLI.

```
$ python -m mosquitomap --city minneapolis --days 5 --hourly 0
MosquitoMap.US - Minneapolis (typical inland or suburban neighbourhood)

Day         Peak           At     9a-5p 6-10p  Best evening hour  Worse than     Hour by hour, midnight to 11 PM
Thu Jul 10   7.6 High      8 PM     3.1   5.7  6 PM (3.6)         98% of nights  ▆▆▆▆▅▅▃▃▂▂▃▃▃▂▂▂▃▃▃▃▆▆▅▅
Fri Jul 11   7.5 High      9 PM     3.3   5.5  6 PM (3.2)         98% of nights  ▅▅▅▅▅▅▃▂▃▃▃▃▃▃▃▃▂▂▃▃▆▆▅▅
Sat Jul 12   7.6 High      9 PM     2.7   5.0  6 PM (2.6)         98% of nights  ▅▅▅▅▅▄▃▂▂▂▂▂▂▂▂▂▂▂▂▂▅▆▅▅
Sun Jul 13   7.3 High      9 PM     3.1   5.0  6 PM (2.8)         98% of nights  ▅▅▅▅▅▄▂▂▂▂▂▃▃▃▃▂▂▂▂▂▅▆▅▅
Mon Jul 14   7.1 High      9 PM     3.5   4.9  6 PM (3.0)         97% of nights  ▅▅▅▅▅▅▃▂▃▃▃▃▃▃▃▃▂▂▂▃▅▆▅▅

Scale: 0-2 minimal, 2-4 low, 4-6 moderate, 6-8 high, 8-10 severe. Each point is roughly a doubling of bites.
Worse than: the share of past nights at this same place with fewer biting mosquitoes about. Better tested than the 0-10 level.

Backyard (container) mosquitoes: neither the yellow fever nor the Asian tiger mosquito is established here.
```

## Out-of-Sample Validation Snapshot

Full reproducible scorecard: `python validation/scorecard.py` · Live interactive scorecard: [mosquitomap.us/validation/](https://mosquitomap.us/validation/)

| Benchmark (strictly held out) | Result | Notes |
|---|---|---|
| **Wildland site ranking (NEON CV / 20-Domain CV)** | `0.78, 0.81, 0.73, 0.84` / `0.71, 0.76, 0.63, 0.73` | Floodwater, snowmelt, marsh, *Culex*; Mondrian 80% conformal intervals (`±1.88` to `±5.50` pts, `81.7%` LODO coverage) |
| **Unseen US town levels (14 municipal CO₂ networks)** | **`1.56` doublings** packaged (`1.44d` with 5-tile rosettes) | Cut in half from `3.25d` by 2-stage Hurdle GBDT + offline 6 km aerial metro rosettes |
| **Backyard container *Aedes* (St. Augustine, FL — zero-shot)** | **`0.75`** timing (`+0.49` beyond calendar) | Latitude-invariant Hurdle hybrid beats temperature alone (`0.64`) across an ocean |
| **Backyard container *Aedes* (Europe — 32 held-out cells)** | **`0.89`** year · **`0.48`** warm season · **`0.60`** years · **`0.71`** rank | Nearly doubles warm-season & interannual skill over the mechanistic ODE alone |
| **Real human biting timing (Iowa & Chicago)** | **`0.90`** Iowa curve · **`15 min`** flood / **`5 min`** *Culex* peak | Polar-day twilight scaling also cuts Alaska daytime error to `0.041` / `0.011` |
| **County species range & human-biting weights** | **`20/24`** networks right · **20** primary US PubMed HBI/HLC studies | Includes 32 FIPS post-2016 western updates & 4 independent US paired HLC-vs-CO₂ studies |

(A week of July 2025, from archived weather.)

Read it in this order. The strip on the right is the shape of each day, hour by
hour: the best-tested part, and the one to use for deciding when to be outside.
"Worse than" ranks the night against the same place's own past, which holds up
where people live. The 0–10 level is the least certain: it can be several points
off for a particular town.

The right-hand strip is the index for each hour of the day. `--hourly 1` (the
default) adds an hour-by-hour table that says which mosquitoes are driving the
number and what the wind is doing to it. The last line says which backyard mosquito
the place has, from a table of every county in the contiguous United States: the
yellow fever mosquito, the Asian tiger mosquito, both or, as here, neither.

No API key and no dependencies beyond Python 3.9+. Weather comes from
[Open-Meteo](https://open-meteo.com) by default, or from your own CSV. In the
United States the tool also looks up the nearest river gauge
([US Geological Survey](https://waterdata.usgs.gov)): a river running high floods
its bottomland a few weeks before the flood mosquitoes arrive, whatever the local
weather has been.

## What the score means

| Index | Category | Roughly |
|---|---|---|
| 0–2 | Minimal | You would have to look for them |
| 2–4 | Low | An occasional bite |
| 4–6 | Moderate | Noticeable. 5 is a typical summer evening in a US city |
| 6–8 | High | Hard to stay out without repellent |
| 8–10 | Severe | Outbreak conditions, such as the weeks after major flooding |

The scale is logarithmic and anchored in the middle: **5 is the typical summer
evening peak across fifteen US cities, and each point is a doubling or halving of
bites from there**. Typical July evening peaks, 2023–2025:

| | | | |
|---|---|---|---|
| Miami 7.1 | Houston 6.5 | Minneapolis 6.3 | New Orleans 6.3 |
| Tampa 6.0 | Washington 5.4 | Atlanta 5.3 | New York 5.3 |
| Boston 5.2 | Kansas City 5.1 | Chicago 4.3 | Los Angeles 4.0 |
| Denver 1.8 | Seattle 1.5 | Phoenix 0.3 |  |

## The calculation

Bites in a given hour are the product of two things that run on different clocks:

```
bite pressure = Σ over 5 mosquito groups of
                  local weight
                × biting adults about tonight   (slow: the last three months of weather, and the climate)
                × fraction biting now      (fast: this hour's sun position, wind and temperature)

index = 10 + log2(bite pressure / 1.07), clamped to 0–10
```

**Adults about tonight, counted in bites.** For four groups this is predicted by a
model learned from 6,078 nights of trap catches at 46 US sites. Each species in a
trap is first weighted by how readily it bites people, so the model learns biting
mosquitoes, not just mosquitoes. It takes temperature and rain over the
past three months, snow, day length and the local climate, and returns the catch a
trap would take tonight. The fifth group, backyard day biters (*Aedes aegypti* and
the Asian tiger mosquito *Aedes albopictus*), uses a latitude-invariant two-stage
Hurdle GBDT hybrid blended with a mechanistic container chain (`container_trees.json`),
validated across 32 held-out European cells (warm-season 0.48, between-years 0.60) and
zero-shot on St. Augustine, Florida BG-Sentinel traps (0.75 vs 0.64 temperature alone),
with a table of every county in the contiguous United States saying which species a place has, if
either.

**Fraction biting now** is a product of:

| Factor | Effect | Basis |
|---|---|---|
| Time relative to sunset and sunrise | 3–50× between the evening peak and midday, depending on the kind of mosquito | Hourly trap catches in two cities; day and night traps at 39 sites; for the tiger mosquito, counts on people in three places |
| Wind | About 19 % fewer bites per m/s of forecast wind; a 10 mph breeze removes about 60 % | Night catches at 45 sites |
| Temperature this hour | Up to twice or half the night's level, by how much warmer or colder the hour is | Published lab curves, applied relative to the night |
| Rain this hour | Halves at 4 mm/h | Assumed |
| Moonlight | Up to +25 % at night under a clear full moon | Direction published, size assumed |

The five groups:

| Group | Where | When they bite |
|---|---|---|
| Summer flood and salt-marsh mosquitoes | Ground that floods after rain or high tide | Dusk, then through the night |
| Snowmelt and spring woodland mosquitoes | Northern and mountain woods and tundra, peaking in June | Dusk, and far more by day than the others |
| Marsh and pond mosquitoes (the cattail mosquito, *Anopheles*) | Cattail marshes, swamps, ponds | Night; the cattail mosquito mostly in early summer |
| *Culex* | Ditches, pools, storm drains | Night, building through the summer |
| Container-breeding *Aedes*: the yellow fever mosquito (far South, desert Southwest) and the Asian tiger mosquito (most of the East) | Buckets, gutters, tires | The yellow fever mosquito before sunset and after sunrise. The tiger mosquito all day in shade and into the night |

Full equations, every parameter and its source: [docs/SCIENCE.md](docs/SCIENCE.md).

## How far to trust it

Scores are agreement with real trap catches at sites the model never saw, where 1 is
a perfect match and the traps' own noise caps a perfect model at about 0.97.

| Question | Score | Notes |
|---|---|---|
| When in the evening do people get bitten? | 0.90 | The curve against quarter-hour counts of mosquitoes biting a person in Iowa. The most direct test of what the index is for |
| What time of day do traps catch most? | 0.81–0.95 in the South | Hourly traps in two southern cities. The day/night split holds at 39 sites nationwide. One northern light-trap series did not match |
| When does the tiger mosquito come to people? | 0.84–0.91 where fitted, 0.72 elsewhere | Counts on people in New Jersey, Florida and Guangzhou. The trap curve it replaced scored 0.42–0.73 on the same people, worse than assuming no pattern at all |
| Does a place have backyard mosquitoes at all? | 20 of 24 networks | A published county table against what 24 town trap networks caught. Assuming them wherever it is warm got 14 |
| Is tonight worse than other nights here, over the year? | 0.44–0.70 | Lowest for marsh mosquitoes |
| Is tonight worse than other summer nights here? | 0.28–0.63 | The weakest part. Best for snowmelt mosquitoes, worst for marsh mosquitoes |
| Is this place worse than that place? | 0.71–0.84 | Among wildland sites, where a place's level is uncertain by about one point |
| Does it work where people live? | timing 0.40, level off by 1.56 points | Fourteen trap networks in towns across ten states. Timing carries over, best for *Culex* (0.5 to 0.75 in eight networks of thirteen). After the 2-stage Hurdle GBDT upgrade, median level error dropped from 3.25 to 1.56 doublings (though extreme irrigated/saline anomalies like Great Salt Lake still read low) |
| Does the nearest river help? | summer nights 0.43 to 0.52 | For flood mosquitoes, which follow a river's flow by one to four weeks. Learned at wildland sites and held in 13 of 18 town series it had never seen. United States only |
| How much does wind help? | measured | 19 % fewer catches per m/s of forecast wind, at 45 sites |

Not yet trustworthy:

- **How bad a particular town is.** The model reads far too low in dry places with
  water from elsewhere (Salt Lake City, Las Vegas) and beside swamp or mangrove, and
  too high in inland Florida suburbs. Land cover and mapped wetlands around 761 trap
  sites did not explain it. The ranking of a night against the same place's past
  ("Worse than") is not affected.
- **Bites, beyond a few small studies.** Bites are estimated from the mosquitoes about,
  each species weighted by how readily it bites people. Two of those weights, the
  evening curve for flood mosquitoes and the tiger mosquito's curve rest on counts
  of mosquitoes on a person. The weight for southern *Culex* is assumed, and nothing
  ties the scale as a whole to bites.
- **Time of day for kinds other than summer flood mosquitoes** in the northern US.
  Landings on people near Chicago put *Culex* and *Anopheles* about an hour later
  in the evening than their curves do.
- **Backyard day biters.** How many: tested once in the US, where the model follows
  their season and little else. Which species: where both live the index mixes
  their hours about evenly, and at the northern edge of the tiger mosquito's range
  it counts them nearly in full where traps catch almost none. How much they count
  beside the other groups is assumed.
- **Dry, irrigated places.** Phoenix reads near zero in summer. Its mosquitoes come
  from irrigation, which weather cannot see.
- **Outside the United States.** The model runs anywhere, but has been trained only
  on US sites and tested abroad only for one species in Italy and Switzerland.
- **Your surroundings.** Wetlands, salt marsh, tides and mosquito control are not in
  the model.

[docs/ROADMAP.md](docs/ROADMAP.md) has the scorecard and the order of work.
[docs/RESEARCH.md](docs/RESEARCH.md) lists the open data found, what has been tested
and rejected, and the experiments planned.
[docs/SPECIES.md](docs/SPECIES.md) goes through the mosquito species the traps catch
and where the model's five groups do not fit them.

## Usage

```
python -m mosquitomap --city minneapolis                 # 32 built-in US cities
python -m mosquitomap --lat 47.90 --lon -91.87           # anywhere
python -m mosquitomap --city miami --setting coastal     # near salt marsh or mangrove
python -m mosquitomap --city houston --days 10 --hourly 3   # 10 days, hourly detail for 3
python -m mosquitomap --city tampa --json                # machine-readable
python -m mosquitomap --city tampa --no-history          # one request fewer, less accurate
python -m mosquitomap --city st-louis --no-river         # weather only: skip the river gauge
```

Each run fetches the forecast and five years of daily weather for the place. The
history is what lets the learned model work; without it the tool falls back to the
hand-built chain and says so. It also fetches eight years of daily flow from the
nearest river gauge, if there is one within about 45 km; where there is none, or
outside the United States, flood mosquitoes are scored from weather alone.

Settings: `suburban` (default), `coastal`, `urban`, `wetland`.

Your own weather: a CSV with columns `time,temp_c,rh_pct,wind_ms,precip_mm` and
optionally `cloud_pct,et0_mm`, one row per hour. (`rh_pct` is read but the current
model does not use it.) With less than two years of data the simpler hand-built
chain is used, which needs 45 days before the first day you want scored.

```
python -m mosquitomap --lat 27.95 --lon -82.46 --csv weather.csv --from 2024-07-28
```

As a library:

```python
from mosquitomap import compute, summarize_days, openmeteo

lat, lon = 44.98, -93.27
hours = openmeteo.fetch_forecast(lat, lon)          # 92 days of history + 7 of forecast
history = openmeteo.fetch_daily_history(lat, lon)   # five years, for the learned model
results = compute(hours, lat, lon, setting="suburban", history=history)
for day in summarize_days(results)[-7:]:
    print(day.day, round(day.peak_index, 1), day.category, day.peak_time.strftime("%I %p"))
```

Each hourly result carries the index, the contribution of each group, the learned
catch per trap-hour and the wind and rain multipliers, so you can see why a number is
what it is.

## Layout

```
mosquitomap/      the model (pure Python 3.9+, zero third-party dependencies)
  guilds.py       the five groups, site settings, and the source of every parameter
  learned.py      2-stage Hurdle GBDT abundance & container hybrid tree walker
  habitat.py      offline 3 km / 5-tile aerial habitat priors (zero runtime APIs)
  data/           trained trees (abundance_trees.json, container_trees.json), habitat_priors.json, county range table
  ranges.py       which container mosquito a place has, from the FIPS county table
  abundance.py    rain → standing water → larvae → adults (mechanistic chain + asymmetric diapause)
  activity.py     hourly biting activity factors, polar-day twilight scaling & northern Culex curves
  thermal.py      published temperature-response curves (Mordecai et al. 2017 verbatim)
  astro.py        sunrise, sunset, moon phase and position
  index.py        combines everything into the 0–10 index + Mondrian 80% conformal intervals
  openmeteo.py    Open-Meteo weather adapter
  nws.py          NOAA National Weather Service forecast adapter
  usgs.py         river flow from the nearest US stream gauge
tests/            python3 -m unittest discover -s tests -t .
validation/       training, fits and checks against trap data; scorecard.py sums it up
docs/SCIENCE.md   the model, the evidence, the validation and the limitations
docs/ROADMAP.md   scorecard and order of work
docs/RESEARCH.md  open data found, what was tested (including rejected ideas), and next experiments
docs/SPECIES.md   the species the traps catch, what times each, and where the groups do not fit
```

## Citation

If you use this software, validation benchmarks, or MosquitoMap.US forecasts in research, journalism, or applications, please cite:

Gordon, S. (2026). MosquitoMap Bite Index: Open-Source Mechanistic & Hurdle-GBDT Mosquito Biting Forecast Model (Version 1.0.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25647453

The concept DOI for all versions is [10.5281/zenodo.25647452](https://doi.org/10.5281/zenodo.25647452). Machine-readable citation metadata is in [`CITATION.cff`](CITATION.cff). The archived release is at [https://zenodo.org/records/25647453](https://zenodo.org/records/25647453).
