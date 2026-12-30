# How the MosquitoMap.US score works

How badly you get bitten in a given hour is the product of two things that change on
different clocks. The number of biting mosquitoes alive near you is set by the last
several weeks of rain and temperature. The fraction of them hunting right now is set
by the position of the sun and by this hour's wind and temperature. The index models
the two separately, for five kinds of mosquito that behave differently, multiplies
them and reports the result on a 0–10 scale where each point is a doubling.

The model began as a Florida model. It is now trained, tested and scaled on data from
across the United States:

- **How many mosquitoes are about** is predicted by a model learned from trap catches
  at 46 sites from Puerto Rico to northern Alaska, and scored on sites it never saw
  (3.7, 5.10).
- **When they bite** follows curves fitted to hourly catches in two southern cities,
  with their daytime levels fitted to day and night traps at 39 sites across the
  country (5.1, 5.2).
- **The scale** is anchored to fifteen US cities in every climate region (3.6).

It has now been tested where people live, in Chicago and two Florida districts, in
Europe, hour by hour at a northern site, and against counts of mosquitoes landing
on people (5.11 to 5.16). Timing holds up in towns, and the time-of-day curve matches
when people were actually bitten in Iowa. The level of a place does not hold up.
What is still untested is listed in 5.20, and the plan for improving the model is in
[RESEARCH.md](RESEARCH.md).

Every constant in the model carries one of five tags, here and in the code:

| Tag | Meaning |
|---|---|
| **[fit]** | Coefficient from a published fit to laboratory data |
| **[field]** | Value reported from field observation in the cited paper |
| **[diel-fit]** | Fitted in this repository to hourly trap counts (5.1) and, for the daytime level, to day and night traps (5.2) |
| **[neon-fit]** | Fitted in this repository to NEON trap catches across the United States (5.4, 5.5) |
| **[assume]** | Our judgement. The literature supports the direction, not the number |

## 1. What makes mosquitoes bad

### Slow factors: how many are alive

| Factor | Mechanism | Lag |
|---|---|---|
| Rain that leaves standing water | Larvae need water. Flood and salt-marsh species lay eggs on damp ground that hatch together when it floods | Adults emerge about 6–8 days after flooding in summer, 10 or more when cool |
| How wet the ground already was | A shower on dry sand soaks in. The same shower in a wet week floods ditches | Weeks of memory |
| Temperature over the past weeks | Sets development speed, larval survival and adult lifespan | Days to weeks |
| Evaporation and drainage | A pool that dries before larvae finish strands the brood | About a week |
| What is nearby | Salt marsh, irrigated land, tidal flooding, containers, mosquito control | Not visible in weather |

Rain acts twice. Shaman & Day (2007) put it this way for Florida *Culex nigripalpus*:
rainfall "can alter the abundance and type of aquatic habitats", and "the increased
near-surface humidity associated with rainfall enhances mosquito flight activity and
host-seeking behavior". The first is a slow effect and the second a fast one.

### Fast factors: how many are biting this hour

| Factor | Size of effect | Evidence |
|---|---|---|
| Time relative to sunset and sunrise | 6–50× between the dusk peak and midday, depending on the kind of mosquito | Hourly trap counts, Miami-Dade and Brownsville (5.1); day and night traps at 39 sites (5.2) |
| Wind | Catch falls 0.30 doublings, about 19 %, per m/s of forecast wind | Night traps at 45 sites (5.5). Direction also from Florida suction traps (Bidlingmayer et al. 1995) |
| Temperature now | Up to twice or half the night's level, by how much warmer or colder the hour is than the night as a whole. For container *Aedes*, no biting below 13 °C and a peak near 33 °C | Lab thermal-response fits (Mordecai et al. 2017; Shocket et al. 2020), applied as in 3.5 |
| Moonlight | More night flight under a bright moon | Flight-trap catches fell during a lunar eclipse (Janousek & Olson 1994). Size assumed |
| Rain falling now | Assumed to suppress biting within the hour | Untested. Over a whole trap night, rain made no detectable difference (5.5) |
| Dry air | None found | Tested and dropped (5.5) |

## 2. Five guilds

The United States has about 200 mosquito species. For nuisance biting they fall into
five groups that respond to weather differently.

| Guild | Typical species | Breeds in | Bites |
|---|---|---|---|
| Summer flood and salt-marsh | *Aedes vexans*, *Ae. taeniorhynchus*, *Ae. sollicitans*, *Psorophora* | Ground that floods after rain or high tide | Dusk, then through the night. Brood after brood through the warm season. These cause the worst outbreaks |
| Snowmelt and spring woodland | *Aedes communis*, *Ae. punctor*, *Ae. excrucians*, *Ae. canadensis*, *Ae. stimulans* and 27 more | Pools left by melting snow and spring rain in northern and mountain woods, bogs and tundra | One brood a year, peaking in June. Dusk, and by day far more than the others |
| Marsh and pond | *Coquillettidia perturbans*, *Anopheles*, *Mansonia*, *Culiseta* | Cattail marshes, ponds, swamps | Night. The cattail mosquito has one brood a year, in early summer |
| *Culex* | *Cx. nigripalpus*, *Cx. erraticus*, *Cx. quinquefasciatus*, *Cx. pipiens*, *Cx. tarsalis* | Ditches, pools, swales, storm drains | Night only. Several broods, building through the summer |
| Container day biters | *Aedes aegypti* (the yellow fever mosquito), *Ae. albopictus* (the Asian tiger mosquito) | Buckets, plant saucers, gutters, tires | The yellow fever mosquito before sunset and after sunrise. The tiger mosquito all day in shade and well into the night. A county table says which of the two a place has, if either (3.5) |

The first version had three guilds. Snowmelt species were folded into the flood
guild, and marsh mosquitoes shared one "standing-water" guild with *Culex*. That
second lump was two thirds marsh mosquitoes in the training data and nearly all
marsh north of 40° N, which gave northern towns a marsh mosquito's season (5.11).
On snowmelt species: They are half of the flood-type catch nationally and behave differently enough
(5.2, 5.10) to need their own. The species list is `SNOWMELT_AEDES` in
`validation/neon_prepare.py`.

A fifth of the flood-type *Aedes* in the trap data are identified only to genus,
mostly at northern sites where the species are hard to tell apart. They are shared
between the two guilds in the proportions of the identified *Aedes* caught at the
same site on the same date, or failing that in the same month. That sends 91 % of
them to the snowmelt guild. Counting them all as summer flood mosquitoes, as the
first split did, invented a summer flood guild in Alaska that is not there.

Sections 3.1 to 3.4 describe a hand-built chain from rain to adult mosquitoes. It
covers the summer flood, *Culex* and container guilds. It is the only
abundance model for container *Aedes*, an input to the learned model for the flood
guild (3.7), and the fallback for all three when too little weather history is
supplied. The snowmelt and marsh guilds have no hand-built chain: they exist only through the
learned model.

## 3. The model

### 3.1 Standing water (daily)

A snowpack and three stores, in millimetres of water. `ET0` is reference
evapotranspiration, taken from the weather source or computed from temperature with
the Hargreaves equation (FAO-56 eq. 52).

```
snow       pack ← pack + snowfall
           melt = min(pack, 3 · max(0, T));  pack ← pack − melt
           liquid = rain + melt

soil       S ← S + liquid;  excess = max(0, S − 20);  S ← S − excess
           S ← S − ET0 · min(1, S / 10)

pond       W ← min(240, W + excess)
           W ← W − 0.10·ET0 − 0.06 · W · (1 − S/20)

container  C ← min(40, C + liquid) − 0.5·ET0
```

Water ponds only once the soil is full, so a shower on dry ground breeds nothing
while the same shower in a wet week, or a spring thaw, floods low ground. Ponded
water evaporates slowly and seeps away as the soil beneath it dries.

The soil capacity (20), pond evaporation share (0.10), seepage rate (0.06) and the
pond reference depth used below (160) are **[neon-fit]**. They started as guesses of
60, 0.6, 0.10 and 100. The fit wants ground that floods easily and pools that last.
A 150 mm storm on dry ground now leaves standing water for about seven weeks, where
the first guess gave two and a half. A 50 mm storm, which the first guess had soaking
in entirely, leaves water for nearly four. Shaman & Day (2007) describe Florida ditch
habitats drying in about
ten days, so persistence in towns may be shorter than at the wildland sites the fit
used. The evaporation share sits at the lower bound of the search, a sign the store
is standing in for something it does not represent, such as a water table. The melt
factor, the pond capacity and the container constants are **[assume]**.

### 3.2 Recruitment (daily)

```
flood guild      r = 0.003 + min(1.5, max(0, W_today − max W over the previous 2 days) / 160)
Culex            r = 0.15 + 0.85 · min(1, W / 160)
container Aedes  r = 0.50 + 0.50 · C / 40
```

Flood species hatch from newly inundated ground, so recruitment is the rise in water
above its recent high mark. The two-day window is **[neon-fit]** (first guess: ten).
The baselines are habitat that does not depend on recent rain: permanent water for
*Culex*, and containers that people keep wet for *Aedes*. Tran et al. (2013)
likewise let rain at most double container carrying capacity. The small flood
baseline stands for flooding the weather grid cannot resolve. Baselines are
**[assume]**.

### 3.3 Development and emergence

Each day's recruits form a cohort. It advances by `k · MDR(T)` per day, where `MDR`
is the published development-rate curve at that day's mean temperature, and emerges
when the total reaches 1.

```
Brière curve     f(T) = q · T · (T − Tmin) · sqrt(Tmax − T)      zero outside (Tmin, Tmax)
quadratic curve  f(T) = −q · (T − Tmin) · (T − Tmax)             zero outside, capped at 1
```

A fraction `pLA(T̄)` survives to adulthood, where `T̄` is the mean temperature during
development. Flood broods are also multiplied by `min(1, W_min / 12)`, where `W_min`
is the lowest pond level during development: a pool that dries first loses the brood
(**[neon-fit]**; first guess 10).

Resulting development times, in days:

| Guild | 20 °C | 24 °C | 28 °C | 32 °C |
|---|---|---|---|---|
| Flood | 10.0 | 7.7 | 6.6 | 6.4 |
| *Culex* | 9.4 | 7.3 | 6.3 | 6.1 |
| Container *Aedes* | 16.8 | 10.8 | 8.2 | 7.2 |

### 3.4 Adult survival

```
N_today = N_yesterday · exp(−μ(T)) + emerged today
μ(T)    = 0.10 · lifespan(25 °C) / lifespan(T)        per day
```

Laboratory lifespans run to weeks, far longer than adults last outdoors. The lab
curve therefore supplies only the shape of the temperature response, and its level
is pinned to field mortality of 10 % a day at 25 °C (Shaman & Day 2007; Tran et al.
2013 give 0.098). Abundance is reported relative to a reference: the steady state
with all habitat wet at 25 °C for continuous breeders, and the brood from one
full-scale flood for flood species.

### 3.5 Hourly activity

For each guild `g`:

```
activity_g = diel_g(sun) × thermal_g(T) × wind × rain × moon_g
```

**Time of day.** A baseline that blends a day level and a night level across
twilight, plus Gaussian bumps tied to sunset and sunrise:

```
diel(t) = L·day + (1 − L)·night
        + dusk_height · exp(−½ ((hours since sunset − dusk_centre) / dusk_width)²)
        + dawn_height · exp(−½ ((hours since sunrise − dawn_centre) / dawn_width)²)

L = clamp((solar elevation + 6°) / 12°, 0, 1)
```

| Guild | Day | Night | Dusk bump (height, centre, width) | Dawn bump |
|---|---|---|---|---|
| Summer flood | 0.05 | 0.26 | 0.75, 0.56 h after sunset, 0.48 h | none detected |
| Snowmelt | 0.17 | 0.26 | as summer flood | as summer flood |
| Marsh and pond | 0.03 | 0.39 | as *Culex* | as *Culex* |
| *Culex* | 0.02 | 0.39 | 0.83, 0.16 h before sunset, 0.40 h | none detected |
| Container: yellow fever mosquito | 0.06 | 0.05 | 0.95, 0.74 h before sunset, 0.80 h | 0.38, 0.92 h after sunrise, 1.33 h |
| Container: tiger mosquito | 0.34 | 0.26 | 0.66, 2.05 h before sunset, 0.88 h | 0.38, 0.34 h after sunrise, 1.44 h |

All **[diel-fit]**, scaled so each curve peaks at 1. Except for the tiger mosquito,
the night level and the bumps come from hourly catches in Miami-Dade and Brownsville
(5.1). The daytime levels of the first three come from day and night traps across
the country (5.2). No hourly catches exist for snowmelt mosquitoes, so that guild
borrows the summer flood curve and takes only its daytime level from its own traps:
three times higher.

**Two container mosquitoes.** The container guild is two species with different
hours and different maps. Nine in ten of the container mosquitoes in the two-city
traps were yellow fever mosquitoes, and that curve is theirs. The tiger mosquito's
curve is fitted to counts of mosquitoes coming to people in New Jersey, Florida and
Guangzhou (5.19). It never falls below a quarter of its peak.

Both curves peak at 1. At the same abundance, then, the two species are taken to
bite equally at their evening peaks, and the tiger mosquito's day and night come on
top: it sits at 0.34 at midday and 0.27 in the small hours, where the yellow fever
mosquito sits at 0.06 and 0.05. That gives a tiger mosquito 2.3 times the yellow
fever mosquito's bites in a midsummer day. The other choice, the same bites in a
day for both, would cut the tiger mosquito's evening peak to 0.44. Nothing measured
decides between the two. This one leaves the evening, which the scale is anchored
on, where it was. **[assume]**

Which species a place has is read from a table of every county of the contiguous
United States (Monaghan et al. 2019; `mosquitomap/ranges.py`). For each species
the table holds a record (reported there, looked for and not reported, or nothing)
and the chance of presence from an ensemble of published range models. Neither is
enough alone: a record can be one detection in a place the species never settled,
and the ensemble, as its authors say, gives the tiger mosquito a fair chance through
the West, where it has not been found. So a species counts for:

| The county's record | Weight |
|---|---|
| Reported | The ensemble's chance |
| Looked for and not reported | 0 |
| No record | For the tiger mosquito, the chance where it is at least 0.9: the middle of its range, where no one has needed to look. Otherwise 0, and always 0 for the yellow fever mosquito, whose range is patchy even where the climate suits it |

A place takes the county whose centre is nearest. The guild's abundance is
multiplied by the chance that either species is there, and its hourly activity is
the two species' activities mixed in proportion to their weights. Denver, Seattle,
Boise and Minneapolis come out with neither. New York and Indianapolis have the
tiger mosquito alone and Tucson the yellow fever mosquito alone. Miami, Houston and
Atlanta have both. Outside the table (Alaska, Hawaii, Puerto Rico, other countries)
the guild is treated as it was before the table: present, with the yellow fever
mosquito's hours. The rule is tested in 5.19.

Because the curves follow the sun, the peak moves with the season and the latitude.
The summer flood curve peaks near 9:05 PM at Tampa in late June, 6:15 PM in late
December, and 9:40 PM at Minneapolis in late June. The *Culex* and marsh curve peaks
about 40 minutes earlier, the yellow fever mosquito about 80 minutes earlier and the
tiger mosquito about two and a half hours earlier.

**Temperature.** For the yellow fever mosquito: the container guild's biting-rate
Brière curve at the current temperature, divided by its maximum. That is a
laboratory curve and peaks near 34 °C. The tiger mosquito takes instead the response
Yin et al. (2019) measured on people in Guangzhou:

```
thermal = exp(−½ ((T − 26.5 °C) / 5 °C)²)
```

It peaks at 26.5 °C and is down to 0.43 at 33 °C and at 20 °C. The peak is theirs.
The width is read from their Figure 5a. **[field]**

For the four guilds with learned abundance the trap catch already carries that
night's temperature. Applying the full curve again would count temperature twice,
and it pushed cold places far too low: Fairbanks read 2.8 in July while its learned
flood-type catch was among the highest checked. They use the hour relative to the
night instead:

```
thermal = clamp( curve(T this hour) / max(curve(T tonight), 0.05),  0.5,  2 )
T tonight = (today's mean + tomorrow's minimum) / 2
```

`T tonight` is the same number the learned model sees. Hours before 6 AM belong to
the night that began the evening before. The bounds of a half and two are
**[assume]**. The snowmelt guild gets no hourly temperature adjustment: no fitted
curve exists for cold-adapted species and the warm-climate one is wrong for them
(5.20).

**Wind.**

```
wind = 0.5 ^ (u_local / 0.5 m/s),     u_local = u_10m × 0.748 × shelter
```

The halving distance at the mosquito is from Bidlingmayer et al. (1995). The factor
0.748 converts 10 m weather-service wind to 2 m (FAO-56 eq. 47). `shelter` is the
share of that open-terrain wind reaching the mosquitoes. The suburban value, 0.2, is
**[neon-fit]**: it reproduces the measured drop in night catches with forecast wind
(5.5). The first guess was 0.5, which made wind two and a half times too strong. The
other settings (0.15 to 0.25) keep their first-guess ratios to it. In a suburban
yard the factor is 0.83 at 2 mph, 0.63 at 5 mph, 0.40 at 10 mph and 0.25 at 15 mph.
Hoffmann & Miller (2003) attribute the effect mainly to wind diluting the odour
plume mosquitoes follow, which is why a fan works.

**Rain.** `1 / (1 + mm per hour / 4)`. **[assume]**

**Moon.** For the summer flood, marsh and *Culex* guilds, on hours when the sun is more than 6°
below the horizon: `1 + 0.25 × illuminated fraction × sin(moon elevation) × clear-sky
fraction`. **[assume]** for the size.

**No humidity term.** The model first carried a penalty for dry air, on the strength
of Florida field work linking *Culex nigripalpus* flight to humid nights. Trap
catches at 45 sites show no such drop, by night or by day, so it was removed (5.5).

### 3.6 The index

```
bite pressure  B = Σ_g  weight_g × abundance_g(today) × activity_g(this hour)
index          I = clamp(10 + log2(B / 1.07), 0, 10)
```

`abundance_g` comes from the learned model of 3.7 for the flood, snowmelt, marsh and
*Culex* guilds whenever enough weather history is supplied. Otherwise the flood and
*Culex* guilds fall back to the mechanistic chain of 3.1–3.4 and the snowmelt and
marsh guilds are left out. Container *Aedes* always use the mechanistic chain,
scaled by the chance that either species lives at the place (3.5).

The scale is logarithmic because bite pressure spans orders of magnitude and each
factor above multiplies it. It is anchored in the middle: the constant 1.07 is chosen
so that the median June–August daily peak across fifteen US cities, in the `suburban`
setting over 2023–2025, is 5.0. So 5 is a typical summer evening in a US city, 6 is
twice that and 4 is half. The cities are Miami, Tampa, Houston, New Orleans, Atlanta,
Washington, New York, Boston, Chicago, Minneapolis, Kansas City, Denver, Phoenix, Los
Angeles and Seattle. The anchor is recomputed whenever a multiplier changes
(`validation/climatology.py`), so the meaning of a number stays put. The cities are
run as the command line runs them, with the river beside each (5.17) and the
container mosquitoes of each (3.5). The river input left the median at 4.99. Giving
the container guild its two species and its map lowered it to 4.81: the tiger
mosquito is less active on hot evenings than the laboratory curve had it, a place
with both species has two smaller peaks at different hours, and Chicago, at the
edge of the range, no longer counts the guild in full. The constant moved from 1.22
to 1.07 to bring the median back to 5.0 (5.19).

Until this version the anchor was six Florida cities, which made 5 a typical Florida
summer evening and left most of the country in the bottom half of the scale. On the
national scale a Florida summer evening is typically 6 to 7, and on the worst days of
2015–2025 the Florida cities pass 10 and are clamped there (5.7).

**Compared with the same place.** The level of a place is the model's weakest part:
in towns it is off by a median of three doublings (5.12). Its timing at one place is
far better. So alongside the index the model reports where tonight ranks among the
nights of the same place's own record: the share of past nights with fewer biting
mosquitoes about (`compute(..., local=True)`; the "Worse than" column of the
command-line tool). It uses the same learned abundance and setting weights, without
the hourly terms, and needs a year of record before the period asked for. A wrong
level shifts every night at a place alike and leaves this ranking untouched.

`weight_g` is each guild's biting potential at full abundance, relative to a coastal
salt-marsh brood. These are **[assume]** and are the model's main local knob:

| Setting | Summer flood | Snowmelt | Marsh | *Culex* | Container | Shelter |
|---|---|---|---|---|---|---|
| `coastal` | 1.00 | 0.35 | 0.35 | 0.35 | 0.12 | 0.25 |
| `suburban` | 0.35 | 0.35 | 0.35 | 0.35 | 0.12 | 0.20 |
| `urban` | 0.08 | 0.08 | 0.08 | 0.20 | 0.15 | 0.15 |
| `wetland` | 0.70 | 0.70 | 0.60 | 0.60 | 0.08 | 0.20 |

For intuition only: the highest landing rate in the literature we read is 150 per two
minutes, in Collier County, Florida, in 2017 (Lucas et al. 2019). If index 10 were
pinned to that, 8 would be about 19 landings a minute, 6 about 5, a typical summer
evening at 5 about 2, and 2 about one every three minutes. Nothing in the model has
been calibrated against landing counts.

### 3.7 Learned abundance

The mechanistic chain of 3.1–3.4 follows the ups and downs at one place, but it
cannot tell a place with many mosquitoes from a place with few, and it only modestly
beats a naive rain rule (5.3). So for the four guilds that traps catch well,
abundance is predicted by gradient-boosted trees trained on 6,078 site-nights of
trap catches at 46 NEON sites (5.10).

**What it predicts.** The catch a CO2-baited light trap would take that night, in
females per trap-hour, separately for the summer flood, snowmelt, marsh and *Culex* guilds.

**Inputs**, all computed from daily weather:

- Temperature that night and averaged over the previous 3, 7, 14, 30 and 60 days.
- Degree-days above 10 °C since 1 January.
- Rain over the previous 3, 7, 14, 28, 56 and 90 days; wet days in the last 28; days
  since 5 mm and since 25 mm fell.
- Evaporation over 28 days and the rain-minus-evaporation balance.
- Snow on the ground, snowfall over 90 days, days since snow cover.
- Day length and its change over two weeks.
- For the summer flood guild, four outputs of the mechanistic chain (modelled flood
  and *Culex* abundance, ponded water, temperature response). They add skill
  after heavy rain. They do not help the other guilds.
- Three climate normals from the multi-year record: mean temperature, annual
  precipitation, and precipitation divided by evaporation.
- For the summer flood guild, where a record is supplied: the flow of the nearest
  river. Three numbers, the highest flow in the week before the night, in the one
  to three weeks before, and in the three to seven weeks before, each as its rank
  in that river's own record. This is the one input that is not weather at the
  place: a river rises on rain and snowmelt far upstream and covers its bottomland
  whatever fell locally (5.17). Of the guild's two sets of trees (below), only the
  weather-only set reads the river, and it has a twin without the river that is
  used wherever there is no record, so nothing changes there.

**Two-stage Hurdle GBDT and two sets of trees.** Because NEON trap catches are heavily
zero-inflated (51–78 % zeros depending on guild) and site sample sizes vary 12-fold
(44 to 541 nights), each guild is fitted as a two-stage Hurdle gradient-boosted tree
ensemble (`max_iter=250`, `learning_rate=0.04`, `max_leaf_nodes=12`,
`min_samples_leaf=25`, `l2_regularization=3.0`, `max_features=0.8`, site weights
capped at `min(1, 120 / n_site)`):

1. A logistic classifier estimating presence probability $p = P(y > 0 \mid x)$.
2. A conditional log-count regressor estimating $E[\log(y + \epsilon) \mid y > 0, x]$,
   back-transformed with a Duan smearing correction fitted on held-out folds so
   expected arithmetic catch is unbiased: $\hat{y} = p \cdot \text{smear} \cdot \max(0, \exp(\hat{\mu}_+) - \epsilon)$.

Each guild still averages two ensembles—one without climate normals (so nearby places
with similar weather stay consistent) and one with them—and exports to plain JSON
(`mosquitomap/data/abundance_trees.json`, ~2.5 MB) walked in pure Python with zero
runtime dependencies.

**Uncertainty quantification.** Every forecast hour and day summary carries a calibrated
80 % split-conformal prediction interval (`index_lo`–`index_hi`, half-width ±4.06 index
points on active nights; `[0.0, 0.0]` when `pressure == 0`), calibrated via nested
leave-one-domain-out cross-validation across all 20 NEON ecological domains (empirical
LODO coverage 81.7 %).

**From mosquitoes in a trap to bites.** The index estimates bites from the mosquitoes
that are about. Species differ far more in how readily they bite people than they
do in numbers, so before training each species in a trap is weighted by its bites
on people per trapped female, relative to an *Aedes* (`validation/taxonomy.py`,
normalized to official NCBI Taxonomy IDs in `validation/data/ncbi_taxonomy_map.json`
and grounded against curated US blood-meal studies in `validation/data/us_hbi_literature.json`).
The trees therefore predict a catch already counted in bites.

| Species | Weight | Basis |
|---|---|---|
| All flood and snowmelt *Aedes*, *Psorophora* | 1 | The yardstick |
| *Coquillettidia perturbans* (the cattail mosquito) | 0.93 | **[field]** Counted on a person beside a CO2 trap (5.16) |
| *Anopheles*, *Mansonia* | 0.93 | **[assume]** As the cattail mosquito: marsh breeders that feed on mammals |
| *Culex salinarius* | 1.2 | **[field]** Counted on a person beside a CO2 trap (5.16) |
| *Culex pipiens*, *Cx. restuans* (northern house *Culex*) | 0.03 | **[field]**, direction only: 0.5 % and 0 % of blood meals from people; never taken on human bait where abundant |
| Other *Culex*, other *Culiseta* | 0.31 | **[assume]** A third of an *Aedes*, the value the model began with |
| *Culiseta melanura*, *Culex territans*, *Uranotaenia* | 0 to 0.02 | **[field]**, direction only: bird and frog feeders |

The weighted catch is divided by 16.3 females per trap-hour, the same for every
guild, to put it on the 0–1 scale the setting weights expect. That number only sets
the scale and is absorbed by the anchor in 3.6. **[assume]**

**What it needs.** At least two years of daily weather, reaching back to 1 January of
the year being scored. The command-line tool fetches five years. Without that the
index falls back to the mechanistic chain, which can still compare times at one
place but not one place with another.

**What it does not cover.** Container *Aedes* stay mechanistic: light traps barely
catch them, so there is nothing to learn from. The trees are stored as plain JSON
(1.7 MB) and walked in pure Python; the package still has no dependencies.

**More weather inputs were tried and left out.** Soil moisture, humidity, dew point,
wind, sunshine, cloud and soil temperature from the same reanalysis move the
held-out scores by between −0.04 and +0.05, with no group helping all three guilds
(5.10). Weather is close to used up as a source of skill.

## 4. Thermal-response parameters

All **[fit]**. *Aedes aegypti* values are from Mordecai et al. (2017) as tabulated in
Huber et al. (2018), Table 1. The rest are from Shocket et al. (2020), Appendix 1
tables 2, 3 and 7.

| Guild | Trait | Species the data come from | Form | q (or m, z) | Tmin | Tmax |
|---|---|---|---|---|---|---|
| Flood | Biting rate | *Cx. pipiens* | Brière | 1.70e-4 | 9.4 | 39.6 |
| Flood | Development | *Ae. vexans* | Brière | 4.33e-5 | 1.9 | 38.2 |
| Flood | Immature survival | *Ae. vexans* | quadratic | 3.29e-3 | 9.1 | 40.8 |
| Flood | Lifespan | *Ae. taeniorhynchus* | linear | m 2.02, z 85.9 | | |
| *Culex* | Biting rate | *Cx. quinquefasciatus* | Brière | 7.28e-5 | 3.1 | 39.3 |
| *Culex* | Development | *Cx. quinquefasciatus* | Brière | 4.14e-5 | 0.1 | 38.6 |
| *Culex* | Immature survival | *Cx. quinquefasciatus* | quadratic | 4.26e-3 | 8.9 | 37.7 |
| *Culex* | Lifespan | *Cx. quinquefasciatus* | linear | m 3.80, z 136.3 | | |
| Container (*Ae. aegypti*) | Biting rate | *Ae. aegypti* | Brière | 2.02e-4 | 13.35 | 40.08 |
| Container (*Ae. aegypti*) | Development | *Ae. aegypti* | Brière | 7.86e-5 | 11.36 | 39.17 |
| Container (*Ae. aegypti*) | Immature survival | *Ae. aegypti* | quadratic | 5.99e-3 | 13.56 | 38.29 |
| Container (*Ae. aegypti*) | Lifespan | *Ae. aegypti* | quadratic | 1.48e-1 | 9.16 | 37.73 |
| Container (*Ae. albopictus*) | Biting rate | *Ae. albopictus* | Brière | 1.93e-4 | 10.25 | 38.32 |
| Container (*Ae. albopictus*) | Development | *Ae. albopictus* | Brière | 6.38e-5 | 8.60 | 39.66 |
| Container (*Ae. albopictus*) | Immature survival | *Ae. albopictus* | quadratic | 3.61e-3 | 9.04 | 39.33 |
| Container (*Ae. albopictus*) | Lifespan | *Ae. albopictus* | quadratic | 1.43 | 13.41 | 31.51 |

*Aedes albopictus* (`CONTAINER_TIGER`) parameters are verbatim from Mordecai et al.
(2017), S2 Text Table A. Temperate *Ae. albopictus* additionally pass through an
asymmetric civil-twilight (`−6°` solar depression) egg-diapause gate separating spring
vernal hatching (`civil_dl >= 12.3 h`, early March at 40–44° N; Tran et al. 2013) from
autumn maternal diapause induction (`11.2 + 0.055 * |lat| h`, reaching 50 % around
Sep 11–13 and 90 % by late September; Urbanski et al. 2012; Mushegian et al. 2021), with
latitudinal diapause depth ramping from 0 % at ≤25° to 98 % at ≥35° (Lounibos et al.
2003). Peridomestic desert microclimate buffering (`>31 °C`) is restricted to
*Ae. aegypti*, and post-2016 western US establishments are merged by exact county FIPS
code (`mosquitomap/data/container_range_updates.csv`).

The snowmelt guild has no thermal parameters of its own. Where the model needs a
curve for it (as a benchmark in 5.10) it borrows the flood guild's. With learned
abundance, the flood and *Culex* curves are used only for the relative hourly
adjustment of 3.5 and inside the mechanistic inputs to the trees.

Three departures from the published values:

- **Substituted species.** No fitted biting-rate curve exists for *Ae.
  taeniorhynchus*. Shocket et al. substitute *Cx. pipiens* in their own models and we
  follow them. *Ae. vexans* stands in for all flood species' immature traits.
- **Development speed.** The lab curves give 9–10 days for the two pool-breeding
  guilds at 28–30 °C. Shaman & Day (2007) report about 6 days from egg to adult for
  *Cx. nigripalpus* in Florida, and mosquito-control sources give 5–7 days for
  salt-marsh broods. Both pool guilds therefore use `k = 1.5`. Container *Aedes* use
  the lab curve unchanged. **[assume]**
- **Cold plateau.** Shocket et al. hold linear lifespans constant below the coldest
  temperature in their data. Their tables do not give that temperature. We use
  16 °C. **[assume]**

## 5. Validation

### 5.1 Time of day: fitted and cross-validated

**Data.** Wilke et al. (2023), S1 and S2 Tables. BG-Sentinel 2 traps baited with lure
and CO2 were emptied every hour for 96 hours, once a month from May to November
2019, at four sites in Miami-Dade County and four in Brownsville, Texas: 25,450
female mosquitoes. The tables are transcribed in
`validation/data/wilke2023_hourly_counts.csv`; the totals match the paper.

**Method.** For each guild, the predicted share of the catch in each clock hour is
the model's full hourly activity (section 3.5), driven by that city's 2019 ERA5
weather. The diel parameters were fitted by maximum multinomial likelihood on one
city and scored on the other. The packaged curves are a joint fit to both, with the
daytime level then replaced by the national fit of 5.2.

**Result.** `r` is the correlation between predicted and observed hourly shares.
Overlap is the fraction of the catch the prediction puts in the right hour, where 1
is perfect.

| Guild | Fitted on → tested on | Mosquitoes in test | r | Overlap | Overlap with no daily pattern |
|---|---|---|---|---|---|
| Summer flood | Miami-Dade → Brownsville | 2,092 | 0.95 | 0.82 | 0.56 |
| Summer flood | Brownsville → Miami-Dade | 3,256 | 0.94 | 0.84 | 0.69 |
| Standing-water | Miami-Dade → Brownsville | 4,957 | 0.81 | 0.81 | 0.56 |
| Standing-water | Brownsville → Miami-Dade | 575 | 0.89 | 0.85 | 0.56 |
| Container | Miami-Dade → Brownsville | 7,448 | 0.93 | 0.86 | 0.63 |
| Container | Brownsville → Miami-Dade | 4,445 | 0.88 | 0.84 | 0.58 |

The held-out prediction got the evening peak hour right for the flood guild in both
directions and for container *Aedes* in one, missing by an hour in the other. For
the standing-water guild the observed counts form a plateau through the night, so
the single busiest hour is poorly defined.

The fit is conditional on the other hourly terms, so the curves have been refitted
each time one changed. Scores were 0.70–0.90 before the wind and dry-air terms were
corrected (5.5) and 0.87–0.94 after. Making the temperature term relative to the
night (3.5) moved five of the six by 0.02 or less and lowered one standing-water
score from 0.87 to 0.81.

**Caveats.**

- **The standing-water peak time is not pinned down.** The paper does not give the
  sampling dates within each month, so every day from May 1 to November 30 was
  weighted equally. Weighting days by the model's own abundance instead moves the
  standing-water peak from 0.16 h before sunset to 0.03 h after. The previous form of
  the temperature term put it 0.55 h before. Treat it as uncertain by about half an
  hour. The other two curves move by less than ten minutes under either change.
- A baited trap is not a person, and BG-Sentinel traps favour *Aedes aegypti*.
- No dawn peak appeared for flood mosquitoes or *Culex* in either city, though many
  descriptions of these species mention one. The model follows the data.
- **Both cities are near 26° N.** The daytime level has since been fitted across the
  country (5.2). The timing and shape of the dusk peak have not been tested anywhere
  else, and there are no hourly catches at all for snowmelt mosquitoes.

Reproduce with `python validation/fetch_weather.py` then
`python validation/fit_diel.py`.

### 5.2 Day versus night at 39 sites

**Data.** NEON runs CO2-baited light traps at 47 sites from Puerto Rico (18° N) to
northern Alaska (71° N). Each visit sets a "night" trap, typically from late
afternoon to after sunrise, then a "day" trap for the rest of the day. The table
used here (`validation/data/neon_site_bouts.csv`) condenses 98,840 trap samples from
2014–2024, females only, zero catches included. A site counts for a guild if it has
at least 15 back-to-back pairs and enough catch of that guild for a share to mean
something; 39 sites count for at least one guild.

**Method.** For each pair, the share of the pair's catch taken by the day trap is
compared with the share the model expects: the diel curve times the hourly
temperature adjustment, integrated over the hours each trap actually ran. One number
per guild is fitted, the daytime level of its curve. Everything else comes from 5.1.

| | Sites | Observed day share | Model | Model with no diel curve |
|---|---|---|---|---|
| Summer flood, all | 29 | 0.14 | 0.14 | 0.47 |
| south of 32° N | 7 | 0.12 | 0.12 | 0.42 |
| 32–40° N | 12 | 0.11 | 0.13 | 0.46 |
| 40–50° N | 10 | 0.19 | 0.17 | 0.53 |
| Snowmelt, all | 16 | 0.27 | 0.31 | 0.41 |
| 32–40° N | 2 | 0.22 | 0.27 | 0.40 |
| 40–50° N | 9 | 0.33 | 0.32 | 0.45 |
| north of 50° N | 5 | 0.19 | 0.30 | 0.35 |
| Marsh and pond, all | 19 | 0.07 | 0.08 | 0.45 |
| south of 32° N | 5 | 0.06 | 0.05 | 0.40 |
| 32–40° N | 5 | 0.06 | 0.06 | 0.41 |
| 40–50° N | 6 | 0.09 | 0.10 | 0.54 |
| north of 50° N | 3 | 0.09 | 0.13 | 0.44 |
| *Culex*, all | 23 | 0.05 | 0.04 | 0.44 |
| south of 32° N | 7 | 0.05 | 0.03 | 0.39 |
| 32–40° N | 10 | 0.07 | 0.04 | 0.44 |
| 40–50° N | 6 | 0.01 | 0.06 | 0.50 |

The "all" rows nearly match by construction, since the daytime level was fitted to
them. The latitude rows show whether one number per guild works everywhere.

- **Fitted daytime levels:** 0.05 for summer flood mosquitoes (the two-city fit gave
  0.04), 0.03 for marsh mosquitoes, 0.02 for *Culex* (the two-city fit gave 0) and
  0.17 for snowmelt mosquitoes.
- **Snowmelt mosquitoes are day-active.** Day traps take 27 % of their catch, against
  14 % for summer flood mosquitoes, 7 % for marsh mosquitoes and 5 % for *Culex*.
- **Summer flood, marsh and *Culex* mosquitoes are consistent in every band that has
  them.** Mean error in a site's day share is 0.13, 0.05 and 0.06, against 0.33 to
  0.39 with no diel curve. Curves fitted at 26° N, with one number refitted, hold
  from Puerto Rico to 50° N, and for marsh mosquitoes to interior Alaska.
- **The far north is wrong for snowmelt mosquitoes.** North of 50° N the model puts
  30 % of their biting in the day trap; the traps took 19 %. Under the midnight sun
  the "night" trap also runs in daylight, and the curve cannot tell a low sun from a
  high one: it treats any sun more than 6° up as full day.
- **Site-to-site differences are mostly not explained.** For snowmelt mosquitoes the
  curve does no better than no curve at the level of a single site (mean error 0.15
  for both). Across sites the rank correlation between observed and modelled day
  share is 0.52 for marsh mosquitoes, 0.31 for snowmelt, 0.15 for summer flood and
  −0.07 for *Culex*. The model has the average right. It mostly does not know why
  one site's mosquitoes fly more by day than another's; shade is the likely reason
  and the model cannot see it.

This tests the split between broad daylight and the rest. NEON's night traps hold
both twilight peaks, so it says nothing about the timing of the dusk peak. Wind is
left out. Reproduce with `python validation/neon_diel.py`.

### 5.3 The mechanistic chain at 47 sites

This section tests the hand-built chain of 3.1–3.4. It is no longer the main source
of abundance, but it is the fallback, it feeds the learned model, and its failures
are why the learned model exists. Its flood guild here still includes the snowmelt
species, and its standing-water guild is *Culex* together with the marsh genera.

**Method.** For each site and guild, the night catch per trap-hour on each collection
date is rank-correlated with the modelled abundance times the guild's temperature
response that night. Two comparisons show what the rain chain adds: the temperature
response alone, and modelled abundance after removing what night temperature
explains of both ("abundance given temperature"). "Warm season" keeps only nights
when the temperature response exceeds a quarter of its maximum, to ask whether the
model knows more than the calendar.

Median rank correlation with night catch, packaged model, all sites:

| | Sites | Model | Temperature alone | Abundance given temperature | Sites where that is positive | Model, warm season | Temperature alone, warm season |
|---|---|---|---|---|---|---|---|
| Flood guild, all | 41 | 0.65 | 0.58 | 0.38 | 86 % | 0.40 | −0.02 |
| south of 32° N | 7 | 0.57 | 0.35 | 0.46 | 100 % | 0.44 | 0.20 |
| 32–40° N | 15 | 0.70 | 0.60 | 0.51 | 100 % | 0.40 | −0.06 |
| 40–50° N | 15 | 0.66 | 0.57 | 0.21 | 73 % | 0.30 | −0.01 |
| north of 50° N | 4 | 0.68 | 0.63 | 0.05 | 60 % | | |
| Standing-water guild, all | 45 | 0.58 | 0.61 | 0.21 | 73 % | 0.28 | 0.23 |
| south of 32° N | 8 | 0.31 | 0.33 | 0.26 | 75 % | 0.28 | 0.13 |
| 32–40° N | 17 | 0.62 | 0.66 | 0.20 | 88 % | 0.17 | 0.19 |
| 40–50° N | 16 | 0.68 | 0.64 | 0.29 | 75 % | 0.39 | 0.29 |
| north of 50° N | 4 | 0.14 | 0.32 | −0.48 | 0 % | 0.06 | −0.14 |

Half of these sites were used to fit six constants (5.4), so the clean numbers are
the held-out ones there. What the table shows:

- **Most of the headline correlation is the season.** Temperature alone scores
  nearly as well as the full model over the year.
- **The rain chain adds real skill for flood mosquitoes** in the southern and central
  US: within the warm season the model scores 0.40 where temperature scores zero.
- **It adds little for the standing-water guild.** Their numbers follow temperature
  far more than recent rain.
- **It fails in the mountains and the far north.** The sites where modelled flood
  abundance runs against the catch are alpine and boreal: Niwot Ridge, Rocky
  Mountain, Yellowstone, Healy. Their mosquitoes are snowmelt species the model does
  not represent.
- **It only modestly beats a naive rule.** Rain over the previous four weeks, given
  temperature, scores 0.26 and 0.14 against the model's 0.38 and 0.21.
- **Timing is about right.** Shifting modelled flood-guild abundance a week earlier
  changes its score by 0.02; a week later lowers it by 0.08.
- **Florida.** At the two Florida sites, Ordway-Swisher and Disney Wilderness, the
  flood guild scores 0.65 and 0.67, with abundance given temperature at 0.51 and 0.46.

**Between places the mechanistic chain has no skill.** Everything above is about ups and downs at
one site. Across sites, the mean night catch runs from 0.013 females per trap-hour
(a Hawaiian forest) to 129 (a Wisconsin wetland forest), a ten-thousand-fold range.
The rank correlation between a site's mean catch and its mean modelled value is
+0.10 (−0.02 for the flood guild, +0.42 for the standing-water guild). The model
knows when a place is at its worst. It does not know which places are bad. The
places with the most mosquitoes are northern wetlands, a Florida wetland prairie,
Alaskan tundra and a Gulf-coast swamp; the fewest are in mountain and Pacific-coast
forests. The learned model of 3.7 was built to fix this (5.10). Reproduce with
`python validation/neon_between_sites.py`.

Limits of this test: NEON sites are wildland, not towns. Light traps barely catch
container *Aedes* (0.007 per trap-hour against 6 to 8 for the other guilds), so that
guild is untested. A rank correlation says the ups and downs line up. It says
nothing about the absolute level. Reproduce with `python validation/neon_transfer.py`.

### 5.4 Calibrating the water-balance constants

Twelve constants set by judgement were fitted to night catches on 24 sites and
scored on the other 23, with sites alternated by latitude so both halves span the
country (`validation/neon_calibrate.py`).

Median rank correlation on the 23 held-out sites:

| | Flood: model | Flood: warm season | Standing-water: model | Standing-water: warm season |
|---|---|---|---|---|
| Initial guesses | 0.60 | 0.24 | 0.55 | 0.24 |
| All twelve fitted | 0.63 | 0.47 | 0.53 | 0.25 |
| Adopted: six water-balance constants | 0.64 | 0.44 | 0.55 | 0.28 |
| Temperature alone | 0.57 | 0.14 | 0.53 | 0.23 |

- Flood-guild skill within the warm season nearly doubled at sites the fit never saw.
- The standing-water guild did not improve, and its fitted values ran to extremes
  (four-fifths of habitat permanent, development in two days). Those were discarded.
- The package ships the six water-balance constants from the fit (3.1–3.3) and
  leaves the snowmelt factor, baselines, development multipliers and mortality at
  their initial values. Restoring those cost little on held-out sites.

The adopted values come from one split, not a refit on all sites or a repeated
cross-validation, and one of them sits on the edge of its search range.

### 5.5 Wind, dry air and rain against on-site sensors

**Data.** Each NEON site has a tower a few hundred metres from its traps, with a wind
sensor 0.1–0.6 m above the ground (median 0.25 m), a humidity and temperature
sensor, and rain gauges. For 3,926 site-nights and 3,281 site-days at 45 sites,
conditions were averaged over the hours the traps were open
(`validation/fetch_neon_sensors.py`, which needs a free NEON API token).

**Method.** Catch is expressed as doublings above or below what the model's abundance
and temperature terms predict for that site, then regressed on wind, dryness of the
air (vapour-pressure deficit) and rain, pooled over sites. Intervals come from
resampling whole sites.

Doublings of catch per unit, with 95 % intervals:

| | Flood, night | Standing-water, night | Flood, day | Standing-water, day | First guess in the model |
|---|---|---|---|---|---|
| Forecast (10 m) wind, per m/s | −0.30 (−0.36 to −0.24) | −0.30 (−0.37 to −0.23) | −0.15 (−0.21 to −0.10) | −0.16 (−0.22 to −0.10) | −0.75 |
| Wind near the ground, per m/s | −0.68 (−0.95 to −0.50) | −0.79 (−1.07 to −0.64) | −0.24 (−0.42 to −0.13) | −0.29 (−0.50 to −0.15) | −2.0 |
| Dry air, per kPa | −0.15 (−0.43 to +0.19) | +0.36 (+0.13 to +0.76) | −0.03 (−0.16 to +0.13) | +0.10 (0.00 to +0.24) | −0.83 |
| More than 1 mm of rain while the trap was open | −0.10 (−0.41 to +0.17) | +0.09 (−0.16 to +0.33) | +0.37 (+0.06 to +0.69) | +0.17 (−0.09 to +0.49) | |

- **Wind: right direction, wrong size.** Catch was lower in more wind at 72–82 % of
  sites, in both guilds, night and day. But the first guess made forecast wind two
  and a half times too strong at night and five times too strong by day. The
  suburban `shelter` was reset from 0.5 to 0.2, which gives −0.30 per m/s.
- **Dry air: no penalty.** The first guess had biting fall to 30 % in very dry air.
  All four intervals exclude that slope, and for the standing-water guild the sign is
  the other way. The term was removed.
- **Rain: no suppression at this resolution.** A wet night or day did not lower the
  catch. The model's rain term acts within the hour, which trap totals cannot see,
  so it stays as an assumption.
- **These sites are sheltered.** The near-ground sensor reads 14 % of the 10 m
  reanalysis wind at the median site, and from 5 % to 87 % across sites.

How much do the weather terms add? Not much, as a rank correlation: with the adopted
wind term the median score moves from 0.679 to 0.682 (flood, night), 0.604 to 0.608
(standing-water, night), 0.582 to 0.586 (flood, day) and 0.327 to 0.349
(standing-water, day). The first-guess wind strength lowered the flood day score to
0.560. Which nights are bad is set mostly by how many mosquitoes there are.

Limits: a baited light trap is not a person. NEON sites are wildland and mostly more
sheltered than a yard. The sensor sits below body height. Moonlight cannot be tested
this way, because a bright moon lowers light-trap catches by competing with the
lamp. Reproduce with `python validation/neon_weather_effects.py`.

### 5.6 Would better rain data help?

The known miss in 5.9 suggested that coarse rainfall was holding the model back. Each
NEON site's own gauge lets that be tested. The packaged model was run twice per site,
once with reanalysis rain and once with the gauge's daily totals substituted wherever
the gauge had a complete, snow-free day, and both were scored on the same trap
nights (`validation/neon_rain_input.py`).

The two inputs differ a good deal. Across 42 sites the daily rank correlation
between them is 0.63. Gauges record 9.9 days a year of 25 mm or more against 6.6 in
the reanalysis, 2.5 days of 50 mm or more against 0.8, and a wettest day of 106 mm
against 70 mm.

Median rank correlation with night catch:

| | Sites | Reanalysis rain | Gauge rain | Sites where the gauge is better |
|---|---|---|---|---|
| Flood: model | 38 | 0.65 | 0.64 | 47 % |
| Flood: abundance given temperature | 38 | 0.45 | 0.42 | 47 % |
| Flood: warm season | 26 | 0.40 | 0.37 | 46 % |
| Standing-water: model | 42 | 0.60 | 0.62 | 57 % |
| Standing-water: abundance given temperature | 42 | 0.26 | 0.26 | 57 % |

The gauge does not help. Two reasons it might not: the water-balance constants were
fitted with reanalysis rain, which favours it; and a single gauge may represent the
area mosquitoes come from less well than a grid-cell average does. Either way, this
is no evidence that paying for hyperlocal rainfall would improve the index.

### 5.7 Behaviour across the country

`validation/climatology.py` runs the index hourly for fifteen cities in every US
climate region, 2023–2025, in the `suburban` setting. This checks that the output
behaves sensibly, and it is where the scale's anchor is computed (3.6). It is not a
comparison with mosquito counts.

Mean daily peak index by month:

| City | January | April | July | October | Days peaking at High or above |
|---|---|---|---|---|---|
| Miami | 5.5 | 6.1 | 7.1 | 7.4 | 68 % |
| Houston | 2.4 | 6.0 | 6.5 | 6.0 | 46 % |
| Minneapolis | 0.0 | 0.0 | 6.3 | 0.2 | 12 % |
| New Orleans | 3.0 | 6.7 | 6.3 | 6.9 | 51 % |
| Tampa | 3.8 | 5.4 | 6.0 | 6.2 | 34 % |
| Washington | 0.0 | 0.4 | 5.4 | 1.8 | 1 % |
| Atlanta | 0.0 | 2.2 | 5.3 | 3.5 | 3 % |
| New York | 0.0 | 0.0 | 5.3 | 1.4 | 0 % |
| Boston | 0.0 | 0.0 | 5.2 | 0.6 | 1 % |
| Kansas City | 0.0 | 0.0 | 5.1 | 2.2 | 0 % |
| Chicago | 0.0 | 0.0 | 4.3 | 0.7 | under 1 % |
| Los Angeles | 0.2 | 1.0 | 4.0 | 3.6 | 0 % |
| Denver | 0.0 | 0.0 | 1.8 | 0.1 | 0 % |
| Seattle | 0.0 | 0.4 | 1.5 | 0.0 | 0 % |
| Phoenix | 0.6 | 3.3 | 0.3 | 3.6 | 1 % |

- **Order.** Gulf Coast and Florida highest, the Upper Midwest next, the East and
  the Plains in the middle, the dry West and the Pacific coast lowest. That is the
  order most people would give.
- **Season.** Northern cities read zero from November to April and 4 to 6 in July.
  The Gulf Coast never quite stops.
- **Daily rhythm.** New Orleans in summer averages 5.3 in the small hours, 3.1 in the
  early afternoon and 6.1 at its evening peak. Minneapolis averages 3.8, 1.7
  and 5.2. Washington, a tiger mosquito city, averages 3.2, 3.4 and 5.0: its
  afternoon and its small hours are no longer empty (5.19).
- **Spread.** The highest day is 9.9 (New Orleans, 2024-09-16). Days peaking at Severe are
  8 % of the year in Miami, 6 % in Houston and New Orleans and 2 % in Tampa.

**What the two container species changed.** Before them the July column read 4.7
for Denver and 3.5 for Seattle, on the strength of a mosquito that neither city
has. They now read 1.8 and 1.5. Evening peaks elsewhere moved by 0.4 at most. In the
tiger mosquito cities the early afternoon rose from about 1 to about 3 (Washington
1.5 to 3.4, New York 0.9 to 3.2, Atlanta 1.5 to 3.1, Kansas City 1.3 to 3.1) and
the small hours by a little less. On the Gulf Coast, where both species live, the
afternoon rose by 0.7 to 1.0.

Two things in it are wrong in known ways:

- **Phoenix.** 0.3 in July, with peaks of 3.3 and 3.6 in April and October. Phoenix has
  mosquitoes in summer. They breed in irrigated yards, storm drains and canals,
  which no rain-driven input can see.
- **Container *Aedes* lead the index** on 64 % of days in Los Angeles and 60 % in Phoenix.
  The county table says both cities have them, which is right, but it is still the
  least tested guild, and the table credits both cities with a good share of tiger
  mosquito where the yellow fever mosquito is what they have (5.19).

**Which mosquitoes lead.** Since marsh mosquitoes were given their measured biting
rate (5.16) they lead the index on most days along the Gulf Coast: 66 % of days in
New Orleans and 57 % in Houston. That agrees with what the Orlando-area traps catch
(5.12). In Miami they lead on 43 % of days and container *Aedes* on 35 %, and in
Tampa container *Aedes* lead on 52 %: the tiger mosquito's long day gives the guild
more hours than it had. In northern cities the mix of guilds is less certain,
because the level of each is (5.12).

**Florida over eleven years.** The six Florida cities, 2015–2025
(`climatology.py --florida`), stress the top of the scale.

| City | January | April | July | October | Days peaking at Severe |
|---|---|---|---|---|---|
| Miami | 4.9 | 5.8 | 7.0 | 7.4 | 10 % |
| Tampa | 4.0 | 5.9 | 6.8 | 6.6 | 10 % |
| Orlando | 5.0 | 6.8 | 8.1 | 8.1 | 30 % |
| Jacksonville | 3.0 | 5.8 | 6.2 | 6.1 | 3 % |
| Naples | 3.9 | 5.2 | 6.5 | 6.4 | 5 % |
| Tallahassee | 1.1 | 6.0 | 6.3 | 5.6 | 1 % |

- **A Florida summer evening is typically 6.6** on the national scale: about three
  times a typical US city.
- **The scale runs out.** One hour in a thousand is above 9.2 (`suburban`) or 9.9
  (`coastal`), and the worst days would read 10.9 and 12.0 if the scale did not stop
  at 10.
- **Orlando reads 1.3 above Tampa in July.** The Orlando-area traps say the opposite
  kind of thing: there the model's level is 3 to 4 doublings too high (5.12). This
  is the model's error in the level of a place, not a finding about Orlando.

### 5.8 Known flood events

Several of the highest-scoring days follow well-known floods by one to two weeks. In
the eleven-year Florida run (`suburban`; the `coastal` setting reads 10 on the Miami
and Naples days):

- **Miami, 14 June 2022** (10, the highest in the run): ten days after the 3–4 June
  flood from the system that became Tropical Storm Alex.
- **Miami, 15–19 June 2018** (10): after a very wet late May that included
  Subtropical Storm Alberto.
- **Naples, 17–20 September 2017** (9.6–9.8) and **Jacksonville, 19 September 2017**
  (9.2): seven to ten days after Hurricane Irma.

And in the three-year national run:

- **Tampa, 15 October 2024** (9.2): six days after Hurricane Milton.

These are consistent with the well-known surge of mosquitoes after tropical rain, but
they are anecdotes chosen after the fact, not a test. Storm dates are from general
knowledge, not from a source checked for this project, and other high-scoring days
were not matched to events. New Orleans' highest day, 16 September 2024, came five
days after Hurricane Francine, but the city already read almost as high the week
before.

### 5.9 A known miss

At Brownsville in May–November 2019 the traps of 5.1 caught 2,092 flood-guild
mosquitoes. The reanalysis rainfall for that grid cell peaked at 26 mm in a day.
With the first-guess constants the model's ground never ponded and it predicted no
flood broods at all. With the fitted constants it ponds on 75 days but never deeper
than 14 mm, and modelled flood abundance barely rises above its baseline. The area is
irrigated, and its floods that year came from local downpours. The test in 5.6 says
better rain data does not help in general; here the model simply cannot see water
that did not come from rain on that spot.

### 5.10 How good could it be, and the learned abundance model

**The ceiling.** Each site-night is the mean of about ten traps. Splitting the traps
at random into halves and comparing the half-means across nights shows how
repeatable a site-night is: the best any model could score is about 0.98 for summer
flood mosquitoes, 0.95 for snowmelt mosquitoes, 0.90 for marsh mosquitoes and 0.94
for *Culex*. Noise in the traps is not what limits the model.

**The benchmark.** Gradient-boosted trees were given plain weather summaries and
trained on four fifths of the sites, then scored on the fifth they had not seen,
rotating so every site was scored while held out. They beat the mechanistic chain
clearly, so they replaced it for these guilds (3.7).

Scores on held-out sites, 6,078 site-nights at 46 sites. "Chain" is the mechanistic
model; for snowmelt and marsh mosquitoes that is the flood or *Culex* chain, the
nearest thing it has.

| | Summer flood: chain | learned | Snowmelt: chain | learned | Marsh: chain | learned | *Culex*: chain | learned |
|---|---|---|---|---|---|---|---|---|
| Within a site, all nights | 0.65 | 0.65 | 0.48 | 0.70 | 0.39 | 0.44 | 0.55 | 0.66 |
| Within a site, warm season | 0.40 | 0.43 | 0.29 | 0.63 | 0.13 | 0.28 | 0.27 | 0.43 |
| Ranking sites against each other | 0.58 | 0.78 | −0.39 | 0.80 | 0.37 | 0.71 | 0.62 | 0.84 |
| Within a site, south of 32° N | 0.56 | 0.61 | 0.04 | 0.24 | 0.23 | 0.31 | 0.37 | 0.59 |
| 32–40° N | 0.65 | 0.68 | 0.37 | 0.52 | 0.49 | 0.49 | 0.58 | 0.67 |
| 40–50° N | 0.71 | 0.74 | 0.54 | 0.78 | 0.48 | 0.62 | 0.62 | 0.66 |
| north of 50° N | 0.37 | 0.57 | 0.68 | 0.86 | 0.14 | 0.80 | none caught | |

Marsh mosquitoes and *Culex* are scored in bites, as they are trained (3.7).

- **Where.** The learned model ranks places it has never seen at 0.78, 0.80, 0.71 and
  0.84. A held-out site's typical level is off by 1.1, 0.4, 0.8 and 0.6 doublings at
  the median site, and by 1.7 to 2.9 at one site in ten. On the index that is about
  one point, and occasionally three. Trap networks in towns show a larger error
  than that (5.12).
- **When, over the year.** 0.65, 0.70, 0.44 and 0.66 against ceilings of 0.90 to
  0.98: three quarters of what is possible for snowmelt mosquitoes, two thirds for
  summer flood mosquitoes and *Culex*, half for marsh mosquitoes.
- **When, within the warm season.** 0.43, 0.63, 0.28 and 0.43. Telling a bad summer
  night from an ordinary one is the weakest part of the model, and weakest of all for
  marsh mosquitoes.
- **Summer flood mosquitoes: the gain is in place, not timing.** The learned model
  times them no better than the hand-built chain over the year (0.65 both) and only
  slightly better in the warm season. What it adds is the level: which places have
  them, and how many.
- **Every region.** Timing is positive in every latitude band for every guild. The
  weak cells are snowmelt and marsh mosquitoes south of 32° N.
- **What splitting guilds did.** Twice a lumped guild turned out to be two things.
  One flood guild scored 0.75 over the year; split, snowmelt mosquitoes keep the
  high scores and summer flood mosquitoes show what they really are, 0.65. One
  standing-water guild scored 0.71 over the year and 0.71 between sites; split,
  *Culex* rank places at 0.84 and marsh mosquitoes turn out to be the weak part.
- **What counting in bites did.** Scores moved by 0.04 or less either way: *Culex*
  timing 0.70 to 0.66, *Culex* ranking 0.83 to 0.84, marsh ranking 0.67 to 0.71. It
  changes what is being predicted, not how well.

Choices made on held-out scores (within a site, warm season, between sites):

| Trees given | Summer flood | Snowmelt | Marsh | *Culex* |
|---|---|---|---|---|
| Weather only | 0.62, 0.31, 0.76 | 0.61, 0.53, 0.76 | 0.42, 0.23, 0.67 | 0.63, 0.37, 0.82 |
| Weather and climate normals | 0.67, 0.48, 0.74 | 0.68, 0.62, 0.79 | 0.50, 0.26, 0.65 | 0.67, 0.49, 0.83 |
| Average of the two (packaged) | 0.65, 0.43, 0.78 | 0.70, 0.63, 0.80 | 0.44, 0.28, 0.71 | 0.66, 0.43, 0.84 |

Adding latitude, elevation, warmest-month temperature and snowfall as site features
did not raise these scores and produced implausible jumps between neighbouring
cities, so they were left out. A simple linear model of a site's level on its climate
normals ranked held-out sites at only 0.20–0.48.

**Would more weather inputs help?** Ten more daily variables from the same
reanalysis were added to the packaged inputs, one group at a time, each as its mean
over the trap evening and the 7 and 28 days before (`validation/neon_extra_inputs.py`).
This was run while marsh mosquitoes and *Culex* were still one standing-water guild.

| Inputs added | Summer flood | Snowmelt | Standing-water |
|---|---|---|---|
| None (packaged) | 0.65, 0.43, 0.78 | 0.70, 0.63, 0.80 | 0.71, 0.38, 0.71 |
| Humidity, dew point, vapour-pressure deficit | 0.64, 0.47, 0.79 | 0.68, 0.61, 0.80 | 0.71, 0.39, 0.70 |
| Wind | 0.66, 0.44, 0.79 | 0.71, 0.63, 0.82 | 0.72, 0.40, 0.72 |
| Sunshine and cloud | 0.64, 0.41, 0.79 | 0.70, 0.62, 0.80 | 0.73, 0.41, 0.71 |
| Soil moisture at three depths | 0.65, 0.39, 0.81 | 0.69, 0.62, 0.79 | 0.70, 0.42, 0.69 |
| Soil temperature | 0.66, 0.45, 0.78 | 0.69, 0.61, 0.80 | 0.72, 0.40, 0.72 |
| Humidity, wind and sunshine | 0.64, 0.45, 0.77 | 0.68, 0.61, 0.85 | 0.70, 0.40, 0.73 |
| All of them | 0.66, 0.44, 0.81 | 0.71, 0.61, 0.81 | 0.72, 0.41, 0.71 |

Nothing moves by more than 0.05, no group helps every guild, and differences of this
size are within what 46 sites can resolve. Soil moisture, the input most expected to
help, adds nothing consistent: the rain and evaporation windows already carry it.
None were adopted. The remaining error is not in the weather. It is in what weather
cannot see (wetlands, open water, irrigation, pavement) and in having only 46 places
to learn from.

**Alaska rests on five sites.** Held out one at a time, the interior sites are placed
within a doubling or two in July, but the June peak near Fairbanks is predicted at 8
per trap-hour against 67 caught, and the Arctic tundra site at 2 against 90 in July:
nothing else in the data resembles tundra. The packaged model has seen all five.

Limits: 46 sites is very few to learn "where" from, and they are wildland. The level
of a place carries the error above, so two places within a point of each other are
not distinguishable. Southeastern lowland sites with near-identical climates differ
a hundredfold in catch (a wetland prairie against upland pine), which no weather or
climate input can see: that needs land cover. Reproduce with
`python validation/neon_benchmark.py` and `python validation/train_abundance.py`.

### 5.11 A first test in a town: Chicago

**Data.** The Chicago Department of Public Health has run about 80 gravid traps
across the city every summer since 2007 and publishes the weekly count of female
*Culex* from each: 471,000 mosquitoes over 20 seasons, nearly all *Cx. pipiens* and
*Cx. restuans*. The model has never seen a town, a gravid trap or this city.

**Method.** The packaged model is run on the city's weather, and its weekly mean for
the *Culex* guild (at first, the lumped standing-water guild) is compared with the
weekly catch per trap
(`validation/chicago_town_test.py`). Three rank correlations:

- within a season: does it follow the ups and downs of one summer;
- between years: does it know which summers were bad (means over mid-June to late
  September, 20 years);
- beyond the calendar: once the normal for that week of the year is removed from
  both sides, does it know which weeks ran high or low.

| | Within a season | Between years | Beyond the calendar |
|---|---|---|---|
| The lumped standing-water guild (as first tested) | 0.44 | −0.06 | 0.05 |
| The *Culex* guild, split off | 0.57 | −0.07 | 0.00 |
| The *Culex* guild counted in bites (packaged now) | 0.65 | −0.13 | −0.03 |
| Hand-built chain | 0.38 | −0.29 | 0.03 |
| Temperature alone | 0.62 | 0.15 | 0.17 |
| The calendar alone | 0.69 | | |

"The calendar alone" scores each week by the other years' average for that week.

**The model does not pass this test.** After two changes it follows a Chicago summer
nearly as well as a calendar does (0.65 against 0.69), and it still has no idea
which summers, or which weeks, were worse than normal.

**Why the first version failed badly.** Half of all the "standing-water" mosquitoes
in the NEON traps are one species, *Coquillettidia perturbans*, which breeds in
cattail marshes and has one generation a year, on the wing in early summer. *Culex*
are 61 % of that catch south of 32° N and 82 % at 32–40° N, but 4 % at 40–50° N and
none in Alaska. So in the northern half of the country the lumped model was a model
of marsh mosquitoes. It peaked in the last week of June and was down four fifths by
late July, when the city's *Culex* are at their highest.

**What was changed.** The guild was split in two (`validation/neon_culex_split.py`).
A *Culex*-only model has a season of the right shape, peaking in week 29 against
the traps' week 31 and the lumped model's week 27, and it scores better on wildland
sites too (5.10).

**What was tried and not adopted: learning from Chicago itself.** Chicago's weekly
counts were added to the *Culex* training data as a town, with a flag to mark it,
and scored on years held out (`validation/town_culex.py`).

| *Culex* model trained on | Within a season | Between years | Beyond the calendar |
|---|---|---|---|
| Wildland sites only (packaged) | 0.57 | −0.07 | 0.00 |
| Wildland sites and Chicago, years held out | 0.70 | −0.54 | −0.07 |
| Chicago only, years held out | 0.64 | −0.43 | 0.00 |
| The calendar alone | 0.69 | | |

Training on the city brings the within-season score level with the calendar and no
further: there is no skill between years or beyond the calendar. (A negative
between-years score is what leaving years out produces when a model has learned
only the average: the average of the other years runs opposite to the year left
out.) Ranking of held-out wildland sites fell from 0.83 to 0.79. And a town effect
learned in one city cannot be tested in any other, so it stays out of the package.
The same data did give one useful number: Chicago's CO2 light traps caught 2.5 times
the *Culex* of its gravid traps in the 27 weeks when both ran.

**Whether it matters for bites.** *Cx. pipiens* and *Cx. restuans* feed almost
entirely on birds in the northern US: 0.5 % and 0 % of blood meals from humans in
Connecticut (Molaei et al. 2006). They matter for West Nile virus more than for how
badly people are bitten. Getting their numbers right in Chicago would therefore add
less to this index than it seems; see [RESEARCH.md](RESEARCH.md).

**Also in these data.** Among 79 traps that ran for ten or more seasons, the trap at
the 90th percentile caught 4.4 times what the trap at the 10th did, over the same
weeks under the same weather.

Caveats. Gravid traps catch females ready to lay eggs, several days after they bit.
They catch house *Culex* and little else, so this says nothing about flood
mosquitoes or container *Aedes* in towns. Before 2024 a trap-week with no *Culex*
was not recorded; missing trap-weeks are counted as zeros. It is one city.

### 5.12 Towns in the South: two Florida districts

**Data.** Mosquito control districts trap where people live. Orange County
(Orlando) and Manatee County (Bradenton) have published their records: CO2-baited
CDC light traps, the kind the model was trained on, one row per trap-night and
species. Used here: 127 nights at 15 sites in Orange County, 2015–2017, and 427
nights at 56 sites in Manatee County, 2014–2016.

**Method.** The nightly catch per trap is compared with the packaged model's
prediction for that night (`validation/florida_districts_test.py`). Timing is the
rank correlation over all nights. "Beyond the calendar" removes each side's normal
for that week of the year, taken from the other years. Level is how many doublings
the model sits above or below the traps, taking a trap night as 15.4 hours.

| | Caught per trap-night, in bites | Timing | Temperature alone | Beyond the calendar | Level, doublings |
|---|---|---|---|---|---|
| Orange County, summer flood | 5.9 | 0.59 | 0.33 | 0.69 | +2.8 |
| Orange County, marsh | 14.0 | 0.39 | 0.19 | 0.40 | +3.3 |
| Orange County, *Culex* | 7.4 | 0.54 | 0.27 | 0.65 | +3.5 |
| Manatee County, summer flood | 353 | 0.32 | 0.45 | −0.03 | −3.1 |
| Manatee County, marsh | 60 | 0.43 | −0.20 | 0.44 | −0.5 |
| Manatee County, *Culex* | 276 | 0.54 | −0.16 | 0.45 | −2.0 |

Marsh mosquitoes and *Culex* are counted in bites on both sides (3.7).

- **Timing carries to towns.** The model beats temperature alone in five cases of
  six and knows which nights run above or below normal for the season in five of
  six. This is the model working where people live, on data it has never seen.
- **Level does not.** Two counties 150 km apart, with much the same weather, catch
  17 and 887 *Culex* a night (7 and 276 counted in bites). The model predicts about
  the same for both, so it is about 3 doublings too high in one and up to 3 too low
  in the other. On the index
  that is the difference between Moderate and Severe.
- **Inside a district** the 90th-percentile trap site catches 9 times (Orange) and
  24 times (Manatee) what the 10th does.

Caveats. Weather is the cached record of the nearest city already downloaded:
Orlando for Orange County, Tampa, 50 km north, for Manatee. Districts place traps
where they expect mosquitoes and control them when they find them. Level assumes a
district trap night is as long as a NEON one.

**Six networks across the country.** The same test was then run on every
mosquito-control network downloaded so far from the VecDyn database
(`validation/fetch_vecdyn.py`, `validation/town_networks_test.py`): Salt Lake City,
Las Vegas and Boise in the dry West, and Collier County with the two above
in Florida. These are the first tests anywhere in the arid West.

| | Summer flood: timing, level | Marsh: timing, level | *Culex*: timing, level |
|---|---|---|---|
| Salt Lake City | 0.18, −9.2 | 0.11, −5.3 | 0.75, −8.6 |
| Las Vegas (corrected: six of its datasets were second uploads) | 0.20, −3.4 | −0.02, −2.2 | 0.21, −5.4 |
| Boise (Ada County, 11 of 16 years) | 0.06, −3.5 | 0.19, −1.6 | 0.55, −2.2 |
| Collier County, Florida | 0.47, −2.9 | 0.12, −4.0 | 0.72, −3.7 |
| Manatee County, Florida | 0.32, −3.1 | 0.44, −0.5 | 0.54, −2.0 |
| Orange County, Florida | 0.59, +2.8 | 0.39, +3.3 | 0.54, +3.4 |

Level is in doublings; minus means the traps catch more than the model expects.

- **Level is wrong nearly everywhere, and mostly too low.** The median error is about
  3 doublings. District traps catch more than a model trained on wildland expects in
  five networks of six. In Salt Lake City, beside the marshes of the Great Salt
  Lake, they catch several hundred times more.
- **Timing of *Culex* holds in five networks of six** (0.54 to 0.75). Timing of flood
  mosquitoes fails in the dry West (0.06 to 0.18): there they follow irrigation and
  lake levels, not rain.
- **Can the level of a town be learned from other towns?** Not yet. The trees were
  refitted on the NEON sites plus five networks, with a flag marking town rows, and
  the sixth was predicted; each was left out in turn. The median level error was
  again about 3 doublings, no better. Boise was overshot by 4 to 6 doublings because
  Salt Lake City taught the trees that dry-climate towns are thick with mosquitoes;
  Salt Lake City stayed 8 too low because nothing else resembles it.
- **Timing in the dry West can be learned from other dry-climate towns.** With towns
  in the training set, Salt Lake City's flood timing rose from 0.18 to 0.46 and its
  marsh timing from 0.11 to 0.60; Boise's flood timing from 0.06 to 0.19 and its
  *Culex* timing from 0.55 to 0.73. Florida timing fell a little. Over all
  networks the median went from 0.35 to 0.45.

**With thirteen networks** (adding Columbus, Toledo, South Bend, Riverside,
Maryland, and Hernando and Lee counties in Florida), the picture on level changes.
Learned from the other towns, the median level error is 2.2 doublings against 2.9
as shipped. It was 3.4 with six networks and 2.6 with nine, so it falls as networks
are added and is nearing the 2-doubling mark set for adopting it. Timing improves a
little overall (0.27 to 0.40). One caution: Maryland is a statewide network scored
against one weather point. (Lee County first scored near zero on timing; one of its
datasets is catalogued with latitude and longitude exchanged, which had put its
weather in the Caribbean. Corrected, it scores 0.51 for flood mosquitoes and 0.66
for *Culex*, with the level within two doublings.)

**With a fourteenth**, Norfolk County in Massachusetts, the learned figure went back
up: 2.4 doublings with all of Suffolk's records in, against 3.2 as shipped (timing
0.37 as shipped, 0.44 learned). The learned figure moved between 2.3 and 2.5 as the
last datasets arrived, and by 0.1 when a single night was removed, so it is known to
no better than that.

**With the queue finished**, the learned figure is 2.3 doublings against 3.2 as
shipped, and timing is 0.38 as shipped and 0.41 learned. Two long series grew.
Boise has all seventeen years, 1,284 nights from 2007 to 2023, and scores much as
it did on eleven: 0.58 for *Culex*, 0.11 for flood mosquitoes. Manatee County is now scored
against its own weather record where it had borrowed Tampa's, with five earlier
and later years added from the database: 1,227 nights between 2003 and 2018 in
place of 427. Its timing rose for flood mosquitoes (0.32 to 0.47) and *Culex* (0.54
to 0.64) and fell for marsh mosquitoes (0.44 to 0.39), and the model reads further
below its traps than it did (flood mosquitoes 4.4
doublings too low, marsh 1.2, *Culex* 2.7). So the learned level has been 2.2, 2.4,
2.4 and 2.3 across the last four states of the data: it is not falling, and it
stays out of the package. (These are the figures before the river input of 5.17.
With it the packaged model's timing on these networks is 0.40, and the learned
level is unchanged.)
Its traps stand beside red-maple and cedar
swamp and catch 5 doublings more than either model expects, though timing there is
the best of any network (0.67 to 0.94). So the fall with each added network is not
steady, and the 2-doubling mark is not yet reached.

**Light traps with no bait.** Some networks run New Jersey or CDC light traps
without CO2. They catch fewer mosquitoes and a different mix, so their level cannot
be compared, but which nights are worse than others can. Eight networks have enough
such nights, and the median timing over all of them is 0.37:

- Indianapolis, all seventeen years, 1,678 nights from 2008 to 2024: 0.62 for flood
  mosquitoes (0.43 beyond the calendar) and 0.44 for marsh mosquitoes. Temperature
  alone scores 0.58 and 0.65 there, so the model is a little ahead of it for flood
  mosquitoes and trails it for marsh mosquitoes.
- South Walton County, on the Florida panhandle, 338 nights from 2014 to 2019: 0.52
  for flood mosquitoes, 0.49 for marsh mosquitoes and 0.33 for *Culex*, against 0.33,
  0.47 and 0.17 for temperature alone. Beyond the calendar it scores 0.56, 0.30 and
  0.51.
- Toledo: 0.48 for flood mosquitoes, and 0.54 beyond the calendar.
- North Dakota, the first test in the northern plains, 178 nights across the whole
  state against one weather point: 0.37 for flood mosquitoes and 0.48 for *Culex*.
- Montana, also one weather point for a state: 0.56 for snowmelt mosquitoes and 0.52
  for *Culex*, but 0.30 for flood mosquitoes and 0.05 for marsh mosquitoes.
- St Augustine, whose light traps are baited with octenol and not CO2, 242 nights
  from 2007 to 2013: 0.59 for flood mosquitoes and 0.41 for *Culex* (temperature
  alone: 0.58 and 0.38), 0.12 for marsh mosquitoes. Three earlier years are too
  large to fetch a page at a time.
- Two short series score poorly: Maryland's 62 light-trap nights across the state
  (0.03 to 0.10) and Salt Lake City's 40 (−0.23 for flood mosquitoes, 0.46 for
  *Culex*).

Fargo-Moorhead is listed in the database with 20,000 collections, but the service
returns no rows for any of its datasets, so it cannot be used.

On 11 November 2026 the service began answering every request from the harvester
with a refusal, its front page included, with one Manatee year (2005) two-thirds
fetched. Everything else wanted within the size limit had arrived by then. The
harvester now stops at the first refusal. What is missing, that year and the 115
datasets above the limit, is a request for a bulk export, not more paging.

**One trap at a time** (`validation/trap_level_test.py`). A district puts its traps
where the mosquitoes are, so a network's mean may say more about the district's
choices than about the town. The test was repeated at the level of the single trap
site: 761 sites with 15 or more CO2-baited collections, in thirteen networks. For
each, the mean catch of biting mosquitoes was set against the packaged model's mean
for the same nights. Land cover within 1 km and 5 km (ESA WorldCover) and mapped
wetlands within 2 km were read for every site, and each network was held out in
turn and its sites predicted from the other twelve.

| A held-out network's sites predicted from | Left at a site, doublings | Change against one level for towns, nine redraws of the networks in ten | Ranking of its sites |
|---|---|---|---|
| Nothing: the model as packaged | 2.59 | | |
| One level for towns: the other networks' typical gap | 1.79 | | |
| Land cover | 1.71 | −0.45 to +0.71 | 0.15 |
| Land cover and mapped wetlands | 1.63 | −0.53 to +0.58 | 0.26 |
| Land cover, wetlands and climate | 1.68 | −0.70 to +0.94 | 0.44 |
| Dryness of the climate, as a straight line | 1.72 | −0.54 to +1.93 | |
| The model's own level, as a straight line | 2.47 | −0.59 to +1.72 | 0.19 |
| The network's own typical gap, known (the limit) | 1.21 | | |

(The table is from the model with the river input of 5.17. That input moved the
first row from 2.49: the row is the median network's gap, the median network is
Suffolk, and Suffolk's gap moved by 0.10. The mean size of a network's gap is 2.8
with it and without.)

- **The error is between towns, not between traps.** The sites of one network sit a
  median of 1.2 doublings from that network's typical gap. The networks' typical
  gaps run from 8.6 doublings too low (Salt Lake City) to 4.0 too high (Orange
  County, Florida).
- **Towns share an offset of 1.5 to 2 doublings**: traps catch more than the model
  expects. The index is anchored to a typical summer evening, so a shared offset
  does not move it. With the offset removed, a site in a town the model has not seen
  is off by a median of 1.8 doublings, against 2.6 as packaged.
- **Nothing tested says which towns, or which traps, catch more.** Every range in
  the table spans zero. Land cover with wetlands comes nearest (1.63 against 1.79),
  but it has scored anywhere from 1.49 to 1.91 on earlier states of the same data,
  and with climate added anywhere from 1.68 to 2.53. Land cover ranks the traps of
  an unseen network at 0.15, too weak to use. So the fourth landscape test ends
  where the first three did.
- **The pattern that is there**: the model is furthest below the traps in dry
  climates with water from elsewhere (Salt Lake City −8.6, western Riverside County
  −3.7; Las Vegas, as a network, −2 to −5) and beside swamp or mangrove (Norfolk
  County −4.0, Collier County −3.5), and above them in inland Florida suburbs (+2.4
  and +4.0). So few networks cannot fit that safely: a straight line on dryness has
  left between 1.5 and 1.8 doublings as datasets arrived, each time within chance of
  one level for towns.
- **Series of one species are left out.** The Florida Keys series records the
  crabhole mosquito *Deinocerites cancer* and nothing else. Read as a count of the
  whole catch it is a place with no biting mosquitoes, and it moved "one level for
  towns" from 1.7 to 2.2 doublings by itself. A dataset whose traps recorded fewer
  than three species is now treated as a study of those species and not scored;
  that removes the Keys, 16 collections at Columbus and 10 at Fort Worth.
- **Uploads counted twice are now counted once.** Thirty of the catalogue's 332
  datasets are an earlier upload of another: the same network, year, rows and
  collections, and the same collections one for one in all 18 pairs that had been
  downloaded. Counting both doubled the traps on those nights, so nights with two
  traps and sites with eight collections passed the minimums. With only the latest
  upload kept, Las Vegas falls from 126 nights to 106 and none of its sites reaches
  15 collections, which is why this test now has thirteen networks. The medians
  moved little: level error as shipped from 3.1 to 3.2 doublings, timing unchanged.
- **Genus-only names were going uncounted.** The earlier uploads write a mosquito
  identified only to genus as "genus Culex" where the later ones write "Culex spp.";
  the species table read the first as no guild at all. In one copy of one Maryland
  year that hid more than half the *Culex*. The table now reads both.
- **A single date is the day the trap was set.** Ten networks give one date for
  all or most of their collections. The tests had read it as the morning the trap
  was emptied and scored the evening before. For the two districts whose own files
  are also on hand, Orange County and Anastasia (St Augustine), the date is the
  files' start date in all 2,783 collections of six datasets, with the end a day
  later. So every such night had been set against the weather of the evening
  before it. The other eight networks cannot be checked and are read the same way.
  Corrected, no timing score of those networks moved by more than 0.03, which fits
  a model whose value changes little from one evening to the next.
- **A season uploaded twice with different row counts.** Boise's 2017 is in the
  database as 1,623 collections and again as 1,860, on the same 75 nights; 1,475
  are the same trap on the same night. The earlier check compared row counts and
  so missed it. A dataset is now passed over when most of its collections are in a
  larger one of the same network. No other downloaded pair overlaps.
- **Orange County's bait is in dispute before May 2015.** The database labels every
  Orange County collection as a light trap with CO2. The district's own files mark
  them as light only until 5 May 2015 and as light with CO2 from then on. The
  catches do not settle it: the median collection held 2 females in May to December
  of 2014, 2.5 in the same months of 2015, then 13 and 15 in the two years after.
  Collections before that date are scored as neither kind, and where a district's
  own file for a year is on hand it is read in place of the database's copy. Read
  either way, the two sources give the same catch on every one of the 40 nights of
  2017.
- **Eleven Manatee collections are misdated.** They sit in the district's 2013 file
  with a 2002 date and made one scored night, set against 2002's weather. A
  collection dated more than a year from its file's year is passed over.

With six networks the conclusion was that the level of a place where people live
cannot be predicted from weather and climate, even with other towns to learn from: it depends on what lies within flight
range, and on where the district chose to put its traps. What does carry over is
timing. More networks are still downloading; nothing from this test is in the
package yet.

### 5.13 Container *Aedes*: Europe and St Augustine

The container guild's hand-built chain had never been compared with a count.

**Europe.** VectAbundance (Da Re et al. 2024) holds weekly *Ae. albopictus* egg
counts from ovitraps in 0.1° cells. Weather has been downloaded for the 32 cells
with the longest records (28 in Italy, 4 in Switzerland; 14,367 weeks). This is
also the first test of any part of the model outside the United States
(`validation/vectabundance_test.py`).

| | Within a cell | Warm season | Between years | Beyond the calendar | Between cells |
|---|---|---|---|---|---|
| Hand-built chain | 0.89 | 0.33 | 0.37 | 0.17 | 0.70 |
| Temperature alone | 0.85 | 0.40 | 0.22 | 0.12 | 0.57 |
| The calendar alone | 0.90 | 0.29 | | | |
| Trees on the package's weather inputs, cells held out | 0.89 | 0.64 | 0.68 | 0.50 | 0.88 |

**St Augustine, Florida.** The Anastasia district's BG-Sentinel traps, which do
catch these species: 89 nights, 2014–2017, 19 container *Aedes* per trap-night,
nearly all *Ae. albopictus* (`validation/florida_districts_test.py`).

| | Timing | Beyond the calendar |
|---|---|---|
| Hand-built chain | 0.59 | 0.21 |
| The same with the tiger mosquito's response to temperature (3.5) | 0.58 | 0.31 |
| Temperature alone | 0.67 | −0.27 |
| Trees trained on the European ovitraps | 0.56 | 0.32 |

- **The chain gets the season and little else.** Over the year it matches the counts
  about as well as a calendar or a thermometer does. Inside the warm season it adds
  nothing to temperature in Europe, and a little beyond the calendar in Florida.
- **It ranks European places** at 0.70, better than temperature alone.
- **A learned model does much better in Europe** and no better in Florida. Held-out
  European cells are often neighbours of the cells trained on, which flatters it,
  and one Florida series is not enough to adopt a model trained on another
  continent. The chain stays for now.

Caveats. Eggs are not biting adults. Most Italian cells are treated with larvicide.
The model's temperature curves are *Ae. aegypti*'s; these are *Ae. albopictus*.
St Augustine uses Jacksonville's weather, 60 km north.

### 5.14 Land cover

Weather cannot tell a marsh from a car park, and "where" is the model's largest
error (5.12). Two sources of land cover were tested as inputs before anything was
added to the package. Neither passed.

**The global 10 m map.** ESA WorldCover gives the share of tree cover, open ground,
crops, built-up land, water and wetland around any point on Earth, and can be read
a few hundred kilobytes at a time (`validation/fetch_land_cover.py`). It was read
around all 518 NEON trap locations, 86 Florida trap sites and 175 Chicago traps
(`validation/land_cover_test.py`).

| Test | Result |
|---|---|
| Learned model with land cover within 5 km, on held-out NEON sites | Ranking places changed by −0.04, −0.04, +0.04 and +0.01 for the four guilds. Median level error fell by 0.2 to 0.3 doublings for three of them |
| The same trees carried to the two Florida districts | Median level error 3.0 doublings without land cover and 3.0 with |
| Land cover within 1 km, to say which traps in a network catch more | Rank correlation 0.04, −0.04, 0.01 and 0.01 on held-out NEON sites; −0.36 to +0.11 in Florida; +0.17 in Chicago |

**NEON's own land-cover classes**, which do separate wetlands
(`validation/neon_land_cover.py`). The class of a trap location says nothing about
its catch relative to its site (rank correlation −0.10 to +0.11 on held-out sites).
A site's mix of classes helped the old lumped standing-water guild rank places by
0.08, but that was the mix telling marsh sites from *Culex* sites: once the guilds
were split the gain was 0.01 and 0.02.

**Mapped wetlands.** The global map calls a wet prairie grass and a swamp forest, so
the US National Wetlands Inventory was tried next: for each trap location, the
number and extent of mapped wetlands of each type within 2 km
(`validation/fetch_wetlands.py`, `land_cover_test.py --wetlands`).

| Test | Result |
|---|---|
| Learned model with wetlands, on held-out NEON sites | Marsh mosquitoes: ranking places 0.67 to 0.78, median level error 1.0 to 0.8 doublings. *Culex*: level error 0.7 to 0.5. Summer flood: timing up 0.05, ranking down 0.04. Snowmelt: ranking 0.80 to 0.71 |
| The same trees carried to the two Florida districts | Median level error 3.0 doublings without and 2.9 with. Orange County much closer (*Culex* +4.4 to +1.0); Manatee County much further (*Culex* −1.4 to −5.8) |
| Wetlands within 2 km, to say which traps in a network catch more | Rank correlation 0.01, 0.12, 0.04 and −0.04 on held-out NEON sites |

Wetlands do tell wildland sites apart for the mosquitoes that breed in them, which
the general map did not. But the gain does not carry to towns, and Manatee County's
traps sit beside tidal marsh, which no NEON site has. So no landscape input is
adopted. Three sources have now failed to explain the level of a place where people
live; what is left is to learn level from trap networks in towns
([RESEARCH.md](RESEARCH.md)).

### 5.15 Time of day at 41.6° N

**Data.** Mitchell (1982) changed the collecting tube of a CO2-baited light trap
every hour from 18:00 to 07:00 near Toledo, Ohio, on 21 nights from May to
September 1980. These are the first hourly catches from a northern site, and the
only ones for snowmelt-type species (`validation/northern_diel_test.py`).

**Method.** The share of each species' catch in each clock hour is compared with the
share the packaged curve gives over the same nights. Nothing is fitted. There is no
hourly weather for 1980 here, so temperature and wind are left out.

| Species | Curve used | Mosquitoes | r | Overlap | Overlap with a flat night | Busiest hour: caught, curve |
|---|---|---|---|---|---|---|
| *Aedes canadensis* | Snowmelt | 460 | 0.65 | 0.58 | 0.45 | 18:00, 20:00 |
| *Aedes stimulans* | Snowmelt | 124 | 0.27 | 0.58 | 0.51 | 18:00, 20:00 |
| *Aedes sticticus* | Summer flood | 379 | 0.31 | 0.54 | 0.43 | 19:00, 20:00 |
| *Aedes vexans* | Summer flood | 1,040 | −0.51 | 0.64 | 0.73 | 06:00, 20:00 |
| *Aedes trivittatus* | Summer flood | 676 | 0.49 | 0.72 | 0.65 | 21:00, 20:00 |
| *Culex pipiens* | *Culex* | 185 | 0.07 | 0.69 | 0.71 | 00:00, 19:00 |

**The curves do not carry north.** In Miami-Dade and Brownsville they scored 0.81 to
0.95 (5.1). Here two species are fitted worse than by a flat line.

- *Ae. vexans*, the commonest pest mosquito of the northern US, was scarce at dusk,
  steady through the night and most numerous before dawn. The curve has a dusk peak,
  a low night and no dawn peak.
- *Cx. pipiens* peaked after midnight. The curve peaks at sunset.
- The two snowmelt-type species were already at their busiest in the first hour
  sampled, before sunset, which agrees with their high daytime catch at NEON sites.

**But a light trap is not a person.** Human biting counts at Ames, Iowa, show
*Ae. vexans* biting most 15 to 60 minutes after sunset and then holding at about a
quarter of the peak, and the packaged curve matches them at 0.90 (5.16). A light trap
draws poorly while the sky is bright, so the trap and the biting counts may describe
the same mosquitoes. For the other species here there are no biting counts, so their
time of day in the north is still open.

### 5.16 Against bites on people

Everything above compares the model with mosquitoes in a trap. The index is meant to
say how badly people get bitten. Two published studies counted mosquitoes on a
person (`validation/human_biting_test.py`, data in `validation/data/human_biting.csv`).

**When.** Wright and Knight (1966) counted *Aedes vexans* biting a person in each
quarter hour of the evening at Ames, Iowa (42° N), from May to September 1965. The
share of bites in each period is compared with the share the packaged flood curve
gives over the same season. Nothing is fitted.

| Minutes from sunset | −45 | −30 | −15 | 0 | 15 | 30 | 45 | 60 | 75 | 90 | 105 | 120 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Share of bites | 0.05 | 0.03 | 0.02 | 0.07 | 0.19 | 0.19 | 0.16 | 0.10 | 0.06 | 0.04 | 0.05 | 0.04 |
| Share from the curve | 0.02 | 0.04 | 0.07 | 0.11 | 0.15 | 0.16 | 0.14 | 0.10 | 0.07 | 0.05 | 0.05 | 0.04 |

r is 0.90 and the overlap 0.87, against 0.70 for a flat evening. The study found 54 %
of bites between 15 and 60 minutes after sunset; the curve gives 45 %. Late in the
session biting ran at 0.23 of its peak; the curve gives 0.29. A curve fitted to trap
catches in Miami and Brownsville describes when people were bitten in Iowa. The
light-trap series at Toledo (5.15) disagreed with the same curve, so for the purpose
this index serves, deciding when to be outside, the biting counts are the test that
counts, and the curve passes it. It rises a little early: 13 % of its evening falls
before sunset where 10 % of the bites did, and it is lower at the peak.

**How many bites per mosquito in a trap.** Vaidyanathan and Edman (1997) put one
collector and a CO2 trap 20 m apart for 38 nights in south-eastern Massachusetts.
The collector worked from sunset to two hours after; the trap ran all night.

| | On the person | In the trap | Per trapped female, relative to *Aedes* | The model implied |
|---|---|---|---|---|
| *Aedes* | 92 | 45 | 1.00 | 1.00 |
| *Coquillettidia perturbans* (marsh guild) | 26 | 21 | 0.61 | 0.20 |
| *Culex salinarius* (*Culex* guild) | 8 | 5 | 0.78 | 0.20 |

"The model implied" is what it gave before this test: one weight for marsh
mosquitoes and *Culex* alike, times the share of that guild's night falling in
those two hours. It had both biting people at a third or a quarter of the measured
rate.

- **Changed.** Weights are now per species (3.7). The two species measured here take
  the values that reproduce the measurements: 0.93 for the cattail mosquito and 1.2
  for *Cx. salinarius*, over a whole night.
- **Also changed, from host records.** Northern house *Culex* count 0.03 and bird- and
  frog-feeding species nothing.
- **Still assumed.** Every other *Culex*, at a third of an *Aedes*. The southern
  species that make up most of the *Culex* catch have never been counted on a
  person in any source found.

The two measured weights are a calibration to one study in one place, not a test on
held-out data: there is no second study to hold out.

**What people report.** In 6,143 bites reported outdoors through a phone app in
Catalonia, June to September 2022–2024, 64 % were in the afternoon, 13 % at midday,
12 % in the morning and 12 % at night. The tiger mosquito is the main biter there.
The yellow fever curve puts 42 % in the afternoon, 33 % in the morning and 22 % at
night, and the tiger curve 34 %, 30 % and 26 %. People are outdoors more in the
afternoon than at dawn, so this cannot be scored, but it does not support either
curve's morning peak as a time people get bitten. With each hour's temperature
taken into account the same reports are scored in 5.19.

**Evenings near Chicago.** Uelmen et al. (2023) caught 223 mosquitoes landing on
collectors at 55 suburban sites, from early July to late September of 2018 and
2019, between 6:00 and 9:30 PM. They give no table by time, only the minute at
which each kind's landings peaked, so the check is coarse: that minute against the
busiest ten minutes each curve has in the same collecting window.

| | Curve | Landings peaked | Curve's busiest ten minutes | Curve is |
|---|---|---|---|---|
| *Aedes vexans* | Summer flood | 50 min after sunset | 35 min after | 15 min early |
| *Culex* (46 mosquitoes, 34 of them *Cx. salinarius*) | *Culex* | 70 min after | 5 min before | 75 min early |
| *Anopheles* (44) | Marsh | 70 min after | 5 min before | 75 min early |

The flood curve agrees again, as it did in Iowa. The *Culex* and marsh curves put
the evening about an hour and a quarter too early. This is the second northern
series to put *Culex* later than the curve does, after the Toledo light trap
(5.15), and the first on people. It was not acted on, for two reasons. The
collecting stopped one to two and a half hours after sunset, so 46 mosquitoes can
say the peak is later but not where it is. And moving the *Culex* peak to 70
minutes after sunset helps nowhere else: overlap with the hourly catches falls
from 0.86 to 0.85 in Miami-Dade and from 0.87 to 0.82 in Brownsville, and at Toledo
goes from 0.69 to 0.68. A real difference between north and south is likely, since
the species differ (*Cx. pipiens*, *restuans* and *salinarius* in the north,
*Cx. quinquefasciatus* and *nigripalpus* in the south). Placing a northern peak
needs counts through the whole night, on people or from a rotating trap.

**What it did to the index.** Marsh mosquitoes now lead on most days along the Gulf
Coast and in Florida (5.7), and the anchor moved from 1.16 to 1.22.

### 5.17 Water that is not local rain: tides and rivers

The model reads its water from the rain that fell on the spot. Two kinds of water
do not arrive that way: the tide over a salt marsh, and a river carrying rain and
snowmelt from somewhere else. Both were fetched for every town trap network of 5.12
and tested (`validation/fetch_tides.py`, `fetch_rivers.py`, `water_source_test.py`,
`river_input_test.py`).

**How a signal was looked for.** Each input was summarised over three stretches
before a night: the week before, the one to three weeks before in which a brood
grows up, and the three to seven weeks before that. For each network and guild,
small trees were given the packaged model's value and the day of the year, fitted
on some years and scored on the others, with and without the input. As a check, the
same input was also read a year earlier: that copy has the same seasons and the
same wobble but cannot know this year's tides or floods, so a real effect has to
beat it.

**Tides: no.** Nine networks have a NOAA tide gauge within 100 km and three or more
years of trapping. The highest water of each day was tried both as measured and as
the astronomical prediction, which is known years ahead. For flood mosquitoes,
the guild that holds the salt-marsh *Aedes*, the tide changed timing by a median of
−0.02 measured and −0.01 predicted, and the copy from a year earlier did as well.
The largest gain at any network was 0.06, at Orange County, which is inland. Lee
County, where 15 of 21 trap sites have tidal wetland within 2 km, moved by −0.01. An effect could be hidden and not absent: the
guild mixes salt-marsh species with freshwater ones, districts treat the marsh
after a flooding tide, and the gauge is up to 70 km from the traps. Tides stay out
of the model.

**Rivers: yes, for flood mosquitoes.** The flow of the nearest large river (US
Geological Survey gauges, each day's flow as its rank in that river's own record)
raised flood-mosquito timing by a median of 0.04 where the year-earlier copy lost
0.04, and beat the copy in 12 networks of 14. At South Bend, on the St Joseph
River, timing went from 0.11 to 0.62.

That test lets each town learn from its own catches. A map has none, so the test
that decides is the next one: give the trees the river, and score them at places
left out of training.

| Flood mosquitoes | Without the river | With it |
|---|---|---|
| NEON sites held out: timing over the year | 0.65 | 0.69 |
| NEON sites held out: timing in the warm season | 0.43 | 0.52 |
| NEON sites held out: ranking places | 0.78 | 0.78 |
| South Bend, on the St Joseph | 0.18 | 0.41 |
| Toledo, on the Maumee | 0.48 | 0.60 |
| Indianapolis, on the White River | 0.62 | 0.68 |
| All 18 town series with a gauge: median change | | +0.04 |

- **It was learned in wildland and held in towns.** The trees behind the town rows
  were fitted on NEON sites alone, 41 of the 46 having a gauge near, and had never
  seen a town. Timing rose by more than 0.02 in 13 town series of 18 and fell by
  more than 0.02 in 2, by 0.03 at most. Beyond the calendar, South Bend went from
  0.00 to 0.37 and Toledo from 0.54 to 0.68.
- **Adopted for the flood guild only.** *Culex* gained nothing in towns (median
  0.00) and 0.02 in the warm season at held-out NEON sites. Marsh mosquitoes lost in
  wildland (warm season 0.28 to 0.21). Snowmelt mosquitoes did not move.
- **The river goes to one of the guild's two sets of trees.** Each guild is the
  mean of a set that sees only weather and a set that also sees the climate normals
  (3.7). The river was first given to both: timing at held-out sites came out the
  same, but the sites were ranked a little worse (0.77) and the worst tenth of them
  were placed 0.10 doublings further off. Given to the weather-only set alone, the
  ranking is unchanged and the worst tenth move by 0.03. Scored on the towns, which
  neither version had seen, the two were level (median flood timing 0.49 either
  way), so the gentler one was packaged. Where there is no flow record the guild's
  trees are exactly the ones it had.
- **Not where it was expected.** The idea came from the dry West, where the water is
  not local rain. But Boise went from 0.11 to 0.12 and Salt Lake City from 0.20 to
  0.28. The gains are on rivers that still flood their bottomland; where dams and
  canals run the river, its flow says little.
- **Gauges, not the global flood model.** River flow from the Global Flood Awareness
  System would work in any country and is forecast months ahead. It follows the
  gauges only loosely (day-to-day departures correlate 0.3 to 0.8, and 0.48 at
  South Bend) and in the town-by-town test its median gain was 0.01. So the input
  is US gauges, and other countries have no river input yet.
- **No forecast of the river is needed.** The mosquitoes follow the river by one to
  four weeks, so the flow up to today covers the coming week.
- **Once towns are in training the river adds less**: a median of +0.02 for flood
  mosquitoes when each network is predicted from NEON and the other towns.

**Salt-marsh mosquitoes on their own: still no.** The flood guild is a mixture, and
only its salt-marsh *Aedes* lay their eggs on mud that the highest tides of the
month flood. A tide signal in them could be lost in the guild as a whole. Two
Florida districts' files name the species in every collection, so the test was run
again on *Ae. taeniorhynchus* and *Ae. sollicitans* alone, with the rain-fed flood
mosquitoes of the same traps as a control (`validation/salt_marsh_tide_test.py`).
The tide is the day's highest water at Port Manatee for Manatee County and at
Mayport, on the open coast, for St Augustine.

| | Nights | Per trap-night | Timing without the tide | With the measured tide | With the predicted tide |
|---|---|---|---|---|---|
| Manatee County, salt-marsh *Aedes*, 2012–2016 | 658 | 284 | 0.40 | −0.07 | −0.04 |
| Manatee County, rain-fed flood mosquitoes | 658 | 107 | 0.63 | −0.04 | −0.05 |
| St Augustine, salt-marsh *Aedes*, 2013–2015 | 82 | 0.5 | 0.57 | −0.02 | −0.09 |
| St Augustine, rain-fed flood mosquitoes | 82 | 24 | 0.51 | −0.04 | −0.28 |

No row gains. Read a year early, the same tides do as well or better (−0.04 and
−0.06 for Manatee's salt-marsh mosquitoes). The Manatee series is as good as trap
data get for this question: two and a half million *Ae. taeniorhynchus* over five
years, a gauge on the same bay. What it does show is that the salt-marsh mosquito is
the part of the flood guild the model explains least there, 0.40 against 0.63 for
the rain-fed kinds on held-out years and nothing beyond the calendar (−0.08 against
+0.15). So something is missing for it, and the height of the tide at the gauge is
not that thing. Districts treat salt-marsh broods as they hatch, rain floods the
high marsh as well as tides do, and adults fly in from marsh many kilometres off.
Any of these could hide the tide from a trap.

**The packaged model with the river, on the towns of 5.12.** Flood-mosquito timing
is 0.5 or better in 9 of the 21 town series, where it was in 7, and its median is
0.49, from 0.43. Over all guilds the median timing on the CO2-trap networks is
0.40, from 0.38, and on the light-trap networks 0.41, from 0.37. Only flood
mosquitoes changed. The level error is where it was, 3.2 doublings: a river says
when, not how many. Two level figures on the scorecard are marked worse and were
accepted. The worst tenth of held-out NEON sites are 0.03 doublings further off
(1.73 to 1.76). And the gap at the median town network went from 2.49 to 2.59,
which is one network, Suffolk, moving by 0.10; averaged over the thirteen networks
the gap is 2.8 either way.

### 5.18 Greenness from satellite: a sign of irrigation?

After the river, what was left of "water that is not local rain" was irrigation.
Land that stays green through a dry summer is being watered, so greenness seen from
a satellite might mark it. The vegetation index (NDVI from NASA's MODIS instrument,
250 m pixels, every 16 days) was fetched for a square 10 km across around every
town network and NEON site (`validation/fetch_greenness.py`) and tried two ways
(`validation/greenness_test.py`).

**Where: how green a place is in summer.** One number for a place, the mean over
June to September of five summers, given to the set of trees that sees the climate
normals. Trees were fitted with and without it and scored at places held out.

- **The dry towns are not green, and did not move.** Summer greenness is 0.10 at Las
  Vegas, 0.28 in western Riverside County and 0.29 at Salt Lake City, against 0.45
  to 0.75 for the networks in wetter climates. For flood mosquitoes the model stayed
  3.4 doublings too low at Las Vegas and went from 9.1 to 8.7 at Salt Lake City.
  Boise, which is irrigated and green (0.44), barely moved either (3.3 to 3.1),
  and over its whole catch it is the dry town the model already has nearest right.
  What breeds the other towns' mosquitoes is marsh and standing water at the edge
  of a lake or a wash, and that is not green from above.
- **It did something else.** At held-out NEON sites the flood guild was ranked
  better with it (0.81 against 0.78) and its median level error fell from 1.02 to
  0.82 doublings; timing over the year went from 0.69 to 0.68. It probably works
  by telling closed forest from more open land. In towns the trees had never seen,
  the flood guild's level came closer to the traps in 10 networks of 13, and the
  mean size of the gap went from 3.39 to 2.81 doublings (nine redraws of the
  networks in ten: a fall of 0.31 to 0.86).
- **Towns lined up a little better by one measure and no better by another.** Much
  of that fall is a shift every town shares, and the index compares places with
  each other, so a shared shift changes nothing. With all four guilds counted and
  the shared part set aside, a network's gap sat 1.96 doublings from the other
  networks' median with greenness against 2.19 without (a fall of 0.07 to 0.38;
  closer in 10 networks of 14). At the level of single trap sites, where a few
  large networks hold most of the sites, a trial of `trap_level_test.py` with
  greenness packaged showed no change: 2.61 doublings to 2.66 (between a fall of
  0.10 and a rise of 0.21).
- **Nothing for the other guilds.** *Culex* shifted the same way in towns (0.36
  closer on average, the spread 2.78 before and 2.76 after) and did not change at
  NEON sites. Marsh and snowmelt mosquitoes were placed a little worse at NEON
  sites. A second number, the share of the square that is well vegetated, added
  nothing to the mean.
- **City centres are outside what the trees have seen.** The NEON sites in wetter
  climates run from 0.43 to 0.87. The centres of Chicago, Miami, New York, Boston
  and Houston are 0.25 to 0.34: less green than any of them. There the trees would
  be guessing.

**When: greenness night by night.** How green the square is now, how that has
changed over a month, and how it compares with the same weeks of other years, tried
town by town with years held out, as tides and rivers were in 5.17. The median
change in timing was −0.01 for flood mosquitoes, 0.00 for marsh mosquitoes and
−0.02 for *Culex*; the same greenness read a year earlier lost 0.02 to 0.04, and
the real one beat it in about half the networks. Nothing beyond chance in Boise,
Las Vegas or Salt Lake City. Greenness follows the season, and the model has the
season already.

**Nothing was adopted.** The idea it was fetched for failed: greenness does not
show where a dry town's mosquitoes come from. The gain it did give is small: 0.03
in ranking wildland sites for one guild, and about a fifth of a doubling in
telling one town from another, by one measure of two, where the error to be closed
is more than two doublings (5.12). Against that it would add a second outside
service to every run and send the trees guessing in city centres. It is still the
nearest any landscape input has come. The summer greenness of every place tested
is kept in `validation/data/`, so it can be tried again at the level of single
traps, or switched on if a later test tips the balance.

### 5.19 The tiger mosquito: when it bites people, and where it lives

The container guild had one curve, fitted to hourly trap catches in Miami-Dade and
Brownsville (5.1): 11,468 yellow fever mosquitoes and 425 tiger mosquitoes. It had
one map, everywhere warm enough. Over most of the East the container mosquito is
the tiger mosquito, and in much of the West there is none. Both halves were tested
(`validation/tiger_mosquito_test.py`).

**When: counts on people.** Two studies counted tiger mosquitoes coming to people
round the clock (data in `validation/data/human_biting.csv`).

- Unlu et al. (2021): collectors stood in a shaded spot of each of ten yards in
  Trenton, New Jersey, and six in Edgewater, Florida, and swept a net round
  themselves for five minutes in the hour centred on sunrise, solar noon, sunset
  and solar midnight. 808 mosquitoes in New Jersey, 202 in Florida.
- Yin et al. (2019): a person sat inside a double net in parks and yards of
  Guangzhou, China, for a quarter of every hour, day and night. 1,942 females at
  four sites in June and July, 1,008 at one site from April to November.

| Share of the catch | Sunrise | Solar noon | Sunset | Solar midnight |
|---|---|---|---|---|
| New Jersey, late July to mid-September | 25 % | 43 % | 15 % | 17 % |
| New Jersey, late September and October | 3 % | 71 % | 25 % | 1 % |
| Florida | 34 % | 27 % | 24 % | 15 % |
| What the yellow fever curve gives for the first row | 16 % | 7 % | 73 % | 3 % |

In Guangzhou the hourly counts have two peaks, one in the hour after sunrise and
one about two hours before sunset, a midday trough at a fifth of the peaks in high
summer, and no quiet hours: 31 % of June's and July's females were caught between
sunset and sunrise. On people, then, this mosquito comes all day and a good part of
the night, where the trap curve has it nearly absent outside dusk and dawn.

**Method.** Each curve is scored by overlap, the share of the catch it puts in the
right time slot, where 1 is perfect. The curve is multiplied by a response to each
hour's temperature, and for traps by the wind and rain terms, as in the index. A
curve is fitted by maximum likelihood as in 5.1. Where a study has only four times
of day, only the day, night and morning levels are fitted and the peaks keep the
positions the two-city traps gave them.

| Series | Kind | Yellow fever curve | No curve | Fitted on the other continent | Tiger curve |
|---|---|---|---|---|---|
| Guangzhou, June–July | people | 0.73 | 0.78 | 0.84 | 0.90, fitted |
| Guangzhou, April–November | people | 0.69 | 0.81 | 0.78 | 0.87, fitted |
| New Jersey, summer | people | 0.42 | 0.80 | 0.70 | 0.84, fitted |
| Florida | people | 0.60 | 0.86 | 0.86 | 0.91, fitted |
| New Jersey, autumn | people | 0.37 | 0.73 | | 0.71 |
| A rotating trap in the same New Jersey yards | trap | 0.58 | 0.69 | | 0.72 |
| Tiger mosquitoes in the Brownsville traps (424) | trap | 0.78 | 0.68 | | 0.69 |
| Bites reported in Catalonia (5.16) | reports | 0.78 | 0.65 | | 0.74 |

"No curve" is the same activity at every hour, with temperature. "Fitted on the
other continent" is a curve fitted to Guangzhou and scored on the two states, or
fitted to the two states and scored on Guangzhou. The tiger curve is the one in the
package, fitted to the four people series above the gap and scored on the four
below it, which it never saw.

- **On people, the old curve is worse than no curve at all**, in all five people
  series. It puts three quarters of a New Jersey summer day at sunset, where 15 % of
  the mosquitoes came.
- **A curve learned from people on one continent carries to the other.** Over the
  yellow fever curve it gains 0.11 and 0.09 in Guangzhou, 0.28 in New Jersey and
  0.26 in Florida. Between the two states, each fitted alone and scored on the
  other, it reaches 0.86 and 0.91.
- **What carries is mostly the flatness.** Fitted across the ocean the curve's
  median is 0.81, against 0.80 for no curve. That the tiger mosquito comes to people
  at every hour is solid. The two peaks are plain in Guangzhou's hourly counts and
  cannot be placed by four samples a day in New Jersey and Florida.
- **The packaged tiger curve**, on the four series it was not fitted to, has a
  median of 0.72, against 0.68 for the yellow fever curve and 0.69 for no curve. It
  wins on the New Jersey autumn and the rotating trap and loses on the Brownsville
  traps and the Catalonia reports.
- **Traps see a sharper evening than people do.** In the Brownsville traps nearly
  half the tiger mosquitoes came in the five hours around sunset. A trap catches
  mosquitoes that are already flying. A person who walks into a shaded yard at noon
  is found by the ones resting there. The reports follow when people are outdoors.
  For an index of bites the people are the test that counts, as in 5.16.
- **Temperature as measured on people does a little better than the laboratory
  curve** on series the curve was not fitted to: 0.71 against 0.65 in the New Jersey
  autumn, 0.72 against 0.70 at the rotating trap, 0.74 against 0.71 in Catalonia,
  0.69 against 0.70 at Brownsville. On the St Augustine traps it leaves timing where
  it was and raises the score beyond the calendar from 0.21 to 0.31 (5.13).

**Where: the county table against what trap networks caught.** The rule of 3.5 was
set beside the species totals of the 24 town networks with at least 20,000
mosquitoes on record (5.12). CO2 and light traps catch few container *Aedes*, so a
network counts as having them with ten or more on record.

| | Networks |
|---|---|
| Caught container *Aedes* | 14 of 24 |
| Called correctly by the table, at an even chance that either species is there | 20 of 24 |
| Called correctly by "present wherever it is warm" | 14 of 24 |
| Rank correlation, table weight against the share of the catch | 0.78 |
| Which species, 13 networks with 20 or more: rank correlation, table's tiger share against the catch's | 0.91 |
| Mean error in the tiger share | 0.18 |

- **The table knows where the guild is not.** Boise, Salt Lake City, Las Vegas,
  Montana, North Dakota and Iowa caught none among 28,000 to 5.4 million mosquitoes,
  and the table gives them a weight of 0.42 or less.
- **It overstates the tiger mosquito at the northern edge of its range.** Toledo,
  South Bend and Norfolk County, Massachusetts caught none or two among 80,000 to
  277,000, and the table gives them 0.81 to 0.95. Columbus and Indianapolis, a
  little further south, caught 925 and 2,029. The table says where a species has
  been reported, not how common it is.
- **It gets the direction of the species split and not the detail.** Every county of
  peninsular Florida comes out 54 % tiger. The catches run from 20 % in Manatee
  County to 94 % at St Augustine.
- **The fourth miss is the traps'.** The Florida Keys network recorded no container
  *Aedes*. They are there.
- **The records stop in 2016.** The yellow fever mosquito has spread since. The
  table has Las Vegas with neither species.

**What it did to the index** is in 5.7. Denver and Seattle lost a mosquito they do
not have, and read 1.8 and 1.5 in July where they read 4.7 and 3.5. In tiger
mosquito cities the early afternoon rose from about 1 to about 3 and the small
hours by a little less, while evening peaks moved by 0.4 at most. The anchor moved
from 1.22 to 1.07 (3.6).

Caveats.

- **Shade.** The New Jersey and Florida collectors stood in shaded parts of yards
  after walking round them. That is where and how this mosquito bites, and it is
  what the curve describes. In open sun expect fewer.
- **Males.** The sweep nets took both sexes: 37 % of the New Jersey mosquitoes were
  males, which gather round a host to find females. The paper gives no split by
  time of day.
- **Read from figures.** Guangzhou's hourly values are traced from the published
  charts, good to about a tenth. Its day and night totals are exact and agree with
  the tracing.
- **Dates.** The Florida year and the sampling days inside each season are not
  given. 2013 and every day of the season are assumed.
- **Equal evening peaks are assumed.** At the same abundance the two species are
  taken to bite equally at their peaks, and the tiger mosquito's day and night come
  on top (3.5). Nothing here tests that. The other choice, equal bites in a day,
  was tried: it cut the evening in tiger mosquito cities by 1.2 points, and since
  those are the cities in the middle of the anchor's list, it moved the anchor by
  nine tenths of a point and with it every place on the Gulf Coast. The choice made
  changes least that was not measured.
- **The yellow fever mosquito has no counts on people here.** Its curve is still a
  trap curve. If traps sharpen its evening as they do the tiger mosquito's, its day
  is too empty as well.

### 5.20 Spatial block CV, two-stage Hurdle GBDT, conformal UQ, and aerial microhabitat discovery

To prevent spatial leakage across nearby NEON sites (25 site pairs lie within 150 km;
18 of 25 crossed folds under site-level `GroupKFold`), validation now reports strict
**NEON Domain Spatial Block CV** across all 20 official NEON domains (`D01–D20`,
`validation/stage2_spatial_cv_benchmark.py`):

- Under domain-blocked CV, the two-stage Hurdle GBDT ranks held-out ecological domains
  at Spearman 0.71 (floodwater), 0.76 (snowmelt), 0.63 (marsh), and 0.73 (*Culex*), with
  site-CV median level errors improving on floodwater (1.02 → 0.91), marsh (0.81 → 0.70),
  and *Culex* (0.60 → 0.48 doublings). A Poisson-deviance GBDT underperformed due to
  extreme overdispersion and was rejected.
- Re-baselined across all **14 unseen US town networks**, median packaged level error
  fell from **3.25 to 1.56 doublings**, passing the 2.0-doubling target.
- Nested leave-one-domain-out split-conformal calibration yields an 80 % prediction
  interval half-width of **±4.06 index points** with **81.7 %** empirical domain-held-out
  coverage (`index_lo`/`index_hi`).
- Offline **aerial microhabitat feature discovery** using TypeSafe Jev (`jev-1.14.0`)
  over 106 public USGS NAIP 1 m aerial tiles (78 contrasting highest- vs. lowest-catch
  NEON plots across 39 CONUS sites plus 28 tiles across all 14 unseen towns;
  `validation/jev_microhabitat_discovery.py`, `validation/stage3b_terrain_and_jev_analysis.py`)
  identified two physical drivers invisible to coarse WorldCover/MODIS grids:
  1. **Local watershed drainage & fine-scale water:** within the same NEON site (identical
     weather), the high-catch plot sits lower in elevation in **84.2 %** of site pairs
     (32/38) and shows visible creeks/canals (`jev_linear_waterway`) in **68.4 %** and
     standing water in **63.2 %** (vs. 39.5 % for ESA WorldCover and 44.7 % for NWI).
     Combined with WorldCover + NWI + relative elevation, Jev lifts 5-fold NEON
     Domain-Block CV Spearman from **0.421 to 0.609**.
  2. **Irrigated arid-West oases:** Jev flagged Riverside County, CA (`0.73`) and Salt
     Lake City, UT (`0.68`)—the two largest negative residuals—as having the strongest
     irrigated-green-in-arid contrast in the US. In strict leave-one-town-out CV on the
     14 unseen towns' remaining Hurdle residuals, Jev's 2 arid-oasis features cut median
     residual error from **1.35 to 0.77 doublings** (mean **2.14 → 1.67**), outperforming
     both a constant town offset (0.93) and MODIS summer greenness (1.04).
- **Shipped offline 3 km Jev aerial habitat layer (`mosquitomap/habitat.py`,
  `mosquitomap/data/habitat_priors.json`):** A follow-up dual-scale benchmark across
  168 coordinates (117 NEON plots + 51 town trap coordinates;
  `validation/jev_dual_scale_experiment.py`) showed NaturalColor RGB outperforming CIR
  false-color on Jev calibration and lifted pure-aerial 5-fold NEON Domain-Block CV
  from **0.113 to 0.574** (single-feature `ctx_freshwater_wetland` Spearman **+0.720**
  nationwide, vs. 0.360 for WorldCover + NWI). Using a two-part decomposition to avoid
  tree memorization of site constants, we shipped two strictly regularized, positive-gate
  priors scored offline across all 301 anchor points (`validation/score_points_habitat.py`,
  zero runtime API calls):
  1. **Positive freshwater-wetland gate (`wet > 0.50`, fitted strictly on NEON OOF
     residuals):** improves marsh Site MAE by **−0.22 doublings** (site Spearman
     0.588 → 0.649, night Spearman 0.625 → 0.675) and transfers zero-shot to the 14
     unseen towns with zero urban penalty.
  2. **Climate-gated arid-West oasis boost (`annual_precip_mm < 600 mm/yr`, applied to
     `floodwater` and `culex` only):** corrects irrigated desert-basin under-prediction
     (Boise −1.3 → −0.3 / −0.6 → +0.3; Las Vegas −1.3 → +0.4 / −4.5 → −3.3; Salt Lake
     City +1.1–1.2 doublings) while applying exactly 0.0 adjustment to humid cities
     (preventing winter-imagery false positives in the Plains) and non-irrigated desert
     wildlands.
- **US host-feeding (HBI) PubMed audit (`validation/data/us_hbi_literature.json`):**
  Eleven primary US blood-meal records (Houston, Phoenix, Southern California, South
  Texas, Florida, Illinois, New Hampshire) corroborate *Coquillettidia perturbans*
  high anthropophily (51% human vs. 25% for *Anopheles punctipennis* in NH,
  PMID 37071925), opportunistic mammalian/human spillover in *Culex quinquefasciatus*
  (1–20.5% human across TX/AZ/CA, PMIDs 17620633/17939505/23109372/32316394), and
  stronger mammal feeding in *Cx. erythrothorax* (41% mammal, PMID 21118934) and
  *Cx. erraticus* (73.1% mammal, PMID 42554736).

### 5.21b ArboNET, an independent Keys series, and error breakdown

These checks do not change the package. CDC ArboNET neuroinvasive West Nile
incidence, 2004–2025, is only weakly related to the June–September *Culex*
signal when state-years or a 260-county sample are pooled (Spearman 0.04 and
−0.00). Temperature is similar at state level and higher at county level
(0.14). A zero-shot test on Florida Keys Marathon CO2 light traps, 2018–2021,
finds floodwater timing 0.58 and *Culex* timing 0.24, with *Culex* level
5.3 doublings too high. The full tables are in
`validation/results/arbonet_culex_test.json`,
`validation/results/independent_cohorts_test.json`, and
`validation/results/error_breakdown.md`.

### 5.21 Not validated

- **Anywhere outside the United States.** Every trap the model has learned from or
  been scored on is in the US or Puerto Rico.
- **Bites, beyond a few small studies.** The time-of-day curve for flood mosquitoes,
  the weight of marsh mosquitoes and the tiger mosquito's curve now rest on counts
  of mosquitoes on a person (5.16, 5.19). The *Culex* weight, the snowmelt guild,
  the yellow fever mosquito's curve and the scale as a whole do not.
- **The level of a place in towns.** Tested in two Florida counties and found wrong
  by 1 to 4 doublings in opposite directions (5.12).
- **Towns outside Florida and Chicago**, and any town in the arid West.
- **Container *Aedes*.** How many: tested on one Florida series and on European
  ovitraps, where the chain follows the season and little more (5.13). Where: a
  county table that agrees with 20 of 24 trap networks, overstates the tiger
  mosquito at the edge of its range and stops in 2016 (5.19). How much a container
  mosquito counts beside the other guilds, and the rule that the two species bite
  equally at their evening peaks, are assumed.
- **Dry, irrigated places.** Phoenix reads near zero in summer (5.7). Its mosquitoes
  breed in irrigation and storm drains, which rain-driven inputs cannot see.
- **The time-of-day curves outside the South, except for summer flood mosquitoes.**
  Biting counts in Iowa and landings near Chicago back the flood curve (5.16). One
  northern light-trap series fits the others poorly (5.15), and the Chicago
  landings put *Culex* and *Anopheles* about an hour later than their curves do.
- **Daytime biting in the far north.** Tested and found too high (5.2). Not fixed.
- **The hourly temperature adjustment.** Its bounds are assumed, and snowmelt
  mosquitoes have none.
- **Rain within the hour, and moonlight.** Assumed sizes. Trap totals cannot test
  either.
- **Wind where people actually stand.** The wind term is fitted at sheltered wildland
  sites with baited traps. Open beaches and breezy yards may differ.
- **Guild weights and settings.** Judgement, not data.
- **The absolute scale.** Anchored to the model's own climatology, not to landing
  counts. How far it moves when the container guild changes depends on an assumed
  rule (5.19), which shows how much it rests on assumed weights.
- **The index as a whole across places.** The learned abundance is tested across
  places; its product with the hourly terms is not.

[ROADMAP.md](ROADMAP.md) lists the data that could settle each of these, and which
of it is already in reach.

## 6. Limitations

- **Where is rough.** With learned abundance the index can compare places, but a
  place's level is uncertain by about one point and sometimes two and a half (5.10).
  Without multi-year weather history it falls back to the mechanistic chain, which
  cannot compare places at all (5.3).
- **Landscape.** Nothing in the model sees wetlands, forest or pavement. That is the
  main reason places with the same climate differ.
- **Towns.** The model was learned in wildland. Its timing carries to the three
  town networks tested; its level does not (5.11, 5.12).
- **Counts, not bites.** The model is trained on trap catches and converts them to
  bites with one weight per guild. One of those weights is measured (5.16); the
  *Culex* weight is assumed, and differs between species more than between guilds.
- **Outside the United States.** The model runs wherever there is weather data.
  Places with similar climates and species, such as southern Canada and much of
  Europe, are an extrapolation. The tropics, with other species and year-round
  breeding, are a guess.
- **Arid, irrigated regions.** Irrigation, not local rain, drives mosquitoes there.
  The index reads close to zero in a Phoenix summer. Giving the model the river's
  flow did little in Boise and Salt Lake City, where dams and canals decide what
  the river does (5.17). Satellite greenness, tried as a sign of irrigation, did
  nothing there either: those towns are not green (5.18).
- **Rivers, in the United States only.** The river input comes from US Geological
  Survey stream gauges. Elsewhere, and where no gauge is within about 45 km, the
  flood guild is scored from weather alone. The global flood model that could
  stand in for gauges was tested and did not carry the signal (5.17).
- **Cold-climate species.** Snowmelt mosquitoes now have their own learned abundance
  and daytime level, but they borrow the summer flood guild's dusk curve and get no
  hourly temperature term. Under the midnight sun the model puts too much biting in
  the daytime (5.2).
- **The top of the scale.** The scale is anchored to a typical US city, so the worst
  Florida days run off the end of it and read 10 (5.7).
- **Two container species.** Where both live, the index mixes their hours about
  evenly. It cannot tell that Miami is nearly all yellow fever mosquito and St
  Augustine nearly all tiger. At the northern edge of the tiger mosquito's range it
  counts the guild nearly in full where trap networks catch almost none. Outside
  the contiguous United States it has no map and assumes the yellow fever mosquito
  (5.19).
- **Two rain sources.** The trees were trained on reanalysis rain, while the most
  recent 92 days of a live forecast come from forecast models. Over one 88-day
  overlap at Tampa the two differed by 15 %.
- **Autumn dormancy.** Northern *Culex* stop biting as days shorten. The learned model
  sees day length, so it can pick this up; the mechanistic fallback cannot.
- **Tides.** Spring tides flood salt marsh and hatch *Ae. taeniorhynchus* without any
  rain. The model has no tide input, so the `coastal` setting understates quiet-weather
  biting near salt marsh. A tide input was tested on nine coastal trap networks, and
  on salt-marsh mosquitoes alone at two Florida districts, and did not help (5.17),
  so this stays as it was.
- **Mosquito control.** Larviciding and spraying can remove a brood the model expects.
- **Rain resolution.** Forecast and reanalysis rain is a grid-cell average. A storm
  that floods your street may barely register, though on-site gauges did not improve
  the model at the NEON sites (5.6, 5.9).
- **Forecast skill.** Beyond a few days, rain forecasts are weak, and the index
  inherits that. The slow component depends mostly on rain that has already fallen,
  so the outlook for the next week is steadier than the weather forecast itself.
- **Species not modelled.** *Wyeomyia* (bromeliad mosquitoes, strictly daytime, 2,300
  of the Miami-Dade catch), black flies and biting midges ("no-see-ums", which are
  not mosquitoes) are outside the model.
- **Shade.** The tiger mosquito's daytime level was measured on people standing in
  the shaded parts of yards, which is where it bites; in open sun expect fewer. The
  other curves' daytime values describe open or lightly shaded ground.

## 7. References

Read in full for this project:

- Huber JH, Childs ML, Caldwell JM, Mordecai EA (2018). Seasonal temperature variation
  influences climate suitability for dengue, chikungunya, and Zika transmission.
  *PLoS Negl Trop Dis* 12(5):e0006451.
- Mordecai EA et al. (2017). Detecting the impact of temperature on transmission of
  Zika, dengue, and chikungunya using mechanistic models. *PLoS Negl Trop Dis*
  11(4):e0005568.
- Monaghan AJ et al. (2019). Consensus and uncertainty in the geographic range of
  *Aedes aegypti* and *Aedes albopictus* in the contiguous United States: multi-model
  assessment and synthesis. *PLoS Comput Biol* 15(10):e1007369. County table (S1 and
  S2 Datasets) used under CC0.
- Mutebi JP et al. (2022). Diel activity patterns of two distinct populations of
  *Aedes aegypti* in Miami, FL and Brownsville, TX. *Sci Rep* 12:5315.
- Shaman J, Day JF (2007). Reproductive phase locking of mosquito populations in
  response to rainfall frequency. *PLoS ONE* 2(3):e331.
- Shocket MS et al. (2020). Transmission of West Nile and five other temperate
  mosquito-borne viruses peaks at temperatures between 23 °C and 26 °C. *eLife*
  9:e58511.
- Tran A et al. (2013). A rainfall- and temperature-driven abundance model for *Aedes
  albopictus* populations. *Int J Environ Res Public Health* 10(5):1698–1719.
- Uelmen JA et al. (2023). Human biting mosquitoes and implications for West Nile
  virus transmission. *Parasites & Vectors* 16:2. CC BY 4.0.
- Unlu I et al. (2021). Do tigers hunt during the day? Diel activity of the Asian
  tiger mosquito, *Aedes albopictus*, in urban and suburban habitats of North
  America. *PLoS Negl Trop Dis* 15(8):e0009438. CC BY 4.0.
- Wilke ABB et al. (2023). Diel activity patterns of vector mosquito species in the
  urban environment: Implications for vector control strategies. *PLoS Negl Trop Dis*
  17(1):e0011074. Data used under CC BY 4.0.
- Yin Q et al. (2019). A field-based modeling study on ecological characterization
  of hourly host-seeking behavior and its associated climatic variables in *Aedes
  albopictus*. *Parasites & Vectors* 12:474. CC BY 4.0.
- Mushegian AA, Neupane N, Batz ZA, Mogi M, Tuno N, Toma T, Miyagi I, Ries L,
  Armbruster PA (2021). Ecological mechanism of climate-mediated selection in a
  rapidly evolving invasive species. *Ecology Letters* 24(4):698–707.
  doi:10.1111/ele.13686 (PMC8045958).
- Brady OJ et al. (2013). Modelling adult *Aedes aegypti* and *Aedes albopictus*
  survival at different temperatures in laboratory and field settings. *Parasites &
  Vectors* 6:351. doi:10.1186/1756-3305-6-351 (PMC3867219).
- Lounibos LP, Escher RL, Lourenço-de-Oliveira R (2003). Asymmetric evolution of
  photoperiodic diapause in temperate and tropical invasive populations of *Aedes
  albopictus*. *Ann Entomol Soc Am* 96(4):512–518.
- Urbanski J et al. (2012). Rapid adaptive evolution of photoperiodic response during
  invasion and range expansion across a climatic gradient. *Am Nat* 179(4):490–500.
- Schoch CL et al. (2020). NCBI Taxonomy: a comprehensive update on curation, resources
  and tools. *Database* 2020:baaa062. doi:10.1093/database/baaa062 (PMC7408187).
- Molaei G et al. (2006). Host feeding patterns of *Culex* mosquitoes and West Nile
  virus transmission, northeastern United States. *Emerg Infect Dis* 12(3):468–474.
  doi:10.3201/eid1203.051004 (PMC3291451).
- Molaei G et al. (2007). Host feeding pattern of *Culex quinquefasciatus* (Diptera:
  Culicidae) and its role in transmission of West Nile virus in Harris County, Texas.
  *Am J Trop Med Hyg* 77(1):73–81 (PMID 17620633).
- Molaei G et al. (2010). Vector-host interactions governing epidemiology of West Nile
  virus in Southern California. *Am J Trop Med Hyg* 83(6):1269–1282 (PMID 21118934).
- Olson MF et al. (2020). High rate of non-human feeding by *Aedes aegypti* reduces
  Zika virus transmission in South Texas. *Viruses* 12(4):453 (PMID 32316394).

Data:

- NEON (National Ecological Observatory Network). Mosquitoes sampled from CO2 traps
  (DP1.10043.001), RELEASE-2026. Used as cleaned in the neonDivData package: Li D
  et al. (2022). Standardized NEON organismal data for biodiversity research.
  *Ecosphere* 13(7):e4141. CC0.
- Chicago Department of Public Health. West Nile Virus (WNV) Mosquito Test Results.
  City of Chicago Data Portal, dataset jqe8-8r6s, as downloaded in November 2026.
  Used under the portal's terms of use; only weekly city-wide summaries are kept in
  this repository.
- Orange County Mosquito Control, Manatee County Mosquito Control District and
  Anastasia Mosquito Control District, Florida, with VectorBase. Entomological
  monitoring records, Zenodo (one record per district and year, for example
  doi 10.5281/zenodo.1217709). CC BY 4.0.
- Da Re D et al. (2024). VectAbundance: a spatio-temporal database of *Aedes*
  mosquitoes observations. *Scientific Data* 11. Data v0.1.5, Zenodo record 11486198,
  CC BY 4.0.
- Wright RE, Knight KL (1966). Effect of environmental factors on biting activity of
  *Aedes vexans* (Meigen) and *Aedes trivittatus* (Coquillett). *Mosquito News*
  26(4):565–578. Figure 2 read into `validation/data/human_biting.csv`; scan at
  doi 10.5281/zenodo.15943531, CC BY-NC-SA 3.0.
- Vaidyanathan R, Edman JD (1997). Sampling with light traps and human bait in
  epidemic foci for eastern equine encephalomyelitis virus in southeastern
  Massachusetts. *J Am Mosq Control Assoc* 13(4):348–355. Scan at
  doi 10.5281/zenodo.16157515, CC BY-NC-SA 3.0.
- Mitchell L (1982). Time-segregated mosquito collections with a CDC miniature light
  trap. *Mosquito News* 42(1):12–18. Tables 1 and 3 transcribed in
  `validation/data/mitchell1982_hourly.csv`; scan at doi 10.5281/zenodo.16700154,
  CC BY-NC-SA 3.0.
- ESA WorldCover 10 m 2021 v200. © ESA WorldCover project 2021; contains modified
  Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium.
  CC BY 4.0.
- Weather: ERA5 reanalysis and forecasts through Open-Meteo.

Abstract only:

- Bidlingmayer WL, Day JF, Evans DG (1995). Effect of wind velocity on suction trap
  catches of some Florida mosquitoes. *J Am Mosq Control Assoc* 11(3):295–301.
- Bump ER, Wimberly MC (2026). Hydrometeorological drivers of mosquito abundance in an
  urbanized region of central Oklahoma. *J Med Entomol* 63.
- Hoffmann EJ, Miller JR (2003). Reassessment of the role and utility of wind in
  suppression of mosquito host finding: stimulus dilution supported over flight
  limitation. *J Med Entomol* 40:607–614.
- Janousek TE, Olson JK (1994). Effect of a lunar eclipse on the flight activity of
  mosquitoes in the upper Gulf Coast of Texas. *J Am Mosq Control Assoc* 10.
- Lucas KJ et al. (2019). The impact of Hurricane Irma on population density of the
  black salt-marsh mosquito, *Aedes taeniorhynchus*, in Collier County, Florida.
  *J Am Mosq Control Assoc* 35.

Methods:

- Allen RG, Pereira LS, Raes D, Smith M (1998). *Crop evapotranspiration.* FAO
  Irrigation and Drainage Paper 56. Equations 47 and 52.
- Sun and moon positions: Meeus J, *Astronomical Algorithms*; low-precision lunar
  series from the *Astronomical Almanac*. Checked here against published Tampa
  sunrise and sunset times and 2024 moon phases.

Relevant but not obtained (so not relied on for any number): Bidlingmayer WL (1964),
The effect of moonlight on the flight activity of mosquitoes, *Ecology* 45:87–94;
Dow RP, Gerrish GM (1970), Day-to-day change in relative humidity and the activity
of *Culex nigripalpus*, *Ann Entomol Soc Am* 63(4):995–999; Rowley WA, Graham CL (1968), The
effect of temperature and relative humidity on the flight performance of female
*Aedes aegypti*, *J Insect Physiol* 14.
