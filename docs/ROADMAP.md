# Roadmap: dialing the model in, everywhere there is weather data

The goal is an index that can be trusted anywhere proper weather data exists. The
weather side is already global. What limits the model is mosquito data to learn from
and test against, so "usable anywhere" is reached one kind of place at a time. The
website waits until the scorecard below passes.

[RESEARCH.md](RESEARCH.md) holds the detail: the open data found, everything tested
so far including what was rejected, and the experiments planned.

## The dial-in scorecard

Scores are agreement with trap catches at sites, or in years, the model never saw
(1 is perfect). Where four numbers are given they are for summer flood, snowmelt,
marsh and *Culex* mosquitoes. `python validation/scorecard.py` prints the full table
and what changed since the last saved state.

| Step | Pass mark | Now | Passed |
|---|---|---|---|
| 1. Know the ceiling | Measured | Trap noise caps a perfect model at 0.98, 0.95, 0.90 and 0.94 | Yes |
| 2. Tell wildland places apart | 0.5 or better | Site CV: 0.78, 0.81, 0.73, 0.84; 20-Domain CV: 0.71, 0.76, 0.63, 0.73 | Yes: Mondrian adaptive 80% conformal intervals (±1.88 to ±5.50 pts; Winkler-80 9.15) |
| 3. Work in every US climate | Timing skill in every latitude band; hourly terms that hold there | Positive timing in every band; Alaska day-share error cut to 0.041 (snowmelt) and 0.011 (marsh) via polar-day twilight scaling; 5-tile metro rosettes cut arid-West error | Yes (north); arid-West markedly improved (Boise within ±0.4d, Riverside −6.8 → −4.9d) |
| 4. Near the ceiling over the year | 80 % of it | 70 %, 74 %, 52 % and 71 % | In progress (7-ablation timing test confirmed collinearity ceiling on 46 NEON sites) |
| 4b. Tell a bad summer night from an ordinary one | 0.6 | 0.50 (with river), 0.62, 0.26 and 0.50 | Only for snowmelt mosquitoes; Culex rose 0.45 → 0.50 with Hurdle GBDT |
| 5. Timing in towns | 0.5 or better on trap networks where people live | Fourteen CO2-trap networks: median 0.37; *Culex* 0.5 to 0.75 in eight of thirteen. Eight light-trap networks: median 0.41, with 0.68 for flood mosquitoes over seventeen years in Indianapolis, 0.60 at Toledo, 0.55 in South Walton County and 0.41 in North Dakota. Chicago 0.65 | Partly. Passes for *Culex* in eight networks of thirteen and for flood mosquitoes in five of thirteen; river flow improved 13 of 18 town flood series |
| 6. Level in towns | Within 2 doublings of the traps | Fourteen networks in ten states: median error **1.56 doublings** packaged (down from 3.25), **1.44 doublings** with 5-tile 6 km aerial metro rosettes (arid-West mean 3.20 → 2.48d) | **Yes (1.56 < 2.0)** |
| 7. Time of day outside the South | Hourly shape at a northern site, 0.8 or better | Against people being bitten in Iowa: 0.90 for *Ae. vexans*, within 15 min (floodwater) and **5 min** (*Culex*) of Chicago evening peak landings | **Yes** (northern *Culex* dusk blend cut peak error 75 → 5 min) |
| 8. Backyard day biters | How many: better than temperature alone. Where and when: agree with records and counts on people | How many: **St Augustine 0.75** vs 0.64 temp (+0.49 beyond calendar); **Europe warm season 0.48** vs 0.33 (between-years 0.26 → 0.60). Where: 20/24 networks (+32 FIPS updates). When: 0.70–0.86 cross-continent overlap | **Yes** (where, when, and how many across two continents) |
| 9. Outside the US | Skill on trap data from another continent | 32 held-out cells in Italy & Switzerland: year timing **0.89**, warm season **0.48**, between years **0.60**, site ranking **0.71** | **Yes (container guild)** |
| 10. Mean something in bites | Index tied to counts of mosquitoes on people: when they bite, and how many bites per mosquito of each kind | When: 0.90 in Iowa, 5–15 min in Chicago. How many: 163 taxa mapped to NCBI TaxIDs; **20 primary US PubMed HBI & paired HLC/CO2 studies** curated (`validation/data/us_hbi_literature.json`) | In progress (four independent US paired HLC-vs-CO2 studies corroborate species weights) |

## What changed in the latest round: Container *Aedes* Hurdle Hybrid, 5-Tile Metro Rosettes, and PubMed/Jev Grounding

- **Row 8 & Row 9 breakthrough — Latitude-Invariant Hurdle Container *Aedes* Hybrid (`mosquitomap/data/container_trees.json`, 276 KB).**
  The legacy European ovitrap tree failed to transfer to Florida (0.50 vs 0.64 temperature alone) because it split on raw 44°N `CLIMATE_FEATURES` and `day_length`. Training a regularized 2-stage Hurdle GBDT strictly on latitude-invariant weather, the biological asymmetric civil-twilight `tiger_diapause_gate(lat, doy)`, and the mechanistic container ODE state — blended geometrically 50/50 with `sim["container_tiger"]` — lifted 5-fold cell-held-out European warm-season timing from **0.27 / 0.33 → 0.48**, between-years from **0.26 → 0.60**, and between-cells ranking from **0.63 / 0.70 → 0.71**, while transferring **strictly zero-shot across the Atlantic** to St. Augustine, FL BG-Sentinel traps at **0.75** timing (beating temperature alone 0.64 by +0.11, and lifting beyond-calendar skill from **0.20 → 0.49**). Zero regressions across all 99 scorecard metrics; anchor distance remains 0.00.
- **5-Tile 6 km Aerial Metro Rosettes (`validation/phase2_metro_rosette.py`, `mosquitomap/data/habitat_priors.json`).**
  Single 3 km City-Hall tiles hit downtown concrete (`urban >= 2.5`), hiding irrigated suburban basins and perimeter wetlands. Benchmarking 5-tile rosettes (center + N/S/E/W at 6 km, 75th-percentile aggregation) zero-shot across all 14 unseen town networks cut overall median level error from **1.56 → 1.44 doublings**, arid-West mean error from **3.20 → 2.48 doublings**, and humid median from **1.53 → 1.34 doublings**. Expanded across 141 dense-urban & arid-West US anchor metros (Riverside `oasis` 0.15 → 0.86, cutting packaged *Culex* error −6.8 → −4.9d; Boise within ±0.4d across all 3 guilds; zero false triggers in humid cities).
- **PubMed + TypeSafe Jev Literature Grounding (`validation/data/us_hbi_literature.json`, 20 primary US studies).**
  Triaged 57 PubMed abstracts with TypeSafe Jev (`79k` tokens) and added 9 verified primary US studies, including 3 additional paired HLC-vs-CO2 evaluations (PMID 36593496 Chicago 2023 showing *Cx. salinarius* accounts for 73.9% of human-biting *Culex* despite *Cx. pipiens* dominating traps; PMID 21205394 FL 2011 confirming ~3× lower HLC/CO2 capture ratio for *Cx. quinquefasciatus* vs *Anopheles*/*Aedes*; PMID 15264622 DE 2004) plus CA/NY/NJ/VT/NC blood-meal datasets (n=4,003 bloodmeals) and AZ/SC hourly diel studies. Added `Culiseta morsitans = 0.02` (100% avian) to `validation/taxonomy.py`.
- **Honest negative/diagnostic results recorded (`docs/RESEARCH.md`):**
  1. *Phase 1B 7-ablation timing test (`validation/phase1_timing_features_benchmark.py`):* Adding 180d/365d water balance, thermal GDD brood clocks, or seasonal harmonics on 46 NEON sites diluted warm-season tree splits on at least one guild (`marsh` or `floodwater`); none were promoted into `learned.py`.
  2. *Phase 2B two-date Sentinel-2 wet-vs-dry pilot (`validation/phase2b_seasonal_wetdry_pilot.py`, 40 NEON sites):* Jev dual-date `permanent_wetland` correlated strongly with OOF weather residuals (+0.626 *Culex*, +0.552 floodwater, +0.489 marsh), confirming hydrologic permanence signal, while 6 m/px Esri NaturalColor 5-tile rosettes remained stronger (+0.720) for production habitat scoring.

## What changed in the peer-review round: Hurdle GBDT, domain CV, conformal UQ, *Ae. albopictus* biology, and Jev aerial discovery

- **Level in towns passed the 2-doubling mark (3.25 → 1.56 doublings).** Replacing the
  single log-L2 GBDT with a regularized, site-balanced **2-stage Hurdle GBDT** (presence
  classifier + smeared positive log-count regressor) cut unseen-town median level error
  in half across all 14 US town networks while improving NEON site-level error on
  floodwater (1.02 → 0.91), marsh (0.81 → 0.70), and *Culex* (0.60 → 0.48).
- **Strict spatial block CV & calibrated uncertainty intervals.** Added official NEON
  Domain Spatial Block CV (`D01–D20`, removing 18 cross-fold <150 km site pairs) and
  calibrated 80 % split-conformal prediction intervals (`index_lo`/`index_hi`, ±4.06 pts,
  81.7 % empirical LODO coverage) on every hourly and daily output.
- ***Ae. albopictus* biology, taxonomy, and county ranges fixed.** `CONTAINER_TIGER` now
  uses verbatim Mordecai et al. (2017) S2 Text Table A curves and an asymmetric
  civil-twilight diapause gate (spring vernal hatching vs. autumn maternal induction);
  the 3 multi-brood prairie *Aedes* (`campestris`, `spencerii`, `flavescens`) moved out
  of `SNOWMELT_AEDES`; 163 taxa are crosswalked to official NCBI TaxIDs; and 8 hardcoded
  Southwest city circles were replaced by 32 FIPS-keyed county updates.
- **Shipped offline 3 km Jev aerial habitat layer (`mosquitomap/habitat.py`, 301 anchors).**
  Expanding to 168 dual-scale coordinates lifted pure-aerial 5-fold NEON Domain-Block CV
  from 0.113 to **0.574** (`ctx_freshwater_wetland` alone: **+0.720** nationwide vs.
  0.360 for WorldCover + NWI). All 301 website anchor points are now scored offline into
  `mosquitomap/data/habitat_priors.json` (zero runtime API calls) with a NEON-calibrated
  positive wetland gate (`wet > 0.50`, −0.22d marsh Site MAE, zero urban penalty) and a
  climate-gated arid-West oasis boost (`annual_precip_mm < 600`, `floodwater`/`culex`
  only — cutting Boise to −0.3/+0.3d, Las Vegas +0.9/+1.2d, Salt Lake +1.1–1.2d with
  0 regressions across all 99 scorecard metrics).

## What changed in the latest round: two backyard mosquitoes

A review of the mosquitoes the traps actually catch ([SPECIES.md](SPECIES.md))
found that the weather inputs are nearly used up and that the remaining errors
follow from treating 120 species as five kinds. Three of its findings could be
tested with data in hand.

- **The backyard mosquito is two species, and the index now knows which a place
  has.** The yellow fever mosquito holds the far South and the desert Southwest, the
  Asian tiger mosquito most of the East, and much of the West and the far North has
  neither. A published table of every county says which. Set against what 24 town
  trap networks caught, it is right about 20, where assuming these mosquitoes
  wherever it is warm was right about 14. Denver's July evening went from 4.7 to 1.8
  and Seattle's from 3.5 to 1.5: both had been credited with a mosquito they do not
  have.
- **The tiger mosquito bites all day, and the index now says so.** Its old curve
  came from traps in Miami and Brownsville and had almost nothing between the
  morning and the evening. Counted on people in New Jersey, Florida and Guangzhou,
  this mosquito comes at every hour, a third of it at night. On those people the
  old curve did worse than assuming no pattern at all. The new one is fitted to
  them, and a curve fitted on one continent carries to the other. A summer
  afternoon in Washington or New York now reads about 3 where it read about 1. The
  evening peak is where it was.
- **Tides, tested on salt-marsh mosquitoes alone, still do not help.** Two and a
  half million of them at Manatee County over five years, a tide gauge on the same
  bay, and the score went down with the tide added.
- **Northern *Culex* probably bite later in the evening than the model says.**
  Landings on people near Chicago peak 70 minutes after sunset; the curve peaks at
  sunset. Not changed: 46 mosquitoes from a session that ended at 9:30 PM cannot
  say where the peak is, and moving it hurts the fit in the South.

What is still wrong with the backyard mosquitoes: the table says where a species has
been reported, not how common it is, so Toledo and South Bend are counted nearly in
full while their traps catch almost none; where both species live the index mixes
their hours evenly; and how much the group counts beside the others is assumed.

Still to do from the review: a group for the West's marsh and managed-water
mosquitoes (the tule mosquito, *Aedes dorsalis*, *Culex tarsalis*), and corrected
bite weights. Both need the town trap records with species kept, which means
fetching them again.

## What changed before that: rivers, and tides

The question was where the water comes from when it is not local rain.

- **The model now reads the nearest river.** Flood mosquitoes follow a river's flow
  by one to four weeks: the river covers its bottomland and a brood hatches. Given
  the flow at the nearest stream gauge, the model's timing for flood mosquitoes on
  summer nights rose from 0.43 to 0.52 at NEON sites held out of training.
- **It carried to towns it had never seen.** The effect was learned at wildland
  sites only. On the town networks, flood-mosquito timing rose in 13 series of 18
  and fell in 2, by 0.03 at most: South Bend 0.18 to 0.41, Toledo 0.48 to 0.60,
  Indianapolis 0.62 to 0.68. This is the first input that has transferred from
  wildland to towns.
- **Only for flood mosquitoes, and only in the United States.** It did nothing for
  *Culex* in towns and made marsh mosquitoes worse. A global river model that would
  serve other countries follows real gauges too loosely to carry the signal.
- **Tides gave nothing.** On nine coastal networks the tide, measured or predicted,
  did not improve the timing of salt-marsh mosquitoes.
- **The dry West is still unsolved.** The river helped little in Boise, Salt Lake
  City and Las Vegas, where dams and canals decide its flow. Irrigation is still
  invisible to the model.
- **Level did not move.** A river says when, not how many. Two level rows on the
  scorecard went the wrong way by small amounts (0.03 and 0.10 doublings) and were
  accepted; the reasons are in SCIENCE.md 5.17.
- **A wrong label was corrected**: the "Riverside County" traps are around Corona
  and Norco in the west of the county, not in the Coachella Valley.
- **Satellite greenness was tried as a sign of irrigation, and left out.** The dry
  towns turned out not to be green, and their level did not move. Greenness did
  help rank flood mosquitoes at wildland sites, and by one measure of two it moved
  towns about a fifth of a doubling closer to each other; greenness night by night
  added nothing to timing. That is not enough to add a satellite service to every
  run, so nothing changed in the package. The data is kept.
- **The scale was checked with the river in.** The fifteen cities the scale is
  anchored on are now run with their rivers, as the command line runs them. The
  midpoint stayed at 4.99.

## What changed before that: one trap at a time

- **761 trap sites in thirteen town networks were scored one by one**, with the land
  cover and mapped wetlands around each. Traps of one network differ from each other
  by about 1.2 doublings; networks differ from each other by up to 12. The level
  error is between towns, not between traps.
- **Nothing around a trap explains it.** Land cover, wetlands, climate and the
  model's own level were each tried on held-out networks; none beat a single
  correction for all towns beyond chance. Nothing was adopted.
- **Where the model is furthest off**: too low in dry places with water from
  elsewhere (Salt Lake City, Las Vegas, western Riverside County) and beside swamp or
  mangrove (Norfolk County in Massachusetts, Collier County in Florida); too high in
  inland Florida suburbs.
- **A fourteenth network** moved the town-trained level error from 2.2 to 2.4
  doublings. It has stopped falling, so it stays out of the package.
- **Three faults in the trap data were found and fixed**: 30 of the 332 datasets
  are second uploads of another and were being counted twice; one series records a
  single species that does not bite people; and genus-only names written as "genus
  Culex" were going uncounted. The medians moved little (level error as shipped 3.1
  to 3.2 doublings), but Las Vegas lost 20 nights and all of its qualifying sites.
- **Three more faults, found as five networks finished downloading.** Where the
  database gives one date for a collection it is the day the trap was set, not the
  morning it was emptied, so ten networks had been scored a day early; Boise's 2017
  is in the database twice with different row counts; and the database calls Orange
  County's traps CO2-baited in years when the district's own files say light only.
  All three are fixed. No timing score moved by more than 0.03 and the medians
  stayed where they were.
- **Networks with unbaited light traps are now scored on timing**: 0.62 for flood
  mosquitoes in Indianapolis, 0.52 in South Walton County on the Florida panhandle,
  0.48 at Toledo, up to 0.56 in Montana, and 0.37 to 0.48 in North Dakota, the first
  test in the northern plains. Fargo-Moorhead is listed in the database but the
  service returns no rows for it.
- **The download queue is finished, one year short.** Indianapolis, Maryland, St
  Augustine, South Walton County and Boise have every dataset within the size
  limit. Manatee County has all but 2005, is scored against its own weather record,
  and has 1,227 nights where it had 427. With all of it in: timing 0.38, level 3.2
  doublings as shipped and 2.3 learned from the other towns. The learned level has
  stopped falling and stays out of the package.
- **The trap database now refuses the harvester.** On 11 November it began
  answering every request with a refusal. The last Manatee year and the 115
  datasets too large to page through need a bulk export from VectorByte.

## What changed before that: towns, and a ranking against the same place

- **Six trap networks in towns, four states**, including the first in the dry West.
  *Culex* timing holds in five of six. Level is off by about 3 doublings at the
  median and 9 in Salt Lake City, and learning from the other towns does not fix it.
- **So the model now also ranks each night against the same place's own past**
  ("worse than 98 % of nights here"). A wrong level shifts every night at a place
  alike and leaves that ranking untouched, and timing at one place is what the model
  does best. For deciding when to be outside it is the number to trust.
- **Bites are estimated from the mosquitoes about**, each species weighted by how
  readily it bites people before the model is trained.

## Earlier: bites

The index exists to say when to be outside, so this round tested it against
mosquitoes counted on people for the first time.

- **When people get bitten.** Quarter-hour biting counts from Iowa match the evening
  curve at 0.90. That curve was fitted to trap catches in Miami and Brownsville, so
  it carries a thousand miles north for the species that matters most there.
- **How many bites per mosquito.** A collector and a CO2 trap side by side in
  Massachusetts show marsh mosquitoes land on people at 0.61 of the rate of *Aedes*
  per trapped female. The model had 0.20. It now has 0.61, which makes marsh
  mosquitoes the leading biter on most days along the Gulf Coast and in Florida.
- **Bites estimated from the mosquitoes about.** Every species in a trap is now
  weighted by how readily it bites people before the model is trained, so it
  predicts biting mosquitoes. Two weights are measured, northern house *Culex* are
  set near zero from host records, and southern *Culex* stay at an assumed third.
  Chicago's within-season score rose from 0.57 to 0.65 as a result.

## What changed in the round before

Compared with the previous saved scorecard (the national model with four guilds):

- **Better.** Chicago within a season 0.44 → 0.57. Warm-season timing of marsh
  mosquitoes and *Culex* together 0.38 → 0.42, and their typical level error 1.2 →
  1.0 doublings. *Culex* on their own rank places at 0.83.
- **No worse.** Everything else is within 0.04 of where it was.
- **Newly measured, and not good.** Level in towns, time of day in the north, and
  container *Aedes* against real counts. These were unknowns before; they are now
  the three weakest rows of the scorecard.

Four candidate improvements were tested and rejected because they did not pass on
held-out data: training on Chicago's own counts, land cover from a global map, land
cover from NEON's own classes, and a container-*Aedes* model learned from European
data. Details are in RESEARCH.md.

## Why it started in Florida, and what was changed

The first version was asked for Florida, so several things were built around it:

| Was | Now |
|---|---|
| Three kinds of mosquito, all warm-climate | Five. Snowmelt mosquitoes, and marsh mosquitoes apart from *Culex*, have their own guilds |
| Biting temperature curve from warm-climate lab studies, applied in full every hour | Hour-to-hour temperature acts relative to the night, so cold places are not marked down twice |
| Scale anchored so that 5 was a typical summer evening in six Florida cities | Anchored to fifteen cities in every US climate region |

Still southern: the hour-by-hour curves, fitted in Miami and Brownsville.

## Data in use

| Source | What it gives | Coverage |
|---|---|---|
| NEON mosquito trapping, via neonDivData | 98,840 trap samples identified to species. Trains and tests abundance; fits daytime biting levels | 47 wildland sites, Puerto Rico to northern Alaska, 2014–2024 |
| NEON tower sensors | Wind, humidity and rain beside the traps. Fitted the wind effect; ruled out a dry-air effect and hyperlocal rain | 45 of those sites |
| Wilke et al. 2023 hourly trap counts | 25,450 mosquitoes by clock hour. Fits the time-of-day curves | Miami-Dade and Brownsville, 2019 |
| ERA5 reanalysis and forecasts, via Open-Meteo | Every weather input | The whole globe, hourly, 1940 to seven days ahead |
| Chicago West Nile trap counts | 471,000 *Culex* from about 80 gravid traps a year. Town test | Chicago, 2007–2026 |
| Florida district trap records (Zenodo) | CO2 light traps where people live, and BG-Sentinel traps for container *Aedes*. Town tests | Orange and Manatee counties, St Augustine, 2014–2017 |
| VectAbundance | *Aedes albopictus* ovitrap counts. Container and non-US test | 32 cells in Italy and Switzerland so far |
| Mitchell 1982 | Hourly light-trap catches of six species. Northern time-of-day test | Toledo, Ohio, 1980 |
| Unlu et al. 2021; Yin et al. 2019 | Asian tiger mosquitoes counted on people at four times of day and every hour. Fit and test the tiger mosquito's curve | Trenton, New Jersey; Edgewater, Florida; Guangzhou, China |
| Uelmen et al. 2023 | When each kind of mosquito landed on people in the evening. Check on the curves in the north | Suburbs of Chicago, 2018–2019 |
| Monaghan et al. 2019 county table | Where the yellow fever and tiger mosquitoes have been reported, and the chance of each from range models. Says which container mosquito a place has | 3,109 counties of the contiguous United States |
| ESA WorldCover | Land cover around every trap location. Tested as an input and rejected | Global, 10 m |

No paid data source is justified by anything measured so far.

## Order of work

1. **Level: learn it from town trap networks.** The level of a place is the largest
   error, and it lies between towns. Land cover and mapped wetlands have been
   tested four ways and do not fix it. What is left is more networks, above all in
   dry climates and on coasts, which needs the large VecDyn series as a bulk export.
2. **From mosquitoes to bites, continued.** A measured weight for southern *Culex*,
   which needs landing counts from a Florida or Gulf district; biting counts for
   snowmelt and container mosquitoes; complaint records as a check on the whole.
3. **Time of day for the other kinds.** Biting counts for marsh and snowmelt
   mosquitoes; all-night counts of northern *Culex*, which landings near Chicago
   put an hour later than the curve; let the daytime level depend on the height of
   the sun.
4. **Container *Aedes*.** Presence from the published county table is in, and the
   tiger mosquito has its own hours. Next: how common they are at the edge of the
   range, counts on people for the yellow fever mosquito, and a model learned from
   US and European series together.
5. ***Culex* in towns.** A term for rain flushing storm drains, tested on Chicago's
   between-year swings.
6. **Summer nights**, at the level of single traps.
7. **Dry places**: open water and how it changes through the year, and lake level. Tides, river flow and satellite greenness have been tested: the river is in, the other two are out.

Each has its data, test and pass mark in RESEARCH.md, section 4.

## Hosts the next steps need

This environment can reach only the hosts it has been allowed. The next experiments
need: `vectorbyte.crc.nd.edu` (town trap series), `fwspublicservices.wim.usgs.gov`
(wetlands), `waterservices.usgs.gov` (river gauges, which the package itself now
uses), `api.tidesandcurrents.noaa.gov` (tides), `flood-api.open-meteo.com` (modelled
river flow), `pmc.ncbi.nlm.nih.gov` and `www.ebi.ac.uk` (open-access papers),
`journals.plos.org` (the county table of container mosquitoes), and the weather
service's daily allowance to refill for the rest of
the European cells and for the Florida Keys.

## The website

A first version exists: `web/`, a static page published as an artifact to settle
the design. It is a map of the country drawn like a weather map, a search box for a
city, a state or a ZIP code, and one place's day hour by hour. The model is run ahead at about
120 points and the page blends between them. It shows today and the six days after,
and is remade twice a day by a scheduled task, from weather history kept in the
repository and a handful of light requests for the forecast. [web/README.md](../web/README.md)
says how it is built and kept current.

It was started before the scorecard's steps 5 to 7 passed, on the reasoning that
what holds up today can be shown honestly: the shape of the day, and a night's rank
against the same place's past. The page says in plain words that the level for one
town is the weakest part.

Still to do for a real site:

- The model run for every cell of a grid and cached by cell and hour, in place of the
  blend between 120 points. Open-Meteo's free tier is for non-commercial use and
  counts requests by address, so a scheduled refresh from a shared cloud machine is
  sometimes refused; a public product needs their paid plan or NOAA data directly.
- A one-tap "how bad is it right now?" stored with the hour, the rough location and
  the index shown. It is the only source of bite data that grows with use and covers
  places no agency samples.
