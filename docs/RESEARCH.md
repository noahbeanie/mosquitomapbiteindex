# Research review: what would make the index reliable

This is the working plan for improving the model with openly available data. It
covers what was tested in the latest round, what the tests say is holding the model
back, what open data exists, and the experiments worth running next, in order.

The rule throughout: nothing goes into the model until it has been tested on sites
or years the model did not see, and has made the scorecard better
(`python validation/scorecard.py`). Negative results are recorded here so they are
not tried twice.

## 1. What was tested this round

### Peer-review round (Stages 1–3B)

| Candidate | Tested on | Result | Decision |
|---|---|---|---|
| Thermal smoothstep shutdown at Brière bounds (`relative_thermal`), overnight `compute_multi` parity, `calibrate_checkins.py` `hour_local` key, `climate_from_days(..., lat=)` | Unit tests (135 tests) & regression audits | Eliminated 0.50 floor artifact at −5 °C / 42 °C, fixed Southern Hemisphere diel symmetry and check-in calibration key bug | **Adopted** |
| Official NEON Domain Spatial Block CV (`D01–D20`) | 46 NEON sites, 6,078 site-nights | Exposed 25 site pairs <150 km (18 crossing site-KFold); between-site ranking dropped 0.05–0.13 under strict domain holdout | **Adopted** on scorecard |
| Poisson-deviance GBDT vs. 2-stage Hurdle GBDT (site-balanced + regularized) | 20-domain spatial CV + 14 unseen US town networks | Poisson degraded under 5-order-of-magnitude overdispersion (**Rejected**). 2-stage Hurdle GBDT cut unseen-town median level error **3.25 → 1.56 doublings**, improved NEON median site level error on floodwater/marsh/*Culex*, and lifted light-trap timing (+0.15 → +0.24 on refreshed weather) | **Adopted** (`abundance_trees.json`) |
| Split-conformal prediction intervals (`index_lo`/`index_hi`) | Nested 20-domain LODO CV on 0–10 index | Half-width ±4.06 pts on active nights; empirical LODO coverage **81.7 %** (target 80 %); unseen-town median MAE 1.97 pts | **Adopted** |
| Verbatim Mordecai 2017 Table A curves for `CONTAINER_TIGER` + asymmetric civil-twilight diapause + FIPS-keyed `container_range_updates.csv` | US latitudinal climate suite & unit tests | Fixed 62 % April spring suppression, 15 % winter floor, and radius spillover into adjacent counties | **Adopted** |
| Move 3 prairie *Aedes* (`campestris`, `spencerii`, `flavescens`) to floodwater + NCBI Taxonomy crosswalk (`ncbi_taxonomy_map.json`) + curated US HBI table (`us_hbi_literature.json`) | 163 taxa across NEON + 22 VecDyn networks | 130 species TaxIDs, 17 genus/complex IDs, 12 VecDyn source typos flagged; 11 primary PubMed HBI records curated | **Adopted** |
| Jev (`jev-1.14.0`) aerial-imagery feature discovery (106 USGS NAIP 1 m tiles) + surveyed relative elevation (HAND proxy) | 38 NEON high/low plot pairs, 5-fold NEON Domain CV, 14 unseen US towns LOTO CV | Within-site: elevation 84.2 %, Jev linear waterway 68.4 %, standing water 63.2 % vs. WorldCover 39.5 %. Domain CV: 0.421 → **0.609**. Unseen towns LOTO residual: **1.35 → 0.77** doublings median (mean 2.14 → 1.67) vs. MODIS greenness 1.04 | **Offline discovery verified** (next physical target: open DEM HAND + OpenET/irrigated contrast) |

### Earlier rounds

| Candidate | Tested on | Result | Decision |
|---|---|---|---|
| Split the standing-water guild into marsh mosquitoes and *Culex* | 46 NEON sites held out in turn; Chicago | Together they score what the lumped guild did (0.71 over the year, 0.71 ranking places) and better in the warm season (0.42 against 0.38). *Culex* alone ranks places at 0.83. Chicago's season: 0.44 to 0.57 | **Adopted** |
| Train *Culex* on Chicago's own counts, with a "town" flag | Chicago, years held out | Within a season 0.70, level with the calendar (0.69). No skill beyond the calendar or between years. Ranking of wildland sites fell 0.04 | Not adopted. One town cannot show that a town effect carries to another town |
| Land cover from the global 10 m map (ESA WorldCover): tree, open, crop, built-up, water, wetland within 5 km | NEON sites held out; two Florida districts | Ranking places moved by −0.04 to +0.04. The Florida level error stayed at 3.0 doublings | Not adopted |
| The same land cover within 1 km, to say which traps in a network catch more | 518 NEON trap locations, 71 Florida trap sites, 79 Chicago traps | Rank correlation 0.0 on held-out sites; no better in Florida or Chicago | Not adopted |
| Each NEON site's mix of land-cover classes from the US land-cover database, which separates wetlands | NEON sites held out | Before the guild split it helped the lumped standing-water guild rank places (+0.08). After the split the gain is gone (marsh +0.01, *Culex* +0.02): it had been telling marsh sites from *Culex* sites. Small mixed changes elsewhere | Not adopted |
| Mapped wetlands by type within 2 km (US National Wetlands Inventory) | NEON sites held out; two Florida districts; between traps | Marsh mosquitoes rank wildland places better (0.67 to 0.78) and *Culex* level error falls. Snowmelt ranking falls (0.80 to 0.71). Florida level error 3.0 to 2.9 doublings: one county much closer, the other much further | Not adopted. Real for marsh mosquitoes in wildland; does not carry to towns |
| A container-*Aedes* model learned from European ovitraps, in place of the hand-built chain | 32 European cells held out; one Florida series | In Europe: warm-season timing 0.64 against the chain's 0.33. In St Augustine: 0.56 against the chain's 0.59 | Not adopted. The gain did not carry to the one US series, and held-out European cells are often neighbours of training cells |

Then, with the index's purpose in mind (deciding when to be outside), the model
was put against counts of mosquitoes on people:

| Candidate or test | Tested on | Result | Decision |
|---|---|---|---|
| The evening curve against people being bitten | Quarter-hour biting counts of *Aedes vexans*, Ames, Iowa, 1965 | r 0.90; 45 % of the curve falls 15 to 60 minutes after sunset where 54 % of the bites did | Passes as it stands. No change |
| Weight of marsh mosquitoes | One collector and a CO2 trap side by side, Massachusetts, 38 nights | Measured 0.61 of the *Aedes* rate per trapped female; the model implied 0.20 | **Adopted**: the measured value |
| Weight of *Culex* | The same study | *Cx. salinarius* measured 0.78; the model implied 0.20 | **Adopted for that species**, once weights were made per species |
| Count every species in bites before training, instead of one weight per guild | 46 NEON sites held out; Chicago | Scores within 0.04 either way; *Culex* ranking 0.83 to 0.84, marsh ranking 0.67 to 0.71; Chicago within a season 0.57 to 0.65 | **Adopted.** Northern house *Culex* count 0.03, bird and frog feeders nothing, other *Culex* an assumed 0.31 |
| The container curve against reported bites | 6,143 outdoor bite reports, Catalonia | 64 % in the afternoon where the curve has 42 %; 12 % in the morning where it has 33 % | No change: people are outdoors more in the afternoon, so it cannot be scored. It does not support the morning peak |

Then the wider net, trap networks where people live (VecDyn):

| Candidate or test | Tested on | Result | Decision |
|---|---|---|---|
| The packaged model in towns across the country | Six networks so far: Salt Lake City, Las Vegas, Boise, and three Florida counties | *Culex* timing 0.54 to 0.75 in five of six. Flood timing fails in the dry West (0.06 to 0.18). Level off by a median of about 3 doublings, mostly too low; Salt Lake City 9 too low | Level in towns is the model's largest error, now measured in four states |
| Learn the level of a town from the other towns | Each network left out in turn; trees refitted on NEON plus the other five, with a town flag | Level error about 3 doublings either way: no gain. Timing median 0.35 to 0.45, with large gains in the dry West | Not adopted yet. Update with thirteen networks in nine states: level error 2.9 doublings as shipped, 2.2 learned from the other towns, down from 3.4 with six and 2.6 with nine. It is approaching the 2-doubling pass mark as networks are added. Timing 0.27 to 0.40 |
| What is around each trap: land cover within 1 km and 5 km, mapped wetlands within 2 km, climate, and the model's own level | 761 trap sites in thirteen town networks, each network held out in turn | One level for all towns leaves a median of 1.78 doublings at a site (2.49 as packaged). Land cover 1.70, with wetlands 1.49, with climate 1.75; none differs from one level beyond chance. Sites of an unseen network ranked at 0.15. Traps of one network differ by 1.2 doublings; networks differ by up to 12 | **Rejected.** The error is between towns, not between traps. With a fourteenth network (Norfolk County, Massachusetts) the town-trained trees score 2.4 doublings against 3.2 as shipped, against 2.2 with thirteen; 2.3 with every fetchable dataset in |

Then water that is not local rain (`water_source_test.py`, `river_input_test.py`):

| Candidate | Tested on | Result | Decision |
|---|---|---|---|
| Tides: the highest water of each day at the nearest NOAA gauge, measured and predicted, over the seven weeks before a night | Nine coastal town networks, years held out | Flood-mosquito timing changed by a median of −0.02 (measured) and −0.01 (predicted); the same tide read a year earlier did as well. Nothing at Lee County, where most traps sit beside tidal wetland | Not adopted. Could be hidden by marsh treatment after flooding tides, or by salt-marsh and freshwater species sharing a guild |
| River flow at the nearest US Geological Survey gauge, as its rank in that river's record, over the seven weeks before a night | 46 NEON sites held out; then 18 town series the trees had never seen | Flood mosquitoes at held-out NEON sites: timing over the year 0.65 to 0.69, in the warm season 0.43 to 0.52, ranking of places unchanged. Towns: median +0.04, better in 13 of 18, worse in 2 by 0.03 at most. South Bend 0.18 to 0.41, Toledo 0.48 to 0.60, Indianapolis 0.62 to 0.68 | **Adopted for the flood guild.** The river goes to the guild's weather-only trees; without a record nothing changes. Two level rows on the scorecard moved the wrong way by 0.03 and 0.10 and were accepted (SCIENCE.md 5.17) |
| The same for the other guilds | The same | *Culex*: nothing in towns, +0.02 in the warm season in wildland. Marsh mosquitoes: warm season 0.28 to 0.21 in wildland. Snowmelt: no change | Not adopted |
| The river given to both of the guild's sets of trees | The same | Same timing; held-out sites ranked 0.77 against 0.78 and the worst tenth placed 0.10 doublings further off. Level with the adopted form on the towns | Not adopted |
| River flow from the global flood model (GloFAS through Open-Meteo) in place of gauges | Town networks, years held out | Median gain 0.01. It follows the gauges loosely: 0.3 to 0.8 day to day, 0.48 at South Bend | Not adopted. No river input outside the United States yet |
| River flow in the dry West, where the idea came from | Boise, Salt Lake City, Las Vegas | Flood timing 0.11 to 0.12, 0.20 to 0.28, 0.17 to 0.22 | Small. Dams and canals run those rivers; irrigation itself is still unseen |

Then greenness from satellite, as a sign of irrigation (`greenness_test.py`):

| Candidate | Tested on | Result | Decision |
|---|---|---|---|
| Where: a place's mean summer greenness (MODIS NDVI, a square 10 km across, five summers), given to the trees that see the climate normals | 46 NEON sites held out; then town networks the trees had never seen | The dry towns are not green and did not move (Las Vegas 0.10, Salt Lake City 0.29; flood level 3.4 and 8.7 doublings too low after). Flood guild at held-out NEON sites: ranking 0.78 to 0.81, median level error 1.02 to 0.82. Flood guild in towns: closer in 10 networks of 13, much of it a shift most towns share. Over the whole catch a network sat 1.96 doublings from the other networks against 2.19 (a fall of 0.07 to 0.38); at single trap sites there was no change | Not adopted. It failed at what it was for, and the side gain is small and shows by one measure of two. City centres are less green than any NEON site in a wet climate, so the trees would be guessing there. The nearest a landscape input has come: worth another look at the level of single traps |
| The same for *Culex*, marsh and snowmelt mosquitoes; and a second number, the share of land that is well vegetated | The same | *Culex*: the same shared shift in towns, nothing at NEON sites. Marsh and snowmelt a little worse at NEON sites. The share added nothing | Not adopted |
| When: greenness now, its change over a month, and against the same weeks of other years | 18 town networks, years held out | Median change in timing −0.01 (flood), 0.00 (marsh), −0.02 (*Culex*); beat a year-earlier dummy in about half the networks | Not adopted. Greenness follows the season, which the model already has |

Then the species themselves (`tiger_mosquito_test.py`, `salt_marsh_tide_test.py`,
`human_biting_test.py`; the review that led to them is [SPECIES.md](SPECIES.md)):

| Candidate | Tested on | Result | Decision |
|---|---|---|---|
| A time-of-day curve for the Asian tiger mosquito, fitted to counts on people, with the response to temperature measured on people | People in New Jersey, Florida and Guangzhou, each scored on a curve fitted on the other continent; then four series the curve was never fitted to | On people the trap curve scored 0.42 to 0.73, worse than no curve at all (0.78 to 0.86). A curve fitted on the other continent: 0.70 to 0.86. The packaged curve on the series it never saw: median 0.72 against 0.68. It loses on the tiger mosquitoes of the Brownsville traps (0.69 against 0.78) and on bite reports from Catalonia (0.74 against 0.78) | **Adopted** for the tiger mosquito. For this index counts on people outrank traps |
| Which container mosquito a place has, if either: county records and range models (Monaghan et al. 2019) | What 24 town trap networks caught | Right about presence in 20 networks of 24, where "present wherever it is warm" was right in 14. Which species: rank correlation 0.91, mean error in the tiger share 0.18 | **Adopted.** It overstates the tiger mosquito at the northern edge of its range |
| The tiger mosquito scaled to bite as often in a day as the yellow fever mosquito | Fifteen cities | Nothing measured can test it. It cut the evening in tiger mosquito cities by 1.2 points and moved the scale's anchor by 0.9 | Not adopted. The two species' evening peaks are kept equal, which changes least that was not measured |
| Tides for salt-marsh *Aedes* alone | Manatee County (658 nights, 2.5 million *Ae. taeniorhynchus*) and St Augustine (82 nights), years held out | Timing changed by −0.07 and −0.04 at Manatee and by −0.02 and −0.09 at St Augustine. The same tides read a year early did as well | Not adopted. The salt-marsh mosquito is the part of the flood guild the model explains least at Manatee, and the tide at the gauge is not what is missing |
| A later evening peak for *Culex* and *Anopheles* in the north | Landings on people near Chicago (46 and 44 mosquitoes); the hourly catches of the two southern cities and of Toledo | The landings peaked 70 minutes after sunset; the curves are busiest 5 minutes before. Moving the *Culex* peak there costs 0.01 and 0.05 in the South and gains nothing at Toledo. The flood curve was 15 minutes off | Not adopted. A collecting window that closed at 9:30 PM cannot place the peak |

Tests of the model itself were added too, and are now part of the scorecard:

| Test | What it showed |
|---|---|
| Two Florida mosquito control districts, CO2 traps where people live | Timing carries to towns: 0.32 to 0.59 night to night, and 0.35 to 0.69 beyond the calendar in five cases of six. Level does not: the model is 3 to 4 doublings too high in Orange County and 1 to 3 too low in Manatee County |
| St Augustine BG-Sentinel traps | First US count for container *Aedes*: the chain times them at 0.59, no better than temperature alone (0.67) |
| European ovitraps (VectAbundance) | First test outside the US: the chain follows the year (0.89) and ranks places (0.70), but inside the warm season it adds nothing to temperature (0.33 against 0.40) |
| Hourly catches at Toledo, Ohio, 1980 | First hourly data from the north. The Florida-fitted curves fit poorly: r from −0.51 (*Aedes vexans*) to 0.65 |

A review of the species themselves is in [SPECIES.md](SPECIES.md): which of the 120
species in the town records matter, what times each, and where a species sits in a
group that does not fit it.

## 2. What is holding the model back

In order of how much each costs, with the evidence.

**1. Where: the level of a place.** This is the largest error by a wide margin.

- Orange and Manatee counties are 150 km apart with much the same weather. Their
  CO2 traps catch 17 and 887 *Culex* a night. The model predicts about the same for
  both.
- Inside one network the traps differ 11-fold (Orange), 30-fold (Manatee) and
  4-fold (Chicago) between the 10th and 90th percentile trap.
- A NEON site the model has not seen is placed within about one doubling at the
  median and 2.6 at the worst tenth.
- Three landscape sources have now been tried: the global 10 m land-cover map, the
  US land-cover classes at NEON's trap locations, and mapped wetlands by type. Only
  wetlands showed anything, for marsh mosquitoes at wildland sites, and none of the
  three moved the level in the Florida districts. Manatee County's traps sit beside
  tidal marsh, a setting no NEON site has, so nothing trained on NEON can know what
  it does. Level in towns has to be learned from trap networks in towns.

**2. Trap counts are not bites.** The index is meant to say how badly people are
bitten. Everything it has been trained and tested on is mosquitoes in a trap.

- Species differ enormously in how readily they bite people. In Connecticut 93 % of
  *Culex pipiens* blood meals were from birds only and 0.5 % from humans; none of 30
  *Cx. restuans* meals were human (Molaei et al. 2006). Those are the two species in
  Chicago's traps. Southern *Culex* and all the *Aedes* bite people far more.
- The model has one assumed discount for the whole *Culex* guild (a trapped *Culex*
  counts a third of a flood mosquito). It should differ by species and region.
- Two small studies of mosquitoes on people are now in use: one for the evening
  curve, one for the weight of marsh mosquitoes. There is still nothing for
  southern *Culex*, snowmelt or container mosquitoes, and nothing that ties the
  scale as a whole to bites.

**3. Time of day outside the South.** The curves are fitted to hourly catches in
Miami-Dade and Brownsville.

- At Toledo the catch of *Aedes vexans* is low at dusk, high all night and highest
  before dawn, the reverse of the curve. *Culex pipiens* peaks after midnight.
  Snowmelt-type *Aedes* are already at their busiest in the first hour sampled,
  before sunset.
- Against that, human biting counts at Ames, Iowa (Wright and Knight 1966) match
  the packaged curve at 0.90. A light trap catches poorly in twilight, so the two
  may not disagree about mosquitoes, and for this index the biting counts are the
  ones that matter. The question is now open only for the other kinds.
- Landings on people near Chicago (Uelmen et al. 2023) agree with the flood curve
  to 15 minutes and put *Culex* and *Anopheles* 75 minutes later than their curves.
- In Alaska the model puts too much biting in the daytime (30 % of the catch
  against 19 %).

**4. Which summer nights.** 0.27 (marsh) to 0.63 (snowmelt) against a ceiling near
0.97. Ten more weather variables did not help. The skill that exists does carry to
towns: in the Florida districts the model knows which nights run above or below
normal for the time of year at 0.35 to 0.69, in five cases of six.

**5. Container *Aedes*.** Now placed by a county table and given each species' own
hours (section 1). Where it has been tested the hand-built chain is a temperature
curve and little more. The table says where a species has been reported, not how
common it is, so the northern edge of the tiger mosquito's range is counted nearly
in full. How much the guild counts beside the others is assumed.

**6. Places weather cannot describe.** Irrigated desert cities (Phoenix reads near
zero in July), tidal salt marsh, and anywhere with mosquito control.

## 3. Open data found

Found by three literature and data surveys. "Reachable" means this environment can
download it today; the rest need a host allowed in the environment's network
settings, or a request to the owner.

### Trap data, United States

| Source | What it holds | Status |
|---|---|---|
| Florida district files on Zenodo (CC BY 4.0) | Orange 2012–17, Manatee 2012–16, Hernando 2014–17, South Walton 2014–17, Anastasia 2004–16 with BG-Sentinel 2014–17. One row per trap-night and species | In use: Orange, Manatee, Anastasia BG |
| VecDyn (VectorByte, Notre Dame) | About 27 US series. CO2 traps: Manatee FL 2003–2020, Ada County ID 2007–2023, Salt Lake City, Riverside CA, Las Vegas, Suffolk VA. Unbaited light traps: Iowa 1969–2017, Fargo, North Dakota, Chicago suburbs | Needs `vectorbyte.crc.nd.edu` allowed. 50 rows per request; no licence stated. Fargo-Moorhead (2011–2017) is listed, but the service returns no rows for any of its datasets. Not every series is a count of the catch: the Florida Keys series is one species (*Deinocerites cancer*), and two small Iowa datasets are corn flea beetles; traps that recorded fewer than three species are not scored. Thirty of the 332 datasets are an earlier upload of another; only the latest is used. Boise's 2017 is there twice with different row counts; a dataset is passed over when most of its collections are in a larger one. Where a collection has one date it is the day the trap was set (checked against the district files for Orange County and Anastasia). The bait label is per dataset and can be wrong: Orange County's files say light only before May 2015. On 11 November 2026 the service began refusing every request; the harvester stops at a refusal, and the rest (Manatee 2005 and 115 datasets above the size limit) needs a bulk export |
| Florida Keys data papers (CC0) | Marathon 2018–21: 2,003 CO2 light-trap and 592 BG-trap nights with explicit zeros. Key West BG-Sentinel 2010–20. Vaca Key, Big Pine Key, Key Largo back to 1998 | Marathon series scored zero-shot (`independent_cohorts_test.py`). Other Keys papers not scored this round |
| St Joseph County, Indiana, 1976–1997 (Zenodo, CC0) | 78,839 rows, 45 species, mostly unbaited light traps | Reachable |
| Norfolk, Virginia, trap counts, 2015 on | Coastal town with tidal marsh | Needs the city portal allowed; columns unconfirmed |
| Edmonton 1990–2023 and Winnipeg 2015 on | Long northern-plains series. Winnipeg has no species or trap coordinates | Portals need allowing; a Winnipeg mirror on GitHub is reachable |
| Washington DC 2016–18, San Diego County, coastal Connecticut 2019–20 | Smaller town series, some with BG-Sentinel and gravid traps | Portals or Dryad need allowing |
| Kalmouni et al. 2024, Maricopa County | Hourly rotator-trap catches of *Culex tarsalis* in an irrigated desert | Journal supplement, not yet opened |
| New York City 311 "Mosquitoes" complaints; Baton Rouge service requests | Not trap data: when people complain | Portals need allowing |
| MMCD Twin Cities annual TAB reports | Yearly district-mean CO2 catches by group; species tables for a few traps. Nightly maps prohibit scraping | Partial: PDFs public; no automatic trap-night download |
| California VectorSurv / CalSurv | Agency trap export; public maps of detections; open-data portal with registration | Needs account. Gateway needs an agency login; open-data portal needs email verification |
| CDC ArboNET West Nile tables | County-year and state-year human cases; non-human activity flag, not counts | Available (`fetch_arbonet.py`) |
| Not open | Maricopa, Harris and Miami-Dade county series; landing-rate counts; hourly data from northern sites | Request to the owner |

### Species: where they live and how they behave

| Source | What the model could take from it |
|---|---|
| Monaghan et al. 2019, *PLoS Comput Biol* (CC0) | Every contiguous-US county with a record of each species and a presence probability: *Ae. aegypti* reported in 291 counties, *Ae. albopictus* in 1,568. **In use** (`mosquitomap/ranges.py`): it replaced "present wherever it is warm" |
| Unlu et al. 2021 (New Jersey, Florida); Yin et al. 2019 (Guangzhou) | *Ae. albopictus* counted on people round the clock. **In use**: the tiger mosquito's time-of-day curve and its response to temperature |
| Uelmen et al. 2023 (Chicago suburbs) | The minute at which landings of each kind peaked in the evening. In use as a check: northern *Culex* and *Anopheles* come about an hour later than their curves |
| Gorris et al. 2021 suitability maps for seven *Culex* species (GitHub) | Which *Culex* a place has, so human-biting weights can differ by species |
| Molaei et al. 2006; Kilpatrick et al. 2006 | Human share of blood meals by species, and its rise from 4 % in June to 28 % in September for *Cx. pipiens* |
| Mitchell 1982 (Toledo), in use; Wright and Knight 1966 (Ames, human biting counts by quarter hour, figures to digitise) | Hourly activity at 41–42° N |
| Trueman and McIver 1986 (Algonquin Park, CO2 ramp traps every 30 minutes, 22 species including *Coquillettidia perturbans* and *Ae. communis*) | The only hourly source found for marsh and snowmelt mosquitoes. Abstract only so far |
| Bidlingmayer, Day and Evans 1995 | The wind response, now read in full: catch halves at 0.5 m/s at the trap, per species in its Table 3 |
| Field et al. 2022 | *Cx. pipiens* enters diapause when days are 13.5 h or shorter and it is 20 °C or cooler |
| Hamer et al. 2014; Provost 1952 | Flight range: *Cx. pipiens* 1.15 km on average, 90 % within 3 km; salt-marsh *Aedes* 20 miles. Sets the radius for landscape inputs by guild |
| Geery and Holub 1989 (Cook County) | Rain flushing storm-drain larvae: 7–17 mm removes 22–34 %, 22 mm 45 %, over 100 mm 85–91 % |

### The landscape around a point, queryable without a key

| Source | Measures | Status |
|---|---|---|
| ESA WorldCover 10 m, global | Eleven cover classes | Tested this round; not useful on its own |
| US National Wetlands Inventory | Wetland polygons by type within a radius | Needs `fwspublicservices.wim.usgs.gov` allowed |
| Height above nearest drainage (GLO-30 HAND), global | How low the ground sits relative to water: where it floods | Reachable; the reader written this round can read it |
| JRC Global Surface Water | Permanent and seasonal open water, 1984–2021 | Reachable |
| US Geological Survey stream gauges | Daily flow of the nearest river | **In use** for flood mosquitoes. The service is due to be replaced; the requests will need moving |
| Global Flood Awareness System river discharge, through Open-Meteo | Modelled daily river flow anywhere, forecast months ahead | Tested; follows gauges too loosely to carry the signal |
| Soil Data Access (SSURGO) | Drainage class, hydric soils, ponding frequency | Needs a host allowed |
| NLCD | Wetland classes, impervious surface, tree canopy | Needs `www.mrlc.gov` allowed |
| Sentinel-2 greenness and water index | Irrigation shows as greenness the climate cannot explain | Reachable; needs cloud masking. The coarser MODIS greenness was tested first and did not mark the dry towns' water |
| MODIS greenness (NDVI, 250 m, every 16 days) from the Oak Ridge DAAC subsets service | How green the land around a point is, 2000 on, anywhere | Tested, not adopted. Slow (about ten seconds a request), and its certificate needs a current `certifi`. Summer values for every place tested are in `validation/data/` |
| NOAA CO-OPS tide predictions and measured water levels | Tidal flooding of salt marsh | Tested on nine coastal networks: no signal |
| Population density (HRSL) | How built-up, how many people | Reachable |

Worth knowing: the Census data API has needed a key since May 2026; the old USGS
water services, which the river input now uses (`mosquitomap/usgs.py`), are being
switched off in early 2027 and the requests will have to move to their successor;
soil-moisture and vegetation
services from NASA need a login; and the free weather service the model uses
allows about 10,000 request-units a day, which fourteen years of daily weather for
150 places exceeds several times over.

## 4. The programme

Each item names its data, its test and the mark it has to reach before anything is
adopted.

**1. Learn level from towns.** Wetlands were tested and did not pass (section 1).
*Data:* the VecDyn CO2-trap series, now reachable, with the wetlands, tidal marsh
and built-up share around each trap as inputs. *Test:* each network left out in
turn. *Pass:* a left-out network is placed within 2 doublings.

**2. More places where people live.** *Data:* the VecDyn CO2 series from six more
towns in four climates. *Test:* each network left out in turn; timing, and level
after the landscape inputs of item 1. *Pass:* timing above 0.5 in each; then train
on them and require that held-out networks are placed within 2 doublings.

**3. From mosquitoes to bites.** Begun: see section 1. *Data still needed:* landing
counts for southern *Culex* (Florida districts take them daily; they have to be
requested), blood-meal shares by species; the *Culex* suitability maps to say which
species a place has; 311 complaints as a check on the whole. *Test:* does weighting each guild by its human-biting share
bring the index closer to complaints, city by city and week by week? *Pass:* higher
rank correlation with complaints than the unweighted index.

**4. Time of day in the north.** *Data:* digitised Wright and Knight biting counts;
the Algonquin Park series if it can be obtained; NEON day and night traps.
*Change to test:* let the daytime level depend on the height of the sun, and give
northern guilds their own dusk timing. *Pass:* the Alaskan day-share error halves,
the Iowa biting curve is matched, and the two-city fit does not get worse.

**5. Container *Aedes*.** Presence from the county table and the tiger mosquito's
own hours are in (section 1). *Data:* BG-Sentinel series from St Augustine, the
Keys, Washington and VecDyn; European ovitraps; counts on people for the yellow
fever mosquito, whose curve is still a trap curve. *Changes to test:* a level for
the northern edge of the tiger mosquito's range, where the table counts it nearly
in full and traps catch almost none; a learned model trained on the European and US
series together. *Pass:* better than temperature alone on every US series held out.

**6. *Culex* in towns and rain.** *Data:* Chicago's 20 seasons; the measured
flushing of catch basins by rain. *Change to test:* a flushing term that removes
larvae after heavy rain. *Pass:* a positive between-years score in Chicago on years
held out, where every model so far scores zero or below.

**7. Summer nights.** Train on single traps and their surroundings once item 1 has
shown which landscape inputs carry weight. *Pass:* warm-season timing above 0.5 for
every guild.

**8. Dry places and coasts.** Tides, river flow and satellite greenness have been
tested (section 1): tides gave nothing, the river helps on rivers that flood and not
in the dry West, and the dry towns are not green. Their mosquitoes come from marsh
and standing water beside a lake or a wash. *Still to try:* open water and its
changes through the year (JRC Global Surface Water, or the water index from
Sentinel-2), and lake level where there is a lake. Salt-marsh species scored on
their own did not follow the tide either (section 1). With four dry towns, any of these can be
tested for timing but not for level. *Pass:* a positive score in each place where
the model now reads flat.

## 5. How a change is judged

1. State what the change should improve and what it must not harm.
2. Test it with a script in `validation/` on sites, networks or years held out.
3. Rerun the validation scripts it touches, then `python validation/scorecard.py`.
4. Keep the change only if its target improves by more than 0.02 and nothing it was
   meant to leave alone falls by more than 0.02.
5. Save the scorecard with `--save`, and record the result in section 1 above,
   whichever way it went.

## 6. Recent experimental log (4-phase validation campaign)

- **Adopted — Latitude-invariant Hurdle Container *Aedes* Hybrid (`validation/phase3b_container_benchmark.py`, `validation/train_container.py`, `mosquitomap/data/container_trees.json`).**
  Stripping raw northern `CLIMATE_FEATURES` and `day_length` from European VectAbundance ovitrap training and supplying rolling weather + biological `tiger_diapause_gate(lat, doy)` + mechanistic container ODE state into a 2-stage Hurdle GBDT blended 50/50 geometrically with `sim["container_tiger"]` lifted held-out European warm-season timing from 0.27/0.33 to **0.48**, between-years 0.26 to **0.60**, and between-cells ranking 0.63/0.70 to **0.71**, while transferring strictly zero-shot across the Atlantic to St. Augustine, FL BG-Sentinel traps at **0.75** timing (vs 0.64 temperature alone, beyond-calendar **0.20 → 0.49**). Scorecard: +2 better, 0 worse across 99 metrics.
- **Adopted — 5-Tile 6 km Aerial Metro Rosettes (`validation/phase2_metro_rosette.py`, `mosquitomap/data/habitat_priors.json`).**
  Scoring 5-tile rosettes (center + N/S/E/W at 6 km, 75th-percentile aggregation) zero-shot across all 14 unseen CO2 town networks reduced overall median level error from 1.56 to **1.44 doublings** and arid-West mean error from 3.20 to **2.48 doublings** (humid median 1.53 → 1.34d, zero humid overshoots). Expanded across 141 dense-urban & arid-West US anchor metros (Riverside `oasis` 0.15 → 0.86, cutting packaged *Culex* error −6.8 → −4.9d; Boise within ±0.4d across all 3 guilds).
- **Adopted — PubMed + TypeSafe Jev Literature Grounding (`validation/phase3a_jev_literature.py`, `validation/data/us_hbi_literature.json`, `validation/taxonomy.py`).**
  Triaged 57 PubMed abstracts via TypeSafe Jev (79k input tokens) and added 9 verified primary US peer-reviewed studies (20 total records), including 3 additional paired HLC-vs-CO2 evaluations (PMIDs 36593496, 21205394, 15264622), CA/NY/NJ/VT/NC blood-meal datasets (PMIDs 22897051, 19941600, 26453283, 8360893), and AZ/SC diel series (PMIDs 39213461, 20836813). Added `Culiseta morsitans = 0.02` (100% avian).
- **Rejected — Long-memory hydrology, thermal GDD brood clocks, synoptic night anomalies, and seasonal harmonics on 4-guild NEON trees (`validation/phase1_timing_features_benchmark.py`).**
  Across 8 ablations evaluated strictly via 5-fold NEON Domain-Block CV + 14 unseen towns, synoptic anomalies (`t_anom_14`, `dtr_7`) improved town floodwater timing (+0.039) and marsh ranking (+0.024) and 180d/365d water balance lifted marsh ranking (+0.089), but every tested feature set diluted warm-season tree splits on at least one guild (`marsh` or `floodwater`, −0.01 to −0.04) due to collinearity across 46 NEON sites. None were promoted into `mosquitomap/learned.py`.
- **Diagnostic (not promoted) — Two-date spring-wet vs late-dry Sentinel-2 Jev pilot (`validation/phase2b_seasonal_wetdry_pilot.py`, 40 NEON sites).**
  Dual-date Sentinel-2 10 m/px `permanent_wetland` correlated strongly with OOF weather residuals (+0.626 *Culex*, +0.552 floodwater, +0.489 marsh), validating hydrologic permanence detection, while 6 m/px Esri NaturalColor 5-tile rosettes remained stronger (+0.720 nationwide) for production habitat scoring.
- **Validated (held back to preserve zero-shot holdout) — Joint wildland + town 2-stage Hurdle GBDT (`validation/track1_joint_town_benchmark.py`, 5-fold whole-town-held-out CV across 14 US towns + 5-fold NEON Domain CV).**
  Unlike the old pre-Hurdle log-L2 model (which stalled at 2.3–2.4 doublings on towns), training our 2-stage Hurdle GBDT jointly on 46 NEON sites + held-in towns lifted strictly unseen-town median timing from **0.358 → 0.458** (+0.100; **0.493** with an explicit `is_town` flag) and cut unseen-town level error by **−0.38 doublings** (2.09 → 1.71d, p90 5.50 → 4.60d). A 75/25 wildland/joint geometric blend captured +0.040 unseen-town timing and −0.22d level error while lifting NEON floodwater (0.684 → 0.704), snowmelt (warm 0.623 → 0.638, rank 0.762 → 0.771), and *Culex* (0.652 → 0.657). Held back from `abundance_trees.json` intentionally so all 14 US CO2 municipal networks remain a strictly zero-shot holdout benchmark until a second independent municipal cohort is added.

## 7. Validation strengthening (v1.0.1, no model change)

This round only measures the frozen v1.0.1 package. Trees, habitat priors, and
scorecard history were left alone. Downloads sit in git-ignored `validation/cache/`.

### CDC ArboNET West Nile virus

Public CSVs behind the CDC historic-data dashboards give county-year and
state-year human cases for 1999–2025. Neuroinvasive cases are the outcome.
The county files flag non-human activity; they do not publish mosquito, bird,
or veterinary counts.

June–September mean packaged *Culex* catch was scored at one point per state
(contiguous US + DC, 2004–2025, n = 941 state-years) and at 260 counties
(population ≥ 250,000, plus the most populous county in each state). Spearman
intervals are percentile bootstraps (1,000 resamples).

| Comparison | Spearman | 95% bootstrap interval |
|---|---:|---|
| State incidence vs *Culex* | 0.036 | −0.030 to 0.105 |
| State incidence vs temperature | 0.037 | −0.028 to 0.105 |
| County-sample incidence vs *Culex* | −0.002 | −0.028 to 0.025 |
| County-sample incidence vs temperature | 0.139 | 0.113 to 0.165 |
| Within-state median, *Culex* | 0.175 | 47 states |
| Within-county median, *Culex* | 0.149 | 259 counties |

Pooled across places and years, the *Culex* signal does not track neuroinvasive
incidence. Temperature does a little better at county level. Within a state or
county, year-to-year *Culex* ranks have a modest positive median correlation.
A single weather point is a coarse stand-in for a state or large county, and
cases are counted by residence.

Reproduce: `python validation/fetch_arbonet.py` then
`python validation/arbonet_culex_test.py`. Results:
`validation/results/arbonet_culex_test.json`.

### Independent trap cohorts

| Source | Availability | Scored? |
|---|---|---|
| MMCD Twin Cities | Partial. Annual PDFs and dashboards; maps prohibit scraping | No trap-night series |
| California VectorSurv | Needs account. Gateway: agency login. Open-data portal: registration and email verification | No |
| Lee, Manatee, Orange, Anastasia | Public, already on existing scorecards | Not reused as a new cohort |
| Florida Keys Marathon, Murray 2022, CC0 | Available, automatic CSV | Yes, zero-shot |

Keys CO2 light traps, 400 nights, 2018–2021:

| Guild | Timing | Beyond calendar | Level (doublings) | Temperature alone |
|---|---:|---:|---:|---:|
| Floodwater | 0.58 | 0.31 | +1.32 | 0.50 |
| Marsh | 0.01 | 0.03 | +3.08 | 0.06 |
| *Culex* | 0.24 | −0.05 | +5.26 | 0.20 |

The model was not trained on this series. *Culex* level is the large miss:
the packaged catch sits about five doublings above the bite-weighted trap mean.

### Error breakdown

`validation/results/error_breakdown.json` and `error_breakdown.md` split the
existing town scorecard by latitude, coarse climate, and guild, and re-score
kept nightly means by season and wet/dry × hot/cool year type.

The five largest patterns in that file:

1. Town level error is worst in the arid West (median |level| 1.94 doublings);
   Salt Lake City floodwater is 6.34 doublings too low.
2. Timing is weakest at 32–40° N (median 0.25) and for marsh mosquitoes
   (median 0.25). Las Vegas marsh timing is −0.14.
3. Chicago between-years *Culex* remains negative (−0.09). Season-mean trap
   catch falls with summer rain (Spearman −0.28); the model rises (+0.34).
4. Fourteen other network–guild pairs have opposite rain–catch signs. The
   largest gaps are Boise floodwater, Las Vegas marsh, Salt Lake marsh and
   floodwater, and Riverside *Culex*.
5. Nightly absolute level error is largest in spring (median 1.74 log2 units).
   Dry/cool years have the largest median |level| among year types (1.93).

### Check-in calibration readiness

`validation/checkin_calibration.py` fits a binned and isotonic map from the
0–10 index to reported bite levels. It refuses to fit below 250 rows. The unit
test uses labelled synthetic rows. No real check-in file is in this repository,
so no real calibration is reported.

### Complaints and landing rates as a bite proxy

Open 311 or mosquito-control series with a mosquito-specific category were
scored weekly against the frozen hourly index
(`validation/complaints_index_test.py`). Complaints are a noisy proxy.

| Place | Index all weeks | Unweighted catch | Calendar | Temperature |
|---|---:|---:|---:|---:|
| New York City complaints | 0.54 | 0.04 | 0.30 | 0.29 |
| Baton Rouge requests | 0.03 | 0.01 | 0.06 | 0.30 |
| New Orleans complaints | 0.28 | 0.24 | 0.11 | 0.09 |
| Miami-Dade requests | 0.26 | 0.21 | 0.19 | 0.30 |
| Miami-Dade landing rates | 0.27 | 0.12 | 0.37 | 0.20 |

Bite weighting beat unweighted catch in four of the five series. Baton Rouge
request totals rose across years and followed temperature, not the index.
Miami-Dade landing rates followed the calendar more than the index. Details:
`validation/results/complaints_index_test.md`.
