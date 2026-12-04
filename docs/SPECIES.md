# The mosquitoes themselves: what each kind does, and where the model's groups do not fit

The model sorts mosquitoes into five groups by where they breed and gives each
trapped female a weight for how readily it bites people (SCIENCE.md 2 and 3.7).
This note asks whether that is good enough: which species matter, what the
literature says times each one, and where a species sits in a group whose logic
does not fit it.

**How far to trust it.** The species tables come from four literature reviews run
in November 2026. Journal articles on PubMed Central were opened and read; most
extension and mosquito-control-district pages could not be opened from this
environment and are known only from search-result snippets. Each fact carries a
tag: **[P]** a paper that was opened, **[s]** a snippet, **[?]** from memory and
unverified. Two papers that could change the model were then read again in full
and are marked **[read]**. Three of the six mismatches in section 3 have since
been tested (the first, third and fifth), and the first changed the model. Each of
those entries ends with what happened.

## 1. Which species matter

`validation/species_inventory.py` ranks every species in the town trap records by
its share of the catch, taken inside each network and averaged over 22 networks.

- 120 named species were caught. **7 make up half the average catch, 23 make up
  nine tenths, and 32 all but a twentieth.**
- By the model's groups: flood mosquitoes 37 %, *Culex* 35 %, marsh and pond 20 %,
  snowmelt 1 %, container 1 %, nothing the model counts 6 %.

| Species | Model's group | Bites per trapped female | Share of catch | Networks where it is 1 % or more | Most of the catch at |
|---|---|---|---|---|---|
| *Aedes vexans* | flood | 1.00 | 14.2 % | 13 | Indianapolis (66 %) |
| *Culex nigripalpus* | *Culex* | 0.31, assumed | 12.0 % | 7 | Manatee County (71 %) |
| *Culex tarsalis* | *Culex* | 0.31, assumed | 6.0 % | 7 | Las Vegas (42 %) |
| *Coquillettidia perturbans* | marsh | 0.93, measured | 5.9 % | 9 | Norfolk County (53 %) |
| *Aedes trivittatus* | flood | 1.00 | 5.5 % | 5 | Columbus (48 %) |
| *Anopheles crucians* | marsh | 0.93, assumed | 4.8 % | 9 | Orange County (24 %) |
| *Culex erythrothorax* | *Culex* | 0.31, assumed | 4.7 % | 3 | western Riverside County (84 %) |
| *Culex pipiens* | *Culex* | 0.03, from host records | 4.5 % | 9 | Iowa (29 %) |
| *Culiseta melanura* | marsh | 0.02, from host records | 4.0 % | 6 | Suffolk (61 %) |
| *Aedes atlanticus* | flood | 1.00 | 2.7 % | 4 | St Augustine (46 %) |
| *Aedes dorsalis* | flood | 1.00 | 2.5 % | 2 | Salt Lake City (45 %) |
| *Culex erraticus* | *Culex* | 0.31, assumed | 2.2 % | 7 | Maryland (20 %) |
| *Aedes taeniorhynchus* | flood | 1.00 | 2.0 % | 4 | Lee County (25 %) |
| *Culex quinquefasciatus* | *Culex* | 0.31, assumed | 1.9 % | 5 | Orange County (20 %) |
| *Psorophora columbiae*, *Ps. ferox* | flood | 1.00 | 1.9 % each | 7 each | Manatee; Norfolk County |
| *Aedes infirmatus* | flood | 1.00 | 1.6 % | 4 | Hernando County (19 %) |
| *Culex salinarius* | *Culex* | 1.2, measured | 1.5 % | 5 | Maryland (9 %) |

One caution about the last column of the model's worst towns. Western Riverside
County's catch is 84 % one species and Salt Lake City's is 45 % another, and
section 3 shows that neither behaves like the group it is counted in.

## 2. What the literature says, group by group

### Flood and salt-marsh mosquitoes

Eggs are laid on damp ground and hatch when it floods. What does the flooding
differs, and that is the point.

| Species | Where | What floods the eggs | Adults; when they bite | Flight | Evidence that it is not local rain |
|---|---|---|---|---|---|
| *Ae. vexans* | Everywhere | Rain in the East and South; river rise and snowmelt on big floodplains; irrigation and river in the dry West [P][s] | 10 to 14 days after flooding when warm; dusk, night, dawn | 8 to 16 km | Floods set the peaks on the Dyje River [s]; Utah's irrigated meadows are "principally vexans" [s] |
| *Ae. trivittatus*, *Ae. atlanticus*, *Ae. infirmatus*, *Ps. ferox*, *Ps. ciliata* | East of the Rockies; the Southeast | Local summer rain on woodland pools [P][s] | About a week; by day in woods, and at dusk | Stay near the site | None found: these follow rain |
| *Ps. columbiae* | Southeast to the plains | Rain, or the flooding of rice fields [s] | Larvae 3 to 5 days; any hour | Mostly under 1 km | Arkansas: larvae after each flood application [s] |
| *Ae. sticticus* | Northern river valleys | River flood, from snowmelt or summer storms; rain is minor [P] | Main spring brood, more with each flood; dusk | To 10 km | Swedish and Czech outbreaks follow floods [P][s] |
| *Ae. taeniorhynchus*, *Ae. sollicitans* | Atlantic and Gulf salt marsh, mangrove | Spring tides and wind tides first, rain second [P][s] | Broods about fortnightly; evening and night | 3 to 8 km, 30 to 40 with wind | Northeast Florida, 17 years: rain not a significant predictor [s]. San Diego: tide the strongest factor [s] |
| *Ae. dorsalis* | West, northern plains, Pacific coast | Coast: the highest tides. Salt Lake: snowmelt pools first, then irrigation and other managed water, about ten broods a season [P][s] | Under two weeks; day and early evening | Mostly under 3 km, to 30 | King tides gave 16 times the larvae at one California marsh [s] |
| *Ae. nigromaculis*, *Ae. melanimon* | West and plains | Irrigation turns on pasture; the autumn flooding of managed wetlands and rice [P][s] | As little as 4 days in heat; ten or more broods; day and night | To 16 km or more | "A new brood with each irrigation" [s]. California's rain falls in the cool season and does not drive summer mosquitoes [P] |
| *Ae. squamiger* | Coastal California | Autumn and winter high tides with the first winter rain [s] | One brood, adults late February to June; by day | 16 to 32 km | Timed by winter tide and rain [s] |

### *Culex* and *Culiseta*

| Species | Where it breeds | What moves its numbers | Season | How readily it bites people |
|---|---|---|---|---|
| *Cx. nigripalpus* | Freshly flooded grassy ditches and pools, Florida and the Gulf [s] | Rain: females hold their eggs through drought and lay after heavy rain [P] | Scarce January to June, abundant July to early winter [P] | Low measured share of blood meals (2.7 % in Baton Rouge [P]); feeds on birds in winter and spring, mammals July to October [P]. Moderate in the wet season, rare in the dry |
| *Cx. tarsalis* | Irrigated fields, rice, managed wetlands [P] | Irrigation: 2.7 times as many for ten times the irrigation; rain not significant [P] | One July peak in northern California; two peaks in the deserts [P] | 0.2 % of blood meals statewide in California, 5 % in urban southern California; mammal feeding rises from under 10 % to over 30 % in September and October [P] |
| *Cx. erythrothorax*, the tule mosquito | Inside dense cattail and tule marsh [P] | How much marsh there is. Numbers rise with wetland cover and fall with rain and irrigation [P] | About May to October [s] | Bites mammals hard near the marsh and is a recorded neighbourhood nuisance; 99.5 % stay within 0.5 km and none were found beyond 2 km [P] |
| *Cx. pipiens* | Catch basins, storm drains [s] | Hot dry spells raise it; heavy rain lowers it [s] | Builds to late summer; stops as days shorten | Rare to moderate: 0.2 to 16 % of blood meals, rising from 4 % in June to 28 % in September in one study [P] |
| *Cx. quinquefasciatus* | Foul water, gutters, containers [P] | Low flow concentrating foul water [?] | All year in the South | 0.4 to 7 % of blood meals; about half in Tucson [P][s] |
| *Cx. salinarius* | Vegetated fresh to brackish pools [s] | Flooding of those pools [?] | Spring to autumn | Readily: 53 to 82 % of meals from mammals [P]; three quarters of the *Culex* landing on people around Chicago though a thousandth of the *Culex* trapped there [read] |
| *Cx. erraticus* | Permanent vegetated ponds [?] | Permanent water [?] | Peak July to October [P] | Moderate: about half to two thirds of meals from mammals [P] |
| *Cx. restuans*, *Cx. stigmatosoma*, *Cx. territans*, *Cx. peccator* | Pools, foul water, ponds | | | Hardly at all: birds, frogs and reptiles [P] |
| *Culiseta melanura* | Underground pockets in cedar and maple swamp [s] | Swamp water level [?] | Two broods in the north [s] | Rare: 90 to 99 % birds in the north [P] |
| *Culiseta inornata* | Cold ground pools [s] | Cool-season water | Spring and autumn, with almost none in summer in California [P] | Rare: 99 % cattle and horses [P] |

### Marsh and pond mosquitoes

| Species | Where it breeds | What moves its numbers | Season | How readily it bites people |
|---|---|---|---|---|
| *Coquillettidia perturbans*, the cattail mosquito | Permanent cattail marsh, larvae fixed to the roots [P] | Permanent water. In Manitoba the rain and warmth of the fortnight before made no difference; a warmer night raised the catch by 1.43 times a degree [P] | One brood in the north, late June to mid July; two or three overlapping ones in Florida [P][s] | Aggressive |
| *Anopheles crucians* | Acid cypress swamps and ponds, the Southeast [P] | Permanent water; no link to rain or temperature in Miami [P] | All year in Florida | Moderate, outdoors; mostly deer and livestock [P][s] |
| *An. quadrimaculatus* | Lake edges, backwaters, rice [P] | Water level: a lake that rose a metre was followed by more larvae and adults [P] | Spring and autumn peaks | Moderate to aggressive, and badly under-caught: a CO2 light trap took 15 % or less of the landing rate [P]; *Anopheles* were 20 % of landings on people around Chicago and about 1 % or less of what the districts' traps caught [read] |
| *An. punctipennis*, *An. walkeri* | Streams and woodland pools; marsh | Rain for the first; marsh level for the second [P][?] | Spring to autumn | Moderate |
| *Mansonia titillans*, *Ma. dyari* | Roots of floating water lettuce and hyacinth, Florida and the Gulf [s] | How much floating plant there is | Late summer and autumn | Aggressive (*titillans*) |
| *Uranotaenia* | Ponds | | | Never: earthworms, leeches and frogs [P] |

### Snowmelt and spring woodland mosquitoes

- One brood from eggs that hatch at snowmelt holds for the woodland and tundra
  species. Adults come three to six weeks after the melt [P][s].
- "Gone by midsummer" holds only for the short-lived ones. In New Hampshire 98.5 %
  of *Ae. abserratus* and *Ae. punctor* were caught before 1 July, but 39 % of
  *Ae. excrucians* and *Ae. stimulans* after it [P]. *Ae. canadensis* bites June
  to September and hatches again after very heavy summer rain [P][s].
- Three formerly on the model's snowmelt list (*Ae. campestris*, *Ae. spencerii*,
  and *Ae. flavescens*) have several broods on the prairies and have now been moved
  out of `SNOWMELT_AEDES` into floodwater (`validation/taxonomy.py`). All 163 recorded
  taxa are mapped to official NCBI Taxonomy IDs in `validation/data/ncbi_taxonomy_map.json`,
  and US vertebrate blood-meal literature grounding is recorded in
  `validation/data/us_hbi_literature.json`.
- In the Arctic the hatch is at ice-out and development takes 21 days at 11 °C and
  10 days at 19 °C; a thaw two weeks earlier moved emergence from 15 June to
  1 June [P]. No activity below 8 °C or above 6 m/s of wind [s].
- Time of day. In forest, landings on people in Sweden were fairly even through
  the day, with peaks at sunset and sunrise; in the open there was little by day
  [P, abstract]. Under continuous daylight the peak is near solar noon and follows
  temperature [s]. Half-hourly curves for five of these species exist for Ontario
  (Trueman and McIver 1986) and have still not been obtained.

### Container and tree-hole mosquitoes

| Species | Where | What moves its numbers | When it bites | People |
|---|---|---|---|---|
| *Ae. albopictus*, the Asian tiger mosquito | 40 states; north to coastal Connecticut and Long Island; near zero where the coldest quarter averages below −2 °C [P] | Rain, and containers people keep filled; commoner in dry spells where yards are watered [P, abstract] | **Through the day.** Section 3 | Half its blood meals are human in New Jersey [P]; "the primary cause of service requests" there [P] |
| *Ae. aegypti* | Florida, the Gulf, Texas, Arizona, 26 to 28 California counties [s] | Domestic containers and storm drains; irrigation carries it through rainless months [P] | Peaks at 7 to 8 am and 7 to 8 pm, some activity all 24 hours (Miami and Brownsville) [P] | Strongly human-biting; 90 % stay within about 300 m [P] |
| *Ae. triseriatus*, *Ae. japonicus*, *Ae. sierrensis* | Eastern forest; 33 states; the Pacific coast | Tree holes and tyres; rock pools and catch basins; tree holes filling in late autumn | By day, in woods | Local nuisances |

**The traps this project relies on barely see them.** A BG-Sentinel trap catches
3 to 33 times as many *Ae. albopictus* as a CO2 light trap [P, abstracts]. In our
records the whole container group is 0.7 % of the catch. Around Knoxville *Ae.
albopictus* was 77 % of the host-seeking females at 44 urban sites [P]. So in
eastern and southern cities the mosquito most likely to bite someone in a yard by
day is one this project has almost no counts of.

## 3. Where the model's groups do not fit

**1. The backyard day biter's curve is the wrong shape for most of the country.**
[read] The model's container curve was fitted to hourly trap catches in Miami and
Brownsville, which are *Ae. aegypti*: two peaks, near sunrise and before sunset,
and almost nothing at midday. North of the Gulf the container mosquito is *Ae.
albopictus*. Unlu et al. (2021) had the same collectors sweep a net around
themselves in shaded yards at four times of day:

| Share of the *Ae. albopictus* caught | Sunrise | Solar noon | Sunset | Midnight |
|---|---|---|---|---|
| New Jersey, 808 mosquitoes | 21 % | 46 % | 19 % | 13 % |
| Florida, 202 mosquitoes | 34 % | 27 % | 24 % | 15 % |
| The model's container curve at the same four times | 31 % | 5 % | 59 % | 4 % |

The model tells someone in a shaded yard in New Jersey that midday is nearly free
of these mosquitoes, when it was the worst of the four times. This is the part of
the index people would use most, and it can be tested and fixed with data in hand:
an *albopictus* curve beside the *aegypti* one, chosen by which species a place
has.

*Tested, and the model changed (SCIENCE.md 5.19).* A second study, in Guangzhou,
counted this mosquito on people every hour: peaks after sunrise and two hours
before sunset, biting all day between them, and 31 % of the catch at night. On the
people of both studies the old curve did worse than no curve at all (0.42 to 0.73
against 0.78 to 0.86). A curve fitted to people on one continent scored 0.70 to
0.86 on the other. The tiger mosquito now has its own curve and its own response to
temperature, and a published county table says which of the two species a place
has, if either: it is right about 20 of 24 trap networks, where assuming the guild
wherever it is warm was right about 14. Denver and Seattle no longer have a
container guild. The table overstates the tiger mosquito at the northern edge of
its range, and where both species live the index can only mix their hours.

**2. The dry West's mosquitoes are not waiting for rain.** Three of the commonest
western species are tied to water that is managed or permanent:

- *Cx. erythrothorax* lives in permanent tule marsh, falls when it rains, and stays
  within half a kilometre. It is 84 % of the western Riverside County catch, and
  the model counts it with rain-pool and storm-drain *Culex*. A catch like that
  says a trap stands beside a marsh. It says little about a street two kilometres
  away.
- *Ae. dorsalis*, 45 % of the Salt Lake City catch, hatches about ten times a
  season on snowmelt and then irrigation and managed wetland water.
- *Cx. tarsalis*, *Ae. nigromaculis* and *Ae. melanimon* follow irrigation.

This is the same conclusion the river and greenness tests reached from the other
side (SCIENCE.md 5.17, 5.18): no weather input will time these. What might is the
irrigation season, canal and river gauges, and maps of open water and marsh.

**3. Salt-marsh mosquitoes follow the tide, and the test of tides could not see
it.** The tide test (5.17) scored the whole flood group at each coastal network,
salt-marsh and freshwater species together, and found nothing. The literature is
clear that *Ae. taeniorhynchus* and *Ae. sollicitans* hatch on spring tides. The
Florida district files keep the species of every collection, so the test can be
rerun for *Ae. taeniorhynchus* alone at Manatee County and St Augustine.

*Tested, and still nothing (SCIENCE.md 5.17).* At Manatee County, 658 nights and
two and a half million *Ae. taeniorhynchus*, the tide at Port Manatee changed
held-out timing by −0.07 (measured) and −0.04 (predicted), and the same tides read
a year early did as well. St Augustine gave −0.02 and −0.09 on 82 nights. The
species does hatch on spring tides. What reaches a district's traps is evidently
decided by other things as well: larvicide put on the broods, rain on the high
marsh, and flights in from marsh far away. The test did show that the salt-marsh
mosquito is the part of the flood guild the model explains least at Manatee, 0.40
against 0.63 for the rain-fed species.

**4. Several bite weights look off, in both directions.**

- *Culiseta inornata* is counted at 0.31 and feeds on cattle and horses; it should
  be near nothing. *Cx. stigmatosoma* and *Cx. peccator*, also at 0.31, feed on
  birds and reptiles.
- *Anopheles* are probably counted too low. Around Chicago they were 20 % of the
  mosquitoes landing on people and about 1 % or less of what traps caught. That study's
  traps were mostly gravid traps, which are built to catch *Culex*, so it gives a
  direction and not a number.
- *Cx. nigripalpus* at 0.31 is 12 % of everything trapped. The blood-meal studies
  suggest that is an upper bound, lower in the dry season. No one has counted
  landings.
- The same Chicago study supports the two weights that were already set from
  evidence. *Cx. salinarius* was three quarters of the *Culex* that landed on
  people. All the other *Culex* together, which fill the district's traps, were
  about 5 % of landings.

**5. Evening timing in the north may be later for *Culex* and *Anopheles*.** [read]
Around Chicago, *Aedes* landed on people earliest (*Ae. vexans* peaked 50 minutes
after sunset, where the model's flood curve peaks 34 minutes after), and *Culex*
and *Anopheles* about 70 minutes after sunset, where the model's curve for them
peaks ten minutes before it. Collections stopped at 9:30 pm, so the late side of
the peak is cut off.

*Tested, confirmed, and not acted on (SCIENCE.md 5.16).* Set against the same
collecting window, the flood curve is 15 minutes early and the *Culex* and marsh
curves 75 minutes early. Moving the *Culex* peak to where the landings peaked
costs 0.01 and 0.05 against the hourly catches of the two southern cities and gains
nothing at Toledo, and 46 mosquitoes from a window that closed at 9:30 cannot say
where a later peak sits. It needs counts through the whole night in the north.

**6. Some species have a season the group does not.** *Culiseta inornata* peaks in
spring and autumn and all but vanishes in summer. *Coquillettidia perturbans* is a
single three-week pulse in the north. *Ae. squamiger* flies in late winter and
spring.

## 4. What it would take to act on this

| Change | Where it stands |
|---|---|
| An *Ae. albopictus* time-of-day curve, and where each container species lives | Done: fitted to counts on people in New Jersey, Florida and Guangzhou, and placed by the published county table (SCIENCE.md 5.19) |
| Evening timing of *Culex* and *Anopheles* in the north | Tested coarsely on the Chicago landing times; the curves are about 75 minutes early; not changed, for want of all-night counts (5.16) |
| Tides for salt-marsh species alone | Tested at Manatee County and St Augustine; no gain (5.17) |
| Bite weights for *Culiseta inornata* and the bird- and reptile-feeding *Culex* | Only in training. The town records were condensed to groups as they were downloaded, and the trap database now refuses requests (SCIENCE.md 5.12), so the towns cannot be rescored with new weights until the records are fetched again |
| A group for marsh and managed-water species in the West | Not yet, for the same reason: it needs the western towns' records with species kept |
| A time-of-day curve for the yellow fever mosquito from counts on people | Not yet: no such counts found. Traps sharpen the tiger mosquito's evening, and may do the same to this one |

## 5. Sources

Opened and read as full text or abstract on PubMed Central or Europe PMC unless
marked (snippet).

- Unlu et al. 2021, *PLoS Negl Trop Dis*: diel activity of *Ae. albopictus*, New Jersey and Florida. PMC8409682 **[read]**
- Uelmen et al. 2023, *Parasit Vectors*: human landing catches around Chicago. PMC9806905 **[read]**
- Yin et al. 2019, *Parasit Vectors*: *Ae. albopictus* on people every hour, Guangzhou. PMC6791010 **[read]**
- Monaghan et al. 2019, *PLoS Comput Biol*: county records and range models for the two container species. PMC6786520 **[read]**
- "Unravelling the activity rhythms of urban vector mosquitoes with smart-trap technology", *Sci Rep* 2026: *Ae. albopictus* and *Cx. pipiens* by the hour in Barcelona; a broad afternoon peak for the first (the hourly data are not open). PMC12992545
- Kovach and Kilpatrick 2024: irrigation, wetlands and *Culex* in California. PMC11358498
- Barker et al. 2013, *PLoS NTD*: California mosquitoes and rain. PMC3828160
- Baril et al. 2023, *Parasit Vectors*: weather and catches in Manitoba. PMC10148408
- Lindström et al. 2021, *Insects*: floodwater mosquitoes in Sweden. PMC8064336
- Thiemann et al. 2011, 2012; Reisen et al. 2013: *Cx. tarsalis* hosts and season. PMC3243726, PMC3542768, PMC3918163
- Esterly et al. 2020: *Cx. erythrothorax* dispersal. PMC7351207
- Edman and Taylor 1968; Day 1990; Day and Curtis 1999: *Cx. nigripalpus* feeding and rain. PubMed 5659128, 2299655, 10083754
- Mackay et al. 2010: blood meals in Baton Rouge. PubMed 20380306
- Kilpatrick et al. 2006: *Cx. pipiens* shift to people. PMC1382011
- Reisen et al. 1989; Anderson and Gallaway 1987: *Culiseta inornata*. PubMed 2568394, 2904945
- Armstrong and Andreadis 2022: *Coquillettidia perturbans* in the Northeast. PMC8755988
- Wilke et al. 2024: *Anopheles* in Miami. PMC10797977
- Barnard et al. 2011: traps against landing rates. PubMed 21205394
- Poggi et al. 2023; Farquhar et al. 2022: spring *Aedes* in New Hampshire and Wisconsin. PMC13031998, PMC9068969
- Culler et al. 2015: Arctic mosquitoes and thaw. PMC4614756
- Rochlin et al. 2013; Armstrong et al. 2017; Faraji et al. 2014; Rowe et al. 2020: *Ae. albopictus* range, traps, hosts. PMC3614918, PMC5451134, PMC4125227, PMC7470364
- Mutebi et al. 2022: hourly *Ae. aegypti* catches, Miami and Brownsville. PMC8964714
- Farajollahi et al. 2009; Meeraus et al. 2008: BG-Sentinel against CO2 light traps (abstracts). doi 10.1603/033.046.0426, 10.2987/5676.1
- Rey et al. 2012, *Int J Environ Res Public Health*: Florida's mosquitoes. PMC3546777
- (snippet) Rutgers species profiles by W. Crans, vectorbio.rutgers.edu; UF/IFAS Featured Creatures, edis.ifas.ufl.edu; UC IPM "Managing mosquitoes on the farm"; Rees 1939 on Utah; Anastasia Mosquito Control District in *J Am Mosq Control Assoc* 2023 39:168; county and district species pages for Brunswick NC, Galveston TX, Napa and Contra Costa CA.
