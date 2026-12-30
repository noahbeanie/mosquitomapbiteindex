# Validation

Scripts that fit and check the model. They need `numpy`; the model itself does not.
Results and their interpretation are in [docs/SCIENCE.md](../docs/SCIENCE.md), section 5.

## The scorecard

```
python validation/scorecard.py                  # every headline score, and the change since the last saved state
python validation/scorecard.py --save "label"   # also append it to results/scorecard_history.json
```

Run it after any change to the model. A change is kept only if what it targets
improves by more than 0.02 and nothing else falls by more than that. Candidate
inputs are tested with their own script first (the "would it help?" scripts below)
and recorded in [docs/RESEARCH.md](../docs/RESEARCH.md) whichever way they go.

## Time of day (Miami-Dade and Brownsville, hourly)

```
python validation/fetch_weather.py          # cache hourly weather (Open-Meteo ERA5)
python validation/fit_diel.py               # fit and cross-validate time-of-day curves
python validation/fit_diel.py abundance     # same, weighting days by modelled abundance
```

## The hand-built chain and the day/night split (47 NEON sites)

```
python validation/fetch_neon_weather.py     # cache daily weather for every site
python validation/neon_transfer.py          # hand-built chain against night catches
python validation/neon_between_sites.py     # can it rank places?
python validation/neon_diel.py              # day-trap versus night-trap share; fits each guild's daytime level
python validation/neon_calibrate.py --evaluate-only   # re-score the saved calibration
python validation/neon_calibrate.py         # redo the search (about 25 minutes)
```

## Ceiling, benchmark and the learned abundance model

```
pip install numpy pandas scikit-learn
python validation/neon_benchmark.py         # trap-noise ceiling; trees versus the mechanistic chain
python validation/train_abundance.py        # cross-validate, refit on all sites, export the trees
python validation/fetch_neon_weather.py --extra   # soil moisture, humidity, wind, sunshine per site
python validation/neon_extra_inputs.py      # would those extra inputs help? (they do not)
```

`train_abundance.py` writes `mosquitomap/data/abundance_trees.json`, which the
package loads. `neon_benchmark.py` needs the per-trap table that `neon_prepare.py`
puts in `cache/`.

After retraining or changing any hourly term, rerun `neon_diel.py`, `fit_diel.py` and
`climatology.py`, in that order: the daytime levels and the scale's anchor depend on
what came before.

## Wind, humidity and rain (45 NEON sites with on-site sensors)

```
python validation/fetch_neon_weather.py --hourly-wind   # the 10 m wind the index uses
python validation/fetch_neon_sensors.py     # needs a free NEON API token in NEON_API_TOKEN
python validation/neon_weather_effects.py   # do catches respond to wind and dry air?
python validation/neon_rain_input.py        # on-site rain gauge versus grid-scale rain
```

`neon_prepare.py` rebuilds the NEON tables from the neonDivData package and needs
`pandas` and `pyreadr`. Its output is committed, except the per-trap table, so most
scripts run without it. It also decides which species belong to which guild.

## Towns (Chicago; Orange and Manatee counties and St Augustine, Florida)

```
python validation/fetch_chicago.py          # city trap counts and daily weather, into cache/
python validation/chicago_town_test.py      # the packaged model against 20 summers of Culex counts
python validation/neon_culex_split.py       # was splitting Culex from marsh mosquitoes right? (yes)
python validation/town_culex.py             # would training on Chicago's counts help? (not beyond the calendar)
python validation/fetch_florida_districts.py   # district trap records from Zenodo, into cache/
python validation/florida_districts_test.py    # timing and level in two counties; container Aedes in a third
```

## Towns across the country (VecDyn)

```
python validation/fetch_vecdyn.py           # trap records of US mosquito-control networks; hours per network
python validation/town_networks_test.py     # the packaged model on each; can a town's level be learned from the others?
python validation/fetch_land_cover.py --towns   # land cover around each network's trap sites (kept in the cache)
python validation/fetch_wetlands.py --towns     # mapped wetlands around the same sites
python validation/trap_level_test.py        # one trap site at a time: does what is around it explain its level?
```

## Held-out US container Aedes

```
python validation/fetch_container_heldout.py
python validation/container_heldout_test.py
```

Zero-shot scores of the packaged container model on Norfolk, Chicago, Key West, Marathon, Brownsville, and Baltimore. St Augustine and the European ovitraps are excluded because they were used to train or choose the hybrid.

```
python validation/aegypti_candidate_test.py
```

Scores the pre-specified `aegypti_lag14_blend` candidate. It is not part of the package.

## Container Aedes in Europe

```
pip install openpyxl
python validation/fetch_vectabundance.py    # ovitrap counts and weather per cell; rerun to fetch more cells
python validation/vectabundance_test.py     # the hand-built chain against egg counts, and a learned alternative
```

## Land cover and wetlands (tested as inputs, not adopted)

```
python validation/fetch_land_cover.py       # ESA WorldCover shares within 1 km and 5 km of every trap location
python validation/land_cover_test.py        # between sites, carried to towns, between traps
python validation/neon_land_cover.py        # the same questions with NEON's own land-cover classes
python validation/fetch_wetlands.py         # mapped wetlands by type within 2 km (US National Wetlands Inventory)
python validation/land_cover_test.py --wetlands
```

`cog.py` reads small windows of a cloud-optimised GeoTIFF over HTTP, so no map is
downloaded whole. `taxonomy.py` says which species belong to which guild.

## Against bites on people

```
python validation/human_biting_test.py      # the evening curve against biting counts; bites per trapped mosquito by guild
```

## Time of day in the north

```
python validation/northern_diel_test.py     # packaged curves against hourly catches at Toledo, Ohio, 1980
```

## Behaviour check and the scale's anchor

```
python validation/fetch_weather.py              # hourly weather for the cities below
python validation/climatology.py                # fifteen US cities, 2023-2025; prints the anchor
python validation/climatology.py suburban --florida   # six Florida cities, 2015-2025
python validation/climatology.py coastal --florida
```

The first prints the median June-August daily peak over the fifteen cities. The
scale is anchored by setting `B10` in `mosquitomap/index.py` so that this is 5.0.

## West Nile, independent cohorts, and error breakdown

These scripts do not change the packaged model.

```
python validation/fetch_arbonet.py
python validation/arbonet_culex_test.py
python validation/fetch_mmcd.py
python validation/fetch_vectorsurv.py
python validation/fetch_independent_florida.py
python validation/independent_cohorts_test.py
python validation/error_breakdown.py
python validation/checkin_calibration.py --csv path/to/checkins.csv
```

ArboNET correlations, the Keys zero-shot scores, and the error tables are in
`results/`. Check-in calibration needs a real CSV and at least 250 rows; the
unit test uses synthetic rows only.

## Files

| Path | Contents |
|---|---|
| `data/wilke2023_hourly_counts.csv` | Female mosquitoes per species per clock hour, transcribed from S1 and S2 Tables of Wilke et al. 2023, *PLoS Negl Trop Dis* 17(1):e0011074 (CC BY 4.0). Column `hNN` is the bag collected at hour NN, holding the catch from the hour before. |
| `data/neon_site_bouts.csv` | NEON CO2-trap catch (females per trap-hour) by site, collection date, night or day, and guild. `floodwater` is every flood-type species; `snowmelt` is the part of it that is snowmelt and spring woodland *Aedes*. `culex` is the standing-water guild; `culex_genus` is the part of it that is genus *Culex*. From NEON DP1.10043.001, RELEASE-2026, via neonDivData (Li et al. 2022, *Ecosphere* 13:e4141; CC0). |
| `data/neon_sites.csv` | Coordinates and sampling span of the 47 NEON sites |
| `data/neon_plots.csv` | The 518 trap locations: land-cover class, position and mean night catch |
| `data/land_cover.csv` | Share of each ESA WorldCover class within 1 km and 5 km of every trap location (NEON, Florida districts, Chicago). © ESA WorldCover project 2021, CC BY 4.0 |
| `data/vecdyn_catalogue.csv` | The 26 US mosquito-control networks in VecDyn: datasets, years, trap methods, size |
| `data/town_nightly.csv` | Nightly mean catch per CO2 trap, by guild, for each network downloaded so far (marsh mosquitoes and *Culex* in bites) |
| `data/town_nightly_light.csv` | The same for networks' unbaited light traps, which are scored on timing only |
| `data/wetlands.csv` | Mapped wetlands by type within 2 km of every trap location, from the US National Wetlands Inventory (public domain) |
| `data/human_biting.csv` | Mosquitoes counted on a person: *Aedes vexans* biting by quarter hour (Wright and Knight 1966, read from its Figure 2) and nightly means on a collector and in a CO2 trap (Vaidyanathan and Edman 1997). Scans licensed CC BY-NC-SA 3.0 |
| `data/mitchell1982_hourly.csv` | Hourly light-trap catches of six species at Toledo, Ohio, transcribed from Mitchell 1982, *Mosquito News* 42:12 (scan licensed CC BY-NC-SA 3.0) |
| `results/diel_fit*.json` | Cross-validation scores, fitted curves, observed and predicted hourly shares |
| `results/neon_transfer.json` | Per-site and summary rank correlations with night catch |
| `results/neon_benchmark.json` | Noise ceiling, and held-out scores for several feature sets |
| `results/abundance_training.json` | Held-out scores of the packaged learned model, overall and by latitude band |
| `results/neon_extra_inputs.json` | Held-out scores with each group of extra weather inputs added |
| `results/chicago_town_test.json` | Scores against Chicago's weekly *Culex* counts, and the weekly observed and modelled series |
| `results/neon_culex_split.json` | Held-out and Chicago scores for the standing-water guild whole and split in two |
| `results/town_culex.json` | Chicago scores on held-out years for Culex models trained with and without the city's counts |
| `results/florida_districts_test.json` | Timing, level and between-trap spread in two Florida counties; container Aedes at St Augustine |
| `results/vectabundance_test.json` | The container chain and a learned alternative against European ovitrap counts |
| `results/land_cover_test.json`, `results/wetlands_test.json`, `results/neon_land_cover.json` | The land-cover and wetlands tests |
| `results/town_networks_test.json` | Timing and level of the packaged model on each town network, and of trees that learned from the other networks |
| `results/trap_level_test.json` | Each town network's gap and the spread between its trap sites; what is left of the gap when a held-out network is predicted from land cover, wetlands, climate or the model's own level |
| `results/human_biting_test.json` | Bites by quarter hour against the curve; landings per trapped female, measured and implied |
| `results/northern_diel_test.json` | Hourly shares caught and predicted at Toledo, by species |
| `results/arbonet_culex_test.json` | Spearman correlations of packaged *Culex* and of temperature with CDC ArboNET neuroinvasive incidence |
| `results/independent_cohorts_test.json` | Zero-shot v1.0.1 scores on the Florida Keys Marathon series, plus availability notes |
| `results/container_heldout_test.json`, `results/container_heldout_2026-12.md` | Zero-shot container-*Aedes* scores on held-out US BG-Sentinel and weekly series |
| `results/aegypti_candidate_spec.md`, `results/aegypti_candidate_test.json`, `results/aegypti_candidate_2026-12.md` | Pre-specified aegypti candidate, scored and not adopted |
| `results/error_breakdown.json`, `results/error_breakdown.md` | Town and NEON errors by region, guild, season, and year type |
| `results/scorecard_history.json` | Every saved scorecard |
| `results/neon_between_sites.json` | Mean catch and mean model value per site, and their rank correlation |
| `results/neon_diel.json` | Observed and predicted day-trap share per site |
| `results/neon_weather_effects.json` | Direction, size and skill of wind, dry air and rain, for night and day traps |
| `results/neon_rain_input.json` | Scores with reanalysis rain and with gauge rain, per site and summarised |
| `results/neon_calibration.json` | Initial, fitted and adopted constants, with scores on training and held-out sites |
| `results/climatology_suburban.json` | Monthly, hourly and category summaries for fifteen US cities, and the anchor |
| `results/climatology_*_florida.json` | The same for six Florida cities over eleven years |
| `cache/` | Downloaded weather, not committed |
