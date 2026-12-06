---
title: 'mosquitomap: A Pure-Python Weather, Hydrology, and Species-Trait Model for Hourly Mosquito Biting Pressure'
tags:
  - Python
  - entomology
  - ecology
  - forecasting
  - hydrology
  - public health
authors:
  - name: Sam Gordon
    affiliation: 1
affiliations:
  - name: Independent Researcher, MosquitoMap.US, Florida, USA
    index: 1
date: 05 December 2026
bibliography: paper.bib
---

# Summary

`mosquitomap` is a zero-dependency, pure-Python (3.9+) modeling library and command-line tool that forecasts hourly mosquito biting pressure on a logarithmic 0–10 scale from standard meteorological data, daily stream-gauge discharge, county-level species distributions, and offline aerial habitat priors. Rather than collapsing mosquito activity into a single temperature heuristic, `mosquitomap` separates slowly varying adult abundance (driven by antecedent rainfall, evapotranspiration, snowmelt, river flooding, and photoperiodic diapause over 1–12 weeks) from rapidly varying hourly host-seeking activity (driven by solar twilight timing, wind speed, rainfall, moonlight, and temperature) across five distinct biting guilds: summer floodwater *Aedes*/*Psorophora*, spring snowmelt *Aedes*, permanent-water marsh genera (*Coquillettidia*, *Anopheles*, *Mansonia*), *Culex* species, and urban container *Aedes* (*Ae. aegypti* and *Ae. albopictus*).

The package ships pre-trained, pure-Python JSON decision-tree ensembles alongside mechanistic hydrological and thermal modules, requiring no external ML libraries or proprietary API keys at runtime. It powers the live public forecast service at [https://mosquitomap.us](https://mosquitomap.us) and includes an open, reproducible 99-metric validation suite (`validation/scorecard.py`) evaluated strictly out-of-sample across 46 National Ecological Observatory Network (NEON) sites, 22 US municipal mosquito-control trap networks, 32 European *Ae. albopictus* ovitrap cells, and published human landing counts.

# Statement of Need

Public-facing "mosquito forecasts" offered by commercial weather portals are typically proprietary, unvalidated indices driven predominantly by daily temperature and humidity, ignoring multi-week hydrological lags, river floodplain inundation, wind suppression, guild-specific diel curves, and regional species presence. Conversely, academic vector-ecology models are frequently implemented as single-species or single-region research scripts tied to heavy scientific stacks or private surveillance feeds, making them difficult for meteorologists, outdoor recreation planners, mosquito-control outreach teams, and developers to run, audit, or benchmark across climates.

`mosquitomap` bridges this gap by providing a transparent, reproducible, stdlib-only forecasting engine grounded in primary entomological literature and open ecological datasets. Every parameter is tagged in source code by evidence type (measured in the field, fitted to published data, or assumed), and every model upgrade is gated by strict spatial and temporal cross-validation—with both successful features and rejected hypotheses documented openly.

# Architecture and Methods

`mosquitomap` computes hourly biting pressure by summing guild-specific contributions across five ecological guilds:

1. **Four Trappable Guilds (2-Stage Hurdle GBDT + USGS River Flow):** Trained on 6,078 night CO$_2$-baited trap collections across 46 NEON wildland sites spanning Puerto Rico to Arctic Alaska [@Li2022]. Because trap catches contain 51–78% zeros across highly imbalanced sites, abundance is modeled via a site-balanced, regularized two-stage Hurdle gradient-boosted decision-tree ensemble (presence probability multiplied by Duan-smeared positive count; @Duan1983) using rolling temperature, precipitation, snowpack, FAO-56 Hargreaves evapotranspiration [@Allen1998], and climate normals. Before training, catches are weighted by species-level human-biting propensity grounded in paired human-landing-vs-CO$_2$ studies [@Vaidyanathan1997] and vertebrate blood-meal literature [@Molaei2006; @Molaei2007]. For floodwater *Aedes*, a twin ensemble ingests daily flow percentiles from the nearest US Geological Survey (USGS) stream gauge over 0–6, 7–21, and 22–49 day lags.
2. **Backyard Container *Aedes* (Cross-Continental Hurdle Hybrid + County Ranges):** County presence for *Ae. aegypti* and *Ae. albopictus* is resolved via the published consensus range table [@Monaghan2019] augmented with FIPS-verified western establishments and a coldest-month winter freeze taper. Thermal responses use verbatim laboratory curves [@Mordecai2017] paired with an asymmetric civil-twilight photoperiodic diapause gate for *Ae. albopictus* [@Urbanski2012; @Tran2013]. To improve warm-season and interannual skill without overfitting European climate shortcuts, `mosquitomap` blends the mechanistic ODE geometrically with a latitude-invariant 2-stage Hurdle GBDT trained on 14,367 weekly European ovitrap records [@DaRe2024].
3. **Hourly Activity, Polar Twilight, and Calibrated Uncertainty:** Guild-specific diel curves combine twilight-anchored Gaussian dusk/dawn peaks, field-measured human-landing curves for *Ae. albopictus* [@Unlu2021; @Yin2019], polar-day twilight scaling north of 50°N, and latitude-blended northern *Culex* evening peaks. Out-of-domain forecast uncertainty is quantified via nested 20-Domain leave-one-domain-out (LODO) Mondrian conformal calibration on the 0–10 index scale (`81.7%` empirical coverage; Winkler-80 score improved from `9.77` to `9.15`).
4. **Offline Aerial Habitat Priors:** Static 3 km and 5-tile 6 km metro-rosette habitat scores (`mosquitomap/data/habitat_priors.json`) apply a NEON-calibrated positive wetland gate and a climate-gated arid-West irrigated oasis boost without runtime network dependencies.

# Validation and Honest Limitations

All model components are evaluated strictly out-of-sample via `python3 validation/scorecard.py`:

- **NEON Spatial Block CV (20 domains, D01–D20):** Site-ranking Spearman correlations of `0.71` (floodwater), `0.76` (snowmelt), `0.63` (marsh), and `0.73` (*Culex*); adding USGS river flow lifted held-out floodwater warm-season timing from `0.43` to `0.50` and transferred zero-shot to 13 of 18 US town flood series.
- **Unseen US Town Networks (14 municipal CO$_2$ networks):** Switching from single log-L2 trees to the 2-stage Hurdle GBDT halved median unseen-town level error from `3.25` to `1.56` doublings (`1.44` doublings with 5-tile metro rosettes).
- **Cross-Continental Container *Aedes* Transfer:** On 32 held-out European cells, the latitude-invariant Hurdle hybrid lifted warm-season timing from `0.33` to `0.48` and between-years skill from `0.26` to `0.60`, while transferring strictly zero-shot across the Atlantic to St. Augustine, FL BG-Sentinel traps at `0.75` timing (beating temperature alone `0.64`; beyond-calendar skill `0.49`).
- **Human Biting Timing:** Evening floodwater curves correlate at $r = 0.90$ against quarter-hourly human biting counts in Iowa [@Wright1966], landing within 15 minutes (floodwater) and 5 minutes (*Culex*) of Chicago human landing peaks; polar-day scaling reduced Alaska day-share error to `0.041` (snowmelt) and `0.011` (marsh).

Key documented limitations remain: (1) direct multi-state human-landing datasets remain sparse, so the absolute 0–10 anchor (`5.0` = 15-city summer evening median) is operational rather than empirically calibrated in bites per hour; (2) municipal abatement spraying and irrigation create large town-to-town level variance that weather alone cannot observe; and (3) several candidate inputs—coastal ocean tides, satellite greenness, and additional collinear weather windows on 46 NEON sites—were tested and explicitly rejected when they failed to improve out-of-sample scores.

# Acknowledgements

This work relies on open ecological and meteorological data provided by the National Ecological Observatory Network (NEON), the US Geological Survey (USGS), NOAA National Weather Service, Open-Meteo, VectAbundance contributors, and public US mosquito-control districts publishing open surveillance archives.

# References
