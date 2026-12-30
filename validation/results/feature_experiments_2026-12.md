# Weather-feature experiments, December 2026

Reference model: frozen v1.0.1. The gate was not changed: keep a model only if the target metric improves by more than 0.02, or median level error falls by more than 0.15 doublings, and no unrelated scorecard metric worsens by more than 0.02. No candidate passed. The packaged trees were left unchanged.

Round 1 retrained the global hurdle ensembles. Those scores are compared with an unchanged-recipe retrain on the same refreshed weather, so a weather refresh is not counted as a model gain. Round 2 left the frozen v1.0.1 catch untouched outside each fix's scope and fitted at most one slope, with leave-one-year-out on towns and Chicago and leave-one-site-out on NEON. Town, Chicago, Florida, and Keys round-2 scores use the frozen packaged model on that same refreshed cache. The committed scorecard still shows the pre-refresh weather: Chicago between-years is -0.095 there and -0.217 on the refreshed cache.

## Noise check

The unchanged v1.0.1 recipe was retrained at seeds 0, 1, 2, and 7. Across 43 tracked metrics (NEON guild timing, rank, and level; Chicago; town medians; Florida districts), 19 moved by more than 0.02 from seed to seed. Against seed 0, seed 1 moved 12 metrics, seed 2 moved 8, and seed 7 moved 11.

The largest seed ranges were standing-water worst-tenth level error (0.147 doublings), Chicago within-season lowest year (0.140), Florida level error (0.134), and marsh median level error (0.072). Chicago within-season median ranged from 0.661 to 0.717, and Chicago between-years ranged from -0.226 to -0.198. Seed noise alone can cross the 0.02 gate. That is a diagnostic, not a reason to loosen the gate.

## Why tides moved Chicago

Round 1 added three tide features and retrained every guild, including Culex. Chicago has no tide series in the coastal rule, so those features were a constant missing-tide value there. Chicago within-season correlation still fell from 0.703 to 0.631. The drop came from refitting the trees. The hurdle model uses `max_features=0.8`, so extra columns change which features each tree sees and the thresholds it fits, even when the new column does not vary at Chicago. A scoped correction would have left Chicago identical to v1.0.1.

## Round 1: retrain one feature set at a time

Baseline for this table is the seed-0 retrain on refreshed weather. "Worse" counts tracked metrics that fell by more than 0.02.

| Experiment | Target before → after | Worse by >0.02 | Verdict |
| --- | --- | --- | --- |
| Soil moisture added | Chicago between-years -0.226 → -0.275 | 14 | FAIL |
| Soil moisture in place of rain | Chicago between-years -0.226 → +0.024 | 16 | FAIL |
| Dew point / VPD | Chicago between-years -0.226 → -0.093 | 11 | FAIL |
| Humidity and radiation | Chicago between-years -0.226 → -0.017 | 8 | FAIL |
| Shortwave radiation | Chicago between-years -0.226 → -0.119 | 5 | FAIL |
| Longer windows and 120-day spin-up | Town timing 0.354 → 0.406 | 5 | FAIL |
| Tides | Florida timing 0.451 → 0.446 | 6 | FAIL |
| MODIS NDVI | Town level 1.686 → 1.712 | 9 | FAIL |
| Culex photoperiod features | Chicago between-years -0.226 → -0.186 | 2 | FAIL |

Soil moisture in place of rain did lift Chicago between-years, and humidity features did too, but each retrain worsened other metrics by more than 0.02. Longer windows lifted town timing and worsened marsh timing. Photoperiod features lifted Chicago between-years and dropped Chicago within-season from 0.717 to 0.646.

Forecast spread was obtainable for 2024-2025 from GFS, ICON, ECMWF, and HRRR previous runs. Daily rain spread tracked absolute rain error (r = 0.90). Temperature spread was weaker (r = 0.28, and 0.09 at lead day 1). That can inform an uncertainty width later. It was not a catch-model change and was not gated as one.

Production note from round 1: archive soil moisture is `soil_moisture_0_to_7cm` and `soil_moisture_7_to_28cm`. The forecast endpoint uses different depth layers. Dew point, vapour-pressure deficit, and shortwave radiation are on the forecast endpoint. NDVI composites arrive about 16 days late, and the test waited 26 days before using a composite.

## Round 2: scoped corrections on frozen v1.0.1

Scopes were fixed before scoring:

- Arid West: annual precipitation below 600 mm, aridity below 0.70, and longitude west of 100°W. Guilds: floodwater and marsh. Towns in scope: Boise, Las Vegas, Riverside, Salt Lake City. NEON sites in scope: CPER, JORN, MOAB, NOGP, ONAQ, SJER, SRER, STER, YELL.
- Culex photoperiod: Culex only. A year-level multiplier keeps within-season ranks identical to v1.0.1.
- Urban Culex rain: Chicago gravid traps, leave-one-year-out. The same rain slope was then applied to other town Culex series as a transfer check.
- Humid subtropical Southeast: latitude south of 37°N and annual precipitation at least 1000 mm. NDVI used only composites at least 26 days old. A month-of-year NDVI climatology from earlier years was the production fallback.
- Longer windows: 60, 90, and 120 day precipitation minus ET0, floodwater and marsh only, computed from stored daily history.

Round-2 town baseline on the refreshed cache: timing median 0.378, level-error median 1.672 doublings, light-trap timing median 0.436. Chicago baseline: within-season 0.703, between-years -0.217, beyond the calendar -0.038. NEON baseline is the seed-0 held-out recipe.

| Fix | Target before → after | What failed the gate | Verdict |
| --- | --- | --- | --- |
| 1. Arid West, 28-day water balance | Town timing 0.378 → 0.444 | NEON marsh warm-season timing 0.277 → 0.227 | FAIL |
| 1. Arid West, ERA5 soil moisture | Town timing 0.378 → 0.378 | Target did not move | FAIL |
| 2. Culex photoperiod, late-season scale | Chicago between-years -0.217 → -0.183 | Chicago within-season 0.703 → 0.558 | FAIL |
| 2. Culex photoperiod, whole-season year scale | Chicago within-season unchanged at 0.703 | Chicago between-years stayed -0.217 | FAIL |
| 3. Chicago rain slope, leave-one-year-out | Chicago between-years -0.217 → -0.164 | Same slope on other town Culex: town level error 1.672 → 1.899 | FAIL |
| 4. Humid Southeast NDVI | Town timing 0.378 → 0.379 | Target gain below 0.02 | FAIL |
| 4. NDVI month climatology | Town timing 0.378 → 0.395 | Gain 0.017, below 0.02 | FAIL |
| 5. 90-day water balance, floodwater and marsh | Town level error 1.672 → 1.513 | NEON marsh level error 0.714 → 0.797; floodwater worst-tenth level error 2.046 → 2.095 | FAIL |

The arid water-balance correction did what the town errors asked for: Salt Lake City floodwater timing rose from 0.263 to 0.431, and its level error moved from -6.08 to -5.86 doublings. The same slope cut NEON marsh warm-season timing by 0.050, so the gate rejects it. Soil moisture from the archive did not move the town medians.

Chicago's leave-one-year-out rain slopes were stable and negative, from -0.0041 to -0.0054 per mm of 28-day rain. Chicago between-years improved by 0.053 and within-season fell by only 0.007. Chicago is one gravid-trap city. Applying that rain response to the other town Culex series raised town level error by 0.227 doublings. A fixed dampening, `exp(-0.01 * p28)`, raised Chicago between-years to -0.036 and dropped within-season to 0.532. The Chicago gain does not transfer, and a Chicago-only rule would be a site pick rather than a climate or guild scope.

The 60-day and 120-day windows failed the same way as the 90-day window: town level error improved, and NEON marsh level error or warm-season timing worsened by more than 0.02.

## Florida Keys and ArboNET

Neither check was used for fitting.

Keys baseline on the cached Marathon weather matched the frozen rescore: median timing 0.238, median level error 3.080 doublings. The 90-day balance slope fitted on town networks and applied zero-shot left Keys median timing at 0.238 and median level error at 3.065. Keys Culex was unchanged. The photoperiod transfer used the Chicago short-day factor, which sat on its cap of 2. Keys Culex timing moved from 0.238 to 0.245, and Culex level error moved from 5.26 to 6.11 doublings. Keys has no cached NDVI series, so the NDVI correction was not applied there.

ArboNET within-state Culex correlation on the frozen model is the published 0.175 median. The state and county weather cache and the signal cache were not on this machine, so ArboNET was not rescored. No Culex candidate passed the gate, and ArboNET was not used to choose one.

## Verdict

No round-1 retrain and no round-2 scoped correction passed the gate. Nothing was combined, and the model stays at v1.0.1. Unit tests: `python3 -m unittest discover -s tests -t .` passed, 152 tests.
