# Held-out trap scores for frozen v1.0.1

Zero-shot scores. The model was not retrained, and the existing scorecard was not changed.
Observed marsh and Culex catches are bite-weighted, as in the town tests. Level error uses 15.4 trap hours and is reported only where the trap type is comparable, or with an explicit caveat.

## Results

| Series | Trap type | n | Timing | Within season | Between years | Beyond calendar | Level, doublings |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VectorSurv California Culex, median county | BGS | 17 counties | 0.249 | 0.210 | 0.183 | 0.134 | — |
| VectorSurv California Culex, median county | CO2 | 17 counties | 0.043 | 0.013 | 0.207 | 0.171 | -5.111 |
| VectorSurv California Culex, median county | GRAV | 17 counties | 0.210 | 0.241 | 0.029 | 0.118 | — |
| VectorSurv California Culex, median county | NJLT | 19 counties | 0.157 | 0.183 | 0.015 | 0.059 | — |
| VectorSurv California Culex, median county | OTHER | 14 counties | 0.112 | 0.153 | 0.092 | 0.037 | — |
| Kern County Culex, weekly | trap type not named | 444 weeks | -0.098 | -0.228 | 0.433 | 0.277 | -2.460 |
| Norfolk floodwater | BG Sentinel | 312 weeks | 0.122 | 0.239 | 0.021 | 0.155 | — |
| Norfolk snowmelt | BG Sentinel | 312 weeks | 0.236 | 0.243 | 0.179 | 0.055 | — |
| Norfolk marsh | BG Sentinel | 312 weeks | 0.145 | 0.143 | -0.028 | 0.101 | — |
| Norfolk culex | BG Sentinel | 312 weeks | -0.211 | -0.232 | -0.070 | 0.070 | — |
| Norfolk container | BG Sentinel | 312 weeks | 0.398 | 0.439 | 0.343 | 0.324 | — |
| Norfolk floodwater | CDC Light Trap | 283 weeks | 0.245 | 0.318 | 0.196 | 0.188 | 2.190 |
| Norfolk snowmelt | CDC Light Trap | 283 weeks | 0.277 | 0.358 | 0.182 | 0.037 | 1.440 |
| Norfolk marsh | CDC Light Trap | 283 weeks | 0.242 | 0.328 | -0.070 | 0.146 | 2.903 |
| Norfolk culex | CDC Light Trap | 283 weeks | -0.097 | -0.045 | -0.364 | 0.087 | -0.248 |
| Norfolk container | CDC Light Trap | 283 weeks | 0.367 | 0.466 | -0.273 | 0.190 | — |
| Norfolk floodwater | Gravid | 411 weeks | 0.300 | 0.336 | 0.236 | 0.149 | — |
| Norfolk snowmelt | Gravid | 411 weeks | 0.169 | 0.234 | -0.061 | 0.038 | — |
| Norfolk marsh | Gravid | 411 weeks | 0.295 | 0.277 | 0.489 | 0.196 | — |
| Norfolk culex | Gravid | 411 weeks | 0.156 | 0.197 | -0.192 | 0.115 | — |
| Norfolk container | Gravid | 411 weeks | 0.525 | 0.525 | -0.187 | 0.273 | — |

## Takeaways

- On the comparable CO2 series, California monthly Culex timing is weak: median county Spearman 0.043, and 0.030 without Riverside. Other trap types are higher, about 0.11 to 0.25, and still modest.
- The arid-level miss shows up again. CO2 counties below 600 mm/year have median level error about -5.3 doublings, so the model sits far below the traps.
- The rain-sign miss shows up again. In most CO2 counties, and in Kern, observed Culex falls as 28-day rain rises while the model rises. Norfolk gravid Culex is nearly uncorrelated with rain, while the model is positive.
- Kern weekly timing is negative, and the bootstrap interval includes zero. Kern between-years ranking is positive.
- Norfolk Culex timing is weak on CDC light traps and gravid traps. Container Aedes timing is higher, including on BG-Sentinel traps, which are not the trap type used to train the learned guilds.
- Spring timing is better than full-record CO2 timing, but the California median is still only about 0.38.

## Known weaknesses

- Arid West levels: VectorSurv CO2 counties with annual precipitation below 600 mm have median signed level error -5.260 doublings. Kern level error is -2.460 doublings, with trap type unnamed.
- VectorSurv CO2 timing median without Riverside is 0.030. Between-county ranking is 0.255.
- Kern timing bootstrap interval is -0.191 to 0.009. Kern rain correlations: observed -0.169, model 0.653.
- Timing at 32–40°N: VectorSurv CO2 median county timing in that band is 0.043. Norfolk is at 36.9°N.
- Spring: VectorSurv CO2 median spring timing is 0.378, using every March-May month in counties with at least 12 spring months. Kern spring timing is 0.320.
- Opposite rain sign: VectorSurv CO2 counties where observed Culex and the model have opposite correlations with 28-day rain: Fresno, Kern, Kings, Los Angeles, Merced, Orange, San Bernardino, San Joaquin, Stanislaus, Sutter, Tulare, Yolo, Yuba.
- Norfolk gravid Culex rain signs: observed -0.012, model 0.378.

## Caveats

- VectorSurv is monthly and county-level. December 2026 is dropped. Trap effort is counted once per county, month, and trap type. Riverside overlaps VecDyn; medians are also reported without Riverside.
- Kern overlaps the Kern County series in VectorSurv. Rows without trap effort are dropped. Weather uses four cluster-group points, not one point per trap.
- Norfolk has no trap-night field and no recorded zeros. Effort is the number of recorded collections. Level is biased high if zero-catch collections were omitted. Street addresses are not retained.
- Gravid, New Jersey light, and BG-Sentinel levels are not treated as comparable to the CO2-trained model.
- Bootstrap intervals in the JSON resample periods. They describe sampling noise in these tables, not a design-based survey interval.

## Attribution

- VectorSurv and partner agencies, California West Nile forecasting challenge abundance snapshot 2026-12-15, CC BY 4.0.
- Kern County weekly Culex: Sambado and colleagues, Dryad https://doi.org/10.5061/dryad.b8gtht7qn, CC0. Author GitHub copy https://github.com/sbsambado/wnv_drought_kern. Original records from Kern Mosquito and Vector Control District.
- City of Norfolk mosquito trap counts, https://data.norfolk.gov/d/wafq-k26c. The dataset page names no license; the city open-data page describes the data as reusable and redistributable.
