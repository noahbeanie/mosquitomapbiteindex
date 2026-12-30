# Dry-summer Culex adjustment experiment

Frozen v1.0.1 baseline rescored at Census 2020 county population centers.
Terms kept: t14, day_length, crop.

| Check | Model | Timing median | Beyond calendar | Level error |
| --- | --- | --- | --- | --- |
| Leave-one-region-out CO2 | candidate | 0.531 | 0.150 | 3.375 |
| Leave-one-region-out CO2 | v101 | -0.041 | 0.144 | 4.485 |
| Leave-one-region-out CO2 | calendar | 0.612 | -0.897 | — |
| Forward holdout CO2 | candidate | 0.555 | -0.009 | 3.776 |
| Forward holdout CO2 | v101 | -0.001 | 0.123 | 4.402 |
| Forward holdout CO2 | calendar | 0.632 | 0.013 | — |
| Kern weekly, south valley held out | candidate | 0.239 | -0.253 | — |
| Kern weekly, south valley held out | v101 | -0.129 | 0.171 | — |
| Kern weekly, south valley held out | calendar | 0.163 | -0.689 | — |

## Verdict

FAIL. The adjustment beats frozen v1.0.1 on California CO2 timing and level, but it does not beat the seasonal calendar baseline. Forward-holdout skill beyond the calendar is also worse than v1.0.1. Las Vegas timing falls. The packaged model stays at v1.0.1.

Winter precipitation and built-up share were dropped because they did not improve the leave-one-region-out CO2 score. Crop share was kept for level only. Production inference was required to use stored weather history, and this experiment is not shipped.

Every California county population center has mean June-August precipitation below 25 mm, so the dry-summer weight is 1 at all 20 fit points. The blend boundary was not exercised inside California.

## Independent western towns

| Town | Weight | Candidate timing | v1.0.1 timing | Calendar timing |
| --- | --- | --- | --- | --- |
| Ada County (Boise), Idaho | 0.844 | 0.717 | 0.630 | 0.620 |
| Las Vegas, Nevada | 1.000 | -0.068 | 0.161 | — |
| Salt Lake City, Utah | 0.806 | 0.846 | 0.796 | 0.741 |

## Attribution

- VectorSurv and partner agencies, California abundance snapshot 2026-12-15, CC BY 4.0.
- Kern County weekly Culex, Dryad https://doi.org/10.5061/dryad.b8gtht7qn, CC0. Author copy https://github.com/sbsambado/wnv_drought_kern.
- County population centers: US Census Bureau, Centers of Population 2020, public domain.
- Land cover: ESA WorldCover 2021, CC BY 4.0. © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data.
- Western town checks use VecDyn records already held for validation. They were not used for fitting.
