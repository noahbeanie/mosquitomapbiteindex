# Dry-summer Culex adjustment experiment

Frozen v1.0.1 rescored at Census 2020 county population centers.
All catches and predictions are bite-weighted females per trap-night.
Leave-one-region-out calendar uses training regions only, normalized by county.
Forward calendar uses each county's own training years; the candidate is scaled to that county's training-year mean.
Calendar beyond-calendar scores are omitted: a seasonal mean has no anomaly skill by construction.

| Check | Model | Timing median | Beyond calendar | Signed level | Absolute level |
| --- | --- | --- | --- | --- | --- |
| Leave-one-region-out CO2 | candidate | 0.470 | 0.180 | 0.779 | 0.848 |
| Leave-one-region-out CO2 | v101 | -0.041 | 0.144 | -4.485 | 4.485 |
| Leave-one-region-out CO2 | calendar | 0.488 | — | — | — |
| Forward holdout CO2 | candidate | 0.437 | 0.023 | -0.006 | 0.607 |
| Forward holdout CO2 | v101 | -0.053 | 0.117 | -4.402 | 4.402 |
| Forward holdout CO2 | calendar | 0.632 | — | — | — |
| Kern weekly, south valley held out | candidate | 0.412 | 0.218 | — | — |
| Kern weekly, south valley held out | v101 | -0.129 | 0.229 | — | — |
| Kern weekly, south valley held out | calendar | 0.347 | — | — | — |

Selected candidates: {'CO2': {'leave_one_region_out': ['curve_temp', 'season_v101', 'curve_temp', 'curve_temp', 'season_v101'], 'forward': 'curve_temp'}, 'GRAV': {'leave_one_region_out': ['curve_temp', 'season_v101', 'curve_temp', 'curve_temp', 'season_v101'], 'forward': 'curve_temp'}, 'NJLT': {'leave_one_region_out': ['curve_temp', 'season_v101', 'curve_temp', 'curve_temp', 'season_v101'], 'forward': 'curve_temp'}, 'BGS': {'leave_one_region_out': ['curve_temp', 'season_v101', 'curve_temp', 'curve_temp', 'season_v101'], 'forward': 'curve_temp'}, 'KERN': {'leave_one_region_out': ['curve_temp', 'season_v101', 'curve_temp', 'curve_temp', 'season_v101'], 'forward': 'curve_temp'}}

## Independent western towns

| Town | Weight | Candidate timing | v1.0.1 timing |
| --- | --- | --- | --- |
| Ada County (Boise), Idaho | 0.844 | 0.540 | 0.630 |
| Las Vegas, Nevada | — | — | — |
| Salt Lake City, Utah | 0.806 | 0.685 | 0.796 |

## Acceptance criteria

- Beat v1.0.1: pass on California CO2. Leave-one-region-out timing rises from -0.041 to 0.470, and absolute level error falls from 4.485 to 0.848 doublings.
- Beat the calendar: fail on California CO2. Leave-one-region-out timing is 0.470 against a fair training-region calendar at 0.488. Forward timing is 0.437 against an own-county calendar at 0.632. Kern weekly timing does beat its calendar, 0.412 against 0.347.
- Usual gate, target gain above 0.02 or level-error drop above 0.15 doublings: pass against v1.0.1.
- No unrelated metric worse by more than 0.02: fail. Boise timing falls from 0.630 to 0.540, Salt Lake City from 0.796 to 0.685, and forward CO2 skill beyond the calendar falls from 0.117 to 0.023.
- Skill beyond the calendar: leave-one-region-out CO2 is 0.180 for the candidate and 0.144 for v1.0.1. Forward CO2 is 0.023 for the candidate and 0.117 for v1.0.1.

## Tradeoff

The candidate is a large gain over frozen v1.0.1 in California and, on the leave-one-region-out check, roughly matches a calendar that never sees the held-out county. It does not match the forward calendar, and it harms the western towns used as an independent check. The packaged model stays at v1.0.1.

Curve-temperature was selected in three leave-one-region-out folds and for the forward holdout. The seasonal curve plus v1.0.1 anomaly was selected in the other two folds. Clark County irrigation is withheld in the USDA table, so Las Vegas was not scored.

## Attribution

- VectorSurv and partner agencies, California abundance snapshot 2026-12-15, CC BY 4.0.
- Kern County weekly Culex, Dryad https://doi.org/10.5061/dryad.b8gtht7qn, CC0.
- County population centers: US Census Bureau, Centers of Population 2020, public domain.
- Irrigated land share: USDA NASS 2017 Census of Agriculture, public domain. Irrigated share of county land is the product of land-in-farms share and irrigated share of farmland.
- Western town checks use VecDyn records already held for validation. They were not used for fitting.
