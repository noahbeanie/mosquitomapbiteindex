# Habitat coverage and frozen v1.0.1 on VectorSurv California CO2

The model is scored at the 20 county population points. Level error is the
PR #6 `heldout_traps.level_doublings` definition: median predicted Culex per
hour times 15.4 night hours, compared with bite-weighted females per trap-night.
Negative signed level means the model sits below the traps.

Covered counties (7): Fresno, Kern, Los Angeles, Sacramento, San Joaquin, Tulare, Yolo.
Uncovered counties (13): Butte, Colusa, Glenn, Kings, Madera, Merced, Orange, Placer, Riverside, San Bernardino, Stanislaus, Sutter, Yuba.

| Slice | Habitat | Counties | Timing median | Between-places rank | Signed level | Absolute level |
| --- | --- | --- | --- | --- | --- | --- |
| All | on | 17 | -0.041 | 0.017 | -4.485 | 4.485 |
| All | off | 17 | -0.041 | 0.059 | -5.215 | 5.215 |
| Covered | on | 7 | -0.109 | -0.571 | -4.485 | 4.485 |
| Covered | off | 7 | -0.109 | -0.107 | -5.382 | 5.382 |
| Uncovered | on | 10 | 0.039 | 0.103 | -4.532 | 4.532 |
| Uncovered | off | 10 | 0.039 | 0.103 | -4.532 | 4.532 |

## County detail

| County | Covered | Culex multiplier | Signed level on | Signed level off | Timing on |
| --- | --- | --- | --- | --- | --- |
| Butte | no | 1.000 | 1.004 | 1.004 | — |
| Fresno | yes | 1.898 | -4.485 | -5.382 | -0.283 |
| Kern | yes | 4.112 | -4.550 | -6.548 | -0.457 |
| Kings | no | 1.000 | -6.677 | -6.677 | -0.279 |
| Los Angeles | yes | 2.292 | -2.509 | -3.663 | 0.057 |
| Madera | no | 1.000 | -6.522 | -6.522 | -0.112 |
| Merced | no | 1.000 | -6.060 | -6.060 | -0.243 |
| Orange | no | 1.000 | -3.056 | -3.056 | 0.231 |
| Placer | no | 1.000 | -3.150 | -3.150 | 0.442 |
| Riverside | no | 1.000 | -7.387 | -7.387 | 0.327 |
| Sacramento | yes | 1.010 | -2.719 | -2.733 | 0.382 |
| San Bernardino | no | 1.000 | -3.536 | -3.536 | 0.439 |
| San Joaquin | yes | 1.951 | -3.819 | -4.758 | 0.157 |
| Stanislaus | no | 1.000 | -5.215 | -5.215 | -0.041 |
| Sutter | no | 1.000 | -3.769 | -3.769 | -0.254 |
| Tulare | yes | 1.000 | -6.745 | -6.745 | -0.517 |
| Yolo | yes | 1.130 | -5.997 | -6.168 | -0.109 |
| Yuba | no | 1.000 | -3.850 | -3.850 | 0.118 |
