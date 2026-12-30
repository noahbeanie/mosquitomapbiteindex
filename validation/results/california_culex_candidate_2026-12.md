# California-only Culex candidate

This section was written before the candidate was scored.

## Design, fixed in advance

One candidate only. It is not reselected by fold.

- Scope: Culex only, inside California. Every other guild, and every place outside California, stays bit-identical to frozen v1.0.1.
- Border: outside California the weight is exactly 0. Inside California the weight rises linearly from 0 at the state line to 1 once the point is 0.25 degrees inland. The line is a coarse California polygon, not a surveyed boundary.
- A priori exclusions, decided before scoring because the fit data are Central Valley and Southern California counties:
  - elevation at or above 1500 m, which excludes the high Sierra
  - north coast, latitude at or above 39.0 and longitude at or west of -123.0
- Daily prediction, in bite-weighted females per trap-night:

  `level_CO2 * statewide_curve(day of year) * exp(b * anomaly)`

- `statewide_curve` is a smooth daily curve. Training counties are normalized to mean 1, averaged, and interpolated around the year so month boundaries do not jump.
- `anomaly` is v1.0.1 at that location divided by v1.0.1's own seasonal expectation at that location. The expectation uses only the previous 5 calendar years, matching `fetch_daily_history(..., years=5)`. It does not use decades of weather.
- `b` and the CO2 level are fit on training rows only. Other trap types keep the same timing shape and get their own training-level scale. Kern is not used to set the CO2 level.
- No design is switched from fold to fold.

## Acceptance criteria, fixed in advance

- Clearly beat v1.0.1 on timing and level, using the usual thresholds: timing gain above 0.02, or median absolute level-error drop above 0.15 doublings.
- Roughly match the fair training-region calendar: candidate timing within 0.02 of that calendar, or better.
- Preserve v1.0.1 skill beyond the calendar within 0.02, including the forward holdout.
- No unrelated scorecard metric worse by more than 0.02.
- These California trap series were already examined in earlier rounds, so this is not a fully untouched test.

## Fit and checks

Fit only on VectorSurv California and Kern County. Leave-one-region-out, forward holdout, Kern weekly, and the other trap types are scored. Riverside VecDyn, California NEON sites SJER, SOAP, and TEAK, and the existing scorecard are independent checks. Units and the fair calendar follow the corrected PR #6 comparison.

## Scores

| Check | Model | Timing median | Beyond calendar | Signed level | Absolute level |
| --- | --- | --- | --- | --- | --- |
| Leave-one-region-out CO2 | candidate | 0.533 | 0.123 | -1.172 | 1.303 |
| Leave-one-region-out CO2 | v101 | -0.041 | 0.144 | -4.485 | 4.485 |
| Leave-one-region-out CO2 | calendar | 0.488 | — | — | — |
| Forward holdout CO2 | candidate | 0.574 | 0.124 | -0.040 | 0.608 |
| Forward holdout CO2 | v101 | -0.053 | 0.117 | -4.402 | 4.402 |
| Forward holdout CO2 | calendar | 0.632 | — | — | — |

## Independent checks

- NEON SJER: weight 1.000, candidate timing 0.303, v1.0.1 timing 0.562, n 186.000.
- NEON SOAP: weight 1.000, candidate timing 0.512, v1.0.1 timing 0.596, n 42.000.
- NEON TEAK: weight 0.000, candidate timing 0.656, v1.0.1 timing 0.656, n 23.000.
- Riverside VecDyn: candidate timing 0.091, v1.0.1 timing 0.298, n 177.000. Not used for fitting.

## Summer city impact

Culex catch ratio and the Bite Index move if Culex dominated the summer evening. Each index point is a doubling.

- Fresno: candidate/v1.0.1 Culex ratio 22.250, about 4.476 index points if Culex dominates.
- Sacramento: candidate/v1.0.1 Culex ratio 8.045, about 3.008 index points if Culex dominates.
- Los Angeles: candidate/v1.0.1 Culex ratio 24.226, about 4.598 index points if Culex dominates.
- Bakersfield: candidate/v1.0.1 Culex ratio 11.793, about 3.560 index points if Culex dominates.

These city ratios use a level fit on all California CO2 rows, including the summers shown. They are an in-sample illustration of visible impact, not a held-out forecast. Other guilds would dilute the index move wherever Culex does not dominate.

## Other trap types and Kern

| Check | Candidate timing | v1.0.1 timing | Calendar timing | Candidate beyond calendar | v1.0.1 beyond calendar |
| --- | --- | --- | --- | --- | --- |
| Gravid, leave-one-region-out | 0.428 | 0.112 | 0.511 | 0.101 | 0.112 |
| Gravid, forward | 0.629 | 0.226 | 0.721 | 0.164 | 0.182 |
| New Jersey light, leave-one-region-out | 0.603 | 0.059 | 0.534 | 0.081 | 0.073 |
| New Jersey light, forward | 0.668 | 0.058 | 0.793 | -0.012 | 0.023 |
| BG-Sentinel, leave-one-region-out | 0.373 | 0.215 | 0.416 | 0.169 | 0.206 |
| BG-Sentinel, forward | 0.223 | 0.232 | 0.285 | 0.314 | 0.342 |
| Kern weekly, south valley held out | 0.378 | -0.129 | 0.347 | 0.090 | 0.229 |
| Kern weekly, forward | 0.255 | 0.111 | 0.303 | 0.341 | 0.383 |

## Verdict

FAIL. The packaged model stays at v1.0.1.

- Beat v1.0.1 on timing and level: pass. Leave-one-region-out CO2 timing rises from -0.041 to 0.533, and absolute level error falls from 4.485 to 1.303 doublings.
- Roughly match the fair calendar: fail. Leave-one-region-out CO2 timing is better than the training-region calendar, 0.533 against 0.488. Forward timing is 0.574 against 0.632, which is more than 0.02 worse.
- Preserve v1.0.1 skill beyond the calendar within 0.02, including forward: fail. Leave-one-region-out falls from 0.144 to 0.123, a drop of 0.021. Forward holds, 0.124 against 0.117.
- No unrelated scorecard metric worse by more than 0.02: fail if this candidate were shipped. SJER Culex timing falls from 0.562 to 0.303, and SOAP from 0.596 to 0.512. TEAK stays identical because elevation excludes it. The shipped scorecard itself is unchanged because the candidate was not implemented.

The existing scorecard was left untouched. These California series had already been examined in earlier rounds.
