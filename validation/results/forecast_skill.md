# Bite Index 7-day outlook skill (v1.0.1 hindcast)

Frozen v1.0.1. Weather before each issue date is ERA5. Each outlook day uses
the Open-Meteo Previous Runs archive at that lead. Truth is the same index
computed from ERA5 on the day that occurred. River gauges were left out.
Production uses self-hosted Open-Meteo 1.10.1; this study uses the public
best-match Previous Runs archive.

Locations scored: 30. Daily peak index, mosquito season, 2024–2026.
Lead 0 is the shortest archived lead (near-analysis), so it is an upper bound
on same-day skill for a morning issue.

## By lead day

| Lead | n | MAE | Bias | Same category | Rank corr. | Persist. MAE | Clim. MAE | Skill vs persist. | Skill vs clim. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1501 | 0.34 | 0.06 | 0.85 | 0.85 | 0.41 | 0.73 | 0.17 | 0.54 |
| 1 | 1501 | 0.40 | -0.10 | 0.82 | 0.82 | 0.50 | 0.72 | 0.21 | 0.45 |
| 2 | 1501 | 0.48 | -0.26 | 0.77 | 0.78 | 0.53 | 0.74 | 0.09 | 0.35 |
| 3 | 1501 | 0.52 | -0.28 | 0.73 | 0.74 | 0.55 | 0.74 | 0.05 | 0.30 |
| 4 | 1501 | 0.52 | -0.27 | 0.75 | 0.75 | 0.58 | 0.73 | 0.10 | 0.28 |
| 5 | 1501 | 0.57 | -0.27 | 0.72 | 0.71 | 0.61 | 0.73 | 0.07 | 0.22 |
| 6 | 1501 | 0.58 | -0.25 | 0.71 | 0.72 | 0.63 | 0.73 | 0.08 | 0.21 |

## By region and lead (MAE / same category / rank corr.)

| Region | L0 | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|---|
| Alaska | 0.17 / 0.92 / 0.99 | 0.26 / 0.92 / 0.96 | 0.23 / 0.83 / 0.98 | 0.38 / 0.89 / 0.95 | 0.33 / 0.92 / 0.92 | 0.49 / 0.78 / 0.88 | 0.50 / 0.81 / 0.95 |
| Arid West | 0.31 / 0.83 / 0.85 | 0.43 / 0.72 / 0.82 | 0.52 / 0.69 / 0.66 | 0.51 / 0.72 / 0.76 | 0.52 / 0.74 / 0.75 | 0.57 / 0.69 / 0.57 | 0.54 / 0.63 / 0.76 |
| Gulf and Florida | 0.40 / 0.78 / 0.83 | 0.41 / 0.78 / 0.87 | 0.59 / 0.66 / 0.85 | 0.60 / 0.61 / 0.84 | 0.64 / 0.61 / 0.81 | 0.69 / 0.58 / 0.76 | 0.69 / 0.57 / 0.79 |
| Midwest | 0.33 / 0.87 / 0.90 | 0.40 / 0.84 / 0.87 | 0.44 / 0.83 / 0.84 | 0.51 / 0.77 / 0.77 | 0.49 / 0.78 / 0.79 | 0.56 / 0.77 / 0.78 | 0.61 / 0.76 / 0.72 |
| Mountain and Plains | 0.35 / 0.90 / 0.85 | 0.48 / 0.81 / 0.77 | 0.55 / 0.74 / 0.72 | 0.64 / 0.66 / 0.62 | 0.59 / 0.74 / 0.74 | 0.66 / 0.69 / 0.62 | 0.68 / 0.72 / 0.69 |
| Northeast | 0.36 / 0.90 / 0.81 | 0.42 / 0.86 / 0.77 | 0.46 / 0.85 / 0.77 | 0.52 / 0.83 / 0.73 | 0.54 / 0.81 / 0.66 | 0.53 / 0.81 / 0.73 | 0.51 / 0.81 / 0.73 |
| Pacific | 0.33 / 0.86 / 0.81 | 0.31 / 0.87 / 0.80 | 0.35 / 0.85 / 0.71 | 0.34 / 0.83 / 0.69 | 0.33 / 0.83 / 0.73 | 0.35 / 0.83 / 0.71 | 0.39 / 0.80 / 0.64 |
| South Central | 0.32 / 0.90 / 0.96 | 0.34 / 0.77 / 0.95 | 0.53 / 0.74 / 0.91 | 0.59 / 0.58 / 0.85 | 0.65 / 0.65 / 0.90 | 0.74 / 0.63 / 0.83 | 0.79 / 0.67 / 0.84 |
| Southeast | 0.24 / 0.88 / 0.86 | 0.36 / 0.90 / 0.64 | 0.40 / 0.88 / 0.66 | 0.46 / 0.87 / 0.56 | 0.46 / 0.89 / 0.63 | 0.48 / 0.82 / 0.54 | 0.49 / 0.87 / 0.46 |

## Reanalysis rain versus forecast-model rain

Location-years: 78. Sources: previous_runs_lead0.
Median daily rain MAE: 3.60 mm. Median daily rank correlation: 0.58. Median relative total bias (model − ERA5): -0.27. Median wet-day disagreement: 0.21.
Index on the last observed day, model-rain history minus ERA5 history: n=834, MAE 0.66 points, bias -0.05.

## NEON 2024 trap nights

Nights: 111. ERA5-index rank correlation with bite-weighted catch: 0.81.

| Lead | n | Rank corr. vs traps |
|---|---:|---:|
| 0 | 86 | 0.78 |
| 1 | 86 | 0.81 |
| 2 | 86 | 0.78 |
| 3 | 86 | 0.77 |
| 4 | 86 | 0.75 |
| 5 | 86 | 0.78 |
| 6 | 86 | 0.79 |

Rank correlation is the mean of within-location Spearman correlations
(locations with at least 8 paired days). Skill is 1 − MAE_forecast / MAE_baseline.
Persistence repeats the ERA5 peak from the day before the issue. Climatology is
the 2021–2023 mean ERA5 peak for that place and day of year (±3 days).

## Takeaways for API buyers

The 7-day outlook stays close to the index computed from the weather that
occurred. Mean absolute error is about a third of a point on the shortest
lead and about six tenths of a point on day 6. Rank correlation stays above
0.70 through day 6, so the outlook remains useful for saying which coming
nights are worse than others at the same place.

Category labels are most reliable on days 0–1 (about 82–85% agreement) and
still agree about 71% of the time on day 6. After day 2 the outlook beats
yesterday's observed peak only slightly, because the index changes slowly.
It continues to beat a day-of-year climatology through day 6.

Gulf, Florida, and Dallas degrade more than the Pacific coast. Alaska and
the Northeast hold category agreement better than the humid South.

Forecast-model rain in recent history is not the same as the ERA5 rain the
trees were trained on. Across location-years the median seasonal total is
27% lower in the forecast-model series, daily rank correlation is 0.58, and
swapping the rain source moves the last observed index by 0.66 points on
average. The Historical Forecast API was not used; the Previous Runs
shortest-lead series stood in for recent forecast-model rain. Production
uses self-hosted Open-Meteo 1.10.1; these scores use the public archive.

## Recommended product change

Keep the 7-day outlook, and label days 3–6 as lower confidence for the
absolute category. Days 0–2 can carry the category; later days are better
used as a ranking of coming nights at the same place. Do not change the
shipped v1.0.1 equations on the strength of this hindcast alone.

