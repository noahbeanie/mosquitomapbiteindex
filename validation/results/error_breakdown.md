# Error breakdown for MosquitoMap Bite Index v1.0.1

Validation only. Numbers come from existing scorecard files and from
re-scoring the frozen packaged model on kept town nightly means.
No model weights were changed.

## Town networks: level error by climate

| Climate | n | median |level| doublings | worst |
|---|---:|---:|---:|
| arid_west | 11 | 1.94 | 6.34 |
| continental | 10 | 1.72 | 5.56 |
| humid_subtropical | 23 | 1.53 | 5.44 |

## Town networks: timing by latitude band

| Band | n | median timing | worst |
|---|---:|---:|---:|
| 32-40 N | 16 | 0.25 | -0.14 |
| 40-50 N | 13 | 0.38 | -0.02 |
| south of 32 N | 15 | 0.53 | 0.16 |

## Town networks: timing by guild

| Guild | n | median timing | worst |
|---|---:|---:|---:|
| marsh | 14 | 0.25 | -0.14 |
| floodwater | 13 | 0.46 | 0.07 |
| culex | 13 | 0.58 | 0.10 |
| snowmelt | 4 | 0.63 | 0.13 |

## Re-scored nightly absolute level error by season

| Season | n | median |log2 error| |
|---|---:|---:|
| spring | 5280 | 1.74 |
| summer | 15448 | 1.58 |
| winter | 1260 | 1.38 |
| fall | 7424 | 1.30 |

## Year type (within each network's own summers)

| Year type | n | median |level| doublings |
|---|---:|---:|
| dry/cool | 52 | 1.93 |
| wet/hot | 88 | 1.61 |
| wet/cool | 144 | 1.20 |
| dry/hot | 144 | 1.16 |

## Chicago rain sign

- Scorecard between-years Spearman: -0.09
- Season-mean catch vs summer rain, traps: -0.28
- Season-mean catch vs summer rain, model: +0.34
- Weekly catch vs 28-day rain, traps: +0.08
- Weekly catch vs 28-day rain, model: +0.17

The between-years failure is the season-total sign: wetter Chicago summers
had fewer gravid-trap *Culex*, and the model predicted more.

## Top failure patterns

1. **Town level error is largest in the arid West and a few eastern towns.** Salt Lake City, Utah floodwater level -6.34 doublings
2. **Floodwater and marsh timing fail in dry western towns.** lowest timing Las Vegas, Nevada marsh -0.14
3. **Chicago between-years Culex: rain sign disagrees with storm-drain traps.** scorecard between-years -0.09473684210526315; season rain vs observed -0.28421052631578947; season rain vs model 0.3443609022556391
4. **Rain-catch sign errors outside Chicago.** 14 network-guild pairs where 28-day rain correlates with opposite signs. The largest gaps are Boise floodwater (traps -0.09, model +0.79), Las Vegas marsh (traps +0.06, model -0.77), Salt Lake City marsh (traps -0.67, model +0.02) and floodwater (traps -0.37, model +0.30), and Riverside *Culex* (traps -0.02, model +0.57). Some of the 14 pairs have near-zero trap correlations.
5. **Absolute level error by season.** worst season median |level| spring 1.74

Pooled night-to-night timing across all towns is not the same as the per-network
scorecard timing. Per-network marsh timing remains the weak guild (median 0.25).

## NEON held-out latitude bands (existing abundance_training.json)

### floodwater

| Band | sites | within-site timing | warm season | level median |
|---|---:|---:|---:|---:|
| all sites | 39 | 0.68 | 0.50 | 0.91 |
| south of 32 N | 7 | 0.62 | 0.55 | 1.36 |
| 32-40 N | 15 | 0.71 | 0.50 | 1.38 |
| 40-50 N | 14 | 0.75 | 0.41 | 0.55 |
| north of 50 N | 3 | 0.65 | — | 0.42 |

### snowmelt

| Band | sites | within-site timing | warm season | level median |
|---|---:|---:|---:|---:|
| all sites | 30 | 0.71 | 0.62 | 0.59 |
| south of 32 N | 4 | 0.31 | 0.31 | 0.05 |
| 32-40 N | 7 | 0.52 | 0.54 | 0.22 |
| 40-50 N | 14 | 0.86 | 0.77 | 1.29 |
| north of 50 N | 5 | 0.86 | 0.71 | 1.14 |

### marsh

| Band | sites | within-site timing | warm season | level median |
|---|---:|---:|---:|---:|
| all sites | 44 | 0.47 | 0.26 | 0.70 |
| south of 32 N | 7 | 0.32 | 0.14 | 3.45 |
| 32-40 N | 17 | 0.47 | 0.21 | 0.59 |
| 40-50 N | 16 | 0.65 | 0.52 | 0.59 |
| north of 50 N | 4 | 0.81 | -0.28 | 0.40 |

### culex

| Band | sites | within-site timing | warm season | level median |
|---|---:|---:|---:|---:|
| all sites | 38 | 0.67 | 0.50 | 0.48 |
| south of 32 N | 8 | 0.59 | 0.47 | 1.48 |
| 32-40 N | 17 | 0.72 | 0.47 | 1.11 |
| 40-50 N | 13 | 0.67 | 0.51 | 0.28 |
| north of 50 N | 0 | nan | — | 0.01 |

### standing-water total

| Band | sites | within-site timing | warm season | level median |
|---|---:|---:|---:|---:|
| all sites | 45 | 0.69 | 0.42 | 0.95 |
| south of 32 N | 8 | 0.42 | 0.26 | 2.58 |
| 32-40 N | 17 | 0.68 | 0.38 | 1.01 |
| 40-50 N | 16 | 0.75 | 0.56 | 0.70 |
| north of 50 N | 4 | 0.81 | -0.28 | 0.40 |

