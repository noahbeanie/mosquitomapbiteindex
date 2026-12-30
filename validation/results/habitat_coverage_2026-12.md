# Offline habitat-layer coverage audit

Lookup radius is 20 km. The packaged file has 333 priors: 301 city/forecast
anchors plus 32 parks. `habitat.lookup` returns the nearest prior within 20 km,
otherwise `None`, and a miss leaves every guild multiplier at 1.0.

## Live site points

The attached live-site list has 326 forecast points. 304 are covered. The 22
misses are all Northeast points added after the original 301-anchor scoring:

| Point | Nearest prior | Distance |
| --- | --- | --- |
| worcester-ma | providence-ri | 58.4 km |
| springfield-ma | providence-ri | 102.1 km |
| new-bedford-ma | providence-ri | 45.5 km |
| pittsfield-ma | east-greenbush-ny | 40.6 km |
| hartford-ct | bridgeport-ct | 77.4 km |
| new-haven-ct | bridgeport-ct | 26.1 km |
| new-london-ct | providence-ri | 77.3 km |
| trenton-nj | philadelphia-pa | 46.4 km |
| atlantic-city-nj | philadelphia-pa | 91.1 km |
| dover-de | wilmington-de | 65.4 km |
| milford-de | salisbury-md | 63.2 km |
| georgetown-de | salisbury-md | 41.1 km |
| woonsocket-ri | providence-ri | 21.6 km |
| newport-ri | providence-ri | 38.1 km |
| westerly-ri | providence-ri | 60.4 km |
| concord-nh | manchester-nh | 24.5 km |
| portsmouth-nh | manchester-nh | 57.4 km |
| keene-nh | manchester-nh | 67.3 km |
| berlin-nh | lewiston-me | 87.4 km |
| rutland-vt | park-adirondack-park | 95.2 km |
| brattleboro-vt | manchester-nh | 91.3 km |
| st-johnsbury-vt | burlington-vt | 95.2 km |

Camden, NJ and the two extra DC points are within 20 km of an existing prior
even though they have no prior of their own.

MosquitoMap.US currently describes 326 forecast anchors and inverse-distance
blending of the six nearest points for ZIP and map queries. If the live cron
runs the model at those 326 coordinates, covering the 22 Northeast points is
enough for the snapped site forecasts. Arbitrary coordinates are different:
the Python package looks up habitat at the requested latitude and longitude.
A 0.5° land-ish CONUS grid within 80 km of a forecast point is only 6.9%
covered (154 / 2,220). Most arbitrary points therefore get no habitat
adjustment.

## Validation sites

NEON: 3 / 47 sites covered (GRSM, NOGP, PUUM). Median nearest-prior distance
is 55 km. The shipped wetland gate was calibrated on NEON out-of-fold
residuals, but runtime lookup still misses almost every NEON coordinate.

VecDyn town networks: 12 / 26 catalogue centres covered. Of the 14 networks
on the packaged town scorecard, 8 are covered and 6 are not: Collier (20.1 km),
Hernando, Manatee, Norfolk County MA, South Bend, and Suffolk.

California county population points from PR #6: 7 / 20 covered. The 13 misses
are Butte, Colusa, Glenn, Kings, Madera, Merced, Orange, Placer, Riverside,
San Bernardino, Stanislaus, Sutter, and Yuba.

## VectorSurv California CO2, frozen v1.0.1

Scoring uses the PR #6 bite-weighted CO2 aggregation and
`level_doublings` definition, at the 20 county population points. Colusa and
Glenn have no CO2 rows in the 2026-12-15 snapshot. Butte has one month and is
excluded from the medians. 17 counties remain.

| Slice | Habitat | Counties | Timing median | Between-places rank | Signed level | Absolute level |
| --- | --- | --- | --- | --- | --- | --- |
| All | on | 17 | -0.041 | 0.017 | -4.485 | 4.485 |
| All | off | 17 | -0.041 | 0.059 | -5.215 | 5.215 |
| Covered | on | 7 | -0.109 | -0.571 | -4.485 | 4.485 |
| Covered | off | 7 | -0.109 | -0.107 | -5.382 | 5.382 |
| Uncovered | on | 10 | 0.039 | 0.103 | -4.532 | 4.532 |
| Uncovered | off | 10 | 0.039 | 0.103 | -4.532 | 4.532 |

The all-county habitat-on figures match the PR #6 v1.0.1 VectorSurv CO2
headline: timing −0.041 and signed level −4.485 doublings. Turning the layer
off moves the overall miss from −4.485 to −5.215. Covered counties improve
when the layer is on (−5.382 to −4.485). Uncovered counties are unchanged,
as required by a miss. Uncovered median error (−4.532) is essentially the
same as covered error (−4.485). Missing coverage therefore does not explain
the roughly −4.5 doubling miss. Covered valley counties that already receive
an oasis boost, including Fresno (−4.485) and Kern (−4.550), remain far below
the traps.

Ranking across counties is near zero with the layer on or off. Timing is
unchanged by a constant habitat multiplier.

## Jev scoring cost

`TYPESAFE_API_KEY` is not available in this environment, and TypeSafe does
not offer free credits. No account was created.

The dual-scale Jev run billed 510,630 input tokens for 168 three-kilometre
tiles, about 3,040 input tokens per tile. At the current $0.042 per million
input tokens, one tile is about $0.00013.

| Batch | Tiles | Estimated input tokens | Estimated cost |
| --- | --- | --- | --- |
| 22 missing site points, centre tile | 22 | 67,000 | $0.003 |
| Same 22 points, 5-tile 6 km rosette | 110 | 334,000 | $0.014 |
| 13 uncovered California counties, centre tile | 13 | 40,000 | $0.002 |
| 6 uncovered town-scorecard centres, centre tile | 6 | 18,000 | $0.001 |

The cash cost is negligible. The blocker is the missing key, not the price.

## Free public-data fallback

A linear map from NWI, NLCD, WorldCover, and MIrAD-US 3 km features was fit
to the 333 existing Jev scores and scored with 5-degree longitude hold-out.
JRC surface-water tiles were not required for this rejection: NWI and NLCD
already supply wetland and water shares, and the reconstruction failed on
those features.

| Field | Hold-out Spearman | Hold-out MAE |
| --- | --- | --- |
| wet | 0.287 | 0.157 |
| oasis | 0.604 | 0.185 |
| arid | 0.604 | 0.175 |
| tidal | 0.566 | 0.119 |
| canals | 0.524 | 0.133 |
| ret_ponds | 0.461 | 0.149 |
| urban | 0.653 | 0.337 |

Wet-gate agreement is 0.844, below the 0.847 majority-class baseline.
Oasis-gate agreement is 0.778 against a 0.715 baseline. Raw NLCD wetland
share correlates with Jev `wet` at only 0.402, in line with the earlier
WorldCover+NWI wetland correlation of 0.360 and well below Jev's 0.720.

On the 14 town-scorecard centres, the fallback does not reproduce the
shipped multipliers. With an arid-gate illustration of 300 mm/yr, Riverside
Culex would fall from 5.66 to 1.65, Boise from 2.50 to 1.40, and Las Vegas
would rise from 1.95 to 4.36. Collier and Manatee would newly fire the
wetland gate. Town trap series were not re-fetched; the reconstruction
already fails the 333-point and town-centre checks.

## Recommendation

Keep the shipped v1.0.1 habitat layer unchanged. Do not add the public-data
fallback. The useful next step, when a TypeSafe key is already available, is
to score the 22 Northeast forecast points with the existing Jev questions,
optionally with the same 5-tile rosette used for other metros. That would
close the live-site gap. It would not repair the California −4.5 doubling
miss.
