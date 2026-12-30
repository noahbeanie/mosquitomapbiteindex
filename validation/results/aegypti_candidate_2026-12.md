# Aegypti candidate test

Candidate `aegypti_lag14_blend`, pre-specified in `aegypti_candidate_spec.md` before these scores.
No coefficient was fitted on Key West, Marathon, or Brownsville.

| Series | Current timing | Candidate timing | Change | Warm season, current | Warm season, candidate | Beyond calendar, current | Beyond calendar, candidate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Norfolk VA BG-Sentinel Ae. albopictus | 0.384 | 0.384 | 0.000 | 0.017 | 0.017 | 0.322 | 0.322 |
| Chicago weekly Ae. albopictus females | 0.190 | 0.210 | 0.020 | 0.201 | 0.221 | 0.172 | 0.183 |
| Key West BG-Sentinel Ae. aegypti | 0.219 | 0.356 | 0.137 | 0.076 | 0.039 | 0.166 | 0.177 |
| Marathon area BG traps Ae. aegypti | 0.413 | 0.507 | 0.094 | 0.334 | 0.286 | 0.353 | 0.286 |
| Brownsville 2017 BG-Sentinel container Aedes | 0.135 | 0.194 | 0.060 | 0.230 | 0.207 | — | — |
| Baltimore BG-Sentinel Ae. albopictus | 0.540 | 0.540 | 0.000 | 0.260 | 0.260 | — | — |

## Forward in time

- Key West BG-Sentinel Ae. aegypti, 2010-2015: timing 0.300 -> 0.424 (0.125), n 307.
- Key West BG-Sentinel Ae. aegypti, 2016-2020: timing 0.139 -> 0.300 (0.161), n 239.
- Marathon area BG traps Ae. aegypti, 2018-2019: timing 0.407 -> 0.466 (0.059), n 102.
- Marathon area BG traps Ae. aegypti, 2020-2021: timing 0.420 -> 0.560 (0.140), n 97.

## Regression checks

- St Augustine index mix: 0.698 -> 0.742 (0.045) on 89 nights. Tiger hybrid alone: 0.734.
- European cells: not rescored. The tiger path is unchanged, so those albopictus scores stay where they were.

## Gate

- Median aegypti timing change: 0.094.
- Key West 2016-2020 timing change: 0.161.
- The pre-specified timing gate passed.
- Not adopted. Warm-season timing fell by more than 0.02 at Key West (−0.037), Marathon (−0.048), and Brownsville (−0.023). Marathon beyond-calendar fell by 0.067. The original gate does not allow a reported score to worsen by more than 0.02.
- Candidate timing at Key West, 0.356, is still well below temperature alone, 0.679.
- Three sites are thin evidence.

## Why the packaged Keys score lags temperature

- The scored series is the abundance the index uses: aegypti chain times the yellow-fever weight plus tiger hybrid times the tiger weight. Rank scores do not need matching units. Weekly trap means were aligned to the same weeks as the daily model means.
- Key West week labels were scored as ISO weeks. Shifting the model window by one week changed the aegypti-chain correlation only from 0.170 to 0.183, so alignment is not the miss.
- Pruszynski 2022 was not used to train or choose the container model. The repo notes list the Key West paper as not yet scored.
- At Key West the diapause gate is 1 on every day, so tiger diapause is not the cause. Spin-up starts in 2008, two years before the traps.
- The aegypti chain is nearly flat across the year: monthly means stay between 0.48 and 0.79, while catch rises from about 1.2 in winter to 7.7 in June and then falls. September and October are the chain's highest months, when container water is highest and the catch is already falling. The chain follows rain-filled containers; the catch follows temperature.
- The packaged mix makes this worse at Marathon, where the tiger hybrid scores 0.159 and the aegypti chain scores 0.525. At Key West the aegypti chain alone scores 0.170, below the mix at 0.219, so the mix is not the Key West failure.

## Chicago winter taper

The county table gives Cook County tiger weight 0.615. The winter taper cuts the weight used by the index to 0.167. Chicago still counted 34,184 female *Ae. albopictus* in 2016–2026, including 5,011 in 2025 and 9,357 in 2026. A taper that strong looks too strong for a city with that summer catch.
