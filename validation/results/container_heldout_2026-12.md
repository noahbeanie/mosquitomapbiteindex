# Held-out container Aedes scores for frozen v1.0.1

Zero-shot scores. The model was not retrained. Primary prediction is the packaged container abundance used by the index.
Temperature is the period mean of daily mean temperature. Calendar is the leave-one-year-out mean catch for the same week.

| Series | n | Packaged timing | Warm season | Beyond calendar | Between years | Temperature | Calendar | Species-matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Norfolk VA BG-Sentinel Ae. albopictus | 312 | 0.384 | 0.017 | 0.322 | 0.371 | 0.359 | 0.329 | 0.384 |
| Chicago weekly Ae. albopictus females | 179 | 0.190 | 0.201 | 0.172 | 0.309 | -0.023 | 0.486 | 0.228 |
| Key West BG-Sentinel Ae. aegypti | 546 | 0.219 | 0.076 | 0.166 | -0.345 | 0.679 | 0.672 | 0.170 |
| Marathon area BG traps Ae. aegypti | 199 | 0.413 | 0.334 | 0.353 | 0.400 | 0.754 | 0.705 | 0.525 |
| Brownsville 2017 BG-Sentinel container Aedes | 47 | 0.135 | 0.230 | — | — | 0.497 | — | 0.135 |
| Baltimore BG-Sentinel Ae. albopictus | 38 | 0.540 | 0.260 | — | 0.300 | 0.504 | — | 0.540 |

## Range and species mix

- Norfolk VA BG-Sentinel Ae. albopictus: table yellow 0.000, tiger 1.000; used after winter taper yellow 0.000, tiger 1.000; mix weights 0.000 / 1.000; observed tiger share 0.999.
- Chicago weekly Ae. albopictus females: table yellow 0.038, tiger 0.615; used after winter taper yellow 0.038, tiger 0.167; mix weights 0.037 / 0.162; observed tiger share 1.000.
- Key West BG-Sentinel Ae. aegypti: table yellow 0.841, tiger 0.997; used after winter taper yellow 0.841, tiger 0.997; mix weights 0.457 / 0.542; observed tiger share 0.000.
- Marathon area BG traps Ae. aegypti: table yellow 0.841, tiger 0.997; used after winter taper yellow 0.841, tiger 0.997; mix weights 0.457 / 0.542; observed tiger share 0.000.
- Brownsville 2017 BG-Sentinel container Aedes: table yellow 0.841, tiger 0.967; used after winter taper yellow 0.841, tiger 0.967; mix weights 0.463 / 0.532; observed tiger share 0.056.
- Baltimore BG-Sentinel Ae. albopictus: table yellow 0.000, tiger 1.000; used after winter taper yellow 0.000, tiger 0.964; mix weights 0.000 / 0.964; observed tiger share 1.000.

## Northern-edge CDC counties

- Arizona Maricopa: table tiger 0.000, albopictus 0.000 in 80090.000 trap-nights (0.000 per trap-night).
- Connecticut Fairfield: table tiger 0.997, albopictus 6434.000 in 10064.000 trap-nights (0.639 per trap-night).
- Connecticut New Haven: table tiger 0.997, albopictus 734.000 in 5122.000 trap-nights (0.143 per trap-night).
- Iowa Clinton: table tiger 0.000, albopictus 0.000 in 1502.000 trap-nights (0.000 per trap-night).
- Iowa Des Moines: table tiger 0.000, albopictus 729.000 in 3865.000 trap-nights (0.189 per trap-night).
- Iowa Fremont: table tiger 0.000, albopictus 0.000 in 1314.000 trap-nights (0.000 per trap-night).
- Iowa Jefferson: table tiger 0.000, albopictus 0.000 in 1567.000 trap-nights (0.000 per trap-night).
- Iowa Johnson: table tiger 0.000, albopictus 0.000 in 1634.000 trap-nights (0.000 per trap-night).
- Iowa Lee: table tiger 0.000, albopictus 1078.000 in 3864.000 trap-nights (0.279 per trap-night).
- Iowa Louisa: table tiger 0.000, albopictus 0.000 in 1435.000 trap-nights (0.000 per trap-night).
- Iowa Page: table tiger 0.000, albopictus 0.000 in 1707.000 trap-nights (0.000 per trap-night).
- Iowa Polk: table tiger 0.615, albopictus 580.000 in 1662.000 trap-nights (0.349 per trap-night).
- Iowa Van Buren: table tiger 0.000, albopictus 0.000 in 1696.000 trap-nights (0.000 per trap-night).
- New York Nassau: table tiger 1.000, albopictus 25894.000 in 10354.000 trap-nights (2.501 per trap-night).
- New York Rockland: table tiger 0.985, albopictus 9207.000 in 10265.000 trap-nights (0.897 per trap-night).
- New York Westchester: table tiger 0.985, albopictus 5515.000 in 5152.000 trap-nights (1.070 per trap-night).
- Wisconsin Dane: table tiger 0.000, albopictus 31.000 in 535.000 trap-nights (0.058 per trap-night).
- Wisconsin Milwaukee: table tiger 0.000, albopictus 0.000 in 891.000 trap-nights (0.000 per trap-night).
- Wisconsin Waukesha: table tiger 0.000, albopictus 239.000 in 362.000 trap-nights (0.660 per trap-night).

## Caveats

- St Augustine BG-Sentinel and European ovitraps were used to train or choose the packaged hybrid, so they are not scored here.
- Chicago counts have no trap-effort field. The city describes the Mosquito Counts dataset as all identified mosquitoes; BG-Sentinel is the trap CDPH uses for Aedes.
- Norfolk records no zero collections. Catch per recorded collection is biased high if empty traps were omitted.
- Brownsville 2017 is one year, so between-years and beyond-calendar are not scored. Hourly Brownsville traps from 2019 were used for time-of-day curves, not for this abundance series.
- Baltimore traps ran in short summer bouts, so the series is thinner than a weekly network.
- Container predictions are relative abundance, not females per trap, so level error is not reported.
- Norfolk, Chicago, Key West, and Marathon use Open-Meteo daily weather. Brownsville and Baltimore use NASA POWER daily weather because the Open-Meteo free archive returned a daily request limit.
- CDC challenge files are used only for the northern-edge presence check. They are not used for fitting.
- No model change was made. The aegypti chain, already computed as a diagnostic, does not beat the packaged mix on Key West and still loses to temperature on the aegypti series.
- A later pre-specified candidate, `aegypti_lag14_blend`, raised median aegypti timing by 0.094 and did not worsen the albopictus checks. It was not adopted: warm-season timing fell by more than 0.02 at all three aegypti sites, and Marathon beyond-calendar fell by 0.067. See `aegypti_candidate_2026-12.md`.
- Chicago winter taper cuts Cook County tiger weight from 0.615 to 0.167, which looks too strong beside 34,184 female *Ae. albopictus* counted in 2016–2026.

## Attribution

- City of Norfolk mosquito trap counts, https://data.norfolk.gov/d/wafq-k26c.
- City of Chicago Mosquito Counts, https://data.cityofchicago.org/d/gtpa-7bvk. This site provides applications using data that has been modified for use from its original source, www.cityofchicago.org, the official website of the City of Chicago. The City of Chicago makes no claims as to the content, accuracy, timeliness, or completeness of any of the data provided at this site. The data provided at this site is subject to change at any time. It is understood that the data provided at this site is being used at one's own risk.
- Pruszynski CA (2022) Data in Brief 41:107907, CC BY 4.0.
- Murray HL (2022) Research Ideas and Outcomes 8:e96714, CC0.
- Myer et al. Brownsville trap data, EPA dataset 10.23719/1503723, public domain.
- LaDeau et al. Baltimore adult trap archive, Cary Institute figshare, CC BY 4.0.
- CDC Epidemic Prediction Initiative Aedes Forecasting Challenge 2020 county files, acknowledgment requested.
