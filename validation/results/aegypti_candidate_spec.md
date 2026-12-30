# Pre-specified aegypti candidate

Written before any candidate score was computed. The frozen-model diagnosis is already known: at Key West the aegypti chain stays high in autumn while catches fall, same-week temperature ranks the catch at 0.679, and the tiger diapause gate is 1 throughout.

## Candidate

`aegypti_lag14_blend`, applied only to the yellow-fever share.

- For each day, take the mean daily temperature of the previous 14 days, not including the scored day. Fourteen days is the development time implied by the package's own *Ae. aegypti* development curve near 28 °C, about 8 days, plus about a week of adult accumulation. The lag is not chosen from the held-out scores.
- Convert that temperature with the package's *Ae. aegypti* development curve, divided by the curve's peak, and clamp to 0–1.
- Blend that index with the existing aegypti chain by a geometric mean, the same form already used for the tiger hybrid. If either input is 0, the blended abundance is 0.
- Leave the tiger hybrid unchanged.
- The packaged container abundance remains `aegypti_share * yellow_weight + tiger_hybrid * tiger_weight`.
- No coefficient is fitted on Key West, Marathon, or Brownsville.

A mix rule that forces the Keys toward aegypti is not part of this candidate. Key West's aegypti chain alone scored below the current mix, so a mix change is not the first fix to test, and a Keys-only rule would be hard to separate from these sites.

## Evaluation

- Score Key West, Marathon, and Brownsville. There is no fitted parameter, so leave-one-site-out is the same as the site score. Report each site and the median timing change.
- Forward in time: Key West 2010–2015 versus 2016–2020, and Marathon 2018–2019 versus 2020–2021. Brownsville is one season and cannot support a forward split.
- Also report warm-season timing and beyond-calendar skill.
- Regression checks: Norfolk, Chicago, and Baltimore albopictus timing; St Augustine, both the published tiger-hybrid score and the index mix; European albopictus cells if their weather is already cached. The tiger path is not changed, so a European or St Augustine hybrid change would mean the implementation leaked.
- Gate: median timing on the three aegypti sites improves by more than 0.02, Key West 2016–2020 timing does not fall by more than 0.02, and no checked albopictus timing falls by more than 0.02.
- Three sites are thin evidence even if the gate passes.
