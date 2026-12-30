# Proposed replacement for RESEARCH.md section 5

This is a proposal only. The shipped gate is unchanged until the owner adopts it.

## 5. How a change is judged

1. State the target metric and the metrics the change must leave alone.
2. Test on sites, networks, or years the fit did not see.
3. If the change is a deterministic adjustment on a frozen model, keep the old rule: the target must improve by more than 0.02, or median level error must fall by more than 0.15 doublings, and no unrelated metric may fall by more than 0.02. A missing scorecard metric fails the comparison.
4. If the change retrains trees, rerun the baseline recipe and the candidate recipe at the same seeds, at least four. Average each metric across those seeds. A target passes only when the mean paired gain is more than 0.02 and larger than its Student-t noise margin. A level target may instead cut absolute error by more than 0.15 doublings and by more than its noise margin.
5. An unrelated metric counts as a regression when its mean paired loss is more than 0.02 and the loss survives a Benjamini-Hochberg false-discovery check at 0.10 across the unrelated family. Any unrelated loss larger than 0.05, or any unrelated level-error loss larger than 0.15 doublings, counts as a regression even if that check does not flag it. A missing baseline metric fails the comparison.
6. Where site or year scores are saved, report a bootstrap interval as well as the seed margin. The bootstrap describes sampling noise; it does not replace the held-out split.
7. Save the scorecard and record the result, whichever way it went.

The noise margin is the standard error of the paired seed gains, multiplied by the one-sided Student-t critical value at 0.05 with degrees of freedom equal to the number of paired seeds minus one.

Write a multi-seed scorecard with `python validation/seed_scorecard.py --recipe baseline --seeds 0-3 --out scores.json`, then judge it with `python validation/noise_gate.py --baseline baseline.json --candidate candidate.json --target towns/timing --level-target towns/level`.

## Gate check

The check uses a representative subset, not the full packaged scorecard: 5-fold NEON domain CV for each guild, plus unseen-town timing and level. Chicago, Florida, and the packaged trees are omitted because a full scorecard at 20 seeds was unnecessary for this audit.

Twenty baseline seeds of the unchanged recipe were split into disjoint groups of four. `judge_retrained` compared one group with another. Across 40 draws the new gate accepted none and flagged a regression in none. The old ±0.02 rule, applied to the same averaged groups, flagged a regression in 52.5% of draws. On single-seed pairs the old rule flagged a regression in 90% of 190 comparisons.

Known shifts were then injected into those same disjoint comparisons. A target gain of 0.03 was detected in 72.5% of draws; gains of 0.05 and 0.10 were detected in every draw. An unrelated loss of 0.03, 0.05, or 0.10 on NEON Culex within-site timing was detected in every draw.

The joint wildland-plus-town recipe was rerun at seeds 0–7 against the baseline recipe at the same seeds. Town timing rose by 0.086 and the target cleared the noise margin, but several NEON metrics fell past the hard cap, so both the old rule and the new gate reject the candidate. VecDyn licensing is unresolved, so that demonstration is diagnostic only.

Compute on this machine: 709 s for 20 baseline seeds and 569 s for 8 joint seeds.
