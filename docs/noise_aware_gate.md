# Proposed replacement for RESEARCH.md section 5

This is a proposal only. The shipped gate is unchanged until the owner adopts it.

## 5. How a change is judged

1. State the target metric and the metrics the change must leave alone.
2. Test on sites, networks, or years the fit did not see.
3. If the change is a deterministic adjustment on a frozen model, keep the old rule: the target must improve by more than 0.02, or median level error must fall by more than 0.15 doublings, and no unrelated metric may fall by more than 0.02.
4. If the change retrains trees, rerun the baseline recipe and the candidate recipe at the same seeds, at least four. Average each metric across those seeds. A target passes only when the mean paired gain is more than 0.02, larger than its noise margin, and larger than the baseline seed range for that metric. A level target may instead cut absolute error by more than 0.15 doublings and by more than its noise margin.
5. An unrelated metric counts as a regression only when its mean paired loss is more than 0.02 and larger than a Bonferroni noise margin for the unrelated family. Seed noise alone should not fail a candidate.
6. Where site or year scores are saved, report a bootstrap interval as well as the seed margin. The bootstrap describes sampling noise; it does not replace the held-out split.
7. Save the scorecard and record the result, whichever way it went.

The noise margin is the standard error of the paired seed gains, multiplied by a one-sided normal critical value. The target uses 0.05. The unrelated family uses 0.05 divided by the number of unrelated metrics.
