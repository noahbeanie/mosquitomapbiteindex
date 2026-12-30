"""Noise-aware gate for retrained model candidates.

The old scorecard rule keeps a change only if the target moves by more than 0.02
and nothing else falls by more than 0.02. Retraining the same recipe at another
seed already moves some metrics by more than that. This harness compares a
candidate recipe with the baseline recipe on paired seeds.

Deterministic post-hoc adjustments on a frozen model keep the old rule.

    python validation/noise_gate.py
"""
from __future__ import annotations

import math
import random
import statistics
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

TOLERANCE = 0.02
LEVEL_DROP = 0.15
TARGET_ALPHA = 0.05
FAMILY_ALPHA = 0.05


def oriented_gain(before: float, after: float, higher_is_better: bool) -> float:
    return (after - before) if higher_is_better else (before - after)


def mean_scores(by_seed: Mapping[str, Mapping[str, float]]) -> Dict[str, float]:
    names = set.intersection(*(set(scores) for scores in by_seed.values()))
    return {name: statistics.fmean(scores[name] for scores in by_seed.values()) for name in names}


def seed_range(by_seed: Mapping[str, Mapping[str, float]], name: str) -> float:
    values = [scores[name] for scores in by_seed.values() if name in scores]
    if len(values) < 2:
        return 0.0
    return max(values) - min(values)


def seed_sd(by_seed: Mapping[str, Mapping[str, float]], name: str) -> float:
    values = [scores[name] for scores in by_seed.values() if name in scores]
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values)


def _z(alpha: float) -> float:
    """One-sided normal critical value. statistics.NormalDist is stdlib."""
    alpha = min(max(alpha, 1e-12), 0.5)
    return statistics.NormalDist().inv_cdf(1.0 - alpha)


def paired_gains(baseline: Mapping[str, Mapping[str, float]],
                 candidate: Mapping[str, Mapping[str, float]],
                 name: str, higher_is_better: bool) -> List[float]:
    seeds = sorted(set(baseline) & set(candidate))
    return [oriented_gain(baseline[s][name], candidate[s][name], higher_is_better) for s in seeds]


def bootstrap_mean_ci(values: Sequence[float], n_boot: int = 400, seed: int = 17,
                      alpha: float = 0.05) -> Tuple[float, float]:
    """Percentile interval for a mean, resampling the provided site or year scores."""
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = []
    n = len(values)
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(statistics.fmean(sample))
    means.sort()
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


def judge_deterministic(before: Mapping[str, float], after: Mapping[str, float],
                        higher: Mapping[str, bool], targets: Iterable[str],
                        level_targets: Iterable[str] = ()) -> Dict[str, object]:
    """Old rule, kept for deterministic post-hoc adjustments on a frozen model."""
    target_set = set(targets)
    level_set = set(level_targets)
    regressions = []
    target_pass = False
    details = {}
    for name, before_value in before.items():
        if name not in after:
            continue
        gain = oriented_gain(before_value, after[name], higher.get(name, True))
        details[name] = gain
        if name in target_set or name in level_set:
            if name in level_set and gain > LEVEL_DROP:
                target_pass = True
            elif gain > TOLERANCE:
                target_pass = True
        elif gain < -TOLERANCE:
            regressions.append(name)
    return {
        "rule": "deterministic",
        "passed": bool(target_pass and not regressions),
        "target_pass": target_pass,
        "regressions": regressions,
        "gains": details,
    }


def judge_retrained(baseline: Mapping[str, Mapping[str, float]],
                    candidate: Mapping[str, Mapping[str, float]],
                    higher: Mapping[str, bool],
                    targets: Sequence[str],
                    level_targets: Sequence[str] = (),
                    noise_baseline: Optional[Mapping[str, Mapping[str, float]]] = None
                    ) -> Dict[str, object]:
    """Paired-seed gate for a retrained candidate.

    A target must beat both 0.02 and its noise margin. A level target may instead
    drop absolute error by more than 0.15 doublings and beyond noise. An unrelated
    metric regresses only when its degradation beats both 0.02 and a Bonferroni
    noise margin for the unrelated family.
    """
    seeds = sorted(set(baseline) & set(candidate))
    if len(seeds) < 2:
        raise ValueError("retrained gate needs at least two paired seeds")
    noise_source = noise_baseline or baseline
    names = sorted(set.intersection(*(set(baseline[s]) & set(candidate[s]) for s in seeds)))
    target_set = set(targets)
    level_set = set(level_targets)
    unrelated = [name for name in names if name not in target_set and name not in level_set]
    z_target = _z(TARGET_ALPHA)
    z_family = _z(FAMILY_ALPHA / max(len(unrelated), 1))

    details = {}
    target_pass = False
    regressions = []
    for name in names:
        gains = paired_gains(baseline, candidate, name, higher.get(name, True))
        mean_gain = statistics.fmean(gains)
        sigma = seed_sd(noise_source, name)
        # Paired seeds share the split noise; use the SD of the paired gains when
        # the candidate was actually rerun, otherwise the baseline seed SD.
        paired_sd = statistics.stdev(gains) if len(gains) > 1 else sigma
        se = paired_sd / math.sqrt(len(gains))
        target_margin = max(TOLERANCE, z_target * se)
        family_margin = max(TOLERANCE, z_family * se)
        details[name] = {
            "mean_gain": mean_gain,
            "paired_sd": paired_sd,
            "seed_sd": sigma,
            "target_margin": target_margin,
            "family_margin": family_margin,
        }
        if name in level_set and mean_gain > LEVEL_DROP and mean_gain > z_target * se:
            target_pass = True
        elif name in target_set and mean_gain > TOLERANCE and mean_gain > target_margin and mean_gain > seed_range(noise_source, name):
            target_pass = True
        elif name in unrelated and mean_gain < -TOLERANCE and mean_gain < -family_margin:
            regressions.append(name)
    return {
        "rule": "retrained",
        "seeds": seeds,
        "passed": bool(target_pass and not regressions),
        "target_pass": target_pass,
        "regressions": regressions,
        "metrics": details,
        "n_unrelated": len(unrelated),
    }


def seed_only_audit(baseline: Mapping[str, Mapping[str, float]],
                    higher: Mapping[str, bool]) -> Dict[str, object]:
    """Treat each other seed as if it were a candidate. No real recipe change."""
    seeds = sorted(baseline)
    accepted = 0
    rejected_no_gain = 0
    false_regressions = 0
    old_regressions = 0
    comparisons = 0
    for base_seed in seeds:
        for cand_seed in seeds:
            if base_seed == cand_seed:
                continue
            comparisons += 1
            # Noise comes from the whole baseline seed panel. The target is declared
            # in advance, not chosen as the metric that happened to move most.
            target = "towns/timing_median" if "towns/timing_median" in baseline[base_seed] else next(iter(baseline[base_seed]))
            verdict = _judge_unpaired(baseline[base_seed], baseline[cand_seed], higher,
                                      [target], baseline)
            if verdict["passed"]:
                accepted += 1
            if not verdict["target_pass"]:
                rejected_no_gain += 1
            false_regressions += len(verdict["regressions"])
            old = judge_deterministic(baseline[base_seed], baseline[cand_seed], higher, [target])
            old_regressions += len(old["regressions"])
    return {
        "comparisons": comparisons,
        "accepted": accepted,
        "rejected_for_no_gain": rejected_no_gain,
        "new_false_regressions": false_regressions,
        "old_false_regressions": old_regressions,
        "mean_new_false_regressions": false_regressions / comparisons if comparisons else float("nan"),
        "mean_old_false_regressions": old_regressions / comparisons if comparisons else float("nan"),
    }


def _judge_unpaired(before: Mapping[str, float], after: Mapping[str, float],
                    higher: Mapping[str, bool], targets: Sequence[str],
                    noise: Mapping[str, Mapping[str, float]]) -> Dict[str, object]:
    target_set = set(targets)
    unrelated = [name for name in before if name in after and name not in target_set]
    z_target = _z(TARGET_ALPHA)
    z_family = _z(FAMILY_ALPHA / max(len(unrelated), 1))
    target_pass = False
    regressions = []
    for name in before:
        if name not in after:
            continue
        gain = oriented_gain(before[name], after[name], higher.get(name, True))
        sigma = seed_sd(noise, name)
        se = sigma * math.sqrt(2.0)
        if name in target_set:
            if gain > TOLERANCE and gain > max(TOLERANCE, z_target * se) and gain > seed_range(noise, name):
                target_pass = True
        elif gain < -TOLERANCE and gain < -max(TOLERANCE, z_family * se):
            regressions.append(name)
    return {"passed": bool(target_pass and not regressions), "target_pass": target_pass,
            "regressions": regressions}
