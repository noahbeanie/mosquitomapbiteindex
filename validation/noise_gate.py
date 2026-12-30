"""Noise-aware gate for retrained model candidates.

Deterministic post-hoc adjustments on a frozen model keep the old rule.
A retrained candidate is compared with the baseline recipe on paired seeds.

    python validation/noise_gate.py --baseline scores.json --candidate scores.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

TOLERANCE = 0.02
LEVEL_DROP = 0.15
HARD_LOSS_CAP = 0.05
LEVEL_HARD_CAP = 0.15
TARGET_ALPHA = 0.05
FDR_Q = 0.10
MIN_SEEDS = 4


def oriented_gain(before: float, after: float, higher_is_better: bool) -> float:
    return (after - before) if higher_is_better else (before - after)


def mean_scores(by_seed: Mapping[str, Mapping[str, float]]) -> Dict[str, float]:
    names = set.intersection(*(set(scores) for scores in by_seed.values()))
    return {name: statistics.fmean(scores[name] for scores in by_seed.values()) for name in names}


def seed_sd(by_seed: Mapping[str, Mapping[str, float]], name: str) -> float:
    values = [scores[name] for scores in by_seed.values() if name in scores]
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values)


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3e-12
    am = bm = az = 1.0
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    bz = 1.0 - qab * x / qap
    for m in range(1, max_iter + 1):
        em = float(m)
        tem = em + em
        d = em * (b - em) * x / ((qam + tem) * (a + tem))
        ap = az + d * am
        bp = bz + d * bm
        d = -(a + em) * (qab + em) * x / ((a + tem) * (qap + tem))
        app = ap + d * az
        bpp = bp + d * bz
        am, bm, az = ap / bpp, bp / bpp, app / bpp
        bz = 1.0
        if abs(az - am) < eps * abs(az):
            return az
    return az


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    front = math.exp(ln)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t: float, df: float) -> float:
    """One-sided upper tail P(T >= t) for Student-t."""
    if df <= 0:
        return float("nan")
    x = df / (df + t * t)
    tail = 0.5 * _reg_inc_beta(df / 2.0, 0.5, x)
    return tail if t >= 0 else 1.0 - tail


def student_t_crit(df: float, alpha: float) -> float:
    """One-sided critical value with P(T >= crit) = alpha."""
    lo, hi = 0.0, 1.0
    while student_t_sf(hi, df) > alpha and hi < 1e6:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_sf(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def paired_gains(baseline: Mapping[str, Mapping[str, float]],
                 candidate: Mapping[str, Mapping[str, float]],
                 name: str, higher_is_better: bool) -> List[float]:
    seeds = sorted(set(baseline) & set(candidate))
    return [oriented_gain(baseline[s][name], candidate[s][name], higher_is_better) for s in seeds]


def bootstrap_mean_ci(values: Sequence[float], n_boot: int = 400, seed: int = 17,
                      alpha: float = 0.05) -> Tuple[float, float]:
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


def missing_metrics(baseline: Mapping[str, float], candidate: Mapping[str, float]) -> List[str]:
    return sorted(name for name in baseline if name not in candidate)


def judge_deterministic(before: Mapping[str, float], after: Mapping[str, float],
                        higher: Mapping[str, bool], targets: Iterable[str],
                        level_targets: Iterable[str] = ()) -> Dict[str, object]:
    """Old rule for deterministic post-hoc adjustments on a frozen model."""
    target_set = set(targets)
    level_set = set(level_targets)
    missing = missing_metrics(before, after)
    regressions = []
    target_pass = False
    details = {}
    for name, before_value in before.items():
        if name not in after:
            continue
        gain = oriented_gain(before_value, after[name], higher.get(name, True))
        details[name] = gain
        if name in level_set:
            if gain > LEVEL_DROP:
                target_pass = True
        elif name in target_set and gain > TOLERANCE:
            target_pass = True
        elif name not in target_set and name not in level_set and gain < -TOLERANCE:
            regressions.append(name)
    return {
        "rule": "deterministic",
        "passed": bool(target_pass and not regressions and not missing),
        "target_pass": target_pass,
        "regressions": regressions,
        "missing": missing,
        "gains": details,
    }


def _bh_reject(pvalues: Mapping[str, float], q: float) -> List[str]:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    cutoff = -1
    for rank, (_, p) in enumerate(items, start=1):
        if p <= q * rank / m:
            cutoff = rank
    if cutoff < 0:
        return []
    return [name for name, _ in items[:cutoff]]


def judge_retrained(baseline: Mapping[str, Mapping[str, float]],
                    candidate: Mapping[str, Mapping[str, float]],
                    higher: Mapping[str, bool],
                    targets: Sequence[str],
                    level_targets: Sequence[str] = ()
                    ) -> Dict[str, object]:
    """Paired-seed gate. Needs at least MIN_SEEDS shared seeds."""
    seeds = sorted(set(baseline) & set(candidate))
    if len(seeds) < MIN_SEEDS:
        raise ValueError(f"retrained gate needs at least {MIN_SEEDS} paired seeds")
    base_names = set.intersection(*(set(baseline[s]) for s in seeds))
    cand_names = set.intersection(*(set(candidate[s]) for s in seeds))
    missing = sorted(base_names - cand_names)
    names = sorted(base_names & cand_names)
    target_set = set(targets)
    level_set = set(level_targets)
    unrelated = [name for name in names if name not in target_set and name not in level_set]
    df = len(seeds) - 1
    t_crit = student_t_crit(df, TARGET_ALPHA)

    details = {}
    target_pass = False
    p_loss = {}
    for name in names:
        gains = paired_gains(baseline, candidate, name, higher.get(name, True))
        mean_gain = statistics.fmean(gains)
        paired_sd = statistics.stdev(gains) if len(gains) > 1 else 0.0
        se = paired_sd / math.sqrt(len(gains)) if paired_sd > 0 else 0.0
        margin = t_crit * se
        details[name] = {
            "mean_gain": mean_gain,
            "paired_sd": paired_sd,
            "se": se,
            "t_crit": t_crit,
            "margin": margin,
        }
        if name in level_set and mean_gain > LEVEL_DROP and (se == 0.0 or mean_gain > margin):
            target_pass = True
        elif name in target_set and mean_gain > TOLERANCE and (se == 0.0 or mean_gain > margin):
            target_pass = True
        if name in unrelated:
            # One-sided p-value for a loss. A zero SE with a loss beyond 0.02 is treated as certain.
            if se == 0.0:
                p_loss[name] = 0.0 if mean_gain < -TOLERANCE else 1.0
            else:
                t_stat = (-mean_gain) / se
                p_loss[name] = student_t_sf(t_stat, df)

    fdr_hits = set(_bh_reject(p_loss, FDR_Q))
    regressions = []
    capped = []
    for name in unrelated:
        loss = -details[name]["mean_gain"]
        cap = LEVEL_HARD_CAP if not higher.get(name, True) else HARD_LOSS_CAP
        if loss > cap:
            capped.append(name)
            regressions.append(name)
        elif loss > TOLERANCE and name in fdr_hits:
            regressions.append(name)
    return {
        "rule": "retrained",
        "seeds": seeds,
        "passed": bool(target_pass and not regressions and not missing),
        "target_pass": target_pass,
        "regressions": regressions,
        "hard_cap_losses": capped,
        "missing": missing,
        "metrics": details,
        "n_unrelated": len(unrelated),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--target", action="append", default=[])
    parser.add_argument("--level-target", action="append", default=[])
    args = parser.parse_args()
    baseline = json.loads(open(args.baseline).read())
    candidate = json.loads(open(args.candidate).read())
    higher = baseline.get("higher_is_better") or candidate.get("higher_is_better") or {}
    verdict = judge_retrained(baseline["seeds"], candidate["seeds"], higher,
                              args.target, args.level_target)
    print(json.dumps({k: verdict[k] for k in ("passed", "target_pass", "regressions", "missing", "hard_cap_losses")}, indent=1))


if __name__ == "__main__":
    main()
