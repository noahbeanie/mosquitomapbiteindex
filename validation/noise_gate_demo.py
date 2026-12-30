"""Audit the retrained gate on disjoint baseline seeds and judge a paired candidate.

    python validation/noise_gate_demo.py

The seed panel is a representative subset: NEON domain CV plus unseen towns.
The joint-town candidate uses VecDyn records whose license is unresolved, so the
demonstration is diagnostic only.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from noise_gate import judge_deterministic, judge_retrained, mean_scores  # noqa: E402

BASELINE20 = HERE / "results" / "seed_scorecard_baseline20.json"
BASELINE8 = HERE / "results" / "seed_scorecard_baseline8.json"
JOINT8 = HERE / "results" / "seed_scorecard_joint8.json"
OUT = HERE / "results" / "noise_gate_demo.json"
TARGET = "towns/timing"
LEVEL_TARGET = "towns/level"
LOSS_METRIC = "neon/culex/within"
GROUP = 4
DRAWS = 40


def disjoint_groups(seeds, rng):
    chosen = rng.sample(list(seeds), 2 * GROUP)
    return chosen[:GROUP], chosen[GROUP:]


def subset(by_seed, seeds):
    """Relabel a disjoint seed group onto shared keys so judge_retrained can pair them."""
    return {str(i): by_seed[str(seed)] for i, seed in enumerate(seeds)}


def old_rule(baseline, candidate, higher):
    return judge_deterministic(mean_scores(baseline), mean_scores(candidate), higher,
                               [TARGET], [LEVEL_TARGET])


def inject(candidate, metric, delta, higher_is_better):
    out = {}
    for seed, scores in candidate.items():
        row = dict(scores)
        row[metric] = scores[metric] + (delta if higher_is_better else -delta)
        out[seed] = row
    return out


def audit(baseline, higher):
    seeds = sorted(baseline, key=int)
    rng = random.Random(11)
    new_accept = new_reg = old_accept = old_reg = 0
    old_single_reg = 0
    single_n = 0
    for _ in range(DRAWS):
        base_seeds, cand_seeds = disjoint_groups(seeds, rng)
        base = subset(baseline, base_seeds)
        cand = subset(baseline, cand_seeds)
        verdict = judge_retrained(base, cand, higher, [TARGET], [LEVEL_TARGET])
        new_accept += int(verdict["passed"])
        new_reg += int(bool(verdict["regressions"]))
        old = old_rule(base, cand, higher)
        old_accept += int(old["passed"])
        old_reg += int(bool(old["regressions"]))
    for i, a in enumerate(seeds):
        for b in seeds[i + 1:]:
            single_n += 1
            old = judge_deterministic(baseline[a], baseline[b], higher, [TARGET], [LEVEL_TARGET])
            old_single_reg += int(bool(old["regressions"]))
    return {
        "draws": DRAWS,
        "group_size": GROUP,
        "n_seeds": len(seeds),
        "new_false_acceptance": new_accept / DRAWS,
        "new_false_regression": new_reg / DRAWS,
        "old_averaged_false_acceptance": old_accept / DRAWS,
        "old_averaged_false_regression": old_reg / DRAWS,
        "old_single_seed_false_regression": old_single_reg / single_n,
        "old_single_seed_comparisons": single_n,
    }


def power(baseline, higher):
    seeds = sorted(baseline, key=int)
    rng = random.Random(23)
    rows = []
    for delta in (0.03, 0.05, 0.10):
        gain_hit = loss_hit = 0
        for _ in range(DRAWS):
            base_seeds, cand_seeds = disjoint_groups(seeds, rng)
            base = subset(baseline, base_seeds)
            cand = subset(baseline, cand_seeds)
            gained = inject(cand, TARGET, delta, True)
            lost = inject(cand, LOSS_METRIC, -delta, True)
            gain_v = judge_retrained(base, gained, higher, [TARGET], [LEVEL_TARGET])
            loss_v = judge_retrained(base, lost, higher, [TARGET], [LEVEL_TARGET])
            gain_hit += int(gain_v["target_pass"])
            loss_hit += int(LOSS_METRIC in loss_v["regressions"] or LOSS_METRIC in loss_v["hard_cap_losses"])
        rows.append({
            "delta": delta,
            "target_detection": gain_hit / DRAWS,
            "loss_detection": loss_hit / DRAWS,
        })
    return rows


def paired_demo(base_blob, joint_blob):
    higher = base_blob["higher_is_better"]
    base = base_blob["seeds"]
    cand = joint_blob["seeds"]
    verdict = judge_retrained(base, cand, higher, [TARGET], [LEVEL_TARGET])
    old = old_rule(base, cand, higher)
    means = {
        "baseline_town_timing": statistics.fmean(s["towns/timing"] for s in base.values()),
        "joint_town_timing": statistics.fmean(s["towns/timing"] for s in cand.values()),
        "baseline_town_level": statistics.fmean(s["towns/level"] for s in base.values()),
        "joint_town_level": statistics.fmean(s["towns/level"] for s in cand.values()),
    }
    return {
        "seeds": sorted(base, key=int),
        "means": means,
        "old_gate": {"passed": old["passed"], "target_pass": old["target_pass"],
                     "regressions": old["regressions"]},
        "noise_gate": {"passed": verdict["passed"], "target_pass": verdict["target_pass"],
                       "regressions": verdict["regressions"],
                       "hard_cap_losses": verdict["hard_cap_losses"],
                       "missing": verdict["missing"]},
        "town_timing_mean_gain": verdict["metrics"]["towns/timing"]["mean_gain"],
        "town_level_mean_gain": verdict["metrics"]["towns/level"]["mean_gain"],
    }


def main() -> None:
    baseline_blob = json.loads(BASELINE20.read_text())
    baseline = baseline_blob["seeds"]
    higher = baseline_blob["higher_is_better"]
    report = {
        "subset": baseline_blob["subset"],
        "audit": audit(baseline, higher),
        "power": power(baseline, higher),
        "note": "VecDyn licensing is unresolved. The joint-town demonstration is diagnostic only.",
        "compute": {
            "baseline_seeds": 20,
            "baseline_elapsed_s": baseline_blob.get("elapsed_s"),
            "subset": baseline_blob["subset"],
        },
    }
    if BASELINE8.exists() and JOINT8.exists():
        joint_blob = json.loads(JOINT8.read_text())
        report["joint_paired"] = paired_demo(json.loads(BASELINE8.read_text()), joint_blob)
        report["compute"]["joint_seeds"] = len(joint_blob["seeds"])
        report["compute"]["joint_elapsed_s"] = joint_blob.get("elapsed_s")
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["audit"], indent=1))
    print(json.dumps(report["power"], indent=1))
    if "joint_paired" in report:
        print(json.dumps(report["joint_paired"], indent=1))
    print(f"wrote {OUT.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
