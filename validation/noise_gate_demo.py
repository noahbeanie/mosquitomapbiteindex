"""Validate the noise-aware gate and rejudge the joint town benchmark.

    python validation/noise_gate_demo.py

Diagnostic only. The joint town fit uses VecDyn records whose license is unresolved.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from noise_gate import _judge_unpaired, judge_deterministic, seed_only_audit  # noqa: E402

SEED_SCORES = HERE / "results" / "seed_noise_scores.json"
TRACK1 = HERE / "results" / "track1_joint_town_benchmark.json"
OUT = HERE / "results" / "noise_gate_demo.json"


def track1_scores(block: dict) -> tuple[dict, dict]:
    scores = {
        "town_timing": block["pooled_town"]["town_timing_median"],
        "town_level": block["pooled_town"]["town_level_median"],
    }
    higher = {"town_timing": True, "town_level": False}
    for guild, vals in block["neon_domain_cv"].items():
        for key, value in vals.items():
            name = f"neon_{guild}_{key}"
            scores[name] = value
            higher[name] = key != "level_med"
    return scores, higher


def main() -> None:
    seed_blob = json.loads(SEED_SCORES.read_text())
    baseline = seed_blob["seeds"]
    higher = seed_blob["higher_is_better"]
    audit = seed_only_audit(baseline, higher)

    track = json.loads(TRACK1.read_text())
    before, track_higher = track1_scores(track["0_wildland_only_hurdle"])
    demonstrations = {}
    for label in ("1_joint_hurdle_no_flag", "3_joint_hurdle_debiased"):
        after, _ = track1_scores(track[label])
        old = judge_deterministic(before, after, track_higher, ["town_timing"], ["town_level"])
        # Only one seed was saved for this benchmark. Judge the single comparison
        # against seed noise measured on the unchanged recipe. Diagnostic only.
        noise = {}
        key = {
            "within": "within_site", "warm": "warm_season", "rank": "between_sites",
            "level_med": "level_error_doublings_median",
        }
        for seed, scores in baseline.items():
            mapped = {
                "town_timing": scores["towns/timing_median"],
                "town_level": scores["towns/level_median"],
            }
            for guild in ("floodwater", "snowmelt", "marsh", "culex"):
                for short, long in key.items():
                    src = f"neon/{guild}/{long}"
                    if src in scores:
                        mapped[f"neon_{guild}_{short}"] = scores[src]
            noise[seed] = mapped
        new = _judge_unpaired(before, after, track_higher, ["town_timing", "town_level"], noise)
        demonstrations[label] = {
            "town_timing_before": before["town_timing"],
            "town_timing_after": after["town_timing"],
            "town_level_before": before["town_level"],
            "town_level_after": after["town_level"],
            "old_gate": {"passed": old["passed"], "regressions": old["regressions"]},
            "noise_gate": {"passed": new["passed"], "target_pass": new["target_pass"],
                           "regressions": new["regressions"]},
        }

    report = {"seed_only_audit": audit, "joint_town": demonstrations,
              "note": "VecDyn licensing is unresolved. The joint-town rejudge is diagnostic only."}
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(audit, indent=1))
    for label, row in demonstrations.items():
        print(label, "old", row["old_gate"], "new", row["noise_gate"])
    print(f"wrote {OUT.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
