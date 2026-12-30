"""Noise-aware gate: seed-only changes are rejected, real gains can pass."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))

from noise_gate import (  # noqa: E402
    bootstrap_mean_ci,
    judge_deterministic,
    judge_retrained,
    seed_only_audit,
)


def _recipe(shift: float, seeds=("0", "1", "2", "7")):
    out = {}
    for i, seed in enumerate(seeds):
        wobble = (i - 1.5) * 0.004
        out[seed] = {
            "target": 0.40 + shift + wobble,
            "other": 0.50 - wobble,
            "level": 1.20 - shift + wobble,
        }
    return out


class NoiseGate(unittest.TestCase):
    def test_deterministic_rule_is_unchanged(self):
        higher = {"target": True, "other": True}
        verdict = judge_deterministic({"target": 0.40, "other": 0.50},
                                      {"target": 0.43, "other": 0.49},
                                      higher, ["target"])
        self.assertTrue(verdict["passed"])
        worse = judge_deterministic({"target": 0.40, "other": 0.50},
                                    {"target": 0.43, "other": 0.47},
                                    higher, ["target"])
        self.assertFalse(worse["passed"])

    def test_retrained_gain_must_clear_noise(self):
        higher = {"target": True, "other": True, "level": False}
        baseline = _recipe(0.0)
        small = _recipe(0.005)
        verdict = judge_retrained(baseline, small, higher, ["target"])
        self.assertFalse(verdict["passed"])
        big = _recipe(0.08)
        passed = judge_retrained(baseline, big, higher, ["target"])
        self.assertTrue(passed["target_pass"])
        self.assertTrue(passed["passed"])
        # A gain inside the baseline seed range is not beyond noise.
        modest = _recipe(0.01)
        self.assertFalse(judge_retrained(baseline, modest, higher, ["target"])["target_pass"])

    def test_seed_only_audit_rejects_no_gain(self):
        higher = {"target": True, "other": True, "level": False}
        recipe = _recipe(0.0)
        for seed, scores in recipe.items():
            scores["towns/timing_median"] = scores["target"]
        higher = dict(higher)
        higher["towns/timing_median"] = True
        audit = seed_only_audit(recipe, higher)
        self.assertEqual(audit["accepted"], 0)
        self.assertEqual(audit["rejected_for_no_gain"], audit["comparisons"])

    def test_bootstrap_interval_covers_the_mean(self):
        lo, hi = bootstrap_mean_ci([0.2, 0.4, 0.6, 0.8], n_boot=200, seed=1)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)


if __name__ == "__main__":
    unittest.main()
