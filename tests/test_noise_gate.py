"""Noise-aware gate: seed-only changes are rejected, real gains can pass."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))

from noise_gate import (  # noqa: E402
    MIN_SEEDS,
    bootstrap_mean_ci,
    judge_deterministic,
    judge_retrained,
    student_t_crit,
)


def _recipe(shift: float, seeds=("0", "1", "2", "3"), other_shift: float = 0.0):
    out = {}
    for i, seed in enumerate(seeds):
        wobble = (i - 1.5) * 0.004
        out[seed] = {
            "target": 0.40 + shift + wobble,
            "other": 0.50 + other_shift - wobble,
            "level": 1.20 - shift + wobble,
        }
    return out


class NoiseGate(unittest.TestCase):
    def test_student_t_matches_table(self):
        self.assertAlmostEqual(student_t_crit(3, 0.05), 2.353363, places=4)
        self.assertAlmostEqual(student_t_crit(7, 0.05), 1.894579, places=4)

    def test_deterministic_level_target_needs_0_15(self):
        higher = {"target": True, "other": True, "level": False}
        small = judge_deterministic(
            {"target": 0.40, "other": 0.50, "level": 1.20},
            {"target": 0.40, "other": 0.50, "level": 1.10},
            higher, ["target"], ["level"])
        self.assertFalse(small["target_pass"])
        big = judge_deterministic(
            {"target": 0.40, "other": 0.50, "level": 1.20},
            {"target": 0.40, "other": 0.50, "level": 1.00},
            higher, ["target"], ["level"])
        self.assertTrue(big["target_pass"])
        self.assertTrue(big["passed"])

    def test_deterministic_missing_metric_fails(self):
        verdict = judge_deterministic({"target": 0.40, "other": 0.50},
                                      {"target": 0.45},
                                      {"target": True, "other": True}, ["target"])
        self.assertEqual(verdict["missing"], ["other"])
        self.assertFalse(verdict["passed"])

    def test_retrained_needs_minimum_seeds(self):
        higher = {"target": True, "other": True, "level": False}
        with self.assertRaises(ValueError):
            judge_retrained(_recipe(0.0, seeds=("0", "1")), _recipe(0.08, seeds=("0", "1")),
                            higher, ["target"])
        self.assertEqual(MIN_SEEDS, 4)

    def test_retrained_gain_must_clear_noise(self):
        higher = {"target": True, "other": True, "level": False}
        baseline = _recipe(0.0)
        small = _recipe(0.005)
        self.assertFalse(judge_retrained(baseline, small, higher, ["target"])["passed"])
        big = _recipe(0.08)
        passed = judge_retrained(baseline, big, higher, ["target"])
        self.assertTrue(passed["target_pass"])
        self.assertTrue(passed["passed"])
        modest = _recipe(0.01)
        self.assertFalse(judge_retrained(baseline, modest, higher, ["target"])["target_pass"])

    def test_hard_cap_flags_large_unrelated_loss(self):
        higher = {"target": True, "other": True, "level": False}
        baseline = _recipe(0.0)
        hurt = _recipe(0.08, other_shift=-0.06)
        verdict = judge_retrained(baseline, hurt, higher, ["target"])
        self.assertIn("other", verdict["hard_cap_losses"])
        self.assertFalse(verdict["passed"])
        level_hurt = _recipe(0.0)
        for scores in level_hurt.values():
            scores["level"] = scores["level"] + 0.16
        level_verdict = judge_retrained(baseline, level_hurt, higher, ["target"])
        self.assertIn("level", level_verdict["hard_cap_losses"])

    def test_missing_candidate_metric_fails(self):
        higher = {"target": True, "other": True, "level": False}
        baseline = _recipe(0.08)
        candidate = _recipe(0.08)
        for scores in candidate.values():
            del scores["other"]
        verdict = judge_retrained(baseline, candidate, higher, ["target"])
        self.assertEqual(verdict["missing"], ["other"])
        self.assertFalse(verdict["passed"])

    def test_bootstrap_interval_covers_the_mean(self):
        lo, hi = bootstrap_mean_ci([0.2, 0.4, 0.6, 0.8], n_boot=200, seed=1)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)


if __name__ == "__main__":
    unittest.main()
