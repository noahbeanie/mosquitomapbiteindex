"""Synthetic check-in calibration tests. These rows are invented, not real reports."""
from __future__ import annotations

import csv
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

import checkin_calibration as cal  # noqa: E402
from stdlib_stats import spearman  # noqa: E402


def synthetic_rows(n: int, seed: int = 7):
    """Clearly synthetic: reported level rises with the index plus small noise."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        index = rng.uniform(0.0, 10.0)
        level = max(0.0, min(3.0, 0.28 * index + rng.uniform(-0.25, 0.25)))
        rows.append({
            "timestamp": f"2024-07-01T{i % 24:02d}:00:00Z",
            "lat": 27.95,
            "lon": -82.46,
            "reported_bite_level": level,
            "predicted_index": index,
        })
    return rows


class CheckinCalibrationTests(unittest.TestCase):
    def test_guard_refuses_below_250(self):
        report = cal.calibrate(synthetic_rows(40), min_n=250)
        self.assertFalse(report["ready"])
        self.assertNotIn("isotonic", report)
        self.assertIn("250", report["status"])

    def test_synthetic_isotonic_is_increasing_and_beats_raw_mae_on_scale_mismatch(self):
        rows = synthetic_rows(300)
        report = cal.calibrate(rows, min_n=250)
        self.assertTrue(report["ready"])
        curve = [(p["predicted_index"], p["fitted_reported_level"]) for p in report["isotonic"]]
        fitted = [y for _x, y in curve]
        self.assertEqual(fitted, sorted(fitted))
        self.assertLess(report["mae_isotonic"], report["mae_raw_index_vs_level"])
        # Higher index bins should not report a lower mean level than much lower bins.
        bins = report["binned"]
        self.assertGreaterEqual(bins[-1]["mean_reported"], bins[0]["mean_reported"])

    def test_csv_roundtrip_synthetic_label(self):
        rows = synthetic_rows(260)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "SYNTHETIC_checkins.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "timestamp", "lat", "lon", "reported_bite_level", "predicted_index"])
                writer.writeheader()
                writer.writerows(rows)
            loaded = cal.load_rows(path)
        self.assertEqual(len(loaded), 260)
        self.assertTrue(cal.calibrate(loaded)["ready"])

    def test_pav_matches_already_increasing_means(self):
        curve = cal.isotonic_increasing([1, 2, 3, 4], [0.2, 0.4, 0.5, 0.9])
        self.assertEqual([round(y, 6) for _x, y in curve], [0.2, 0.4, 0.5, 0.9])

    def test_pav_pools_a_violation(self):
        curve = cal.isotonic_increasing([1, 2, 3], [0.5, 0.1, 0.8])
        ys = [y for _x, y in curve]
        self.assertLessEqual(ys[0], ys[1])
        self.assertLessEqual(ys[1], ys[2])
        self.assertAlmostEqual(ys[0], ys[1])


class StdlibStatsTests(unittest.TestCase):
    def test_spearman_perfect_and_inverse(self):
        x = [1, 2, 3, 4, 5]
        self.assertAlmostEqual(spearman(x, x), 1.0)
        self.assertAlmostEqual(spearman(x, list(reversed(x))), -1.0)

    def test_spearman_handles_ties(self):
        rho = spearman([1, 2, 2, 3], [1, 2, 3, 4])
        self.assertTrue(rho == rho)
        self.assertGreater(rho, 0.7)
        self.assertFalse(math.isnan(rho))


if __name__ == "__main__":
    unittest.main()
