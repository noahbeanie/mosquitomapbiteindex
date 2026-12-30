"""Coverage checks for the offline habitat lookup radius."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from mosquitomap import habitat

ROOT = Path(__file__).resolve().parents[1]
SITE_POINTS = ROOT / "validation" / "data" / "site_points.json"


class HabitatCoverageTest(unittest.TestCase):
    def test_lookup_radius_is_twenty_km(self) -> None:
        data = json.loads((ROOT / "mosquitomap" / "data" / "habitat_priors.json").read_text())
        self.assertEqual(float(data["lookup_radius_km"]), 20.0)
        self.assertEqual(len(data["points"]), 333)

    def test_boston_is_covered_and_worcester_is_outside_twenty_km(self) -> None:
        self.assertIsNotNone(habitat.lookup(42.358, -71.060))
        self.assertIsNone(habitat.lookup(42.263, -71.802))
        self.assertIsNotNone(habitat.lookup(42.263, -71.802, max_km=60.0))

    def test_site_points_file_lists_326_forecast_points(self) -> None:
        points = json.loads(SITE_POINTS.read_text())
        self.assertEqual(len(points), 326)
        uncovered = [p["id"] for p in points if habitat.lookup(float(p["lat"]), float(p["lon"])) is None]
        self.assertEqual(len(uncovered), 22)
        self.assertTrue(all(pid.endswith(("-ma", "-ct", "-nj", "-de", "-ri", "-nh", "-vt"))
                            for pid in uncovered))


if __name__ == "__main__":
    unittest.main()
