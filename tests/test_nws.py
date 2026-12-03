from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from mosquitomap import nws
from mosquitomap.index import compute


class TestNwsAdapter(unittest.TestCase):
    def test_duration_parsing(self) -> None:
        self.assertEqual(nws._parse_duration_hours("PT1H"), 1)
        self.assertEqual(nws._parse_duration_hours("PT6H"), 6)
        self.assertEqual(nws._parse_duration_hours("P1D"), 24)
        self.assertEqual(nws._parse_duration_hours("P1DT3H"), 27)

    def test_parse_grid_and_units(self) -> None:
        start = datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc)
        payload = {
            "properties": {
                "temperature": {
                    "uom": "wmoUnit:degC",
                    "values": [
                        {"validTime": f"{start.isoformat()}/PT24H", "value": 27.0},
                        {"validTime": f"{(start + timedelta(hours=24)).isoformat()}/PT24H", "value": 28.5},
                    ],
                },
                "relativeHumidity": {
                    "uom": "wmoUnit:percent",
                    "values": [{"validTime": f"{start.isoformat()}/P2D", "value": 78.0}],
                },
                "windSpeed": {
                    "uom": "wmoUnit:km_h-1",
                    "values": [{"validTime": f"{start.isoformat()}/P2D", "value": 7.2}],
                },
                "quantitativePrecipitation": {
                    "uom": "wmoUnit:mm",
                    "values": [{"validTime": f"{start.isoformat()}/PT6H", "value": 12.0}],
                },
                "skyCover": {
                    "uom": "wmoUnit:percent",
                    "values": [{"validTime": f"{start.isoformat()}/P2D", "value": 40.0}],
                },
            }
        }
        hours = nws.parse_grid(payload, "America/New_York")
        self.assertEqual(len(hours), 48)
        self.assertAlmostEqual(hours[0].temp_c, 27.0)
        self.assertAlmostEqual(hours[0].wind_ms, 2.0, places=3)  # 7.2 km/h = 2.0 m/s
        self.assertAlmostEqual(hours[0].precip_mm, 2.0, places=3)  # 12 mm / 6h = 2 mm/h
        self.assertAlmostEqual(hours[6].precip_mm, 0.0, places=3)
        self.assertAlmostEqual(hours[0].cloud_pct, 40.0)

        # Verify model computes cleanly directly on NWS-parsed hourly weather
        results = compute(hours, 25.774, -80.194, "suburban")
        self.assertEqual(len(results), 48)
        self.assertTrue(all(0.0 <= r.index <= 10.0 for r in results))


if __name__ == "__main__":
    unittest.main()
