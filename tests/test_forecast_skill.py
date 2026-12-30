"""Stdlib tests for the outlook-hindcast helpers. No network."""
from __future__ import annotations

import math
import sys
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))

from forecast_skill import (  # noqa: E402
    mae, parse_lead, score_pairs, skill, stitch_issue,
)
from forecast_skill_locations import LOCATIONS, issue_dates  # noqa: E402
from mosquitomap.index import HourlyWeather, category  # noqa: E402

TZ = ZoneInfo("America/New_York")


def hour(day: date, h: int, temp: float = 25.0, rain: float = 0.0) -> HourlyWeather:
    when = datetime(day.year, day.month, day.day, h, tzinfo=TZ)
    return HourlyWeather(when, temp, 80.0, 1.5, rain, 40.0, 0.1)


class TestForecastSkillHelpers(unittest.TestCase):
    def test_thirty_locations_and_wednesday_issues(self):
        self.assertEqual(len(LOCATIONS), 30)
        issues = issue_dates(LOCATIONS["tampa"], 2024)
        self.assertTrue(issues)
        self.assertTrue(all(day.weekday() == 2 for day in issues))
        self.assertGreaterEqual(issues[0], date(2024, 5, 1))
        self.assertLessEqual(issues[-1] + timedelta(days=6), date(2024, 10, 15))

    def test_skill_and_mae(self):
        self.assertAlmostEqual(mae([1.0, -3.0]), 2.0)
        self.assertAlmostEqual(skill(1.0, 2.0), 0.5)
        self.assertTrue(math.isnan(skill(1.0, 0.0)))

    def test_stitch_uses_reanalysis_before_issue_and_lead_forecast_after(self):
        issue = date(2024, 7, 10)
        era5 = {}
        leads = {lead: {} for lead in range(7)}
        day = issue - timedelta(days=92)
        while day < issue:
            era5[day] = [hour(day, h, temp=20.0) for h in range(24)]
            day += timedelta(days=1)
        for lead in range(7):
            valid = issue + timedelta(days=lead)
            leads[lead][valid] = [hour(valid, h, temp=30.0 + lead) for h in range(24)]
            era5[valid] = [hour(valid, h, temp=10.0) for h in range(24)]
        stitched = stitch_issue(era5, leads, issue)
        before = [h for h in stitched if h.time.date() < issue]
        self.assertTrue(before)
        self.assertTrue(all(h.temp_c == 20.0 for h in before))
        for lead in range(7):
            valid = issue + timedelta(days=lead)
            day_hours = [h for h in stitched if h.time.date() == valid]
            self.assertEqual(len(day_hours), 24)
            self.assertTrue(all(h.temp_c == 30.0 + lead for h in day_hours))

    def test_parse_lead_shifts_precipitation_like_the_live_adapter(self):
        # Two hours: rain stamped at the end of the hour must move back one step.
        t0 = int(datetime(2024, 7, 1, 4, tzinfo=ZoneInfo("UTC")).timestamp())
        payload = {
            "timezone": "UTC",
            "utc_offset_seconds": 0,
            "hourly": {
                "time": [t0, t0 + 3600],
                "temperature_2m": [20.0, 21.0],
                "wind_speed_10m": [1.0, 1.0],
                "precipitation": [0.0, 4.0],
                "snowfall": [0.0, 0.0],
                "cloud_cover": [10.0, 10.0],
                "et0_fao_evapotranspiration": [0.0, 0.2],
                "temperature_2m_previous_day2": [19.0, 19.5],
                "wind_speed_10m_previous_day2": [2.0, 2.0],
                "precipitation_previous_day2": [0.0, 1.5],
                "snowfall_previous_day2": [0.0, 0.0],
                "cloud_cover_previous_day2": [80.0, 80.0],
                "et0_fao_evapotranspiration_previous_day2": [0.0, 0.1],
            },
        }
        lead0 = parse_lead(payload, 0)
        lead2 = parse_lead(payload, 2)
        self.assertEqual(lead0[0].precip_mm, 4.0)
        self.assertEqual(lead2[0].precip_mm, 1.5)
        self.assertEqual(lead2[0].temp_c, 19.0)

    def test_score_pairs_reports_requested_metrics(self):
        rows = []
        for i in range(10):
            truth = 4.0 + 0.2 * i
            rows.append({
                "location": "tampa",
                "forecast": truth + 0.4,
                "truth": truth,
                "persistence": 5.0,
                "climatology": 5.0,
                "forecast_cat": category(truth + 0.4),
                "truth_cat": category(truth),
            })
        scored = score_pairs(rows)
        self.assertEqual(scored["n"], 10)
        self.assertAlmostEqual(scored["mae"], 0.4)
        self.assertGreater(scored["category_hit"], 0.5)
        self.assertGreater(scored["spearman_within_location"], 0.9)
        self.assertIsNotNone(scored["skill_vs_persistence"])
        self.assertIsNotNone(scored["skill_vs_climatology"])


if __name__ == "__main__":
    unittest.main()
