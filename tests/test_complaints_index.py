"""Weekly complaint scoring helpers. Synthetic counts only."""
from __future__ import annotations

import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))

from complaints_common import (  # noqa: E402
    anomalies, holiday_set, iso_key, score_pair, season_keys, us_federal_holidays,
    weekday_adjust, weekday_means, week_starts, weekly_sum,
)


class ComplaintHelperTests(unittest.TestCase):
    def test_iso_week_and_starts(self):
        day = date(2024, 7, 4)  # Thursday
        self.assertEqual(iso_key(day), (2024, 27))
        starts = week_starts([(2024, 27)])
        self.assertEqual(starts[(2024, 27)], date(2024, 7, 1))

    def test_federal_holidays_include_independence_day_observed(self):
        days = us_federal_holidays(2021)
        self.assertIn(date(2021, 7, 5), days)  # 4 July 2021 was a Sunday
        self.assertIn(date(2021, 11, 25), days)

    def test_weekday_adjust_flattens_reporting_cycle(self):
        daily = {}
        start = date(2024, 6, 3)  # Monday
        for i in range(28):
            day = start + timedelta(days=i)
            daily[day] = 10.0 if day.weekday() < 5 else 2.0
        means = weekday_means(daily)
        self.assertGreater(means[0], means[6])
        adjusted = weekday_adjust(daily)
        weekday_vals = [adjusted[start + timedelta(days=i)] for i in range(28)]
        self.assertAlmostEqual(min(weekday_vals), max(weekday_vals), places=6)

    def test_weekly_sum_requires_complete_weeks(self):
        daily = {date(2024, 7, 1) + timedelta(days=i): 1.0 for i in range(10)}
        weekly = weekly_sum(daily)
        self.assertEqual(weekly[(2024, 27)], 7.0)
        self.assertNotIn((2024, 28), weekly)

    def test_score_pair_detects_calendar_and_beyond(self):
        obs = {}
        pred = {}
        temp = {}
        for year in range(2018, 2024):
            monday = date(year, 6, 4)
            monday = monday - timedelta(days=monday.weekday())
            for week in range(12):
                day = monday + timedelta(weeks=week)
                key = iso_key(day)
                seasonal = 10.0 + key[1]
                bump = 4.0 if year == 2021 else 0.0
                obs[key] = seasonal + bump
                pred[key] = seasonal + bump
                temp[key] = seasonal
        starts = week_starts(obs)
        season = season_keys(obs, starts, 6, 9)
        perfect = score_pair(obs, pred, season)
        calendar = score_pair(obs, temp, season)
        self.assertGreater(perfect["all_weeks"], 0.9)
        self.assertGreater(perfect["beyond_the_calendar"], 0.9)
        # Temperature repeats the same week every year, so its anomalies vanish.
        self.assertNotEqual(calendar["beyond_the_calendar"], calendar["beyond_the_calendar"])
        leftover = anomalies(obs)
        self.assertTrue(any(abs(v) > 1.0 for v in leftover.values()))

    def test_holiday_set_covers_years(self):
        days = holiday_set([2022, 2023])
        self.assertIn(date(2022, 12, 26), days)  # Christmas 2022 was a Sunday
        self.assertIn(date(2023, 7, 4), days)


if __name__ == "__main__":
    unittest.main()
