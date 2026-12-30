"""Parser checks for the held-out container-Aedes validation helpers."""
import sys
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))

from container_heldout import (  # noqa: E402
    aggregate_chicago,
    aggregate_norfolk_bg,
    calendar_baseline,
    excel_serial_day,
    parse_dmy,
    score_series,
)


class Parsers(unittest.TestCase):
    def test_norfolk_bg_counts_missing_species_as_zero_and_drops_addresses(self):
        rows = [
            {"date": "2016-07-01", "trap_type": "BG Sentinel", "mosquito_species": "Aedes albopictus",
             "number_of_mosquitos_collected": "4", "address": "1 Main St", "latitude": "36.8501",
             "longitude": "-76.2901"},
            {"date": "2016-07-01", "trap_type": "BG sentinel", "mosquito_species": "Culex pipiens/restuans",
             "number_of_mosquitos_collected": "9", "address": "2 Main St", "latitude": "36.8601",
             "longitude": "-76.2801"},
            {"date": "2016-07-01", "trap_type": "Gravid", "mosquito_species": "Aedes albopictus",
             "number_of_mosquitos_collected": "20", "address": "3 Main St", "latitude": "36.8501",
             "longitude": "-76.2901"},
        ]
        weekly = aggregate_norfolk_bg(rows)
        self.assertEqual(len(weekly), 1)
        self.assertAlmostEqual(weekly[0]["obs"], 2.0)
        self.assertNotIn("address", weekly[0])

    def test_chicago_uses_female_counts(self):
        rows = [{
            "season_year": "2020", "week": "34", "week_start": "2020-08-16T00:00:00.000",
            "week_end": "2020-08-22T00:00:00.000", "female": "413", "total": "574",
        }]
        weekly = aggregate_chicago(rows)
        self.assertEqual(weekly[0]["obs"], 413.0)
        self.assertEqual(weekly[0]["start"], date(2020, 8, 16))

    def test_marathon_dates_are_day_month(self):
        self.assertEqual(parse_dmy("17/01/2018"), date(2018, 1, 17))
        self.assertEqual(parse_dmy("3/1/2018"), date(2018, 1, 3))

    def test_excel_serial_matches_baltimore_sample(self):
        self.assertEqual(excel_serial_day("41436"), date(2013, 6, 11))


class Scores(unittest.TestCase):
    def test_calendar_baseline_leaves_the_scored_year_out(self):
        periods = []
        for year in (2018, 2019, 2020, 2021):
            periods.append({"year": year, "week": 30, "month": 7, "obs": float(year - 2017)})
        baseline = calendar_baseline(periods)
        self.assertAlmostEqual(baseline[0], (2 + 3 + 4) / 3)
        self.assertIsNone(calendar_baseline(periods[:2])[0])

    def test_perfect_timing_is_one(self):
        periods = [{"year": 2020, "week": w, "month": 7, "obs": float(w), "pred": float(w)}
                   for w in range(20, 32)]
        scored = score_series(periods, "pred")
        self.assertAlmostEqual(scored["timing"], 1.0)


if __name__ == "__main__":
    unittest.main()
