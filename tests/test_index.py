import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone

from mosquitomap import B10, cli, compute, openmeteo, summarize_days, to_index
from mosquitomap.index import HourlyWeather, category, daily_weather

from .helpers import TAMPA, TZ, hourly

LAT, LON = TAMPA
SUMMER = datetime(2024, 6, 1, tzinfo=TZ)
WINTER = datetime(2024, 1, 1, tzinfo=TZ)


def afternoon_storms(day, hour):
    """A typical wet-season pattern: 20 mm every third afternoon (about 200 mm a month)."""
    return 10.0 if day % 3 == 0 and hour in (15, 16) else 0.0


def peak(results, day):
    return max(r.index for r in results if r.time.date() == day)


class Scale(unittest.TestCase):
    def test_each_point_is_a_doubling(self):
        self.assertAlmostEqual(to_index(0.02) - to_index(0.01), 1.0)
        self.assertEqual(to_index(B10), 10.0)
        self.assertAlmostEqual(to_index(B10 / 32.0), 5.0)

    def test_scale_is_clamped(self):
        self.assertEqual(to_index(0.0), 0.0)
        self.assertEqual(to_index(1e-9), 0.0)
        self.assertEqual(to_index(50.0), 10.0)

    def test_categories(self):
        self.assertEqual([category(x) for x in (0.0, 1.94, 2.0, 5.0, 7.9, 8.0, 10.0)],
                         ["Minimal", "Minimal", "Low", "Moderate", "High", "Severe", "Severe"])

    def test_category_agrees_with_the_index_as_displayed_to_one_decimal(self):
        self.assertEqual(category(5.96), "High")      # shown as 6.0
        self.assertEqual(category(5.94), "Moderate")  # shown as 5.9


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wet_summer = compute(hourly(75, SUMMER, 28.0, 80.0, 2.0, afternoon_storms), LAT, LON)
        cls.dry_winter = compute(hourly(75, WINTER, 15.0, 60.0, 2.0), LAT, LON)

    def test_wet_summer_is_much_worse_than_dry_winter(self):
        summer = peak(self.wet_summer, (SUMMER + timedelta(days=70)).date())
        winter = peak(self.dry_winter, (WINTER + timedelta(days=70)).date())
        self.assertGreater(summer, winter + 2.0)

    def test_evening_is_worse_than_midday(self):
        day = (SUMMER + timedelta(days=70)).date()
        by_hour = {r.time.hour: r.index for r in self.wet_summer if r.time.date() == day}
        self.assertGreater(by_hour[20], by_hour[13] + 2.0)
        self.assertIn(max(by_hour, key=by_hour.get), (19, 20, 21))

    def test_wind_lowers_the_index(self):
        calm = compute(hourly(75, SUMMER, wind=0.5, rain=afternoon_storms), LAT, LON)
        breezy = compute(hourly(75, SUMMER, wind=6.0, rain=afternoon_storms), LAT, LON)
        day = (SUMMER + timedelta(days=70)).date()
        # 5.5 m/s more wind at 0.30 doublings per m/s is about 1.6 points.
        self.assertAlmostEqual(peak(calm, day) - peak(breezy, day), 1.65, delta=0.3)

    def test_index_jumps_about_a_week_after_a_tropical_storm_not_the_same_day(self):
        storm = lambda d, h: 8.0 if d == 50 else afternoon_storms(d, h)  # noqa: E731  192 mm in a day
        with_storm = compute(hourly(75, SUMMER, rain=storm), LAT, LON, "coastal")
        without = compute(hourly(75, SUMMER, rain=afternoon_storms), LAT, LON, "coastal")
        at = lambda res, d: peak(res, (SUMMER + timedelta(days=d)).date())  # noqa: E731
        self.assertLessEqual(at(with_storm, 50), at(without, 50) + 0.1)
        self.assertGreater(at(with_storm, 58), at(without, 58) + 2.0)

    def test_flood_broods_hit_the_coastal_setting_harder_than_the_urban_one(self):
        hours = hourly(75, SUMMER, rain=lambda d, h: 8.0 if d == 50 else 0.0)
        worst = {s: max(r.index for r in compute(hours, LAT, LON, s))
                 for s in ("urban", "suburban", "coastal")}
        self.assertGreater(worst["coastal"], worst["suburban"] + 0.5)
        self.assertGreater(worst["suburban"], worst["urban"] + 0.5)

    def test_start_limits_the_reported_hours_without_changing_them(self):
        hours = hourly(60, SUMMER, rain=afternoon_storms)
        start = SUMMER + timedelta(days=55)
        full = compute(hours, LAT, LON)
        tail = compute(hours, LAT, LON, start=start)
        self.assertEqual(len(tail), 5 * 24)
        self.assertEqual([r.index for r in full if r.time >= start], [r.index for r in tail])

    def test_contributions_add_up_and_results_are_bounded(self):
        for r in self.wet_summer[-48:]:
            self.assertAlmostEqual(sum(r.contributions.values()), r.bite_pressure)
            self.assertTrue(0.0 <= r.index <= 10.0)
            self.assertTrue(all(0.0 < v <= 1.0 for v in r.factors.values()))

    def test_daily_summary(self):
        days = summarize_days(self.wet_summer)
        self.assertEqual(len(days), 75)
        last = days[-1]
        self.assertEqual(last.peak_index, peak(self.wet_summer, last.day))
        self.assertGreater(last.evening_mean, last.daytime_mean)
        self.assertIn(last.best_evening_hour.hour, (18, 19, 20, 21))

    def test_container_mosquitoes_count_only_where_they_live(self):
        day = (SUMMER + timedelta(days=70)).date()
        weather = hourly(75, SUMMER, 28.0, 80.0, 2.0, afternoon_storms)
        everywhere = [r for r in compute(weather, LAT, LON, container=(1.0, 0.0)) if r.time.date() == day]
        nowhere = [r for r in compute(weather, LAT, LON, container=(0.0, 0.0)) if r.time.date() == day]
        self.assertGreater(max(r.contributions["container"] for r in everywhere), 0.01)
        self.assertEqual(max(r.contributions["container"] for r in nowhere), 0.0)
        self.assertEqual(max(r.abundance["container"] for r in nowhere), 0.0)
        for a, b in zip(everywhere, nowhere):   # the other guilds are untouched
            self.assertAlmostEqual(a.contributions["culex"], b.contributions["culex"])

    def test_the_tiger_mosquito_bites_through_the_day_and_the_yellow_fever_mosquito_at_dusk(self):
        day = (SUMMER + timedelta(days=70)).date()
        weather = hourly(75, SUMMER, 26.0, 80.0, 2.0, afternoon_storms)
        yellow = {r.time.hour: r.contributions["container"] for r in compute(weather, LAT, LON, container=(1.0, 0.0))
                  if r.time.date() == day}
        tiger = {r.time.hour: r.contributions["container"] for r in compute(weather, LAT, LON, container=(0.0, 1.0))
                 if r.time.date() == day}
        self.assertGreater(tiger[13], 3.0 * yellow[13])          # midday
        self.assertGreater(tiger[2], 3.0 * yellow[2])            # the small hours
        self.assertGreater(yellow[19], 1.3 * tiger[19])          # the hour before sunset
        self.assertAlmostEqual(max(tiger.values()), max(yellow.values()), delta=0.25 * max(yellow.values()))   # like peaks
        self.assertGreater(max(yellow.values()) / yellow[13], 3.0 * max(tiger.values()) / tiger[13])   # a flatter day

    def test_a_mixed_place_lies_between_the_two_species(self):
        day = (SUMMER + timedelta(days=70)).date()
        weather = hourly(75, SUMMER, 26.0, 80.0, 2.0, afternoon_storms)

        def midday(mix):
            return next(r.contributions["container"] for r in compute(weather, LAT, LON, container=mix)
                        if r.time.date() == day and r.time.hour == 13)
        self.assertGreater(midday((1.0, 1.0)), midday((1.0, 0.0)))
        self.assertGreater(midday((0.0, 1.0)), midday((1.0, 1.0)))

    def test_empty_input(self):
        self.assertEqual(compute([], LAT, LON), [])

    def test_compute_multi_matches_individual_compute_for_every_setting(self):
        from mosquitomap.index import compute_multi
        hours = hourly(60, SUMMER, rain=afternoon_storms)
        start = SUMMER + timedelta(days=55)
        multi = compute_multi(hours, LAT, LON, ("suburban", "urban", "wetland", "coastal"), start=start)
        for s in ("suburban", "urban", "wetland", "coastal"):
            single = compute(hours, LAT, LON, s, start=start)
            self.assertEqual(len(multi[s]), len(single))
            for a, b in zip(multi[s], single):
                self.assertAlmostEqual(a.index, b.index, places=6, msg=s)


class DailyAggregation(unittest.TestCase):
    def test_days_are_local_and_gaps_are_filled(self):
        hours = hourly(3, SUMMER, rain=lambda d, h: 1.0 if d == 0 else 0.0)
        del hours[24:48]  # lose the middle day
        days = daily_weather(hours)
        self.assertEqual([d.day.day for d in days], [1, 2, 3])
        self.assertAlmostEqual(days[0].precip_mm, 24.0)
        self.assertEqual(days[1].precip_mm, 0.0)
        self.assertAlmostEqual(days[0].et0_mm, 5.0)
        self.assertIsNone(days[1].et0_mm)


class OpenMeteoParsing(unittest.TestCase):
    def payload(self):
        t0 = int(datetime(2024, 6, 1, 4, tzinfo=timezone.utc).timestamp())  # midnight EDT
        return {
            "timezone": "America/New_York",
            "hourly": {
                "time": [t0 + 3600 * i for i in range(4)],
                "temperature_2m": [25.0, 24.5, None, 24.0],
                "relative_humidity_2m": [90, 91, 92, 93],
                "wind_speed_10m": [1.0, 1.5, 2.0, 2.5],
                "precipitation": [0.0, 3.0, 0.0, 7.0],
                "snowfall": [0.0, 0.7, 0.0, 0.0],
                "cloud_cover": [10, 20, 30, 40],
                "et0_fao_evapotranspiration": [0.0, 0.1, 0.2, 0.3],
            },
        }

    def test_times_are_local_and_null_rows_are_dropped(self):
        hours = openmeteo.parse(self.payload())
        self.assertEqual(len(hours), 3)
        self.assertEqual(hours[0].time.isoformat(), "2024-06-01T00:00:00-04:00")

    def test_rain_is_moved_to_the_hour_it_fell_in(self):
        # Open-Meteo stamps the 3 mm that fell 00:00-01:00 as 01:00.
        hours = openmeteo.parse(self.payload())
        self.assertEqual([h.precip_mm for h in hours], [3.0, 0.0, 7.0])
        self.assertEqual(hours[0].et0_mm, 0.1)

    def test_snowfall_is_converted_to_water_and_never_exceeds_precipitation(self):
        hours = openmeteo.parse(self.payload())   # 0.7 cm of snow = 1 mm of water
        self.assertAlmostEqual(hours[0].snow_mm, 1.0)
        self.assertEqual(hours[1].snow_mm, 0.0)
        payload = self.payload()
        payload["hourly"]["snowfall"] = [0.0, 7.0, 0.0, 0.0]
        self.assertEqual(openmeteo.parse(payload)[0].snow_mm, 3.0)
        del payload["hourly"]["snowfall"]
        self.assertEqual(openmeteo.parse(payload)[0].snow_mm, 0.0)


class CommandLine(unittest.TestCase):
    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def write_csv(self, hours, with_optional=True):
        handle = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="")
        self.addCleanup(os.unlink, handle.name)
        cols = "time,temp_c,rh_pct,wind_ms,precip_mm" + (",cloud_pct,et0_mm" if with_optional else "")
        handle.write(cols + "\n")
        for h in hours:
            row = f"{h.time.replace(tzinfo=None).isoformat()},{h.temp_c:.2f},{h.rh_pct},{h.wind_ms},{h.precip_mm}"
            handle.write(row + (f",{h.cloud_pct},{h.et0_mm}" if with_optional else "") + "\n")
        handle.close()
        return handle.name

    def test_csv_input_matches_the_library(self):
        hours = hourly(60, SUMMER, rain=afternoon_storms)
        path = self.write_csv(hours)
        code, out, err = self.run_cli("--lat", str(LAT), "--lon", str(LON), "--csv", path,
                                      "--from", "2024-07-28", "--json")
        self.assertEqual(code, 0)
        rows = json.loads(out)
        expected = compute(hours, LAT, LON, start=SUMMER + timedelta(days=57))
        self.assertEqual(len(rows), len(expected))
        self.assertAlmostEqual(rows[20]["index"], expected[20].index, places=1)
        self.assertEqual(err, "")

    def test_text_report_and_optional_columns(self):
        path = self.write_csv(hourly(60, SUMMER, rain=afternoon_storms), with_optional=False)
        code, out, _ = self.run_cli("--city", "tampa", "--csv", path, "--from", "2024-07-28", "--hourly", "1")
        self.assertEqual(code, 0)
        self.assertIn("MosquitoMap.US - Tampa", out)
        self.assertIn("Sun Jul 28", out)
        self.assertIn("hour by hour", out)

    def test_short_history_warns(self):
        path = self.write_csv(hourly(10, SUMMER))
        code, _, err = self.run_cli("--city", "tampa", "--csv", path, "--from", "2024-06-08")
        self.assertEqual(code, 0)
        self.assertIn("Warning", err)

    def test_location_is_required(self):
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            cli.main(["--csv", "x.csv"])


if __name__ == "__main__":
    unittest.main()
