import math
import unittest
from datetime import datetime

from mosquitomap import activity
from mosquitomap.guilds import ALL_GUILDS, CONTAINER, CULEX, FLOODWATER, GUILDS, SNOWMELT

from .helpers import TAMPA, TZ

LAT, LON = TAMPA
# Tampa, 21 June 2024: sunrise 6:35 AM, sunset 8:29 PM EDT.


def hour(h, day=21):
    return datetime(2024, 6, day, h, tzinfo=TZ).timestamp()


class WeatherFactors(unittest.TestCase):
    def test_wind_halves_per_half_metre_per_second_at_body_height(self):
        # Bidlingmayer et al. 1995: -50 % at 0.5 m/s, -75 % at 1.0 m/s.
        to_10m = 1.0 / (activity.WIND_10M_TO_2M * 1.0)
        self.assertAlmostEqual(activity.wind_factor(0.0, 1.0), 1.0)
        self.assertAlmostEqual(activity.wind_factor(0.5 * to_10m, 1.0), 0.5)
        self.assertAlmostEqual(activity.wind_factor(1.0 * to_10m, 1.0), 0.25)

    def test_shelter_weakens_the_wind_effect(self):
        self.assertGreater(activity.wind_factor(4.0, 0.25), activity.wind_factor(4.0, 1.0))

    def test_suburban_setting_matches_the_measured_wind_effect(self):
        # NEON night catches fall 0.30 doublings per m/s of 10 m wind.
        from mosquitomap.guilds import SETTINGS
        shelter = SETTINGS["suburban"].shelter
        per_m_s = math.log2(activity.wind_factor(0.0, shelter) / activity.wind_factor(1.0, shelter))
        self.assertAlmostEqual(per_m_s, 0.30, delta=0.01)
        # So a 10 mph breeze removes a bit over half of the biting, not nearly all of it.
        self.assertTrue(0.3 < activity.wind_factor(4.47, shelter) < 0.5)

    def test_rain_factor(self):
        self.assertEqual(activity.rain_factor(0.0), 1.0)
        self.assertAlmostEqual(activity.rain_factor(activity.RAIN_HALVING_MM_PER_H), 0.5)

    def test_thermal_factor_peaks_at_one_and_vanishes_in_the_cold(self):
        for guild in GUILDS:
            best = max(activity.thermal_factor(guild, t / 10.0) for t in range(0, 450))
            self.assertAlmostEqual(best, 1.0, places=3)
        self.assertEqual(activity.thermal_factor(CONTAINER, 12.0), 0.0)
        self.assertGreater(activity.thermal_factor(CULEX, 12.0), 0.0)


class RelativeTemperature(unittest.TestCase):
    def test_an_hour_as_warm_as_the_night_changes_nothing(self):
        self.assertAlmostEqual(activity.relative_thermal(FLOODWATER, 20.0, 20.0), 1.0)

    def test_warmer_hours_raise_biting_and_colder_ones_lower_it_within_bounds(self):
        self.assertGreater(activity.relative_thermal(FLOODWATER, 26.0, 20.0), 1.0)
        self.assertLess(activity.relative_thermal(FLOODWATER, 14.0, 20.0), 1.0)
        for hour_temp in (10.0, 15.0, 25.0, 35.0):
            for night_temp in (-5.0, 5.0, 15.0, 30.0):
                value = activity.relative_thermal(CULEX, hour_temp, night_temp)
                self.assertTrue(0.5 <= value <= 2.0, (hour_temp, night_temp, value))

    def test_extreme_cold_and_lethal_heat_shut_down_biting(self):
        for guild in (FLOODWATER, CULEX):
            self.assertEqual(activity.relative_thermal(guild, -5.0, 20.0), 0.0)
            self.assertEqual(activity.relative_thermal(guild, 0.0, 20.0), 0.0)
            self.assertEqual(activity.relative_thermal(guild, 42.0, 25.0), 0.0)
        self.assertEqual(activity.relative_thermal(FLOODWATER, 9.0, 20.0), 0.0)
        self.assertTrue(0.0 < activity.relative_thermal(FLOODWATER, 10.5, 20.0) < 0.5)

    def test_a_cold_place_is_not_penalised_twice(self):
        # At 12 C the full curve would cut flood-mosquito biting by more than 90 %.
        self.assertLess(activity.thermal_factor(FLOODWATER, 12.0), 0.1)
        self.assertAlmostEqual(activity.relative_thermal(FLOODWATER, 12.0, 12.0), 1.0)

    def test_snowmelt_mosquitoes_stay_flat_when_warm_and_shut_down_at_thermal_extremes(self):
        self.assertEqual(activity.relative_thermal(SNOWMELT, 12.0, 20.0), 1.0)
        self.assertEqual(activity.relative_thermal(SNOWMELT, 22.0, 12.0), 1.0)
        self.assertEqual(activity.relative_thermal(SNOWMELT, 3.0, 15.0), 0.0)
        self.assertTrue(0.1 < activity.relative_thermal(SNOWMELT, 7.0, 15.0) < 0.9)
        self.assertTrue(0.1 < activity.relative_thermal(SNOWMELT, 37.0, 20.0) < 0.9)
        self.assertEqual(activity.relative_thermal(SNOWMELT, 42.0, 20.0), 0.0)


class DielPatterns(unittest.TestCase):
    def test_culex_do_not_bite_at_midday_and_do_after_dark(self):
        noon = activity.diel_factor(CULEX.diel, hour(13), LAT, LON)
        night = activity.diel_factor(CULEX.diel, hour(23), LAT, LON)
        self.assertLess(noon, 0.05)
        self.assertGreater(night, 10.0 * noon)

    def test_every_guild_peaks_within_two_hours_of_sunset(self):
        for guild in GUILDS:
            by_hour = {h: activity.diel_factor(guild.diel, hour(h), LAT, LON) for h in range(24)}
            self.assertIn(max(by_hour, key=by_hour.get), (18, 19, 20, 21), guild.key)

    def test_snowmelt_mosquitoes_bite_by_day_far_more_than_the_others(self):
        midday = {g.key: activity.diel_factor(g.diel, hour(13), LAT, LON) for g in ALL_GUILDS}
        self.assertGreater(midday["snowmelt"], 3.0 * midday["floodwater"])
        self.assertGreater(midday["snowmelt"], 5.0 * midday["culex"])

    def test_container_breeders_have_a_morning_peak_above_midday(self):
        morning = activity.diel_factor(CONTAINER.diel, hour(7), LAT, LON)
        midday = activity.diel_factor(CONTAINER.diel, hour(13), LAT, LON)
        self.assertGreater(morning, 1.5 * midday)

    def test_peak_follows_the_sun_not_the_clock(self):
        # Tampa's sunset is at 8:29 PM in late June and 5:39 PM in late December; the
        # salt-marsh peak, about half an hour after sunset, moves with it.
        def peak_hour(month):
            stamps = {h: datetime(2024, month, 21, h, tzinfo=TZ).timestamp() for h in range(24)}
            return max(stamps, key=lambda h: activity.diel_factor(FLOODWATER.diel, stamps[h], LAT, LON))
        self.assertIn(peak_hour(6), (20, 21))
        self.assertIn(peak_hour(12), (17, 18))
        self.assertGreaterEqual(peak_hour(6) - peak_hour(12), 2)

    def test_curve_tops_out_near_one(self):
        for guild in GUILDS:
            top = max(activity.diel_at(guild.diel, hour(0) + m * 60.0, LAT, LON) for m in range(1440))
            self.assertTrue(0.8 <= top <= 1.05, (guild.key, top))

    def test_northern_diel_pattern_leaves_south_unchanged_and_adjusts_north(self):
        self.assertEqual(activity.northern_diel_pattern(CULEX, 25.8), CULEX.diel)
        self.assertEqual(activity.northern_diel_pattern(CULEX, 32.0), CULEX.diel)
        self.assertEqual(activity.northern_diel_pattern(FLOODWATER, 45.0), FLOODWATER.diel)
        north = activity.northern_diel_pattern(CULEX, 42.0)
        self.assertLess(north.dusk[0], CULEX.diel.dusk[0] * 0.5)
        self.assertGreater(north.dusk[1], CULEX.diel.dusk[1] + 1.0)
        self.assertEqual(north.night, CULEX.diel.night)
        self.assertEqual(activity.northern_diel_pattern(CULEX, -42.0), north)

    def test_arctic_midnight_sun_preserves_low_sun_activity_peak(self):
        # Utqiagvik (71.3 N, -156.8 W) on June 21: sun never sets, but solar midnight
        # (~01:30 AKDT = 09:30 UTC) still produces a low-sun activity peak above midday.
        from datetime import timezone
        lat, lon = 71.29, -156.79
        midnight = datetime(2024, 6, 21, 10, 30, tzinfo=timezone.utc).timestamp()
        noon = datetime(2024, 6, 21, 22, 30, tzinfo=timezone.utc).timestamp()
        self.assertGreater(
            activity.diel_at(SNOWMELT.diel, midnight, lat, lon),
            2.0 * activity.diel_at(SNOWMELT.diel, noon, lat, lon),
        )
        self.assertLess(activity.daylight_factor(midnight, lat, lon), 0.15)
        self.assertEqual(activity.daylight_factor(noon, lat, lon), 1.0)


class Moonlight(unittest.TestCase):
    def test_full_moon_boosts_night_flight_only_for_night_biters_and_only_when_clear(self):
        full_moon_night = datetime(2024, 8, 20, 0, tzinfo=TZ).timestamp()
        new_moon_night = datetime(2024, 8, 4, 0, tzinfo=TZ).timestamp()
        midday = datetime(2024, 8, 20, 12, tzinfo=TZ).timestamp()
        self.assertGreater(activity.moon_factor(CULEX, full_moon_night, LAT, LON, 0.0), 1.1)
        self.assertEqual(activity.moon_factor(CULEX, full_moon_night, LAT, LON, 100.0), 1.0)
        self.assertAlmostEqual(activity.moon_factor(CULEX, new_moon_night, LAT, LON, 0.0), 1.0, places=2)
        self.assertEqual(activity.moon_factor(CULEX, midday, LAT, LON, 0.0), 1.0)
        self.assertEqual(activity.moon_factor(CONTAINER, full_moon_night, LAT, LON, 0.0), 1.0)


if __name__ == "__main__":
    unittest.main()
