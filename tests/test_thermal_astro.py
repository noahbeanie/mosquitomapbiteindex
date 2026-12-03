import unittest
from datetime import datetime, timedelta, timezone

from mosquitomap import astro
from mosquitomap.guilds import CONTAINER, CULEX, FLOODWATER
from mosquitomap.thermal import (Briere, LinearLifespan, Quadratic,
                                    vapor_pressure_deficit_kpa)

from .helpers import TAMPA, TZ


class ThermalCurves(unittest.TestCase):
    def test_briere_matches_hand_calculation(self):
        # Ae. aegypti biting rate at 28 C: 2.02e-4 * 28 * 14.65 * sqrt(12.08)
        self.assertAlmostEqual(CONTAINER.bite_rate(28.0), 0.28799, places=4)

    def test_briere_is_zero_outside_thermal_limits(self):
        curve = Briere(2.02e-4, 13.35, 40.08)
        for temp in (-5.0, 13.35, 40.08, 45.0):
            self.assertEqual(curve(temp), 0.0)

    def test_quadratic_survival_is_a_probability(self):
        for guild in (FLOODWATER, CULEX, CONTAINER):
            for temp in range(0, 45):
                self.assertTrue(0.0 <= guild.immature_survival(float(temp)) <= 1.0)

    def test_quadratic_peaks_midway(self):
        curve = Quadratic(4.26e-3, 8.9, 37.7)
        self.assertAlmostEqual(curve.peak(), 4.26e-3 * 14.4 * 14.4, places=6)

    def test_linear_lifespan_plateaus_in_the_cold_and_never_goes_negative(self):
        life = LinearLifespan(m=3.80, z=136.3)
        self.assertEqual(life(5.0), life(16.0))
        self.assertAlmostEqual(life(28.0), 136.3 - 3.80 * 28.0)
        self.assertEqual(life(50.0), 0.0)

    def test_development_time_is_about_a_week_in_summer(self):
        # Egg-to-adult for Ae. aegypti at 28 C should be 7-10 days.
        self.assertTrue(7.0 < 1.0 / CONTAINER.development(28.0) < 10.0)

    def test_vapor_pressure_deficit(self):
        self.assertAlmostEqual(vapor_pressure_deficit_kpa(25.0, 100.0), 0.0)
        self.assertAlmostEqual(vapor_pressure_deficit_kpa(25.0, 50.0), 1.584, places=2)


class SunAndMoon(unittest.TestCase):
    def _local_events(self, year, month, day):
        lat, lon = TAMPA
        noon = datetime(year, month, day, 12, tzinfo=TZ).timestamp()
        rise, set_ = astro.sun_events(astro.solar_day_index(noon, lon), lat, lon)
        return datetime.fromtimestamp(rise, TZ), datetime.fromtimestamp(set_, TZ)

    def assertClock(self, when, hour, minute, tolerance_min=3):
        expected = when.replace(hour=hour, minute=minute, second=0, microsecond=0)
        self.assertLessEqual(abs(when - expected), timedelta(minutes=tolerance_min), when)

    def test_tampa_summer_solstice(self):
        rise, set_ = self._local_events(2024, 6, 21)
        self.assertClock(rise, 6, 35)   # published: 6:35 AM EDT
        self.assertClock(set_, 20, 29)  # published: 8:29 PM EDT

    def test_tampa_winter_solstice(self):
        rise, set_ = self._local_events(2024, 12, 21)
        self.assertClock(rise, 7, 17)   # published: 7:17 AM EST
        self.assertClock(set_, 17, 39)  # published: 5:39 PM EST

    def test_polar_night_has_no_sunrise(self):
        ts = datetime(2024, 12, 21, 12, tzinfo=timezone.utc).timestamp()
        self.assertEqual(astro.sun_events(astro.solar_day_index(ts, 0.0), 80.0, 0.0), (None, None))

    def test_moon_phase_at_known_syzygies(self):
        full = datetime(2024, 8, 19, 18, 26, tzinfo=timezone.utc).timestamp()
        new = datetime(2024, 8, 4, 11, 13, tzinfo=timezone.utc).timestamp()
        quarter = datetime(2024, 8, 12, 15, 19, tzinfo=timezone.utc).timestamp()
        self.assertGreater(astro.moon_illumination(full), 0.99)
        self.assertLess(astro.moon_illumination(new), 0.01)
        self.assertAlmostEqual(astro.moon_illumination(quarter), 0.5, delta=0.02)

    def test_full_moon_is_up_at_midnight_and_gives_no_light_when_set_or_overcast(self):
        lat, lon = TAMPA
        midnight = datetime(2024, 8, 20, 0, 30, tzinfo=TZ).timestamp()
        noon = datetime(2024, 8, 20, 12, 30, tzinfo=TZ).timestamp()
        self.assertGreater(astro.moon_elevation(midnight, lat, lon), 30.0)
        self.assertGreater(astro.moonlight(midnight, lat, lon, cloud_pct=0.0), 0.5)
        self.assertEqual(astro.moonlight(midnight, lat, lon, cloud_pct=100.0), 0.0)
        self.assertEqual(astro.moonlight(noon, lat, lon), 0.0)


if __name__ == "__main__":
    unittest.main()
