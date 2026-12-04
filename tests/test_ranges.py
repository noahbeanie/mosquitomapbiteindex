import unittest

from mosquitomap import activity, ranges
from mosquitomap.guilds import CONTAINER, TIGER_DIEL


class Weights(unittest.TestCase):
    def test_a_report_counts_for_as_much_as_the_models_back_it(self):
        self.assertEqual(ranges.weight("tiger", "1", 0.97), 0.97)
        self.assertEqual(ranges.weight("yellow_fever", "1", 0.04), 0.04)   # one detection where no model expects it

    def test_looked_for_and_not_found_counts_for_nothing(self):
        self.assertEqual(ranges.weight("tiger", "0", 0.99), 0.0)
        self.assertEqual(ranges.weight("yellow_fever", "0", 0.84), 0.0)

    def test_with_no_record_only_the_tiger_mosquito_counts_and_only_where_the_models_are_sure(self):
        self.assertEqual(ranges.weight("tiger", "", 0.95), 0.95)
        self.assertEqual(ranges.weight("tiger", "", 0.77), 0.0)
        self.assertEqual(ranges.weight("yellow_fever", "", 0.84), 0.0)


class Places(unittest.TestCase):
    def test_the_table_knows_the_three_kinds_of_country(self):
        yellow, tiger = ranges.container_presence(25.77, -80.19)        # Miami: both
        self.assertGreater(yellow, 0.5)
        self.assertGreater(tiger, 0.5)
        yellow, tiger = ranges.container_presence(40.22, -74.76)        # Trenton, New Jersey: the tiger mosquito
        self.assertEqual(yellow, 0.0)
        self.assertGreater(tiger, 0.9)
        yellow, tiger = ranges.container_presence(32.22, -110.97)       # Tucson: the yellow fever mosquito
        self.assertGreater(yellow, 0.3)
        self.assertEqual(tiger, 0.0)
        for lat, lon in ((39.74, -104.99), (47.61, -122.33), (44.98, -93.27)):   # Denver, Seattle, Minneapolis: neither
            self.assertEqual(ranges.container_presence(lat, lon), (0.0, 0.0))

    def test_non_conus_us_regions_are_mapped_and_foreign_places_stay_unknown(self):
        self.assertEqual(ranges.container_presence(64.84, -147.72), (0.0, 0.0))        # Fairbanks, AK: neither
        self.assertEqual(ranges.container_presence(61.22, -149.90), (0.0, 0.0))        # Anchorage, AK: neither
        hy, ht = ranges.container_presence(21.3, -157.86)                              # Honolulu, HI: tiger-dominant
        self.assertGreater(ht, 0.8)
        self.assertGreater(ht, hy)
        py, pt = ranges.container_presence(18.47, -66.11)                              # San Juan, PR: yellow fever
        self.assertGreater(py, 0.9)
        self.assertLess(pt, 0.2)
        self.assertIsNone(ranges.container_presence(51.5, -0.1))                       # London: unmapped
        self.assertEqual(ranges.container_mix(None), (1.0, 0.0))                       # unmapped fallback

    def test_post_2016_western_aegypti_establishments_and_winter_taper(self):
        lv_y, lv_t = ranges.container_presence(36.17, -115.14)                         # Las Vegas, NV
        self.assertGreaterEqual(lv_y, 0.70)
        self.assertLessEqual(lv_t, 0.05)
        sac_y, _ = ranges.container_presence(38.58, -121.49)                           # Sacramento, CA
        self.assertGreaterEqual(sac_y, 0.70)
        phx_y, phx_t = ranges.container_presence(33.45, -112.07)                       # Phoenix, AZ
        self.assertGreater(phx_y, phx_t)
        self.assertEqual(phx_t, 0.0)
        la_y, la_t = ranges.container_presence(34.05, -118.24)                         # Los Angeles, CA (both)
        self.assertGreaterEqual(la_y, 0.75)
        self.assertGreaterEqual(la_t, 0.50)
        reno_y, reno_t = ranges.container_presence(39.53, -119.81)                     # Reno, NV (neither)
        self.assertEqual((reno_y, reno_t), (0.0, 0.0))
        self.assertEqual(ranges.tiger_winter_factor(0.3), 1.0)    # NYC/NJ
        self.assertEqual(ranges.tiger_winter_factor(-1.0), 1.0)   # St. Louis / Philadelphia
        self.assertLess(ranges.tiger_winter_factor(-3.8), 0.40)   # Chicago / Detroit
        self.assertEqual(ranges.tiger_winter_factor(-6.0), 0.05)  # Minneapolis / Anchorage

    def test_the_mix_adds_up_to_the_chance_that_either_is_there(self):
        self.assertEqual(ranges.container_mix((0.0, 0.0)), (0.0, 0.0))
        yellow, tiger = ranges.container_mix((0.5, 0.5))
        self.assertAlmostEqual(yellow + tiger, 0.75)
        self.assertAlmostEqual(yellow, tiger)
        yellow, tiger = ranges.container_mix((0.0, 0.8))
        self.assertEqual((yellow, round(tiger, 6)), (0.0, 0.8))


class Sentence(unittest.TestCase):
    def test_a_report_names_the_species_of_the_place(self):
        self.assertIn("tiger mosquito, which bites through the day", ranges.describe(40.22, -74.76))      # Trenton
        self.assertIn("yellow fever mosquito, which bites mostly", ranges.describe(32.22, -110.97))       # Tucson
        self.assertIn("both", ranges.describe(25.77, -80.19))                                             # Miami
        self.assertIn("neither", ranges.describe(39.74, -104.99))                                         # Denver
        self.assertIn("edge of its range", ranges.describe(41.88, -87.63))                                # Chicago
        self.assertIn("tiger mosquito", ranges.describe(21.3, -157.86))                                   # Honolulu
        self.assertIn("neither", ranges.describe(64.84, -147.72))                                         # Fairbanks
        self.assertIn("not mapped", ranges.describe(51.5, -0.1))                                          # London


class TigerHabits(unittest.TestCase):
    def test_temperature_response_peaks_in_the_mid_twenties_and_falls_in_heat(self):
        self.assertAlmostEqual(activity.tiger_thermal(26.5), 1.0)
        self.assertLess(activity.tiger_thermal(35.0), 0.3)
        self.assertLess(activity.tiger_thermal(15.0), 0.1)
        self.assertGreater(activity.thermal_factor(CONTAINER, 35.0), 0.9)   # the laboratory curve is still near its peak

    def test_the_curve_is_scaled_so_its_highest_point_is_about_one(self):
        lat, lon = 38.0, -77.0
        start = 1688187600.0   # 1 July 2023, 05:00 UTC
        levels = [activity.diel_at(TIGER_DIEL, start + k * 360.0, lat, lon) for k in range(240)]
        self.assertAlmostEqual(max(levels), 1.0, delta=0.03)
        self.assertGreater(min(levels), 0.2)    # never near zero, day or night


if __name__ == "__main__":
    unittest.main()
