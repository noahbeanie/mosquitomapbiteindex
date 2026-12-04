import unittest
from dataclasses import replace
from datetime import date, timedelta

from mosquitomap import abundance
from mosquitomap.abundance import DailyWeather
from mosquitomap.guilds import CONTAINER, CONTAINER_TIGER, CULEX, FLOODWATER

from .helpers import TAMPA, daily

LAT = TAMPA[0]


def one_storm(day, mm):
    return lambda i: mm if i == day else 0.0


class WaterBalance(unittest.TestCase):
    def test_no_rain_means_no_standing_water(self):
        water = abundance.water_balance(daily(60), LAT)
        self.assertTrue(all(w.pond_mm == 0.0 and w.container_mm == 0.0 for w in water))

    def test_a_shower_on_dry_ground_does_not_pond_but_does_fill_containers(self):
        water = abundance.water_balance(daily(40, rain=one_storm(30, 15.0)), LAT)
        self.assertEqual(max(w.pond_mm for w in water), 0.0)
        self.assertGreater(water[30].container_mm, 10.0)

    def test_the_same_shower_on_saturated_ground_ponds(self):
        rain = lambda i: 80.0 if i == 28 else 25.0 if i == 30 else 0.0  # noqa: E731
        water = abundance.water_balance(daily(40, rain=rain), LAT)
        self.assertGreater(water[30].pond_mm, water[29].pond_mm)

    def test_ponding_from_heavy_rain_lasts_weeks_then_dries(self):
        water = abundance.water_balance(daily(120, rain=one_storm(30, 150.0)), LAT)
        wet_days = sum(1 for w in water if w.pond_mm > 0.0)
        self.assertTrue(21 <= wet_days <= 70, wet_days)
        self.assertEqual(water[-1].pond_mm, 0.0)

    def test_ponding_is_capped_however_much_it_rains(self):
        water = abundance.water_balance(daily(60, rain=lambda i: 80.0), LAT)
        deepest = max(w.pond_mm for w in water)
        self.assertLessEqual(deepest, abundance.DEFAULT_HYDROLOGY.pond_capacity_mm)
        self.assertGreater(deepest, abundance.DEFAULT_HYDROLOGY.pond_capacity_mm - 10.0)

    def test_snow_is_held_until_the_thaw_then_floods(self):
        # 90 freezing days with 2 mm of snow a day, then a thaw: no water until it melts.
        cold = [DailyWeather(d.day, -5.0, -9.0, -1.0, 2.0, 0.3, 2.0) for d in daily(90)]
        thaw = [DailyWeather(d.day, 8.0, 3.0, 13.0, 0.0, 2.0, 0.0)
                for d in daily(40, start=cold[-1].day + timedelta(days=1))]
        water = abundance.water_balance(cold + thaw, 45.0)
        self.assertEqual(max(w.pond_mm for w in water[:90]), 0.0)
        self.assertAlmostEqual(water[89].snowpack_mm, 180.0)
        self.assertGreater(max(w.pond_mm for w in water[90:]), 50.0)
        self.assertEqual(water[-1].snowpack_mm, 0.0)

    def test_the_same_precipitation_as_rain_is_not_stored(self):
        rain = [DailyWeather(d.day, -5.0, -9.0, -1.0, 2.0, 0.3, 0.0) for d in daily(90)]
        self.assertEqual(abundance.water_balance(rain, 45.0)[-1].snowpack_mm, 0.0)

    def test_hargreaves_et0_is_plausible_for_florida(self):
        summer = abundance.hargreaves_et0(date(2024, 7, 1), LAT, 28.0, 24.0, 33.0)
        winter = abundance.hargreaves_et0(date(2024, 1, 1), LAT, 16.0, 10.0, 22.0)
        self.assertTrue(4.0 < summer < 7.0, summer)
        self.assertTrue(1.5 < winter < 4.0, winter)
        self.assertGreater(summer, winter)

    def test_missing_et0_falls_back_to_hargreaves(self):
        days = [DailyWeather(d.day, d.tmean_c, d.tmin_c, d.tmax_c, d.precip_mm, None)
                for d in daily(40, rain=one_storm(10, 200.0))]
        water = abundance.water_balance(days, LAT)
        self.assertGreater(water[10].pond_mm, 100.0)
        self.assertLess(water[-1].pond_mm, 0.5 * water[10].pond_mm)


class Populations(unittest.TestCase):
    def simulate(self, guild, days):
        return abundance.simulate_adults(guild, days, abundance.water_balance(days, LAT))

    def test_floodwater_brood_emerges_about_a_week_after_a_flood_then_dies_off(self):
        adults = self.simulate(FLOODWATER, daily(90, temp=28.0, rain=one_storm(30, 200.0)))
        self.assertLess(max(adults[:35]), 0.05)          # only the trickle before, and for 5 days after
        peak_day = max(range(90), key=lambda i: adults[i])
        self.assertTrue(5 <= peak_day - 30 <= 9, peak_day - 30)
        self.assertGreater(adults[peak_day], 0.5)
        self.assertLess(adults[peak_day + 21], 0.15 * adults[peak_day])

    def test_floodwater_brood_is_lost_when_the_pool_dries_first(self):
        # A small flood in hot, dry weather: the pool is gone before the larvae finish.
        days = daily(70, temp=28.0, rain=one_storm(30, 30.0), et0=10.0)
        water = abundance.water_balance(days, LAT)
        self.assertGreater(water[30].pond_mm, 5.0)
        self.assertEqual(water[38].pond_mm, 0.0)
        dry = self.simulate(FLOODWATER, daily(70, temp=28.0, et0=10.0))
        flooded = abundance.simulate_adults(FLOODWATER, days, water)
        self.assertAlmostEqual(max(flooded), max(dry), places=6)

    def test_floodwater_brood_partly_survives_a_shrinking_pool(self):
        days = daily(70, temp=28.0, rain=one_storm(30, 30.0), et0=5.0)
        water = abundance.water_balance(days, LAT)
        dry = max(self.simulate(FLOODWATER, daily(70, temp=28.0, et0=5.0)))
        shrinking = max(abundance.simulate_adults(FLOODWATER, days, water))
        never_strands = replace(abundance.DEFAULT_HYDROLOGY, stranding_depth_mm=1e-6)
        full = max(abundance.simulate_adults(FLOODWATER, days, water, never_strands))
        self.assertGreater(shrinking, dry)
        self.assertLess(shrinking - dry, 0.5 * (full - dry))

    def test_bigger_floods_make_bigger_broods(self):
        small = max(self.simulate(FLOODWATER, daily(90, rain=one_storm(30, 120.0))))
        large = max(self.simulate(FLOODWATER, daily(90, rain=one_storm(30, 220.0))))
        self.assertGreater(large, 1.5 * small)
        self.assertGreater(small, 0.2)

    def test_rain_that_keeps_falling_on_flooded_ground_adds_no_new_brood(self):
        once = self.simulate(FLOODWATER, daily(90, rain=one_storm(30, 200.0)))
        topped_up = self.simulate(
            FLOODWATER, daily(90, rain=lambda i: 200.0 if i == 30 else 6.0 if 31 <= i <= 36 else 0.0))
        self.assertAlmostEqual(max(topped_up), max(once), delta=0.1 * max(once))

    def test_cold_weather_stops_development(self):
        warm = self.simulate(FLOODWATER, daily(90, temp=28.0, rain=one_storm(30, 200.0), et0=2.0))
        cold = self.simulate(CONTAINER, daily(90, temp=10.0, rain=one_storm(30, 200.0), et0=2.0))
        self.assertGreater(max(warm), 0.5)
        self.assertEqual(max(cold), 0.0)

    def test_continuous_breeders_settle_at_their_baseline_in_dry_weather(self):
        # With ideal temperature and no rain, abundance = baseline habitat.
        for guild in (CULEX, CONTAINER):
            adults = self.simulate(guild, daily(150, temp=25.0))
            self.assertAlmostEqual(adults[-1], guild.baseline_habitat, delta=0.01)

    def test_floodwater_mosquitoes_never_vanish_entirely(self):
        adults = self.simulate(FLOODWATER, daily(150, temp=25.0))
        self.assertTrue(0.02 < adults[-1] < 0.05, adults[-1])

    def test_rain_raises_continuous_breeders_after_a_development_lag(self):
        adults = self.simulate(CULEX, daily(120, temp=28.0, rain=one_storm(60, 200.0)))
        self.assertAlmostEqual(adults[62], adults[59], delta=0.01)   # no instant response
        self.assertGreater(max(adults[66:85]), 2.0 * adults[59])

    def test_adult_mortality_matches_the_field_rate_at_reference_temperature(self):
        for guild in (FLOODWATER, CULEX, CONTAINER):
            self.assertAlmostEqual(abundance.adult_mortality(guild, 25.0), 0.10)
            self.assertGreater(abundance.adult_mortality(guild, 34.0), 0.10)

    def test_shaded_microclimate_prevents_desert_container_extinction(self):
        # Phoenix-like July heat (38 C daily mean) should stress container Aedes relative to 25 C
        # without wiping out the population via unshaded lab-chamber mortality.
        mild = self.simulate(CONTAINER, daily(90, temp=25.0))[-1]
        desert = self.simulate(CONTAINER, daily(90, temp=38.0))[-1]
        self.assertGreater(desert, 0.08)
        self.assertLess(desert, mild)
        self.assertEqual(abundance.microclimate_temp(CONTAINER, 30.0), 30.0)
        self.assertEqual(abundance.microclimate_temp(FLOODWATER, 38.0), 38.0)

    def test_tiger_diapause_gate_is_inactive_in_tropics_and_asymmetric_in_temperate_zones(self):
        # Tropical populations (<= 25 N) do not undergo photoperiodic egg diapause.
        self.assertEqual(abundance.tiger_diapause_gate(21.3, 355), 1.0)
        self.assertEqual(abundance.tiger_diapause_gate(18.5, 15), 1.0)
        # Temperate populations (40 N) break diapause in spring (Apr 15 > 0.90), stay active
        # at summer solstice, enter progressive diapause in September, and shut down (~0.02)
        # by late autumn/winter rather than leaking a symmetric 15% winter floor.
        self.assertGreater(abundance.tiger_diapause_gate(40.0, 105), 0.90)
        self.assertGreater(abundance.tiger_diapause_gate(40.0, 172), 0.98)
        self.assertLess(abundance.tiger_diapause_gate(40.0, 290), 0.10)
        self.assertLess(abundance.tiger_diapause_gate(40.0, 315), 0.03)
        self.assertLess(abundance.tiger_diapause_gate(40.0, 15), 0.03)
        # Higher latitudes have a longer critical photoperiod and deeper diapause in fall.
        self.assertLess(
            abundance.tiger_diapause_gate(41.0, 265),
            abundance.tiger_diapause_gate(30.0, 265),
        )
        # Southern hemisphere symmetry: -40 S in austral summer (~Dec 21, doy 355) is active
        # and in austral winter (~Jun 21, doy 172) is dormant.
        self.assertGreater(abundance.tiger_diapause_gate(-40.0, 355), 0.98)
        self.assertLess(abundance.tiger_diapause_gate(-40.0, 172), 0.03)

    def test_container_tiger_uses_albopictus_thermal_curves(self):
        # Mordecai et al. (2017) Table A: Ae. albopictus tolerates cooler immature temps
        # (T0 = 8.60 / 9.04 C) than Ae. aegypti (11.36 / 13.56 C) and less desert heat.
        self.assertGreater(CONTAINER_TIGER.development(11.0), 0.0)
        self.assertEqual(CONTAINER.development(11.0), 0.0)
        self.assertGreater(CONTAINER_TIGER.immature_survival(12.0), 0.0)
        self.assertEqual(CONTAINER.immature_survival(12.0), 0.0)
        # Exophilic Ae. albopictus does not get desert indoor microclimate buffering.
        self.assertEqual(abundance.microclimate_temp(CONTAINER_TIGER, 38.0), 38.0)

    def test_simulate_all_separates_diapausing_tiger_from_tropical_container(self):
        # Warm autumn days at 40 N: non-diapausing Ae. aegypti stays active while Ae. albopictus
        # recruitment shuts down under short autumn daylength.
        days = daily(120, temp=24.0, start=date(2024, 8, 1))
        sim = abundance.simulate_all(days, lat=40.0)
        self.assertIn("container_tiger", sim)
        self.assertGreater(sim["container"][-1], 0.20)
        self.assertLess(sim["container_tiger"][-1], 0.25 * sim["container"][-1])


if __name__ == "__main__":
    unittest.main()
