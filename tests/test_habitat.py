"""Tests for offline Jev 3 km aerial habitat priors (mosquitomap/habitat.py)."""
from __future__ import annotations

import unittest

from mosquitomap import habitat


class HabitatPriorsTest(unittest.TestCase):
    def test_lookup_hits_known_anchor_and_misses_remote(self) -> None:
        phx = habitat.lookup(33.448, -112.074)
        self.assertIsNotNone(phx)
        assert phx is not None
        self.assertGreater(phx["oasis"], 0.4)
        # Middle of Pacific Ocean -> None (no wild guesses far from scored anchors)
        self.assertIsNone(habitat.lookup(0.0, -150.0))

    def test_aridity_gate_blocks_humid_cities_and_activates_desert(self) -> None:
        self.assertEqual(habitat.aridity_gate(800.0), 0.0)   # Omaha / humid Plains
        self.assertEqual(habitat.aridity_gate(600.0), 0.0)
        self.assertEqual(habitat.aridity_gate(350.0), 1.0)   # Phoenix / Riverside / Boise
        self.assertAlmostEqual(habitat.aridity_gate(475.0), 0.5, places=6)

    def test_humid_city_gets_no_oasis_boost_even_if_winter_tile_looks_brown(self) -> None:
        # Omaha NE: annual_precip_mm ~ 800 -> zero oasis boost regardless of Jev oasis score
        mults = habitat.guild_multipliers(41.257, -95.995, annual_precip_mm=800.0)
        self.assertEqual(mults, {"floodwater": 1.0, "snowmelt": 1.0, "marsh": 1.0, "culex": 1.0})

    def test_desert_wildland_gets_no_oasis_boost(self) -> None:
        # Wildland desert (urban=0.2, oasis=0.17, arid=0.95): stays neutral
        mults = habitat.guild_multipliers(
            31.82, -110.86, annual_precip_mm=280.0,
            habitat={"wet": 0.08, "oasis": 0.17, "arid": 0.95, "urban": 0.20},
        )
        self.assertEqual(mults, {"floodwater": 1.0, "snowmelt": 1.0, "marsh": 1.0, "culex": 1.0})

    def test_arid_oasis_city_boosts_cleanly_and_is_capped(self) -> None:
        # Phoenix AZ (annual_precip_mm ~ 200, oasis ~ 0.58): significant positive boost, <= 2^2.5
        mults = habitat.guild_multipliers(33.448, -112.074, annual_precip_mm=200.0)
        self.assertGreater(mults["culex"], 2.0)
        self.assertLessEqual(mults["culex"], 2.0 ** 2.5 + 1e-9)

    def test_wetland_positive_gate_boosts_marsh_without_hurting_suburbs(self) -> None:
        suburb = habitat.guild_multipliers(
            28.5, -82.4, annual_precip_mm=1300.0,
            habitat={"wet": 0.35, "oasis": 0.05, "urban": 1.8},
        )
        self.assertEqual(suburb["marsh"], 1.0)
        swamp = habitat.guild_multipliers(
            30.0, -82.0, annual_precip_mm=1300.0,
            habitat={"wet": 0.85, "oasis": 0.03, "urban": 0.1},
        )
        self.assertAlmostEqual(swamp["marsh"], 2.0 ** 1.5, places=6)
        self.assertGreater(swamp["floodwater"], 1.0)
        self.assertEqual(swamp["snowmelt"], 1.0)

    def test_explicit_empty_dict_disables_lookup(self) -> None:
        mults = habitat.guild_multipliers(33.448, -112.074, annual_precip_mm=200.0, habitat={})
        self.assertEqual(mults, {"floodwater": 1.0, "snowmelt": 1.0, "marsh": 1.0, "culex": 1.0})


if __name__ == "__main__":
    unittest.main()
