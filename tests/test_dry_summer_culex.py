"""Dry-summer Culex rule: blend bounds and unchanged output outside the scope."""
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))

from dry_summer_culex import (  # noqa: E402
    NIGHT_HOURS,
    blend,
    dry_summer_weight,
    duan_smear,
    fit_linear,
    level_error_night,
    per_trap_night,
    predict_linear,
    prior_winter_precip_mm,
    summer_precip_mm,
)


def _days(start: date, n: int, precip: float, summer_only: bool = False):
    out = []
    for i in range(n):
        day = start + timedelta(days=i)
        rain = precip if (not summer_only or day.month in (6, 7, 8)) else 0.0
        out.append(SimpleNamespace(day=day, precip_mm=rain, tmean_c=20.0))
    return out


class DrySummerRule(unittest.TestCase):
    def test_weight_is_full_inside_and_zero_outside(self):
        self.assertEqual(dry_summer_weight(10.0), 1.0)
        self.assertEqual(dry_summer_weight(75.0), 0.0)
        self.assertEqual(dry_summer_weight(120.0), 0.0)
        mid = dry_summer_weight(50.0)
        self.assertGreater(mid, 0.0)
        self.assertLess(mid, 1.0)

    def test_out_of_scope_blend_matches_baseline(self):
        base = 1.7
        adjusted = 9.0
        self.assertEqual(blend(base, adjusted, dry_summer_weight(90.0)), base)
        self.assertEqual(blend(base, adjusted, 0.0), base)

    def test_summer_precip_uses_june_through_august(self):
        days = _days(date(2010, 1, 1), 800, precip=2.0, summer_only=True)
        value = summer_precip_mm(days)
        self.assertIsNotNone(value)
        self.assertGreater(value, 150.0)
        self.assertEqual(dry_summer_weight(value), 0.0)

    def test_prior_winter_ignores_the_coming_summer(self):
        days = _days(date(2018, 1, 1), 900, precip=0.0)
        for day in days:
            if day.day.month in (11, 12, 1, 2, 3):
                day.precip_mm = 1.0
            if day.day.month in (6, 7, 8):
                day.precip_mm = 50.0
        index = {day.day: i for i, day in enumerate(days)}
        winter = prior_winter_precip_mm(days, index, date(2020, 7, 15))
        self.assertIsNotNone(winter)
        self.assertLess(winter, 200.0)
        self.assertGreater(winter, 100.0)

    def test_linear_fit_recovers_a_temperature_slope(self):
        rows = []
        for t in range(10, 30):
            rows.append({"t14": float(t), "log_obs": 0.1 * t})
        coef = fit_linear(rows, ["t14"])
        self.assertIsNotNone(coef)
        pred = predict_linear(coef, {"t14": 20.0}, ["t14"])
        self.assertAlmostEqual(pred, math_exp(2.0), places=5)

    def test_level_and_blend_use_per_trap_night(self):
        # A per-hour catch of 1 is 15.4 per trap-night. Level error must not
        # multiply a prediction that is already per trap-night by 15.4 again.
        obs = [15.4, 15.4]
        pred_night = [per_trap_night(1.0), per_trap_night(1.0)]
        self.assertAlmostEqual(level_error_night(pred_night, obs), 0.0, places=6)
        blended = blend(per_trap_night(1.0), 15.4, 0.5)
        self.assertAlmostEqual(blended, 15.4, places=6)
        self.assertEqual(blend(per_trap_night(2.0), 99.0, dry_summer_weight(90.0)), per_trap_night(2.0))

    def test_smearing_corrects_log_back_transform_bias(self):
        obs = [1.0, 2.0, 4.0, 8.0]
        fitted_log = [0.0, 0.0, 0.0, 0.0]
        smear = duan_smear(obs, fitted_log)
        raw = [predict_linear([0.0], {}, []) for _ in obs]
        corrected = [predict_linear([0.0], {}, [], smear) for _ in obs]
        raw_err = abs(sum(raw) / len(raw) - sum(obs) / len(obs))
        corr_err = abs(sum(corrected) / len(corrected) - sum(obs) / len(obs))
        self.assertLess(corr_err, raw_err)
        self.assertGreater(smear, 1.0)


def math_exp(value: float) -> float:
    import math
    return math.exp(value)


if __name__ == "__main__":
    unittest.main()
