import math
import unittest
from datetime import date, datetime, timedelta

from mosquitomap import compute, learned
from mosquitomap.abundance import DailyWeather, simulate_all, water_balance
from mosquitomap.index import HourlyWeather, compute_multi, merge_days, summarize_days

from .helpers import TAMPA, TZ, hourly

LAT, LON = TAMPA


def record(years: int = 3, start: date = date(2021, 1, 1), wet: bool = True):
    """A synthetic daily record with a warm, wet summer and a cool, dry winter."""
    days = []
    for k in range(years * 365):
        day = start + timedelta(days=k)
        season = math.sin((day.timetuple().tm_yday - 105) / 365.0 * 2.0 * math.pi)
        temp = 22.0 + 6.0 * season
        rain = 18.0 if wet and season > 0 and k % 3 == 0 else 0.0
        days.append(DailyWeather(day, temp, temp - 5.0, temp + 5.0, rain, 3.0 + 2.0 * season))
    return days


def builder(days):
    water = water_balance(days, LAT)
    sim = simulate_all(days, LAT, water=water)
    climate = learned.climate_from_days(days)
    return learned.FeatureBuilder(days, LAT, climate, water, sim), climate, water, sim


class TreeEnsemble(unittest.TestCase):
    SPEC = {"features": ["a", "b"], "baseline": 1.0, "floor": 0.01, "trees": [
        {"f": [0, -1, -1], "t": [5.0, 0.0, 0.0], "l": [1, 0, 0], "r": [2, 0, 0], "v": [0.0, -0.5, 0.5]},
        {"f": [1, -1, 0, -1, -1], "t": [2.0, 0.0, 9.0, 0.0, 0.0], "l": [1, 0, 3, 0, 0],
         "r": [2, 0, 4, 0, 0], "v": [0.0, 0.1, 0.0, 0.2, 0.3]},
    ]}

    def test_walks_each_tree_and_adds_the_leaves_to_the_baseline(self):
        trees = learned.Trees(self.SPEC)
        self.assertAlmostEqual(trees.predict([4.0, 1.0]), 1.0 - 0.5 + 0.1)
        self.assertAlmostEqual(trees.predict([6.0, 3.0]), 1.0 + 0.5 + 0.2)
        self.assertAlmostEqual(trees.predict([10.0, 3.0]), 1.0 + 0.5 + 0.3)

    def test_a_value_on_the_threshold_goes_left(self):
        self.assertAlmostEqual(learned.Trees(self.SPEC).predict([5.0, 2.0]), 1.0 - 0.5 + 0.1)

    def test_catch_undoes_the_log_and_is_never_negative(self):
        trees = learned.Trees(self.SPEC)
        self.assertAlmostEqual(trees.catch([4.0, 1.0]), math.exp(0.6) - 0.01)
        smeared = learned.Trees(dict(self.SPEC, smear=3.0))
        self.assertAlmostEqual(smeared.catch([4.0, 1.0]), 3.0 * (math.exp(0.6) - 0.01))
        low = learned.Trees(dict(self.SPEC, baseline=-20.0, smear=3.0))
        self.assertEqual(low.catch([4.0, 1.0]), 0.0)

    def test_hurdle_trees_combine_occurrence_probability_with_positive_intensity(self):
        hurdle_spec = dict(self.SPEC, smear=2.0, clf_baseline=0.0, clf_trees=[self.SPEC["trees"][0]])
        h = learned.Trees(hurdle_spec)
        self.assertTrue(h.is_hurdle)
        p = 1.0 / (1.0 + math.exp(-(-0.5)))   # x[0]=4 <= 5 -> leaf -0.5
        self.assertAlmostEqual(h.prob([4.0, 1.0]), p)
        self.assertAlmostEqual(h.catch([4.0, 1.0]), p * 2.0 * math.exp(0.6))
        a = learned.Trees(dict(hurdle_spec, baseline=1.0, clf_baseline=0.0))
        b = learned.Trees(dict(hurdle_spec, baseline=3.0, clf_baseline=2.0))
        row = {"a": 4.0, "b": 1.0}
        p_avg = 0.5 * (a.prob([4.0, 1.0]) + b.prob([4.0, 1.0]))
        lp_avg = 0.5 * (a.predict([4.0, 1.0]) + b.predict([4.0, 1.0]))
        self.assertAlmostEqual(learned.ensemble_catch([a, b], row, smear=2.0), p_avg * 2.0 * math.exp(lp_avg))


class PackagedModel(unittest.TestCase):
    def test_it_loads_and_matches_the_feature_lists_in_the_code(self):
        model = learned.load_model()
        self.assertIsNotNone(model)
        for guild in learned.LEARNED_GUILDS:
            members = model["guilds"][guild.key]["members"]
            self.assertEqual([m["features"] for m in members], learned.GUILD_MEMBERS[guild.key])
            self.assertTrue(all(len(m["trees"]) > 100 for m in members))

    def test_ensemble_averages_the_members_on_the_log_scale(self):
        a = learned.Trees(dict(TreeEnsemble.SPEC, baseline=1.0))
        b = learned.Trees(dict(TreeEnsemble.SPEC, baseline=3.0))
        row = {"a": 4.0, "b": 1.0}
        expected = math.exp((a.predict([4.0, 1.0]) + b.predict([4.0, 1.0])) / 2.0) - 0.01
        self.assertAlmostEqual(learned.ensemble_catch([a, b], row), expected)

    def test_summer_reads_far_higher_than_winter(self):
        days = record()
        b, climate, water, sim = builder(days)
        row = b.row(len(days) - 10)
        self.assertIsNotNone(row)
        self.assertTrue(0.0 <= row["dry_warm_21"] <= 21.0)
        catch = learned.predict_catch(days, LAT, climate, water, sim, first=len(days) - 365)
        position = {d.day: i for i, d in enumerate(days)}
        for guild in ("floodwater", "culex"):
            july = catch[guild][position[date(2023, 7, 20)]]
            january = catch[guild][position[date(2023, 1, 20)]]
            self.assertGreater(july, 3.0 * january, guild)

    def test_a_colder_place_has_no_mosquitoes_in_winter(self):
        cold = [DailyWeather(d.day, d.tmean_c - 25.0, d.tmin_c - 25.0, d.tmax_c - 25.0, d.precip_mm,
                             1.0, d.precip_mm if d.tmean_c < 25.0 else 0.0) for d in record()]
        water = water_balance(cold, 46.0)
        sim = simulate_all(cold, 46.0, water=water)
        climate = learned.climate_from_days(cold)
        catch = learned.predict_catch(cold, 46.0, climate, water, sim, first=len(cold) - 365)
        january = {d.day: i for i, d in enumerate(cold)}[date(2023, 1, 20)]
        self.assertLess(catch["floodwater"][january] + catch["culex"][january], 0.05)


def river(days, summer_2023: float = 0.0):
    """A daily flow record for the same days, with the summer of 2023 raised or lowered."""
    return {d.day: 10.0 + 5.0 * math.sin(k / 58.0) + (summer_2023 if d.day.year == 2023 and 4 <= d.day.month <= 9 else 0.0)
            for k, d in enumerate(days)}


class RiverInput(unittest.TestCase):
    def test_a_days_flow_is_ranked_within_the_whole_record(self):
        flow = {date(2020, 1, 1) + timedelta(days=k): float(k % 200) for k in range(8 * 200)}
        ranks = learned.flow_ranks(flow)
        self.assertEqual(max(ranks.values()), 1.0)
        self.assertTrue(all(0.0 < r <= 1.0 for r in ranks.values()))
        self.assertLess(ranks[date(2020, 1, 1)], 0.01)                       # the lowest flow in the record
        self.assertAlmostEqual(ranks[date(2020, 1, 1) + timedelta(days=100)], 0.5, delta=0.01)

    def test_a_record_too_short_to_say_what_is_normal_is_not_used(self):
        flow = {date(2022, 1, 1) + timedelta(days=k): float(k) for k in range(learned.MIN_RIVER_DAYS - 1)}
        self.assertEqual(learned.flow_ranks(flow), {})

    def test_features_are_the_highest_rank_in_each_stretch_before_the_night(self):
        days = record()
        d = 500
        ranks = {day.day: 0.2 for day in days}
        ranks[days[d - 3].day] = 0.9       # this week
        ranks[days[d - 10].day] = 0.7      # while the brood grew
        ranks[days[d - 30].day] = 0.5      # before that
        water = water_balance(days, LAT)
        sim = simulate_all(days, LAT, water=water)
        b = learned.FeatureBuilder(days, LAT, learned.climate_from_days(days), water, sim, ranks)
        self.assertEqual(b.river_features(d), {"river_week": 0.9, "river_brood": 0.7, "river_before": 0.5})
        self.assertEqual(b.row(d)["river_brood"], 0.7)
        self.assertEqual(b.river_features(d + 4)["river_week"], 0.2)   # the high day has left the week

    def test_a_stretch_with_too_few_days_of_record_has_no_value(self):
        days = record()
        d = 500
        ranks = {days[d - k].day: 0.4 for k in range(0, 7)}   # only the last week is on record
        water = water_balance(days, LAT)
        sim = simulate_all(days, LAT, water=water)
        b = learned.FeatureBuilder(days, LAT, learned.climate_from_days(days), water, sim, ranks)
        self.assertEqual(b.river_features(d), {"river_week": 0.4, "river_brood": learned.NO_RIVER,
                                               "river_before": learned.NO_RIVER})
        plain, *_ = builder(days)
        self.assertEqual(set(plain.river_features(d).values()), {learned.NO_RIVER})

    def test_the_packaged_river_trees_match_the_feature_lists_in_the_code(self):
        model = learned.load_model()
        self.assertEqual(set(model["river_trees"]), set(learned.RIVER_GUILDS))
        for key in learned.RIVER_GUILDS:
            used = model["river_trees"][key]
            self.assertEqual([t.features for t in used], learned.river_members(key))
            self.assertEqual(used[0].features[-3:], learned.RIVER_FEATURES)   # the weather-only member reads the river
            self.assertIs(used[1], model["trees"][key][1])                    # the climate member is the same trees

    def test_a_high_river_raises_flood_mosquitoes_and_leaves_the_other_guilds_alone(self):
        days = record(years=5, start=date(2019, 1, 1))
        _, climate, water, sim = builder(days)
        first = len(days) - 365
        summer = [i for i, d in enumerate(days) if d.day.year == 2023 and 6 <= d.day.month <= 8]

        def run(flow):
            return learned.predict_catch(days, LAT, climate, water, sim, first=first, river=flow)

        without, high, low = run(None), run(river(days, 500.0)), run(river(days, -9.9))
        mean = lambda catch: sum(catch["floodwater"][i] for i in summer) / len(summer)   # noqa: E731
        self.assertGreater(mean(high), 1.08 * mean(without))
        self.assertLess(mean(low), 0.9 * mean(without))
        for key in ("snowmelt", "marsh", "culex"):
            self.assertEqual(high[key], without[key])

    def test_with_no_usable_record_nothing_changes(self):
        days = record()
        _, climate, water, sim = builder(days)
        first = len(days) - 200
        without = learned.predict_catch(days, LAT, climate, water, sim, first=first)
        short = {d.day: 5.0 for d in days[-400:]}
        self.assertEqual(learned.predict_catch(days, LAT, climate, water, sim, first=first, river={}), without)
        self.assertEqual(learned.predict_catch(days, LAT, climate, water, sim, first=first, river=short), without)

    def test_river_model_stays_active_across_all_seven_forecast_days(self):
        days = record(years=4, start=date(2020, 1, 1))
        # Observed river ends 7 days before the end of days (simulating a 7-day forecast ahead).
        obs_end = len(days) - 7
        ranks = {d.day: 0.85 for d in days[:obs_end]}
        water = water_balance(days, LAT)
        sim = simulate_all(days, LAT, water=water)
        b = learned.FeatureBuilder(days, LAT, learned.climate_from_days(days, lat=LAT), water, sim, ranks)
        for off in range(7):
            rf = b.river_features(obs_end - 1 + off)
            self.assertNotEqual(rf["river_week"], learned.NO_RIVER, f"day +{off}")
            self.assertNotEqual(rf["river_brood"], learned.NO_RIVER, f"day +{off}")
            self.assertNotEqual(rf["river_before"], learned.NO_RIVER, f"day +{off}")

    def test_missing_et0_falls_back_to_hargreaves_instead_of_zero(self):
        days = [DailyWeather(d.day, d.tmean_c, d.tmin_c, d.tmax_c, d.precip_mm, None) for d in record()]
        climate = learned.climate_from_days(days, lat=LAT)
        self.assertIsNotNone(climate)
        self.assertLess(climate.aridity, 10.0)   # not divided by 1.0 mm fallback
        water = water_balance(days, LAT)
        sim = simulate_all(days, LAT, water=water)
        b = learned.FeatureBuilder(days, LAT, climate, water, sim)
        row = b.row(len(days) - 2)
        self.assertGreater(row["et0_28"], 20.0)


class Features(unittest.TestCase):
    def test_no_row_until_ninety_days_of_weather(self):
        b, *_ = builder(record())
        self.assertIsNone(b.row(learned.HISTORY_DAYS - 2))
        self.assertIsNotNone(b.row(learned.HISTORY_DAYS - 1))

    def test_no_row_before_the_record_reaches_a_first_of_january(self):
        b, *_ = builder(record(years=3, start=date(2021, 3, 1)))
        self.assertIsNone(b.row(200))                       # still in 2021: degree-days unknown
        self.assertIsNotNone(b.row(320))                    # 2022: counted from 1 January

    def test_windows_cover_the_days_up_to_and_including_the_evening(self):
        days = record(wet=False)
        d = 400
        days[d] = DailyWeather(days[d].day, 25.0, 20.0, 30.0, 30.0, 4.0)
        b, *_ = builder(days)
        self.assertAlmostEqual(b.row(d)["p_3"], 30.0)
        self.assertAlmostEqual(b.row(d + 2)["p_3"], 30.0)
        self.assertAlmostEqual(b.row(d + 3)["p_3"], 0.0)
        self.assertEqual(b.row(d + 5)["since_25mm"], 5)
        self.assertEqual(b.row(d - 1)["p_90"], 0.0)

    def test_rows_do_not_depend_on_where_the_record_starts(self):
        long = record(years=4)
        short = long[365:]
        full, *_ = builder(long)
        cut, *_ = builder(short)
        d = len(long) - 40
        skip = ("model_floodwater", "model_culex", "model_pond")   # these carry state from the start
        a, b = full.row(d), cut.row(d - 365)
        climate = set(learned.CLIMATE_FEATURES)
        for name in a:
            if name not in skip and name not in climate:
                self.assertEqual(a[name], b[name], name)

    def test_climate_needs_two_years(self):
        self.assertIsNone(learned.climate_from_days(record(years=1)))
        climate = learned.climate_from_days(record(years=3))
        self.assertAlmostEqual(climate.mean_temp_c, 22.0, delta=0.5)
        self.assertGreater(climate.annual_precip_mm, 500.0)
        self.assertAlmostEqual(climate.aridity, climate.annual_precip_mm / (3.0 * 365.0), delta=0.2)

    def test_day_length(self):
        self.assertAlmostEqual(learned.day_length(0.0, 80), 12.0, delta=0.1)
        self.assertGreater(learned.day_length(45.0, 172), 15.0)
        self.assertEqual(learned.day_length(80.0, 172), 24.0)


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = record(years=3, start=date(2021, 1, 1))            # to 31 Dec 2023
        cls.hours = hourly(30, datetime(2024, 6, 1, tzinfo=TZ), rain=lambda d, h: 0.0)
        gap = [DailyWeather(date(2024, 1, 1) + timedelta(days=k), 24.0, 19.0, 29.0, 4.0, 4.0)
               for k in range(152)]
        cls.history = cls.history + gap                                   # to 31 May 2024

    def test_with_history_the_learned_model_supplies_abundance(self):
        results = compute(self.hours, LAT, LON, history=self.history)
        last = results[-1]
        self.assertEqual(set(last.catch), {"floodwater", "snowmelt", "marsh", "culex"})
        for guild, value in last.catch.items():
            self.assertAlmostEqual(last.abundance[guild], value / learned.CATCH_REFERENCE[guild])
        self.assertNotIn("container", last.catch)

    def test_without_history_it_falls_back_to_the_mechanistic_chain(self):
        results = compute(self.hours, LAT, LON)
        self.assertEqual(results[-1].catch, {})
        self.assertTrue(0.0 <= results[-1].index <= 10.0)

    def test_snowmelt_mosquitoes_exist_only_with_the_learned_model(self):
        learned_run = compute(self.hours, LAT, LON, history=self.history)
        fallback = compute(self.hours, LAT, LON)
        self.assertIn("snowmelt", learned_run[-1].catch)
        self.assertEqual(fallback[-1].abundance["snowmelt"], 0.0)
        self.assertEqual(fallback[-1].contributions["snowmelt"], 0.0)

    def test_a_night_is_ranked_against_the_same_places_past(self):
        ranked = compute(self.hours, LAT, LON, history=self.history, local=True)
        plain = compute(self.hours, LAT, LON, history=self.history)
        self.assertIsNone(plain[-1].usual)
        self.assertIsNone(compute(self.hours, LAT, LON, local=True)[-1].usual)   # no history, no past
        for a, b in zip(ranked, plain):
            self.assertAlmostEqual(a.index, b.index, places=9)   # ranking changes nothing else
            self.assertTrue(0.0 <= a.usual <= 1.0)
        last = summarize_days(ranked)[-1]
        peak = max((r for r in ranked if r.time.date() == last.day), key=lambda r: r.index)
        self.assertEqual(last.usual, peak.usual)

    def test_compute_multi_matches_compute_including_overnight_usual_rank(self):
        from mosquitomap.index import compute_multi
        single = compute(self.hours, LAT, LON, setting="suburban", history=self.history, local=True)
        multi = compute_multi(self.hours, LAT, LON, settings=("suburban",), history=self.history, local=True)["suburban"]
        self.assertEqual(len(single), len(multi))
        for a, b in zip(single, multi):
            self.assertAlmostEqual(a.index, b.index, places=9)
            self.assertEqual(a.usual, b.usual)
            self.assertAlmostEqual(a.index_lo, b.index_lo, places=9)
            self.assertAlmostEqual(a.index_hi, b.index_hi, places=9)

    def test_container_hurdle_hybrid_loads_and_preserves_bounds(self):
        self.assertIsNotNone(learned.load_container_model())
        days = self.history
        water = water_balance(days, LAT)
        sim = simulate_all(days, LAT, water=water)
        hyb = learned.predict_container_hybrid(days, LAT, water, sim, first=0)
        self.assertEqual(len(hyb), len(days))
        self.assertTrue(all(v >= 0.0 and v < 20.0 for v in hyb))
        # Must stay zero whenever mechanistic container_tiger is zero
        for s_val, h_val in zip(sim["container_tiger"], hyb):
            if s_val <= 0.0:
                self.assertEqual(h_val, 0.0)
        # Warm summer days should produce positive hybrid abundance
        self.assertGreater(hyb[-1], 0.0)

    def test_calibrated_conformal_intervals_present_when_learned_and_absent_in_fallback(self):
        learned_run = compute(self.hours, LAT, LON, history=self.history)
        fallback = compute(self.hours, LAT, LON)
        r = learned_run[-1]
        self.assertIsNotNone(r.index_lo)
        self.assertIsNotNone(r.index_hi)
        self.assertTrue(0.0 <= r.index_lo <= r.index <= r.index_hi <= 10.0)
        summary = summarize_days(learned_run)[-1]
        self.assertIsNotNone(summary.peak_lo)
        self.assertIsNotNone(summary.peak_hi)
        self.assertIsNone(fallback[-1].index_lo)
        self.assertIsNone(fallback[-1].index_hi)
        # Freezing weather yields exact [0.0, 0.0] interval when pressure is zero.
        frozen = [HourlyWeather(h.time, -10.0, h.rh_pct, h.wind_ms, 0.0, h.cloud_pct, 0.0) for h in self.hours[-24:]]
        fr = compute(frozen, LAT, LON, history=self.history, container=(0.0, 0.0))[-1]
        self.assertEqual(fr.index, 0.0)
        self.assertEqual((fr.index_lo, fr.index_hi), (0.0, 0.0))

    def test_every_guild_is_reported(self):
        last = compute(self.hours, LAT, LON, history=self.history)[-1]
        self.assertEqual(set(last.contributions), {"floodwater", "snowmelt", "marsh", "culex", "container"})
        self.assertAlmostEqual(sum(last.contributions.values()), last.bite_pressure)

    def test_small_hours_use_the_night_that_began_the_evening_before(self):
        results = compute(self.hours, LAT, LON, history=self.history)
        by_time = {r.time: r for r in results}
        evening = by_time[datetime(2024, 6, 20, 21, tzinfo=TZ)]
        small_hours = by_time[datetime(2024, 6, 21, 3, tzinfo=TZ)]
        self.assertEqual(small_hours.catch, evening.catch)

    def test_merge_days_prefers_hourly_days_but_not_partial_ones(self):
        a = [DailyWeather(date(2024, 1, d), 10.0, 5.0, 15.0, 1.0) for d in (1, 2, 3)]
        b = [DailyWeather(date(2024, 1, d), 20.0, 15.0, 25.0, 2.0) for d in (3, 4, 6)]
        merged = merge_days(a, b)
        self.assertEqual([d.day.day for d in merged], [1, 2, 3, 4, 5, 6])
        self.assertEqual([d.tmean_c for d in merged], [10.0, 10.0, 20.0, 20.0, 20.0, 20.0])
        self.assertEqual(merged[4].precip_mm, 0.0)                     # the filled gap
        kept = merge_days(a, b, partial=[date(2024, 1, 3), date(2024, 1, 4)])
        self.assertEqual(kept[2].tmean_c, 10.0)                        # history wins a partial day
        self.assertEqual(kept[3].tmean_c, 20.0)                        # unless it has nothing for it

    def test_compute_multi_past_by_setting_matches_full_local(self):
        start = datetime(2024, 6, 20, tzinfo=TZ)
        full = compute_multi(self.hours, LAT, LON, ("suburban", "urban", "wetland", "coastal"),
                             start=start, history=self.history, local=True)
        # Build exact synthetic 101-quantile baselines matching the full run's usual distribution
        # by taking a simple monotonic grid from 0 to 1 and checking index/catch exact parity.
        dummy_past = {s: [i * 0.01 for i in range(101)] for s in ("suburban", "urban", "wetland", "coastal")}
        fast = compute_multi(self.hours, LAT, LON, ("suburban", "urban", "wetland", "coastal"),
                             start=start, history=self.history, local=True, past_by_setting=dummy_past)
        for s in ("suburban", "urban", "wetland", "coastal"):
            self.assertEqual(len(full[s]), len(fast[s]))
            for a, b in zip(full[s], fast[s]):
                self.assertAlmostEqual(a.index, b.index, places=9)
                self.assertEqual(a.catch, b.catch)
                self.assertIsNotNone(b.usual)
                self.assertTrue(0.0 <= b.usual <= 1.0)


if __name__ == "__main__":
    unittest.main()
