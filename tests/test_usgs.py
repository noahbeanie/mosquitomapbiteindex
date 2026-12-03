import unittest
from datetime import date
from unittest import mock

from mosquitomap import usgs

CATALOGUE = """# a comment line
agency_cd\tsite_no\tstation_nm\tdec_lat_va\tdec_long_va\tdata_type_cd\tparm_cd\tstat_cd\tbegin_date\tend_date\tcount_nu
5s\t15s\t50s\t16s\t16s\t2s\t5s\t5s\t20d\t20d\t5n
USGS\t01\tBIG RIVER FAR AWAY\t40.35\t-86.00\tdv\t00060\t00003\t1950-01-01\t2026-11-10\t28000
USGS\t02\tTOWN RIVER\t40.05\t-86.00\tdv\t00060\t00003\t1950-01-01\t2026-11-10\t28000
USGS\t03\tTOWN CREEK\t40.01\t-86.00\tdv\t00060\t00003\t1950-01-01\t2026-11-10\t28000
USGS\t04\tCLOSED GAUGE\t40.00\t-86.00\tdv\t00060\t00003\t1950-01-01\t2012-09-30\t22000
USGS\t05\tGAUGE HEIGHT ONLY\t40.00\t-86.00\tdv\t00065\t00003\t1950-01-01\t2026-11-10\t28000
"""
DETAIL = """agency_cd\tsite_no\tstation_nm\tdrain_area_va
5s\t15s\t50s\t8s
USGS\t01\tBIG RIVER FAR AWAY\t9000
USGS\t02\tTOWN RIVER\t1200
USGS\t03\tTOWN CREEK\t40
"""
VALUES = """{"value": {"timeSeries": [{"values": [{"value": [
 {"value": "1000", "dateTime": "2020-05-01T00:00:00.000"},
 {"value": "-999999", "dateTime": "2020-05-02T00:00:00.000"},
 {"value": "2000", "dateTime": "2020-05-03T00:00:00.000"}]}]}]}}"""


def fake(url, query, timeout=120.0):
    if url == usgs.VALUES:
        return VALUES.encode()
    return (DETAIL if "siteOutput" in query else CATALOGUE).encode()


class Gauges(unittest.TestCase):
    def test_the_largest_river_close_by_comes_before_a_larger_one_further_off(self):
        with mock.patch.object(usgs, "_get", fake):
            found = usgs.gauges_nearby(40.0, -86.0, 2015, 2024)
        self.assertEqual([g["gauge"] for g in found], ["02", "03", "01"])
        self.assertEqual(found[0]["name"], "TOWN RIVER")
        self.assertEqual(found[0]["drainage_km2"], round(1200 * 2.59))
        self.assertLess(found[0]["km"], usgs.NEAR_KM)

    def test_gauges_that_stopped_early_or_do_not_measure_flow_are_left_out(self):
        with mock.patch.object(usgs, "_get", fake):
            offered = [g["gauge"] for g in usgs.gauges_nearby(40.0, -86.0, 2015, 2024)]
        self.assertNotIn("04", offered)   # closed in 2012
        self.assertNotIn("05", offered)   # records gauge height, not flow

    def test_flow_is_in_cubic_metres_a_second_and_missing_days_are_dropped(self):
        with mock.patch.object(usgs, "_get", fake):
            flow = usgs.daily_flow("02", date(2020, 5, 1), date(2020, 5, 3))
        self.assertEqual(sorted(flow), [date(2020, 5, 1), date(2020, 5, 3)])
        self.assertAlmostEqual(flow[date(2020, 5, 1)], 28.317, places=3)

    def test_a_gauge_that_serves_too_little_of_the_record_is_passed_over(self):
        with mock.patch.object(usgs, "_get", fake):   # three days served where years were promised
            self.assertIsNone(usgs.river_record(40.0, -86.0, 2015, 2024))

    def test_ogc_api_parses_daily_discharge_and_paginates(self):
        page1 = (
            '{"features": ['
            '{"properties": {"time": "2024-06-01", "value": "1000"}},'
            '{"properties": {"time": "2024-06-02", "value": "-999999"}}'
            '], "links": [{"rel": "next", "href": "https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily/items?offset=2"}]}'
        )
        page2 = '{"features": [{"properties": {"time": "2024-06-03", "value": "2000"}}], "links": []}'

        def fake_ogc(url, query, timeout=120.0):
            return (page2 if "offset=2" in url else page1).encode()

        with mock.patch.object(usgs, "_get", fake_ogc):
            flow = usgs.daily_flow_ogc("02301500", date(2024, 6, 1), date(2024, 6, 3))
        self.assertEqual(sorted(flow), [date(2024, 6, 1), date(2024, 6, 3)])
        self.assertAlmostEqual(flow[date(2024, 6, 1)], 28.317, places=3)
        self.assertAlmostEqual(flow[date(2024, 6, 3)], 56.634, places=3)

    def test_daily_flow_falls_back_to_ogc_when_legacy_nwis_fails(self):
        ogc_reply = '{"features": [{"properties": {"time": "2024-06-01", "value": "500"}}], "links": []}'

        def fail_legacy(url, query, timeout=120.0):
            if url == usgs.VALUES:
                raise RuntimeError("legacy NWIS retired")
            return ogc_reply.encode()

        with mock.patch.object(usgs, "_get", fail_legacy):
            flow = usgs.daily_flow("02301500", date(2024, 6, 1), date(2024, 6, 1))
        self.assertAlmostEqual(flow[date(2024, 6, 1)], 14.158, places=3)


if __name__ == "__main__":
    unittest.main()
