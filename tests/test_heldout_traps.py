"""Held-out trap parsing rules. No network and no model fit."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))

from heldout_traps import (  # noqa: E402
    aggregate_kern,
    aggregate_norfolk,
    aggregate_vectorsurv,
    drop_partial_month,
    load_kern_clusters,
    normalize_trap_type,
)


class VectorSurvRules(unittest.TestCase):
    def test_drops_partial_december_and_counts_effort_once(self):
        rows = [
            {"county": "Kern", "trap_type": "CO2", "year": "2026", "month": "11",
             "species": "Culex tarsalis", "num_trap_nights": "10",
             "num_adult_females_collected": "4"},
            {"county": "Kern", "trap_type": "CO2", "year": "2026", "month": "11",
             "species": "Culex quinquefasciatus", "num_trap_nights": "10",
             "num_adult_females_collected": "6"},
            {"county": "Kern", "trap_type": "CO2", "year": "2026", "month": "11",
             "species": "No Detection", "num_trap_nights": "10",
             "num_adult_females_collected": "0"},
            {"county": "Kern", "trap_type": "CO2", "year": "2026", "month": "12",
             "species": "Culex tarsalis", "num_trap_nights": "3",
             "num_adult_females_collected": "9"},
            {"county": "Riverside", "trap_type": "GRAV", "year": "2018", "month": "7",
             "species": "Culex tarsalis", "num_trap_nights": "5",
             "num_adult_females_collected": "2"},
        ]
        out = aggregate_vectorsurv(rows)
        self.assertTrue(drop_partial_month(2026, 12))
        self.assertEqual(len(out), 2)
        kern = next(r for r in out if r["county"] == "Kern")
        self.assertEqual(kern["trap_nights"], 10.0)
        self.assertEqual(kern["females"], 10.0)
        riverside = next(r for r in out if r["county"] == "Riverside")
        self.assertTrue(riverside["riverside_overlap"])
        self.assertFalse(kern["riverside_overlap"])


class KernRules(unittest.TestCase):
    def test_drops_rows_without_effort_and_does_not_double_effort(self):
        clusters = {"1": (35.4, -119.1)}
        rows = [
            {"clust": "1", "collection_date": "2010-03-28", "species": "Cx. tarsalis",
             "trap_nights": "3", "total_mosquitoes": "3"},
            {"clust": "1", "collection_date": "2010-03-28", "species": "Cx. quinquefasciatus",
             "trap_nights": "3", "total_mosquitoes": "0"},
            {"clust": "1", "collection_date": "2010-04-04", "species": "Cx. tarsalis",
             "trap_nights": "", "total_mosquitoes": "8"},
        ]
        out = aggregate_kern(rows, clusters)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["trap_nights"], 3.0)
        self.assertEqual(out[0]["females"], 3.0)

    def test_cluster_coordinates_average_stations(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stations.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["clust", "lat", "lon"])
                writer.writeheader()
                writer.writerow({"clust": "1", "lat": "35.0", "lon": "-119.0"})
                writer.writerow({"clust": "1", "lat": "36.0", "lon": "-118.0"})
            clusters = load_kern_clusters(path)
        self.assertEqual(clusters["1"], (35.5, -118.5))


class NorfolkRules(unittest.TestCase):
    def test_estimates_effort_from_collections_and_drops_addresses(self):
        rows = [
            {"date": "2014-04-15", "trap_type": "CDC Light Trap",
             "mosquito_species": "Culex pipiens/restuans", "number_of_mosquitos_collected": "3",
             "address": "1 Main St", "latitude": "36.866", "longitude": "-76.207"},
            {"date": "2014-04-15", "trap_type": "CDC Light Trap",
             "mosquito_species": "Aedes albopictus", "number_of_mosquitos_collected": "2",
             "address": "1 Main St", "latitude": "36.866", "longitude": "-76.207"},
            {"date": "2014-04-15", "trap_type": "BG sentinel",
             "mosquito_species": "Aedes albopictus", "number_of_mosquitos_collected": "4",
             "address": "2 Oak St", "latitude": "36.900", "longitude": "-76.250"},
            {"date": "2012-10-01", "trap_type": "Gravid",
             "mosquito_species": "Culex pipiens/restuans", "number_of_mosquitos_collected": "86",
             "address": "3 Bay St", "latitude": "36.927", "longitude": "-76.182"},
        ]
        out = aggregate_norfolk(rows)
        self.assertEqual(normalize_trap_type("BG sentinel"), "BG Sentinel")
        self.assertEqual({r["trap_type"] for r in out}, {"CDC Light Trap", "BG Sentinel"})
        light = next(r for r in out if r["trap_type"] == "CDC Light Trap")
        self.assertEqual(light["collections"], 1)
        self.assertGreater(light["culex"], 0.0)
        self.assertEqual(light["container"], 2.0)
        self.assertTrue(all("address" not in r for r in out))
        # A recorded collection with no marsh catch is a zero for that guild, not a missing night.
        self.assertEqual(light["marsh"], 0.0)


if __name__ == "__main__":
    unittest.main()
