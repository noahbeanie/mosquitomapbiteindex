"""Build the county table of where the two container mosquitoes are established.

    python validation/fetch_container_ranges.py

Source: Monaghan AJ et al. 2019, "Consensus and uncertainty in the geographic range
of Aedes aegypti and Aedes albopictus in the contiguous United States: multi-model
assessment and synthesis", PLoS Comput Biol 15(10):e1007369, S1 and S2 Datasets
(the article and its data are in the public domain, CC0). For each of 3,109
counties and each species they give:

  a record    1 where the species has been reported (the county records of Hahn et
              al. 2017, 1995-2016), 0 where mosquito surveillance is known to have
              run without reporting it, and nothing where no one is known to have
              looked. The table marks 291 counties for Ae. aegypti and 1,568 for
              Ae. albopictus as reported.
  a chance    the calibrated probability of presence from their ensemble of six
              (Ae. aegypti) or eight (Ae. albopictus) published range models

The two files are fetched once into validation/cache/container_ranges/ and written,
with nothing changed but the column names, to mosquitomap/data/container_ranges.csv,
which the package reads (mosquitomap/ranges.py holds the rule that turns a record
and a chance into the weight the index uses).
"""
from __future__ import annotations

import csv
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOLDER = HERE / "cache" / "container_ranges"
TABLE = HERE.parent / "mosquitomap" / "data" / "container_ranges.csv"
SOURCE = "https://journals.plos.org/ploscompbiol/article/file?type=supplementary&id=10.1371/journal.pcbi.1007369."
# file, the two record columns (training and testing halves), the calibrated chance
SPECIES = {"yellow_fever": ("s006", "record_train_Fig1b", "record_test_Fig1b", "pred_calib_Fig5a"),
           "tiger": ("s007", "record_train_Fig1d", "record_test_Fig1d", "pred_calib_Fig6a")}


def source(name: str) -> Path:
    path = FOLDER / f"pcbi.1007369.{name}.csv"
    if not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(SOURCE + name, headers={"User-Agent": "mosquitomap-validation"})
        with urllib.request.urlopen(request, timeout=300) as response:
            path.write_bytes(response.read())
        print(f"fetched {path.name}")
    return path


def record(row: dict, first: str, second: str) -> str:
    """1 reported, 0 looked for and not reported, blank no record. Each county is in at most one half."""
    seen = {row[first].strip(), row[second].strip()}
    return "1" if "1" in seen else "0" if "0" in seen else ""


def main() -> None:
    counties: dict = {}
    for species, (name, first, second, chance) in SPECIES.items():
        with open(source(name), newline="", encoding="utf8", errors="replace") as handle:
            for r in csv.DictReader(handle):
                entry = counties.setdefault(r["fips_counties"], {
                    "fips": r["fips_counties"].zfill(5),
                    "county": r["mpdatanames_counties"].replace("Conterminous US : ", "").replace(" : ", ", "),
                    "lat": f"{float(r['lat_counties']):.3f}", "lon": f"{float(r['lon_counties']):.3f}"})
                entry[f"{species}_record"] = record(r, first, second)
                entry[f"{species}_chance"] = f"{float(r[chance]):.3f}"
    columns = ["fips", "county", "lat", "lon", "yellow_fever_record", "yellow_fever_chance", "tiger_record", "tiger_chance"]
    rows = sorted(counties.values(), key=lambda e: e["fips"])
    with open(TABLE, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for species in SPECIES:
        reported = sum(1 for e in rows if e[f"{species}_record"] == "1")
        looked = sum(1 for e in rows if e[f"{species}_record"] == "0")
        print(f"{species}: reported in {reported} counties, looked for and not reported in {looked}, no record in {len(rows) - reported - looked}")
    print(f"wrote {TABLE.relative_to(HERE.parent)}: {len(rows)} counties")


if __name__ == "__main__":
    main()
