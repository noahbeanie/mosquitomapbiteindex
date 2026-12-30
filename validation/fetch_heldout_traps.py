"""Download the three held-out trap sources used by heldout_traps_test.py.

    python validation/fetch_heldout_traps.py

Caches under validation/cache/heldout_traps/, which is git-ignored. Does not
download the national CDC challenge file, whose license is not the California
CC BY 4.0 release.

Sources:
  VectorSurv California abundance, CC BY 4.0
    https://github.com/vectorsurv/ca-wnv-forecasting-challenge
  Kern County weekly Culex, Dryad CC0, author GitHub copy
    https://doi.org/10.5061/dryad.b8gtht7qn
    https://github.com/sbsambado/wnv_drought_kern
  City of Norfolk mosquito trap counts
    https://data.norfolk.gov/d/wafq-k26c
"""
from __future__ import annotations

import csv
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_common import CACHE, download  # noqa: E402

FOLDER = CACHE / "heldout_traps"
VS_URL = ("https://raw.githubusercontent.com/vectorsurv/ca-wnv-forecasting-challenge/"
          "main/2026/abundance/2026-12-15/abundance.csv")
KERN_BASE = "https://raw.githubusercontent.com/sbsambado/wnv_drought_kern/main/data/"
KERN_FILES = (
    "abund_tar_full_clean.csv",
    "abund_quinq_full_clean.csv",
    "trapstation_info_clean.csv",
)
NORFOLK_URL = "https://data.norfolk.gov/resource/wafq-k26c.csv?$limit=50000"
GAZETTEER = ("https://www2.census.gov/geo/docs/maps-data/data/gazetteer/"
             "2024_Gazetteer/2024_Gaz_counties_national.zip")


def california_centroids(zip_path: Path, dest: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".txt"))
        text = archive.read(name).decode("utf-8", "replace")
    rows = []
    reader = csv.DictReader(text.splitlines(), delimiter="\t")
    for row in reader:
        clean = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
        if clean.get("USPS") != "CA" and not str(clean.get("GEOID", "")).startswith("06"):
            continue
        rows.append({
            "county": clean["NAME"].replace(" County", ""),
            "fips": clean["GEOID"],
            "lat": clean["INTPTLAT"],
            "lon": clean["INTPTLONG"],
        })
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["county", "fips", "lat", "lon"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    download(VS_URL, FOLDER / "vectorsurv_ca_abundance.csv")
    for name in KERN_FILES:
        download(KERN_BASE + name, FOLDER / name)
    download(NORFOLK_URL, FOLDER / "norfolk_traps.csv")
    gaz = download(GAZETTEER, FOLDER / "2024_Gaz_counties_national.zip")
    california_centroids(gaz, FOLDER / "ca_county_centroids.csv")
    meta = {
        "vectorsurv": {
            "url": VS_URL,
            "license": "CC BY 4.0",
            "attribution": "VectorSurv and partner mosquito and vector control agencies, California West Nile forecasting challenge abundance snapshot 2026-12-15.",
            "snapshot": "2026-12-15",
        },
        "kern": {
            "doi": "https://doi.org/10.5061/dryad.b8gtht7qn",
            "github": "https://github.com/sbsambado/wnv_drought_kern",
            "license": "CC0 1.0 on Dryad; GitHub copy used because the Dryad download required a login",
            "attribution": "Sambado, Sipin, Rennie, Larsen, Cunningham, Quandt, Sousa, and MacDonald, Kern County weekly Culex panel. Original records: Kern Mosquito and Vector Control District.",
        },
        "norfolk": {
            "url": "https://data.norfolk.gov/d/wafq-k26c",
            "license": "No dataset-specific license. City of Norfolk open data is described as reusable and redistributable: https://www.norfolk.gov/3885/Open-Data-Norfolk",
            "attribution": "City of Norfolk, Virginia, Mosquito Trap Counts.",
        },
    }
    (FOLDER / "attribution.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"cached held-out trap sources in {FOLDER.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
