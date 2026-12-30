"""Download CDC ArboNET West Nile virus public tables used by the Culex test.

    python validation/fetch_arbonet.py

CDC publishes finalized ArboNET summaries on the West Nile historic-data pages.
The maps are JavaScript dashboards; the tables behind them are public CSVs:

  county-year human cases, neuroinvasive cases, blood-donor detections, and a
  non-human activity flag (mosquito / bird / veterinary / sentinel), 1999-2025
  state-year reported cases and neuroinvasive cases
  county cumulative neuroinvasive incidence with a population field

Non-human surveillance is a presence flag in these files, not a count of
mosquito pools, dead birds, or veterinary cases. Those counts are not in the
public CSVs.

County centroids come from the Census 2024 gazetteer. Files go to
validation/cache/arbonet/ (git-ignored). CDC content is public domain; cite
ArboNET / CDC when using the numbers.

https://www.cdc.gov/west-nile-virus/data-maps/historic-data.html
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path
from typing import Dict, List
from urllib.parse import quote

import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_common import CACHE, download  # noqa: E402

FOLDER = CACHE / "arbonet"
CDC = "https://www.cdc.gov/wcms/vizdata/live/ncezid_dvbd/WNV/"
FILES = {
    "county_yearly": "wnv_hist_hum_nonhum_yearly.csv",
    "county_cumulative": "wnv_hist_hum_nonhum_cumulative.csv",
    "county_incidence": "wnv_hum_historic_County Inc.csv",
    "state_yearly": "wnv_hum_historic - Historic Sta.csv",
    "national_yearly": "wnv_hum_historic - Yearly Data.csv",
}
GAZETTEER = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_counties_national.zip"
STATE_POP = "https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/state/totals/NST-EST2024-ALLDATA.csv"


def cdc_url(name: str) -> str:
    return CDC + quote(name)


def fetch_all(force: bool = False) -> Dict[str, Path]:
    FOLDER.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Path] = {}
    for key, name in FILES.items():
        path = FOLDER / name.replace(" ", "_")
        download(cdc_url(name), path, pause_s=0.6, force=force)
        out[key] = path
        print(f"cached {path.name} ({path.stat().st_size} bytes)", flush=True)
    gaz_zip = FOLDER / "2024_Gaz_counties_national.zip"
    download(GAZETTEER, gaz_zip, pause_s=0.6, force=force)
    gaz_txt = FOLDER / "county_centroids.csv"
    if force or not gaz_txt.exists():
        write_centroids(gaz_zip, gaz_txt)
    out["centroids"] = gaz_txt
    pop = FOLDER / "state_population.csv"
    download(STATE_POP, pop, pause_s=0.6, force=force)
    out["state_population"] = pop
    meta = {
        "source": "CDC ArboNET public West Nile virus tables",
        "pages": [
            "https://www.cdc.gov/west-nile-virus/data-maps/historic-data.html",
            "https://www.cdc.gov/west-nile-virus/data-maps/current-year-data.html",
        ],
        "files": {k: str(v.relative_to(CACHE.parent)) for k, v in out.items()},
        "license": "US government work; public domain. Cite CDC ArboNET.",
        "nonhuman": "County files record a non-human activity flag, not counts.",
    }
    (FOLDER / "fetch_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return out


def write_centroids(zip_path: Path, dest: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".txt"))
        text = archive.read(name).decode("utf-8", "replace")
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    with dest.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fips", "name", "lat", "lon", "aland_m2"])
        for row in reader:
            fips = (row.get("GEOID") or row.get("GEOID ") or "").strip()
            lat = (row.get("INTPTLAT") or row.get("INTPTLAT ") or "").strip()
            lon = (row.get("INTPTLONG") or row.get("INTPTLONG ") or "").strip()
            if not fips or not lat or not lon:
                continue
            writer.writerow([fips.zfill(5), (row.get("NAME") or "").strip(),
                             lat, lon, (row.get("ALAND") or "").strip()])


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    fetch_all()


if __name__ == "__main__":
    main()
