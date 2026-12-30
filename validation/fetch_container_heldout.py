"""Download held-out US container-Aedes trap series into validation/cache/.

    python validation/fetch_container_heldout.py

Does not commit the downloads. Weather is fetched separately by the scoring script,
one Open-Meteo archive request per place.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_common import download  # noqa: E402

FOLDER = HERE / "cache" / "container_heldout"

SOURCES = {
    "norfolk_traps.csv": "https://data.norfolk.gov/resource/wafq-k26c.csv?$limit=50000",
    "chicago_albopictus.csv": "https://data.cityofchicago.org/resource/gtpa-7bvk.csv?$limit=5000",
    "marathon_traps.csv": "https://arpha.pensoft.net/getfile.php?filename=oo_779871.csv",
    "brownsville_2017.csv": "https://pasteur.epa.gov/uploads/10.23719/1503723/BrownsvilleData_SciHub.csv",
    "keywest.xlsx": "https://ars.els-cdn.com/content/image/1-s2.0-S2352340922001196-mmc1.xlsx",
    "baltimore_adult.xlsx": None,  # filled after the figshare zip is unpacked
}

BALTIMORE_ZIP = "https://ndownloader.figshare.com/articles/7418027/versions/2"
CDC_2020 = "https://raw.githubusercontent.com/cdcepi/Aedes-forecast-project-2019-2020/main/Data-2020/"
CDC_RANGE_FILES = (
    "aedes_collections_wisconsin.csv",
    "aedes_collections_connecticut.csv",
    "aedes_collections_iowa.csv",
    "aedes_collections_new_york.csv",
    "aedes_collections_arizona.csv",
)


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if url is None:
            continue
        path = download(url, FOLDER / name, pause_s=0.6, timeout=180.0)
        print(f"cached {path.name} ({path.stat().st_size} bytes)", flush=True)
    zip_path = download(BALTIMORE_ZIP, FOLDER / "baltimore_figshare.zip", pause_s=0.6, timeout=180.0)
    import zipfile
    with zipfile.ZipFile(zip_path) as archive:
        archive.extract("MASTERadult.xlsx", FOLDER)
    adult = FOLDER / "MASTERadult.xlsx"
    target = FOLDER / "baltimore_adult.xlsx"
    if adult.exists():
        target.write_bytes(adult.read_bytes())
    print(f"cached {target.name} ({target.stat().st_size} bytes)", flush=True)
    for name in CDC_RANGE_FILES:
        path = download(CDC_2020 + name, FOLDER / ("cdc2020_" + name), pause_s=0.4, timeout=60.0)
        print(f"cached {path.name} ({path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
