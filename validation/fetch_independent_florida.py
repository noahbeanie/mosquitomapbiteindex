"""Fetch Florida trap series that are public and not already a town-scorecard network.

    python validation/fetch_independent_florida.py

Already used, so not re-fetched as a new cohort:
  Lee, Manatee, Orange (VecDyn / Zenodo; on the 14-network town scorecard)
  Anastasia / St Augustine BG-Sentinel (container Aedes test)

New public series cached here:
  Florida Keys Mosquito Control District, Marathon area, 2018-2021
  Murray 2022, Research Ideas and Outcomes 8:e96714, CC0
  CDC light traps and BG traps, species counts, overnight collections

Also probed, not scored unless a usable public table appears:
  Lee County MCD public GIS / records request
  Polk County FieldSeeker TrapResults (totals, no species; layer may be empty)

Cache: validation/cache/independent_florida/
"""
from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_common import CACHE, download, get_bytes  # noqa: E402

FOLDER = CACHE / "independent_florida"
KEYS_CSV = "https://arpha.pensoft.net/getfile.php?filename=oo_779871.csv"
KEYS_DOI = "https://doi.org/10.3897/rio.8.e96714"
POLK = ("https://gis.polkfl.gov/hosting/rest/services/FieldSeekerMosquito/"
        "FieldSeekerSurveillance/FeatureServer/0/query?where=1%3D1&returnCountOnly=true&f=json")
LEE_ITEM = "https://www.arcgis.com/sharing/rest/content/items/6e877730519546a8a892173129b5bbf0?f=json"


def probe(url: str) -> dict:
    try:
        body = get_bytes(url, timeout=40.0, retries=2)
        return {"url": url, "ok": True, "bytes": len(body),
                "snippet": body[:240].decode("utf-8", "replace")}
    except urllib.error.HTTPError as err:
        return {"url": url, "ok": False, "status": err.code}
    except Exception as err:
        return {"url": url, "ok": False, "error": str(err)}


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    keys = FOLDER / "marathon_area_trap_data_2018_2021.csv"
    download(KEYS_CSV, keys, pause_s=0.8, timeout=180.0)
    print(f"cached {keys.name} ({keys.stat().st_size} bytes)", flush=True)
    report = {
        "keys_marathon": {
            "availability": "available",
            "automatic_fetch": True,
            "license": "CC0",
            "years": "2018-2021",
            "format": "CSV, one row per trap collection, species M/F/Total",
            "citation": "Murray HL (2022) RIO 8:e96714",
            "doi": KEYS_DOI,
            "file": str(keys.relative_to(CACHE.parent)),
            "bytes": keys.stat().st_size,
        },
        "already_used_not_new": {
            "Lee County, Florida": "On the 14-network town scorecard (VecDyn).",
            "Manatee County, Florida": "On the town scorecard and Florida districts test (Zenodo CC BY 4.0).",
            "Orange County, Florida": "On the town scorecard and Florida districts test (Zenodo CC BY 4.0).",
            "Anastasia / St Augustine": "Container Aedes BG-Sentinel test (Zenodo CC BY 4.0).",
        },
        "lee_county_live_gis": probe(LEE_ITEM),
        "polk_trapresults": probe(POLK),
        "lee_note": (
            "Lee County MCD publishes maps and takes public-records requests. "
            "A 2023 ArcGIS adult-trap item exists; the town scorecard already "
            "holds Lee County 2008-2018 from VecDyn, so it is not a new cohort."
        ),
    }
    (FOLDER / "availability.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
