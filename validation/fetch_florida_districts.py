"""Download trap records published by three Florida mosquito control districts.

    python validation/fetch_florida_districts.py

Orange County (Orlando) 2012-2017, Manatee County (Bradenton) 2012-2016 and
Anastasia (St Augustine) 2004-2015 with its BG-Sentinel traps 2014-2017: one row per
trap-night and species, CO2-baited CDC light traps where people live. Published by
the districts with VectorBase on Zenodo under CC BY 4.0, one record per year. Files
go to validation/cache/florida_districts/ (git-ignored).
"""
from __future__ import annotations

import time
import urllib.parse
import urllib.request
from pathlib import Path

FOLDER = Path(__file__).resolve().parent / "cache" / "florida_districts"
ORANGE = "Orange_County_Mosquito_Control_Florida_USA"
MANATEE = "Manatee_County_Mosquito_Control_District_Florida_USA"
ANASTASIA = "Anastasia_Mosquito_Control_District_Florida_USA"
# Zenodo record -> file. Each record holds one district-year.
FILES = {
    1220209: f"VectorBase-2012-{ORANGE}.csv", 1220211: f"VectorBase-2013-{ORANGE}.csv",
    1220213: f"VectorBase-2014-{ORANGE}.csv", 1220218: f"VectorBase-2015-{ORANGE}.csv",
    1220220: f"VectorBase-2016-{ORANGE}.csv", 1220222: f"VectorBase-2017-{ORANGE}.csv",
    1217702: f"VectorBase-2012-{MANATEE}.csv", 1217704: f"VectorBase-2013-{MANATEE}.csv",
    1217706: f"VectorBase-2014-{MANATEE}.csv", 1217709: f"VectorBase-2015-{MANATEE}.csv",
    1217711: f"VectorBase-2016-{MANATEE}.csv",
    1288583: f"VectorBase-2013-{ANASTASIA}.csv", 1288585: f"VectorBase-2014-{ANASTASIA}.csv",
    1288589: f"VectorBase-2015-{ANASTASIA}.csv",
    1288599: f"VectorBase-2014_BG-{ANASTASIA}.csv", 1288602: f"VectorBase-2015_BG-{ANASTASIA}.csv",
    1288606: f"VectorBase-2016_BG-{ANASTASIA}.csv", 1288608: f"VectorBase-2017_BG-{ANASTASIA}.csv",
}


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    for record, name in FILES.items():
        path = FOLDER / name
        if path.exists():
            continue
        url = f"https://zenodo.org/api/records/{record}/files/{urllib.parse.quote(name)}/content"
        request = urllib.request.Request(url, headers={"User-Agent": "mosquitomap-validation"})
        for attempt in range(6):   # transfers are sometimes cut short
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    data = response.read()
                path.write_bytes(data)
                print(f"saved {name}", flush=True)
                break
            except Exception as err:
                print(f"retrying {name}: {err}", flush=True)
                time.sleep(3.0 * (attempt + 1))
        time.sleep(1.0)


if __name__ == "__main__":
    main()
