"""Download VectAbundance and daily weather for each of its cells.

    python validation/fetch_vectabundance.py

VectAbundance v0.1.5 (Da Re et al. 2024, Scientific Data, doi 10.1038/s41597-024-03482-y;
Zenodo record 11486198, CC BY 4.0): weekly Aedes albopictus egg counts from ovitraps,
aggregated to 0.1-degree cells in Italy, Albania, Switzerland and France, 2010-2022.
The workbook also holds contributors' contact details, so it stays in
validation/cache/ (git-ignored) and only cell-level summaries are written elsewhere.

Weather: daily ERA5 from Open-Meteo for each cell centre, from the year before its
first observation. Fourteen years of daily weather for 149 cells is several times
the free daily allowance of that service, so cells are fetched longest record first
and a rerun carries on where the last one stopped. The test uses whatever is there.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import openmeteo  # noqa: E402

FOLDER = HERE / "cache" / "vectabundance"
WORKBOOK = FOLDER / "Vectabundace_v015.xlsx"
TABLE = FOLDER / "weekly.json"
SOURCE = "https://zenodo.org/records/11486198/files/Vectabundace_v015.xlsx?download=1"


def weather_path(cell: str) -> Path:
    return FOLDER / f"daily_{cell}.json"


def read_workbook() -> Dict[str, Dict]:
    """Cell id -> country, coordinates and [(week start date, eggs per ovitrap)]."""
    import openpyxl   # only needed here
    sheet = openpyxl.load_workbook(WORKBOOK, read_only=True).worksheets[0]
    rows = sheet.iter_rows(values_only=True)
    column = {name: i for i, name in enumerate(next(rows))}
    cells: Dict[str, Dict] = {}
    for r in rows:
        try:
            value = float(r[column["value"]])
        except (TypeError, ValueError):   # weeks without sampling are "NA"
            continue
        cell = cells.setdefault(str(r[column["ID"]]), {
            "country": r[column["Country"]], "latitude": float(r[column["latitude"]]),
            "longitude": float(r[column["longitude"]]), "weeks": []})
        cell["weeks"].append((str(r[column["date"]])[:10], value))
    return cells


def load_cells() -> Dict[str, Dict]:
    if not TABLE.exists():
        TABLE.write_text(json.dumps(read_workbook()))
    return json.loads(TABLE.read_text())


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    if not WORKBOOK.exists():
        request = urllib.request.Request(SOURCE, headers={"User-Agent": "mosquitomap-validation"})
        with urllib.request.urlopen(request, timeout=300) as response:
            WORKBOOK.write_bytes(response.read())
        print(f"saved {WORKBOOK.name}")
    cells = load_cells()
    order: List[Tuple[str, Dict]] = sorted(cells.items(), key=lambda kv: -len(kv[1]["weeks"]))
    for key, cell in order:
        path = weather_path(key)
        if path.exists():
            continue
        first = min(day for day, _ in cell["weeks"])
        last = max(day for day, _ in cell["weeks"])
        params = {"latitude": cell["latitude"], "longitude": cell["longitude"],
                  "daily": openmeteo.DAILY_VARS, "timezone": "auto",
                  "start_date": date(int(first[:4]) - 1, 1, 1).isoformat(),
                  "end_date": date(int(last[:4]), 12, 31).isoformat()}
        payload = None
        for _ in range(24):   # up to two hours on one cell: the allowance refills by the hour
            try:
                payload = openmeteo._get(openmeteo.ARCHIVE_URL, params, retries=4, timeout=45.0)
                break
            except Exception as err:
                print(f"waiting on {key}: {err}", flush=True)
                time.sleep(300.0)
        if payload is None:
            print("giving up for now; rerun later to continue")
            return
        path.write_text(json.dumps(payload))
        print(f"saved {path.name}", flush=True)
        time.sleep(2.0)


if __name__ == "__main__":
    main()
