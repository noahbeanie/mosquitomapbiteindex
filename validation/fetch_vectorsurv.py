"""Record what California VectorSurv / CalSurv makes public, without using gated data.

    python validation/fetch_vectorsurv.py

The VectorSurv Gateway (trap-level export) needs an agency account. The public
maps site shows arbovirus detections and invasive-mosquito presence, not a
downloadable abundance series. The CalSurv open-data portal
(https://opendata.vectorsurv.org/) can release aggregated abundance (census
county division, two-week bins, 18-month lag) after a visitor registers and
verifies an email. That is an account of a sort, and this environment has no
mailbox to complete it. California data policy also requires permission before
surveillance data are used.

This script only probes public URLs and writes an availability record. It does
not register, log in, or download gated tables.

Riverside County, California trap records already used on the town scorecard
came from VecDyn, not from VectorSurv.
"""
from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_common import CACHE, get_bytes  # noqa: E402

FOLDER = CACHE / "vectorsurv"
URLS = {
    "gateway": "https://gateway.vectorsurv.org/",
    "maps": "https://maps.vectorsurv.org/",
    "open_data_portal": "https://opendata.vectorsurv.org/",
    "docs": "https://vectorsurv.org/starting/",
    "data_policy": "https://vectorsurv.org/assets/files/calsurv_data_policy.pdf",
    "california_gateway": "https://ca.vectorsurv.org/",
}


def probe(url: str) -> dict:
    try:
        body = get_bytes(url, timeout=40.0, retries=2)
        return {"url": url, "ok": True, "bytes": len(body),
                "snippet": body[:180].decode("utf-8", "replace")}
    except urllib.error.HTTPError as err:
        return {"url": url, "ok": False, "status": err.code, "error": str(err)}
    except Exception as err:
        return {"url": url, "ok": False, "error": str(err)}


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    probes = {name: probe(url) for name, url in URLS.items()}
    report = {
        "source": "California VectorSurv / CalSurv",
        "availability": "needs account",
        "agency_account_for_trap_export": True,
        "open_data_portal": (
            "https://opendata.vectorsurv.org/ requires visitor registration and "
            "email verification; data are aggregated and lagged 18 months."
        ),
        "public_maps": "maps.vectorsurv.org shows detections, not trap abundance downloads.",
        "automatic_fetch": False,
        "license": "CalSurv data policy: permission required before use; cite CalSurv and contributing agencies.",
        "already_on_scorecard": "Riverside County via VecDyn, not VectorSurv.",
        "probes": probes,
    }
    (FOLDER / "availability.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
