"""Probe and cache what MMCD (Twin Cities) publishes without scraping prohibited maps.

    python validation/fetch_mmcd.py

Metropolitan Mosquito Control District runs a Monday-night CO2 trap network
(~120-140 traps, weekly, May-September) and identifies many collections to
species or species group. What is public:

  - Annual Technical Advisory Board reports (PDF) with yearly district-mean
    CO2 catches by group (summer Aedes, Cq. perturbans, spring Aedes, Cx. tarsalis)
    and, in appendices, species totals for a few New Jersey traps and 15
    long-term CO2 traps in the report year.
  - Weekly HTML updates and PDF maps of that week's Culex counts.
  - metrics.mmcd.org dashboards.

The district map pages state that multiple downloads, screen scraping, or other
computer extraction are prohibited. This fetcher therefore downloads only the
published annual-report PDFs and records dashboard/map URLs. It does not query
the live trap dashboard or harvest weekly map PDFs.

A yearly district mean is not a trap-night series, so it is not scored as a
zero-shot town network.

Cache: validation/cache/mmcd/
"""
from __future__ import annotations

import json
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_common import CACHE, download  # noqa: E402

FOLDER = CACHE / "mmcd"
# Known public annual-report URLs. Missing years are recorded, not guessed.
REPORTS = {
    2019: "https://www.mmcd.org/docs/publications/TAB-Final-2019.pdf",
    2020: "https://www.mmcd.org/docs/publications/TAB-Final-2020.pdf",
    2021: "https://www.mmcd.org/docs/publications/TAB-Final-2021.pdf",
    2023: "https://www.mmcd.org/docs/publications/TAB-Final-2023.pdf",
}
PROBES = {
    "metrics_dashboard": "https://metrics.mmcd.org/",
    "district_maps": "https://mmcd.org/district-maps/",
    "co2_weekly_updates": "https://mmcd.org/tag/co2-traps/",
}


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    saved = []
    failed = []
    for year, url in REPORTS.items():
        dest = FOLDER / f"TAB-Final-{year}.pdf"
        try:
            download(url, dest, pause_s=1.0, timeout=180.0)
            saved.append({"year": year, "url": url, "bytes": dest.stat().st_size})
            print(f"cached {dest.name} ({dest.stat().st_size} bytes)", flush=True)
        except Exception as err:
            failed.append({"year": year, "url": url, "error": str(err)})
            print(f"failed {year}: {err}", flush=True)
    report = {
        "source": "Metropolitan Mosquito Control District, Twin Cities",
        "availability": "partial",
        "automatic_trap_night_fetch": False,
        "reason": (
            "Trap maps prohibit bulk extraction. Dashboards are interactive. "
            "Annual PDFs give yearly district means and some species tables, "
            "not a reusable nightly trap series."
        ),
        "license": "Public agency reports; map pages prohibit scraping. Do not redistribute extracted dashboard data.",
        "years_in_reports": "CO2 network described as running for decades; machine-readable nightly files are not posted.",
        "species_detail": "Annual reports: species groups in CO2 traps; species totals for NJ traps and 15 long-term CO2 traps.",
        "reports_cached": saved,
        "reports_failed": failed,
        "probes": PROBES,
    }
    (FOLDER / "availability.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
