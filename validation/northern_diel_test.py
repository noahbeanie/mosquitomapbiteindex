"""Do the time-of-day curves hold in the north? Hourly catches at 41.6 N.

The curves were fitted to hourly catches in Miami-Dade and Brownsville, both near
26 N. Mitchell (1982) changed the collecting tube of a CO2-baited light trap every
hour from 18:00 to 07:00 near Toledo, Ohio, through the summer of 1980. That gives
hourly catches for two snowmelt-type Aedes, three summer flood Aedes and Culex
pipiens: the first hourly data from a northern site, and the only hourly data at
all for snowmelt-type species.

For each species the share of the night's catch in each clock hour is compared with
the share the packaged curve gives, averaged over every night of the sampling
period (the paper does not list the nights). Nothing is fitted. Only the curve is
used: there is no hourly weather for 1980 here, so temperature and wind are left out.

    python validation/northern_diel_test.py
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import activity  # noqa: E402
from mosquitomap.guilds import CULEX, FLOODWATER, SNOWMELT  # noqa: E402

EST = timezone(timedelta(hours=-5))
PLACES = {"woodland": (41.55, -83.85, date(1980, 5, 19), date(1980, 9, 21)),
          "tower": (41.66, -83.58, date(1980, 6, 26), date(1980, 9, 16))}
SPECIES = {"Aedes canadensis": SNOWMELT, "Aedes stimulans": SNOWMELT, "Aedes sticticus": FLOODWATER,
           "Aedes vexans": FLOODWATER, "Aedes trivittatus": FLOODWATER, "Culex pipiens": CULEX}


def curve_shares(guild, series: str, hours: List[int]) -> np.ndarray:
    lat, lon, first, last = PLACES[series]
    pattern = activity.northern_diel_pattern(guild, lat)
    total = np.zeros(len(hours))
    day = first
    while day <= last:
        for i, hour in enumerate(hours):
            start = datetime(day.year, day.month, day.day, hour, tzinfo=EST)
            if hour < 12:   # the small hours belong to the night that began the evening before
                start += timedelta(days=1)
            total[i] += activity.diel_factor(pattern, start.timestamp(), lat, lon)
        day += timedelta(days=1)
    return total / total.sum()


def main() -> None:
    with open(HERE / "data" / "mitchell1982_hourly.csv", newline="") as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
    report: Dict = {"species": {}, "scorecard": {}}
    print(f"{'':<20}{'guild curve':>12}{'mosquitoes':>12}{'r':>7}{'overlap':>9}{'overlap, flat night':>21}"
          f"{'busiest hour: caught':>22}{'curve':>7}")
    for species, guild in SPECIES.items():
        series = "tower" if species == "Culex pipiens" else "woodland"
        used = [r for r in rows if r["series"] == series]
        hours = [int(r["hour_start"]) for r in used]
        rate = np.array([float(r[species]) / float(r["nights"]) for r in used])
        observed = rate / rate.sum()
        model = curve_shares(guild, series, hours)
        flat = np.full(len(hours), 1.0 / len(hours))
        s = {"guild": guild.key, "n": int(sum(float(r[species]) for r in used)),
             "pearson_r": float(np.corrcoef(observed, model)[0, 1]),
             "overlap": float(np.minimum(observed, model).sum()),
             "overlap_if_flat": float(np.minimum(observed, flat).sum()),
             "observed_peak_hour": hours[int(np.argmax(observed))], "curve_peak_hour": hours[int(np.argmax(model))],
             "observed_share": [round(float(v), 3) for v in observed],
             "curve_share": [round(float(v), 3) for v in model], "hours": hours}
        report["species"][species] = s
        print(f"{species:<20}{guild.key:>12}{s['n']:>12}{s['pearson_r']:>+7.2f}{s['overlap']:>9.2f}"
              f"{s['overlap_if_flat']:>21.2f}{s['observed_peak_hour']:>19}:00{s['curve_peak_hour']:>4}:00")
    for guild in ("snowmelt", "floodwater", "culex"):
        scores = [(s["pearson_r"], s["n"]) for s in report["species"].values() if s["guild"] == guild]
        weighted = float(sum(r * n for r, n in scores) / sum(n for _, n in scores))
        report["scorecard"][f"{guild} / hourly shape at 41.6 N (catch-weighted r)"] = [weighted, True]
    out = HERE / "results" / "northern_diel_test.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
