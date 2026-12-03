"""Can the model tell places with many mosquitoes from places with few?

Every other NEON test here asks whether the model's ups and downs match the catches
at one site. A map asks a different question: is the model higher where there are
more mosquitoes? This script compares, across sites, the mean night catch with the
mean of the model's prediction on the same nights.

    python validation/fetch_neon_weather.py
    python validation/neon_between_sites.py
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np

from neon_common import HERE, TRAP_GUILDS, load_bouts, load_sites, load_weather, spearman
from neon_transfer import MIN_BOUTS, night_rows, night_temperature

from mosquitomap import activity  # noqa: E402
from mosquitomap.abundance import simulate_all  # noqa: E402
from mosquitomap.guilds import GUILDS, SETTINGS  # noqa: E402


def main() -> None:
    by_key = {g.key: g for g in GUILDS}
    weights = SETTINGS["suburban"].weights
    bouts = load_bouts()
    rows: List[Dict] = []
    for site in load_sites():
        days = load_weather(site.key)
        if days is None:
            continue
        nights = night_rows(bouts[site.key], days)
        if len(nights) < MIN_BOUTS:
            continue
        sim = simulate_all(days, site.lat)
        row: Dict = {"site": site.key, "latitude": site.lat}
        for key in TRAP_GUILDS:
            row[f"{key}_catch"] = float(np.mean([b.catch[key] for _, b in nights]))
            row[f"{key}_model"] = float(np.mean([
                sim[key][i] * activity.thermal_factor(by_key[key], night_temperature(days, i))
                for i, _ in nights]))
        row["total_catch"] = sum(row[f"{k}_catch"] for k in TRAP_GUILDS)
        row["total_model"] = sum(weights[k] * row[f"{k}_model"] for k in TRAP_GUILDS)
        rows.append(row)

    report: Dict = {"sites": rows, "summary": {}}
    print(f"{len(rows)} sites: mean night catch (females per trap-hour) against mean model prediction")
    for key in list(TRAP_GUILDS) + ["total"]:
        catch = np.array([r[f"{key}_catch"] for r in rows])
        model = np.array([r[f"{key}_model"] for r in rows])
        entry = {"rank_correlation_across_sites": spearman(catch, model),
                 "catch_min": float(catch.min()), "catch_median": float(np.median(catch)),
                 "catch_max": float(catch.max())}
        report["summary"][key] = entry
        print(f"  {key:<11} rank correlation across sites {entry['rank_correlation_across_sites']:+.2f}; "
              f"site means run from {catch.min():.3f} to {catch.max():.1f} (median {np.median(catch):.2f})")
    ranked = sorted(rows, key=lambda r: -r["total_catch"])
    report["summary"]["most"] = [(r["site"], round(r["total_catch"], 1)) for r in ranked[:5]]
    report["summary"]["fewest"] = [(r["site"], round(r["total_catch"], 3)) for r in ranked[-5:]]
    latitude = spearman([r["total_catch"] for r in rows], [r["latitude"] for r in rows])
    report["summary"]["catch_vs_latitude"] = latitude
    print("  most: ", ", ".join(f"{s} {v}" for s, v in report["summary"]["most"]))
    print("  fewest:", ", ".join(f"{s} {v}" for s, v in report["summary"]["fewest"]))
    print(f"  rank correlation of mean catch with latitude: {latitude:+.2f}")
    out = HERE / "results" / "neon_between_sites.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
