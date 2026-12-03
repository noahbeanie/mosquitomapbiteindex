"""The index against mosquitoes actually landing on people.

Everything else in validation/ compares the model with mosquitoes in a trap. The
index is meant to say how badly people get bitten. Two published studies counted
mosquitoes on a person, and both are small enough to check by hand.

A. When. Wright and Knight (1966) counted Aedes vexans biting a person in each
   quarter hour of the evening at Ames, Iowa, through the summer of 1965. The share
   of biting in each period is compared with the share the packaged flood curve
   gives, averaged over the same season. Nothing is fitted.

B. How many per mosquito in a trap. Vaidyanathan and Edman (1997) put one collector
   and a CO2 trap side by side for 38 nights in Massachusetts. The collector worked
   from sunset to two hours after; the trap ran all night. For each kind of mosquito
   the landings per trapped female are compared with what the model implies: its
   weight for that guild, times the share of the guild's night that falls in those
   two hours. Aedes are the yardstick, so only the ratios between kinds are tested.
   The two measured ratios are what the bite weights of those two species were set
   from, so this part checks the arithmetic, not the model.

C. When people say they were bitten. Bites reported outdoors through a phone app in
   Catalonia, by time of day, beside the container curve. A consistency check.

D. Evenings near Chicago. Uelmen et al. (2023) caught mosquitoes landing on people at
   55 suburban sites and give the minute, from sunset, at which each kind's landings
   peaked. The curves' busiest ten minutes of the same collecting window are set
   beside them: summer flood mosquitoes, Culex, and Anopheles (the marsh curve).

    python validation/human_biting_test.py
"""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mosquitomap import activity, astro, learned  # noqa: E402
from mosquitomap.guilds import CULEX, FLOODWATER, MARSH, DielPattern  # noqa: E402

from taxonomy import bite_weight  # noqa: E402

AMES = (42.03, -93.62, date(1965, 5, 12), date(1965, 9, 1))
MASSACHUSETTS = (41.9, -70.9, date(1994, 6, 1), date(1994, 9, 30))
KINDS = {"Aedes": FLOODWATER, "Coquillettidia perturbans": MARSH, "Culex salinarius": CULEX}
CHICAGO = (42.05, -87.95)     # the Northwest Mosquito Abatement District, Cook County
CHICAGO_KINDS = {"Aedes vexans": FLOODWATER, "Culex": CULEX, "Anopheles": MARSH}


def load() -> Dict[str, Dict[str, Dict[str, float]]]:
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    with open(HERE / "data" / "human_biting.csv", newline="") as handle:
        for r in csv.DictReader(line for line in handle if not line.startswith("#")):
            out.setdefault(r["source"], {}).setdefault(r["series"], {})[r["key"]] = float(r["value"])
    return out


def nights(first: date, last: date) -> List[date]:
    return [first + timedelta(days=k) for k in range((last - first).days + 1)]


def sunset_and_sunrise(day: date, lat: float, lon: float):
    noon = datetime(day.year, day.month, day.day, 18, tzinfo=timezone.utc).timestamp()   # midday in North America
    k = astro.solar_day_index(noon, lon)
    return astro.sun_events(k, lat, lon)[1], astro.sun_events(k + 1, lat, lon)[0]


def mean_curve(guild, start: float, end: float, lat: float, lon: float, step: float = 300.0) -> float:
    pattern = activity.northern_diel_pattern(guild, lat)
    times = np.arange(start + step / 2.0, end, step)
    return float(np.mean([activity.diel_at(pattern, t, lat, lon) for t in times]))


def when(data: Dict, report: Dict) -> None:
    lat, lon, first, last = AMES
    biting = np.array([data["wright1966"]["biting"][str(p)] for p in range(1, 13)])
    model = np.zeros(12)
    for day in nights(first, last):
        sunset, _ = sunset_and_sunrise(day, lat, lon)
        for p in range(12):   # period 4 begins at sunset
            start = sunset + (p - 3) * 900.0
            model[p] += mean_curve(FLOODWATER, start, start + 900.0, lat, lon, step=150.0)
    observed, model = biting / biting.sum(), model / model.sum()
    flat = np.full(12, 1.0 / 12.0)
    s = {"mosquitoes": int(biting.sum()), "pearson_r": float(np.corrcoef(observed, model)[0, 1]),
         "overlap": float(np.minimum(observed, model).sum()), "overlap_if_flat": float(np.minimum(observed, flat).sum()),
         "share_15_to_60_min_after_sunset": {"bitten": float(observed[4:7].sum()), "curve": float(model[4:7].sum())},
         "late_over_peak": {"bitten": float(observed[9:].mean() / observed.max()), "curve": float(model[9:].mean() / model.max())},
         "observed_share": [round(float(v), 3) for v in observed], "curve_share": [round(float(v), 3) for v in model]}
    report["when"] = s
    print("A. Aedes vexans biting a person, by quarter hour of the evening, Ames, Iowa, 1965\n")
    print("   minutes from sunset   " + "".join(f"{(p - 3) * 15:>6}" for p in range(12)))
    print("   share of bites        " + "".join(f"{v:>6.2f}" for v in observed))
    print("   share from the curve  " + "".join(f"{v:>6.2f}" for v in model))
    print(f"\n   r {s['pearson_r']:+.2f}; overlap {s['overlap']:.2f} (a flat evening: {s['overlap_if_flat']:.2f}); "
          f"share 15 to 60 minutes after sunset: bitten {observed[4:7].sum():.2f}, curve {model[4:7].sum():.2f}; "
          f"last 45 minutes over the peak: bitten {s['late_over_peak']['bitten']:.2f}, curve {s['late_over_peak']['curve']:.2f}")


def how_many(data: Dict, report: Dict) -> None:
    lat, lon, first, last = MASSACHUSETTS
    human, trap = data["vaidyanathan1997"]["human"], data["vaidyanathan1997"]["co2_trap"]
    implied: Dict[str, float] = {}
    for kind, guild in KINDS.items():
        values = []
        for day in nights(first, last):
            sunset, sunrise = sunset_and_sunrise(day, lat, lon)
            early = mean_curve(guild, sunset, sunset + 7200.0, lat, lon) * 7200.0
            night = mean_curve(guild, sunset, sunrise, lat, lon) * (sunrise - sunset)
            values.append(early / night)
        # landings on a person in the two hours per female in the all-night trap, up to a constant:
        # the species' bite weight times the share of its guild's night that falls in those hours
        implied[kind] = bite_weight(kind) * float(np.mean(values)) / learned.CATCH_REFERENCE[guild.key]
    report["how_many"] = {}
    print("\nB. Landings on a person per female in the CO2 trap, relative to Aedes, Massachusetts, 1994-95\n")
    print(f"   {'':<28}{'on the person':>14}{'in the trap':>13}{'measured':>10}{'model':>8}{'model is off by':>18}")
    errors = []
    for kind, guild in KINDS.items():
        measured = (human[kind] / trap[kind]) / (human["Aedes"] / trap["Aedes"])
        model = implied[kind] / implied["Aedes"]
        off = float(np.log2(model / measured))
        report["how_many"][kind] = {"guild": guild.key, "human": human[kind], "trap": trap[kind],
                                    "measured_relative_to_aedes": measured, "model_relative_to_aedes": model,
                                    "doublings_off": off, "bite_weight": bite_weight(kind),
                                    "bite_weight_that_would_match": bite_weight(kind) * measured / model}
        if kind != "Aedes":
            errors.append(abs(off))
        tail = "" if kind == "Aedes" else f"{off:>+11.1f} doublings"
        print(f"   {kind:<28}{human[kind]:>14.0f}{trap[kind]:>13.0f}{measured:>10.2f}{model:>8.2f}{tail}")
    report["scorecard"] = {
        "Aedes vexans biting by quarter hour at 42 N (r)": [report["when"]["pearson_r"], True],
        "landings per trapped female, marsh against Aedes: error in doublings": [
            abs(report["how_many"]["Coquillettidia perturbans"]["doublings_off"]), False],
        "landings per trapped female, Culex against Aedes: error in doublings": [
            abs(report["how_many"]["Culex salinarius"]["doublings_off"]), False],
    }


def reported_outdoors(report: Dict) -> None:
    """When people in Catalonia say they were bitten outdoors, beside the two container curves.

    Mosquito Alert bite reports, 2022-2024 (Zenodo record 18847376, CC BY-NC-SA: kept
    in cache/, not in the repository). The tiger mosquito is the main biter there. The
    app records only morning, midday, afternoon or night, and people are outdoors
    more at some hours than others, so this is a consistency check, not a score.
    The clock hours given to each word are our guess. tiger_mosquito_test.py scores
    the same reports with each hour's temperature taken into account.
    """
    path = HERE / "cache" / "mosquito_alert" / "bites.csv"
    if not path.exists():
        return
    from mosquitomap.guilds import CONTAINER, TIGER_DIEL
    words = {"Morning": range(6, 12), "Midday": range(12, 15), "Afternoon": range(15, 21),
             "Night": list(range(21, 24)) + list(range(0, 6))}
    bites = {w: 0.0 for w in words}
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as handle:
        for r in csv.DictReader(handle, delimiter=";"):
            if r["b_location"] == "Outdoors" and r["date"][3:5] in ("06", "07", "08", "09") and r["b_time"] in bites:
                bites[r["b_time"]] += float(r["b_count"] or 1.0)
    curves = {"yellow fever curve": CONTAINER.diel, "tiger curve": TIGER_DIEL}
    shares = {label: {w: 0.0 for w in words} for label in curves}
    local = timezone(timedelta(hours=2))   # Central European Summer Time
    for day in nights(date(2023, 6, 1), date(2023, 9, 30)):
        for word, hours in words.items():
            for hour in hours:
                start = datetime(day.year, day.month, day.day, hour, tzinfo=local).timestamp()
                for label, pattern in curves.items():
                    shares[label][word] += activity.diel_factor(pattern, start, 41.39, 2.17)
    total_b = sum(bites.values())
    report["reported_outdoors"] = {w: {"bites": bites[w] / total_b,
                                       **{label.replace(" ", "_"): shares[label][w] / sum(shares[label].values()) for label in curves}}
                                   for w in words}
    print(f"\nC. {int(total_b)} bites reported outdoors in Catalonia, June to September, by time of day\n")
    print(f"   {'':<24}" + "".join(f"{w:>11}" for w in words))
    print(f"   {'share of bites':<24}" + "".join(f"{bites[w] / total_b:>11.2f}" for w in words))
    for label in curves:
        print(f"   {label:<24}" + "".join(f"{shares[label][w] / sum(shares[label].values()):>11.2f}" for w in words))


def chicago_evenings(data: Dict, report: Dict) -> None:
    """Where in the evening each curve puts its landings, beside where they fell on people near Chicago.

    Uelmen et al. (2023) give no table by time, only the minute at which each kind's
    landings peaked, so this is a coarse check: the curve's busiest ten minutes of the
    collecting window (18:00 to 21:30, early July to late September) against that
    minute. Their window closed at 21:30, one to two and a half hours after sunset, so
    a peak later than that could not have been seen. Nothing is fitted.
    """
    lat, lon = CHICAGO
    peaks = data["uelmen2023"]["peak_minutes_from_sunset"]
    edges = np.arange(-150.0, 170.0, 10.0)
    block: Dict = {}
    print(f"\nD. {int(sum(data['uelmen2023']['landings'].values()))} mosquitoes landing on people near Chicago, 2018-2019: "
          "minutes from sunset at which landings peaked\n")
    print(f"   {'':<16}{'curve':<14}{'landed':>8}{'curve':>8}{'curve is':>10}")
    for kind, guild in CHICAGO_KINDS.items():
        level, seen = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
        for year in (2018, 2019):
            for day in nights(date(year, 7, 8), date(year, 9, 22)):          # weeks 28 to 38
                sunset, _ = sunset_and_sunrise(day, lat, lon)
                start = datetime(day.year, day.month, day.day, 23, tzinfo=timezone.utc).timestamp()   # 18:00 in Chicago
                for ts in np.arange(start + 150.0, start + 3.5 * 3600.0, 300.0):
                    k = int((ts - sunset) / 60.0 - edges[0]) // 10
                    if 0 <= k < len(level):
                        level[k] += activity.diel_at(activity.northern_diel_pattern(guild, lat), float(ts), lat, lon)
                        seen[k] += 1
        mean = np.where(seen > 0, level / np.maximum(seen, 1), 0.0)
        curve = float(edges[int(mean.argmax())] + 5.0)
        block[kind] = {"landed": peaks[kind], "curve": curve, "curve_early_by": peaks[kind] - curve}
        off = peaks[kind] - curve
        print(f"   {kind:<16}{guild.key:<14}{peaks[kind]:>+8.0f}{curve:>+8.0f}{abs(off):>7.0f} min {'early' if off > 0 else 'late'}")
    # Would moving the Culex peak to where it fell near Chicago help anywhere else? The
    # hourly Culex catches there are: the two southern cities the curve was fitted to
    # (fit_diel.py) and the light trap at Toledo (northern_diel_test.py).
    import fit_diel
    import northern_diel_test
    dusk = CULEX.diel.dusk
    late = replace(CULEX, diel=DielPattern(CULEX.diel.day, CULEX.diel.night, (dusk[0], peaks["Culex"] / 60.0, dusk[2]),
                                           CULEX.diel.dawn))
    moved: Dict[str, List[float]] = {}
    counts = fit_diel.load_counts()
    for site in fit_diel.SITES:
        if (HERE / "cache" / fit_diel.SITES[site][2]).exists():
            geometry = fit_diel.SiteGeometry(site, "equal")
            moved[site] = [fit_diel.score(geometry.predicted_share("culex", fit_diel.theta_of(g.diel)), counts[(site, "culex")])["overlap"]
                           for g in (CULEX, late)]
    with open(HERE / "data" / "mitchell1982_hourly.csv", newline="") as handle:
        rows = [r for r in csv.DictReader(line for line in handle if not line.startswith("#")) if r["series"] == "tower"]
    hours = [int(r["hour_start"]) for r in rows]
    rate = np.array([float(r["Culex pipiens"]) / float(r["nights"]) for r in rows])
    moved["toledo"] = [float(np.minimum(rate / rate.sum(), northern_diel_test.curve_shares(g, "tower", hours)).sum())
                       for g in (CULEX, late)]
    block["culex_peak_moved_to_chicago"] = moved
    print(f"\n   the Culex curve with its peak moved to {peaks['Culex']:+.0f} minutes, overlap with hourly trap catches, as packaged -> moved:")
    print("   " + ";  ".join(f"{place} {a:.2f} -> {b:.2f}" for place, (a, b) in moved.items()))
    report["chicago_evenings"] = block
    report["scorecard"]["Chicago landings: flood mosquitoes' evening peak, minutes the curve is off"] = [
        abs(block["Aedes vexans"]["curve_early_by"]), False]
    report["scorecard"]["Chicago landings: Culex evening peak, minutes the curve is off"] = [
        abs(block["Culex"]["curve_early_by"]), False]


def main() -> None:
    data = load()
    report: Dict = {}
    when(data, report)
    how_many(data, report)
    reported_outdoors(report)
    chicago_evenings(data, report)
    out = HERE / "results" / "human_biting_test.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
