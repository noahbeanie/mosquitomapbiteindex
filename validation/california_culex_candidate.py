"""Score the pre-specified California-only Culex candidate.

    python validation/california_culex_candidate.py

The design and acceptance criteria are in
validation/results/california_culex_candidate_2026-12.md and are not changed here.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from dry_summer_culex import NIGHT_HOURS, level_error_night, per_trap_night, region_of  # noqa: E402
from dry_summer_culex_test import (  # noqa: E402
    build_rows,
    identical,
    own_calendar,
    score_rows,
    training_calendar,
)
from heldout_traps import month_bounds  # noqa: E402
from model_signal import packaged_catch  # noqa: E402
from neon_common import load_bouts, load_sites, load_weather as load_neon_weather, spearman  # noqa: E402
from stdlib_stats import mean, median  # noqa: E402

RESULTS = HERE / "results" / "california_culex_candidate_test.json"
REPORT = HERE / "results" / "california_culex_candidate_2026-12.md"
FORWARD_TRAIN_END = 2018
HISTORY_YEARS = 5
SMOOTH_DAYS = 15

# Coarse California polygon, lon/lat. Used only for the scope mask.
CALIFORNIA = (
    (-124.40, 42.00), (-120.00, 42.00), (-120.00, 39.00), (-114.63, 35.00),
    (-114.13, 34.26), (-114.43, 32.72), (-117.13, 32.53), (-118.40, 33.30),
    (-120.60, 34.45), (-122.40, 36.30), (-123.00, 37.00), (-124.40, 40.00),
)


def in_california(lat: float, lon: float) -> bool:
    inside = False
    n = len(CALIFORNIA)
    for i in range(n):
        x1, y1 = CALIFORNIA[i]
        x2, y2 = CALIFORNIA[(i + 1) % n]
        if (y1 > lat) != (y2 > lat):
            cross = (x2 - x1) * (lat - y1) / (y2 - y1 + 1e-15) + x1
            if lon < cross:
                inside = not inside
    return inside


def border_weight(lat: float, lon: float) -> float:
    if not in_california(lat, lon):
        return 0.0
    # Distance in degrees to the nearest polygon edge, used only for the inland blend.
    best = 9.0
    n = len(CALIFORNIA)
    for i in range(n):
        x1, y1 = CALIFORNIA[i]
        x2, y2 = CALIFORNIA[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        span = dx * dx + dy * dy
        t = 0.0 if span == 0 else max(0.0, min(1.0, ((lon - x1) * dx + (lat - y1) * dy) / span))
        px, py = x1 + t * dx, y1 + t * dy
        best = min(best, math.hypot(lon - px, lat - py))
    if best >= 0.25:
        return 1.0
    return max(0.0, best / 0.25)


def excluded(lat: float, lon: float, elevation_m: Optional[float]) -> bool:
    if elevation_m is not None and elevation_m >= 1500.0:
        return True
    if lat >= 39.0 and lon <= -123.0:
        return True
    return False


def smooth_daily(month_shape: Dict[int, float]) -> List[float]:
    """Turn a monthly shape into a daily curve with no month-boundary jump."""
    # Month centers, then circular linear interpolation across the year.
    centers = []
    for month, value in month_shape.items():
        start, end = month_bounds(2021, month)
        mid = start.toordinal() + (end.toordinal() - start.toordinal()) // 2
        centers.append((mid - date(2021, 1, 1).toordinal() + 1, value))
    centers.sort()
    daily = []
    for doy in range(1, 367):
        # wrap
        prev = centers[-1]
        nxt = centers[0]
        prev_doy, prev_val = prev[0] - 366, prev[1]
        next_doy, next_val = centers[0][0] + 366, centers[0][1]
        for i, (c_doy, c_val) in enumerate(centers):
            if c_doy <= doy:
                prev_doy, prev_val = c_doy, c_val
                if i + 1 < len(centers):
                    next_doy, next_val = centers[i + 1]
                else:
                    next_doy, next_val = centers[0][0] + 366, centers[0][1]
        span = next_doy - prev_doy
        frac = 0.0 if span == 0 else (doy - prev_doy) / span
        daily.append(prev_val + frac * (next_val - prev_val))
    scale = sum(daily) / len(daily)
    return [v / scale for v in daily]


def month_shape(train: Sequence[Dict[str, object]]) -> Dict[int, float]:
    by_county: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    for row in train:
        if row["trap_type"] != "CO2":
            continue
        by_county[str(row["county"])][int(row["month"])].append(float(row["per_trap_night"]))
    curves = []
    for months in by_county.values():
        means = {m: mean(v) for m, v in months.items()}
        if len(means) < 4:
            continue
        scale = mean(list(means.values()))
        if scale > 0:
            curves.append({m: v / scale for m, v in means.items()})
    out = {}
    for month in range(1, 13):
        vals = [c[month] for c in curves if month in c]
        if vals:
            out[month] = mean(vals)
    scale = mean(list(out.values())) if out else 1.0
    return {m: v / scale for m, v in out.items()}


def fit_anomaly_slope(train: Sequence[Dict[str, object]], curve: Sequence[float]) -> float:
    """One slope: log observation residual after the seasonal curve, against the v1.0.1 anomaly."""
    xs, ys = [], []
    for row in train:
        if row["trap_type"] != "CO2":
            continue
        shape = month_mean_curve(curve, int(row["year"]), int(row["month"]))
        if shape <= 0:
            continue
        xs.append(float(row["v101_anom"]))
        ys.append(math.log(float(row["per_trap_night"]) + 0.01) - math.log(shape))
    if len(xs) < 8:
        return 0.0
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return max(-1.5, min(1.5, num / den))


def month_mean_curve(curve: Sequence[float], year: int, month: int) -> float:
    start, end = month_bounds(year, month)
    vals = []
    day = start
    while day <= end:
        vals.append(curve[day.timetuple().tm_yday - 1])
        day += timedelta(days=1)
    return mean(vals)


def fit_level(train: Sequence[Dict[str, object]], curve: Sequence[float], slope: float, trap: str) -> float:
    ratios = []
    for row in train:
        if row["trap_type"] != trap:
            continue
        shape = month_mean_curve(curve, int(row["year"]), int(row["month"]))
        raw = shape * math.exp(slope * float(row["v101_anom"]))
        if raw > 0:
            ratios.append((float(row["per_trap_night"]) + 0.01) / raw)
    return median(ratios) if ratios else 1.0


def predict_month(row: Dict[str, object], curve: Sequence[float], slope: float, level: float) -> float:
    shape = month_mean_curve(curve, int(row["year"]), int(row["month"]))
    return level * shape * math.exp(slope * float(row["v101_anom"]))


def apply_fold(train: Sequence[Dict[str, object]], test: Sequence[Dict[str, object]], trap: str,
               calendar_fn) -> List[Dict[str, object]]:
    shape = month_shape(train)
    if not shape:
        return []
    curve = smooth_daily(shape)
    slope = fit_anomaly_slope(train, curve)
    level = fit_level(train, curve, slope, trap if trap != "KERN" else "CO2")
    held = []
    for row in test:
        item = dict(row)
        item["candidate"] = predict_month(row, curve, slope, level)
        item["calendar"] = calendar_fn(train, row)
        held.append(item)
    return identical(held)


def leave_region_out(rows: Sequence[Dict[str, object]], trap: str) -> List[Dict[str, object]]:
    held = []
    for region in sorted({str(r["region"]) for r in rows if r["region"]}):
        train = [r for r in rows if r["region"] != region]
        test = [r for r in rows if r["region"] == region and r["trap_type"] == trap]
        held.extend(apply_fold(train, test, trap, training_calendar))
    return identical(held)


def forward(rows: Sequence[Dict[str, object]], trap: str) -> List[Dict[str, object]]:
    train = [r for r in rows if int(r["year"]) <= FORWARD_TRAIN_END]
    test = [r for r in rows if FORWARD_TRAIN_END < int(r["year"]) <= 2025 and r["trap_type"] == trap]
    held = apply_fold(train, test, trap, lambda history, row: own_calendar(train, row))
    # Same county-level information as the forward calendar: scale to the training-year mean.
    train_obs, train_pred = defaultdict(list), defaultdict(list)
    shape = month_shape(train)
    curve = smooth_daily(shape)
    slope = fit_anomaly_slope(train, curve)
    level = fit_level(train, curve, slope, trap if trap != "KERN" else "CO2")
    for row in train:
        if row["trap_type"] != trap:
            continue
        train_obs[str(row["county"])].append(float(row["per_trap_night"]))
        train_pred[str(row["county"])].append(predict_month(row, curve, slope, level))
    scale = {c: mean(train_obs[c]) / mean(train_pred[c]) for c in train_pred if mean(train_pred[c]) > 0}
    scaled = []
    for row in held:
        item = dict(row)
        factor = scale.get(str(row["county"]))
        if factor is not None:
            item["candidate"] = float(row["candidate"]) * factor
        scaled.append(item)
    return identical(scaled)


def block(rows: Sequence[Dict[str, object]], comparable: bool) -> Dict[str, Dict[str, float]]:
    return {
        "candidate": score_rows(rows, "candidate", comparable, True),
        "v101": score_rows(rows, "v101", comparable, True),
        "calendar": score_rows(rows, "calendar", False, False),
    }


def fmt(value: object) -> str:
    if not isinstance(value, float) or value != value:
        return "—"
    return f"{value:.3f}"


def neon_checks() -> Dict[str, object]:
    """Independent California NEON check. TEAK is excluded a priori by elevation."""
    sites = {s.key: s for s in load_sites()}
    bouts = load_bouts()
    out = {}
    for key in ("SJER", "SOAP", "TEAK"):
        site = sites[key]
        days = load_neon_weather(key)
        if not days:
            out[key] = {"skipped": "no weather"}
            continue
        elev = None
        path = HERE / "cache" / f"neon_daily_{key}.json"
        if path.exists():
            elev = json.loads(path.read_text()).get("elevation")
        weight = 0.0 if excluded(site.lat, site.lon, elev) else border_weight(site.lat, site.lon)
        catch = packaged_catch(days, site.lat, site.lon)
        if catch is None:
            out[key] = {"skipped": "model could not score"}
            continue
        index = {d.day: i for i, d in enumerate(days)}
        obs, base = [], []
        for bout in bouts.get(key, []):
            if bout.period != "night" or bout.n_traps < 3:
                continue
            i = index.get(bout.day)
            if i is None or catch["culex"][i] is None:
                continue
            obs.append(bout.catch["bite_culex"] / max(bout.trap_hours, 1.0))
            base.append(catch["culex"][i])
        out[key] = {
            "elevation_m": elev,
            "weight": weight,
            "n": float(len(obs)),
            "v101_timing": spearman(obs, base) if len(obs) >= 8 else float("nan"),
            "note": "excluded a priori" if weight == 0 else "independent check; candidate timing scored separately if the fit is applied",
        }
    return out


def fit_all(rows: Sequence[Dict[str, object]]):
    train = [r for r in rows if r["trap_type"] == "CO2"]
    shape = month_shape(train)
    curve = smooth_daily(shape)
    slope = fit_anomaly_slope(train, curve)
    level = fit_level(train, curve, slope, "CO2")
    return curve, slope, level


def score_neon_candidate(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    curve, slope, level = fit_all(rows)
    sites = {s.key: s for s in load_sites()}
    bouts = load_bouts()
    out = {}
    for key in ("SJER", "SOAP", "TEAK"):
        site = sites[key]
        days = load_neon_weather(key)
        path = HERE / "cache" / f"neon_daily_{key}.json"
        elev = json.loads(path.read_text()).get("elevation") if path.exists() else None
        weight = 0.0 if excluded(site.lat, site.lon, elev) else border_weight(site.lat, site.lon)
        catch = packaged_catch(days, site.lat, site.lon) if days else None
        if not days or catch is None:
            out[key] = {"skipped": "no score"}
            continue
        index = {d.day: i for i, d in enumerate(days)}
        # Seasonal expectation from the previous 5 years of this site's own v1.0.1 series.
        by_doy: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        for day, i in index.items():
            if catch["culex"][i] is not None:
                by_doy[day.timetuple().tm_yday].append((day.year, per_trap_night(catch["culex"][i])))
        obs, base, cand = [], [], []
        for bout in bouts.get(key, []):
            if bout.period != "night" or bout.n_traps < 3:
                continue
            i = index.get(bout.day)
            if i is None or catch["culex"][i] is None:
                continue
            v101 = per_trap_night(catch["culex"][i])
            prior = [v for year, v in by_doy[bout.day.timetuple().tm_yday]
                     if bout.day.year - HISTORY_YEARS <= year < bout.day.year]
            if len(prior) >= 2 and mean(prior) > 0:
                anom = math.log(v101 + 0.01) - math.log(mean(prior) + 0.01)
            else:
                anom = 0.0
            doy = bout.day.timetuple().tm_yday
            raw = level * curve[doy - 1] * math.exp(slope * anom)
            obs.append(bout.catch["bite_culex"])
            base.append(v101)
            cand.append((1.0 - weight) * v101 + weight * raw)
        out[key] = {
            "elevation_m": elev, "weight": weight, "n": float(len(obs)),
            "candidate_timing": spearman(obs, cand) if len(obs) >= 8 else float("nan"),
            "v101_timing": spearman(obs, base) if len(obs) >= 8 else float("nan"),
        }
    return out


def city_impact(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Summer Culex catch change at four population centers. Index points follow if Culex dominates."""
    curve, slope, level = fit_all(rows)
    cities = {
        "Fresno": "Fresno",
        "Sacramento": "Sacramento",
        "Los Angeles": "Los Angeles",
        "Bakersfield": "Kern",
    }
    points = {}
    with (HERE / "data" / "ca_county_population_points.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            points[row["county"]] = row
    out = {}
    for label, county in cities.items():
        summer = [r for r in rows if r["county"] == county and r["trap_type"] == "CO2" and int(r["month"]) in (6, 7, 8)]
        if not summer:
            continue
        v101 = mean([float(r["v101"]) for r in summer])
        cand = mean([predict_month(r, curve, slope, level) for r in summer])
        # Each Bite Index point is a doubling of bite pressure. If Culex dominated the
        # summer evening, the index would move by log2(candidate / v1.0.1).
        ratio = (cand + 0.01) / (v101 + 0.01)
        out[label] = {
            "summer_v101_per_trap_night": v101,
            "summer_candidate_per_trap_night": cand,
            "culex_ratio": ratio,
            "index_points_if_culex_dominates": math.log2(ratio),
        }
    return out


def riverside_check(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    from mosquitomap import openmeteo
    path = HERE / "cache" / "vecdyn" / "weather_Riverside_County.json"
    if not path.exists():
        return {"skipped": "no weather"}
    days = openmeteo.parse_daily(json.loads(path.read_text()))
    catch = packaged_catch(days, 33.90, -117.48)
    if catch is None:
        return {"skipped": "model could not score"}
    curve, slope, level = fit_all(rows)
    index = {d.day: i for i, d in enumerate(days)}
    by_doy: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for day, i in index.items():
        if catch["culex"][i] is not None:
            by_doy[day.timetuple().tm_yday].append((day.year, per_trap_night(catch["culex"][i])))
    obs, base, cand = [], [], []
    with (HERE / "data" / "town_nightly.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if not row["network"].startswith("Riverside"):
                continue
            night = date.fromisoformat(row["night"])
            i = index.get(night)
            if i is None or catch["culex"][i] is None:
                continue
            v101 = per_trap_night(catch["culex"][i])
            prior = [v for year, v in by_doy[night.timetuple().tm_yday]
                     if night.year - HISTORY_YEARS <= year < night.year]
            anom = 0.0 if len(prior) < 2 else math.log(v101 + 0.01) - math.log(mean(prior) + 0.01)
            raw = level * curve[night.timetuple().tm_yday - 1] * math.exp(slope * anom)
            obs.append(float(row["culex"]))
            base.append(v101)
            cand.append(raw)
    return {
        "n": float(len(obs)),
        "candidate_timing": spearman(obs, cand) if len(obs) >= 8 else float("nan"),
        "v101_timing": spearman(obs, base) if len(obs) >= 8 else float("nan"),
        "note": "VecDyn Riverside overlaps VectorSurv Riverside and was not used for fitting.",
    }


def main() -> None:
    rows, climate = build_rows()
    # Anomaly in build_rows uses the full record. Rebuild it from the previous 5 years only.
    recompute_anomaly(rows)
    report = {"design": "smooth statewide curve times v1.0.1 anomaly, CO2 level", "trap_types": {}}
    for trap in ("CO2", "GRAV", "NJLT", "BGS", "KERN"):
        report["trap_types"][trap] = {
            "leave_one_region_out": block(leave_region_out(rows, trap), trap == "CO2"),
            "forward": block(forward(rows, trap), trap == "CO2"),
        }
    report["neon"] = score_neon_candidate(rows)
    report["riverside_vecdyn"] = riverside_check(rows)
    report["city_impact"] = city_impact(rows)
    report["climate"] = climate
    RESULTS.write_text(json.dumps(report, indent=1, default=str) + "\n")
    append_results(report)
    print(f"wrote {RESULTS.relative_to(HERE.parent)}")


def recompute_anomaly(rows: List[Dict[str, object]]) -> None:
    """Replace the full-record anomaly with a previous-5-year seasonal expectation."""
    by_place: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_place[(str(row["county"]), str(row["trap_type"]))].append(row)
    for items in by_place.values():
        for row in items:
            year = int(row["year"])
            prior = [r for r in items if year - HISTORY_YEARS <= int(r["year"]) < year
                     and int(r["period"]) == int(row["period"])]
            if len(prior) < 2:
                row["v101_anom"] = 0.0
                continue
            expected = mean([math.log(float(r["v101"]) + 0.01) for r in prior])
            row["v101_anom"] = math.log(float(row["v101"]) + 0.01) - expected


def append_results(report: Dict[str, object]) -> None:
    lines = ["", "## Scores", "",
             "| Check | Model | Timing median | Beyond calendar | Signed level | Absolute level |",
             "| --- | --- | --- | --- | --- | --- |"]
    co2 = report["trap_types"]["CO2"]
    for label, key in (("Leave-one-region-out CO2", "leave_one_region_out"),
                       ("Forward holdout CO2", "forward")):
        for model in ("candidate", "v101", "calendar"):
            s = co2[key][model]
            lines.append(
                f"| {label} | {model} | {fmt(s['timing_median'])} | {fmt(s['beyond_calendar'])} | "
                f"{fmt(s['level_signed_median'])} | {fmt(s['level_abs_median'])} |"
            )
    lines += ["", "## Independent checks", ""]
    for site, scored in report["neon"].items():
        lines.append(
            f"- NEON {site}: weight {fmt(scored.get('weight'))}, candidate timing {fmt(scored.get('candidate_timing'))}, "
            f"v1.0.1 timing {fmt(scored.get('v101_timing'))}, n {fmt(scored.get('n'))}."
        )
    riv = report["riverside_vecdyn"]
    lines.append(
        f"- Riverside VecDyn: candidate timing {fmt(riv.get('candidate_timing'))}, "
        f"v1.0.1 timing {fmt(riv.get('v101_timing'))}, n {fmt(riv.get('n'))}. Not used for fitting."
    )
    lines += ["", "## Summer city impact", "",
              "Culex catch ratio and the Bite Index move if Culex dominated the summer evening. Each index point is a doubling.",
              ""]
    for city, scored in report["city_impact"].items():
        lines.append(
            f"- {city}: candidate/v1.0.1 Culex ratio {fmt(scored['culex_ratio'])}, "
            f"about {fmt(scored['index_points_if_culex_dominates'])} index points if Culex dominates."
        )
    text = REPORT.read_text()
    if "## Scores" in text:
        text = text.split("## Scores")[0].rstrip() + "\n"
    REPORT.write_text(text + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
