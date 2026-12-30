"""Calibrate the 0-10 Bite Index against reported bite levels from check-ins.

This script does not read the private MosquitoMap.US site. It takes a CSV of
already-joined rows:

    timestamp,lat,lon,reported_bite_level,predicted_index

``reported_bite_level`` is a numeric level (for example 0-3 from the 1-tap
check-in, or any ordinal scale the exporter uses). ``predicted_index`` is the
packaged 0-10 index at that time and place.

A fit is refused unless at least MIN_N = 250 rows are present. Below that the
script prints the count and exits without writing a calibration.

Two maps are reported:

  binned     mean reported level in each 1-point index bin
  isotonic   increasing isotonic regression of reported level on the index
             (pool-adjacent-violators), so a higher index never maps to a
             lower expected report

    python validation/checkin_calibration.py --csv path/to/checkins.csv
    python validation/checkin_calibration.py --csv path/to/checkins.csv --json out.json

Do not treat a synthetic CSV as real check-in evidence. Real results require
real reports.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

MIN_N = 250
INDEX_BINS = [(float(i), float(i + 1)) for i in range(10)] + [(10.0, 10.0001)]


def parse_float(value: object) -> Optional[float]:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def load_rows(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"timestamp", "lat", "lon", "reported_bite_level", "predicted_index"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            missing = required - set(reader.fieldnames or [])
            raise SystemExit(f"CSV is missing columns: {sorted(missing)}")
        for raw in reader:
            lat = parse_float(raw.get("lat"))
            lon = parse_float(raw.get("lon"))
            level = parse_float(raw.get("reported_bite_level"))
            index = parse_float(raw.get("predicted_index"))
            stamp = (raw.get("timestamp") or "").strip()
            if None in (lat, lon, level, index) or not stamp:
                continue
            rows.append({
                "timestamp": stamp, "lat": lat, "lon": lon,
                "reported_bite_level": level, "predicted_index": index,
            })
    return rows


def binned_calibration(rows: Sequence[Dict[str, object]]) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    for lo, hi in INDEX_BINS:
        bucket = [float(r["reported_bite_level"]) for r in rows
                  if lo <= float(r["predicted_index"]) < hi]
        if not bucket:
            continue
        mean = sum(bucket) / len(bucket)
        out.append({
            "index_lo": lo, "index_hi": min(hi, 10.0), "n": float(len(bucket)),
            "mean_reported": mean,
        })
    return out


def isotonic_increasing(x: Sequence[float], y: Sequence[float]) -> List[Tuple[float, float]]:
    """Isotonic regression of y on x, increasing, pool-adjacent-violators.

    Returns (x, fitted_y) pairs in the original order's sorted-x sequence,
    collapsed to unique x values by averaging y first.
    """
    if len(x) != len(y) or not x:
        return []
    grouped: Dict[float, List[float]] = {}
    for xi, yi in zip(x, y):
        grouped.setdefault(float(xi), []).append(float(yi))
    xs = sorted(grouped)
    means = [sum(grouped[v]) / len(grouped[v]) for v in xs]
    weights = [float(len(grouped[v])) for v in xs]
    # blocks of (mean, weight, start, end) over the unique-x arrays
    blocks: List[List[float]] = []
    for i, (m, w) in enumerate(zip(means, weights)):
        blocks.append([m, w, float(i), float(i)])
        while len(blocks) >= 2 and blocks[-2][0] > blocks[-1][0]:
            m2, w2, s2, e2 = blocks.pop()
            m1, w1, s1, e1 = blocks.pop()
            w = w1 + w2
            blocks.append([(m1 * w1 + m2 * w2) / w, w, s1, e2])
    fitted = [0.0] * len(xs)
    for m, _w, start, end in blocks:
        for i in range(int(start), int(end) + 1):
            fitted[i] = m
    return list(zip(xs, fitted))


def apply_isotonic(curve: Sequence[Tuple[float, float]], index: float) -> float:
    if not curve:
        return float("nan")
    if index <= curve[0][0]:
        return curve[0][1]
    if index >= curve[-1][0]:
        return curve[-1][1]
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x0 <= index <= x1:
            if x1 == x0:
                return y1
            t = (index - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return curve[-1][1]


def mae_raw(rows: Sequence[Dict[str, object]]) -> float:
    if not rows:
        return float("nan")
    return sum(abs(float(r["reported_bite_level"]) - float(r["predicted_index"]))
               for r in rows) / len(rows)


def mae_calibrated(rows: Sequence[Dict[str, object]],
                   curve: Sequence[Tuple[float, float]]) -> float:
    if not rows or not curve:
        return float("nan")
    return sum(abs(float(r["reported_bite_level"]) - apply_isotonic(curve, float(r["predicted_index"])))
               for r in rows) / len(rows)


def calibrate(rows: Sequence[Dict[str, object]], min_n: int = MIN_N) -> Dict[str, object]:
    n = len(rows)
    report: Dict[str, object] = {
        "n": n,
        "min_n": min_n,
        "ready": n >= min_n,
        "note": ("Synthetic or real: this file only fits a map. It does not collect check-ins."),
    }
    if n < min_n:
        report["status"] = f"{n}/{min_n} rows: below the minimum-N guard; no calibration fitted."
        return report
    x = [float(r["predicted_index"]) for r in rows]
    y = [float(r["reported_bite_level"]) for r in rows]
    curve = isotonic_increasing(x, y)
    bins = binned_calibration(rows)
    report.update({
        "status": f"{n} rows: calibration fitted.",
        "mae_raw_index_vs_level": mae_raw(rows),
        "mae_isotonic": mae_calibrated(rows, curve),
        "binned": bins,
        "isotonic": [{"predicted_index": a, "fitted_reported_level": b} for a, b in curve],
    })
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate the 0-10 index to reported bite levels.")
    parser.add_argument("--csv", required=True, help="CSV with timestamp,lat,lon,reported_bite_level,predicted_index")
    parser.add_argument("--min-n", type=int, default=MIN_N)
    parser.add_argument("--json", dest="json_out", default=None)
    args = parser.parse_args()
    rows = load_rows(Path(args.csv))
    report = calibrate(rows, min_n=args.min_n)
    print(f"Loaded {report['n']} usable rows from {args.csv}")
    print(report["status"])
    if report.get("ready"):
        print(f"MAE raw index vs reported level: {report['mae_raw_index_vs_level']:.3f}")
        print(f"MAE after isotonic map:          {report['mae_isotonic']:.3f}")
        print("Binned mean reported level:")
        for row in report["binned"]:  # type: ignore[union-attr]
            print(f"  [{row['index_lo']:.0f},{row['index_hi']:.0f})  n={int(row['n']):4d}  "
                  f"mean={row['mean_reported']:.3f}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=1) + "\n")
        print(f"Wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
