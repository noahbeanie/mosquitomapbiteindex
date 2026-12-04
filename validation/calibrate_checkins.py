"""Analyze crowdsourced 1-tap human bite check-ins to calibrate MosquitoMap Bite Index weights.

Reads zero-PII JSONL reports collected by /api/checkin.php (default: ~/mosquitomap/checkins/reports.jsonl
or a path passed via --input) and reports raw + empirical-Bayes shrunk residual bias by habitat
setting, dominant guild, state, and time of day. Once >= 250 independent reports accumulate, outputs
suggested B10 and setting/guild weight adjustments.

    python validation/calibrate_checkins.py --input=path/to/reports.jsonl
    python validation/calibrate_checkins.py --input=path/to/reports.jsonl --json=out.json
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

# Expected 0-10 MosquitoMap Bite Index anchor for each 1-tap report level:
# 0 ("None") -> 0.5, 1 ("A few") -> 3.0, 2 ("Biting") -> 5.8, 3 ("Swarmed") -> 8.5
LEVEL_TO_INDEX = {0: 0.5, 1: 3.0, 2: 5.8, 3: 8.5}
EB_PRIOR_N = 15.0        # empirical-Bayes shrinkage toward 0 bias (equivalent to 15 prior reports)
RECOMMEND_MIN_N = 250    # minimum total reports before recommending parameter changes


def hour_bucket(rec: Dict) -> str:
    """Group report timestamp/hour into morning, daytime, evening, or night."""
    hr = rec.get("hour_local")
    if not isinstance(hr, int):
        hr = rec.get("local_hour")
    if not isinstance(hr, int):
        ts = rec.get("ts")
        if isinstance(ts, (int, float)):
            hr = datetime.utcfromtimestamp(ts).hour
        elif isinstance(ts, str) and ts:
            try:
                hr = datetime.fromisoformat(ts.replace("Z", "+00:00")).hour
            except ValueError:
                return "unknown"
        else:
            return "unknown"
    if 5 <= hr <= 8:
        return "morning (5-8)"
    if 9 <= hr <= 16:
        return "daytime (9-16)"
    if 17 <= hr <= 21:
        return "evening (17-21)"
    return "night (22-4)"


def load_reports(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    out: List[Dict] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if rec.get("level") in LEVEL_TO_INDEX and isinstance(rec.get("predicted"), (int, float)):
                rec["_hour_bucket"] = hour_bucket(rec)
                out.append(rec)
        except Exception:
            continue
    return out


def group_stats(rows: List[Dict], key: str, min_n: int = 5, prior_n: float = EB_PRIOR_N) -> Dict[str, Dict[str, float]]:
    """Compute raw bias, empirical-Bayes shrunk bias, standard error, and MAE per bucket."""
    groups: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        k = str(r.get(key) or "unknown")
        obs = LEVEL_TO_INDEX[r["level"]]
        groups[k].append(obs - float(r["predicted"]))
    out: Dict[str, Dict[str, float]] = {}
    for k, diffs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        n = len(diffs)
        if n < min_n:
            continue
        mean = sum(diffs) / n
        mae = sum(abs(x) for x in diffs) / n
        var = sum((x - mean) ** 2 for x in diffs) / max(1, n - 1)
        se = math.sqrt(var / n) if n > 1 else 0.0
        shrink = n / (n + prior_n)
        out[k] = {
            "n": n,
            "raw_bias": round(mean, 3),
            "eb_bias": round(mean * shrink, 3),
            "se": round(se, 3),
            "mae": round(mae, 3),
        }
    return out


def summarize(rows: List[Dict], key: str, label: Optional[str] = None, min_n: int = 5) -> Dict[str, Dict[str, float]]:
    stats = group_stats(rows, key, min_n=min_n)
    print(f"\nBias by {label or key} (observed_human - predicted_index; positive = model reads too low):")
    if not stats:
        print(f"  (need >= {min_n} reports per bucket; total reports = {len(rows)})")
        return stats
    for k, s in stats.items():
        print(
            f"  {k:<18s} n={int(s['n']):>4d}  raw={s['raw_bias']:+.2f}  "
            f"EB={s['eb_bias']:+.2f} (±{1.96 * s['se']:.2f})  MAE={s['mae']:.2f} pts"
        )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze MosquitoMap human bite check-in calibration logs.")
    parser.add_argument("--input", default=str(Path.home() / "mosquitomap" / "checkins" / "reports.jsonl"))
    parser.add_argument("--min-n", type=int, default=5)
    parser.add_argument("--json", dest="json_out", default=None, help="Optional JSON summary output path")
    args = parser.parse_args()
    rows = load_reports(Path(args.input))
    print(f"Loaded {len(rows)} valid check-ins from {args.input}")
    if not rows:
        return 0
    all_diffs = [LEVEL_TO_INDEX[r["level"]] - float(r["predicted"]) for r in rows]
    overall_bias = sum(all_diffs) / len(all_diffs)
    overall_mae = sum(abs(x) for x in all_diffs) / len(all_diffs)
    eb_overall = overall_bias * (len(all_diffs) / (len(all_diffs) + EB_PRIOR_N))
    print(
        f"Overall bias: {overall_bias:+.2f} pts (EB: {eb_overall:+.2f}) | "
        f"MAE: {overall_mae:.2f} pts"
    )
    summary = {
        "n": len(rows),
        "overall_bias": round(overall_bias, 3),
        "overall_eb_bias": round(eb_overall, 3),
        "overall_mae": round(overall_mae, 3),
        "ready_for_recalibration": len(rows) >= RECOMMEND_MIN_N,
        "by_setting": summarize(rows, "setting", "setting", min_n=args.min_n),
        "by_guild": summarize(rows, "guild", "guild", min_n=args.min_n),
        "by_state": summarize(rows, "state", "state", min_n=args.min_n),
        "by_time_of_day": summarize(rows, "_hour_bucket", "time of day", min_n=args.min_n),
    }
    if len(rows) < RECOMMEND_MIN_N:
        print(f"\nStatus: {len(rows)}/{RECOMMEND_MIN_N} reports — keep collecting before shifting model constants.")
    else:
        print(f"\nStatus: {len(rows)} reports (>= {RECOMMEND_MIN_N}) — EB bias shifts ready for scorecard-gated review.")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
