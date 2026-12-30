"""Write multi-seed scorecards for a recipe.

    python validation/seed_scorecard.py --recipe baseline --seeds 0-19 --out validation/cache/seed_scorecards/baseline.json
    python validation/seed_scorecard.py --recipe paired --seeds 0-7 --out validation/cache/seed_scorecards/paired.json

Uses cached weather only. The scorecard is a representative subset: 5-fold NEON
domain CV for each guild (within-site, warm-season, between-site ranking, median
level error) plus unseen-town timing and level. The full packaged scorecard,
Chicago, and Florida are not rerun for every seed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import town_networks_test as tnt  # noqa: E402
import track1_joint_town_benchmark as joint  # noqa: E402
import train_abundance as ta  # noqa: E402
from mosquitomap import learned  # noqa: E402
from neon_common import NEON_DOMAIN, load_sites, spearman  # noqa: E402


def parse_seeds(text: str) -> list[int]:
    if "-" in text and "," not in text:
        start, end = text.split("-", 1)
        return list(range(int(start), int(end) + 1))
    return [int(part) for part in text.split(",") if part]


def members_for(guild: str) -> list:
    return learned.river_members(guild) if guild == "floodwater" else learned.GUILD_MEMBERS[guild]


def score_variant(neon, towns, town_names, mults, all_town, doms, lats, use_towns: bool) -> dict:
    town_timing, town_level = [], []
    scores = {}
    for guild in ta.TARGETS:
        members = members_for(guild)
        qual = [tn for tn in town_names if towns[tn][guild].mean() * tnt.NIGHT_HOURS >= tnt.MIN_CATCH]
        if not use_towns:
            te = pd.concat([towns[tn].assign(_tn=tn) for tn in qual], ignore_index=True)
            pred, _ = joint.fit_predict_hurdle(neon, te, guild, members, guild)
            te = te.copy()
            te["_pred"] = pred
            for tn in qual:
                sub = te[te["_tn"] == tn]
                p = sub["_pred"].to_numpy() * mults[tn][guild]
                obs = sub[guild].to_numpy()
                town_timing.append(spearman(obs, p))
                town_level.append(abs(float(np.log2((p.mean() + ta.FLOOR) / (obs.mean() + ta.FLOOR)))))
        else:
            fold_map = {tn: i % 5 for i, tn in enumerate(town_names)}
            for fold in range(5):
                te_names = [tn for tn in qual if fold_map[tn] == fold]
                if not te_names:
                    continue
                tr_towns = [towns[tn] for tn in town_names if fold_map[tn] != fold]
                tr = pd.concat([neon] + tr_towns, ignore_index=True)
                te = pd.concat([towns[tn].assign(_tn=tn) for tn in te_names], ignore_index=True)
                pred, _ = joint.fit_predict_hurdle(tr, te, guild, members, guild)
                te = te.copy()
                te["_pred"] = pred
                for tn in te_names:
                    sub = te[te["_tn"] == tn]
                    p = sub["_pred"].to_numpy() * mults[tn][guild]
                    obs = sub[guild].to_numpy()
                    town_timing.append(spearman(obs, p))
                    town_level.append(abs(float(np.log2((p.mean() + ta.FLOOR) / (obs.mean() + ta.FLOOR)))))
        oof = np.zeros(len(neon))
        for tr_i, te_i in GroupKFold(n_splits=5).split(neon, groups=doms):
            tr_n = neon.iloc[tr_i]
            te_n = neon.iloc[te_i]
            tr_full = pd.concat([tr_n, all_town], ignore_index=True) if use_towns else tr_n
            pred_n, _ = joint.fit_predict_hurdle(tr_full, te_n, guild, members, guild)
            oof[te_i] = pred_n
        ev = ta.evaluate(neon, guild, np.log(oof + ta.FLOOR), lats)
        scores[f"neon/{guild}/within"] = float(ev["within_site"])
        scores[f"neon/{guild}/warm"] = float(ev["warm_season"])
        scores[f"neon/{guild}/rank"] = float(ev["between_sites"])
        scores[f"neon/{guild}/level"] = float(ev["level_error_doublings_median"])
    scores["towns/timing"] = float(np.median(town_timing))
    scores["towns/level"] = float(np.median(town_level))
    return scores


def higher_map(scores: dict) -> dict:
    return {name: not name.endswith("/level") and name != "towns/level" for name in scores}


def load_frames():
    neon = ta.build_table()
    neon["is_town"] = 0.0
    towns, mults = joint.build_town_frames_with_habitat()
    town_names = sorted(towns)
    all_town = pd.concat([towns[t] for t in town_names], ignore_index=True)
    doms = neon["site"].map(NEON_DOMAIN).to_numpy()
    lats = {s.key: s.lat for s in load_sites()}
    return neon, towns, town_names, mults, all_town, doms, lats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", choices=("baseline", "joint", "paired"), required=True)
    parser.add_argument("--seeds", default="0-3")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    frames = load_frames()
    print(f"loaded frames in {time.time() - t0:.1f}s", flush=True)

    baseline_seeds = {}
    joint_seeds = {}
    higher = None
    for seed in seeds:
        ta.HURDLE_SETTINGS["random_state"] = seed
        if args.recipe in ("baseline", "paired"):
            t1 = time.time()
            scores = score_variant(*frames, use_towns=False)
            baseline_seeds[str(seed)] = scores
            higher = higher_map(scores)
            print(f"baseline seed {seed} {time.time() - t1:.1f}s timing={scores['towns/timing']:.3f}", flush=True)
        if args.recipe in ("joint", "paired"):
            t1 = time.time()
            scores = score_variant(*frames, use_towns=True)
            joint_seeds[str(seed)] = scores
            higher = higher_map(scores)
            print(f"joint seed {seed} {time.time() - t1:.1f}s timing={scores['towns/timing']:.3f}", flush=True)

    blob = {
        "subset": "NEON domain CV guild scores plus unseen-town timing and level",
        "higher_is_better": higher,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if args.recipe == "baseline":
        blob.update({"recipe": "baseline", "seeds": baseline_seeds})
    elif args.recipe == "joint":
        blob.update({"recipe": "joint", "seeds": joint_seeds})
    else:
        blob.update({"recipe": "paired", "baseline": {"seeds": baseline_seeds}, "joint": {"seeds": joint_seeds}})
    out_path.write_text(json.dumps(blob, indent=1) + "\n")
    print(f"wrote {out_path} in {blob['elapsed_s']}s")


if __name__ == "__main__":
    main()
