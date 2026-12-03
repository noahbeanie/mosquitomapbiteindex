"""Controlled Phase 2 held-out model & calibration experiments on 46 NEON sites.

Evaluates candidate GBDT improvements via strict 5-fold site-grouped cross-validation
(sites held completely out of training), comparing both rank timing (Spearman) and
log/arithmetic level error against the current packaged baseline.

    .venv/bin/python validation/experiment_phase2.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from mosquitomap import learned  # noqa: E402
from neon_common import load_sites, spearman  # noqa: E402
from train_abundance import FLOOR, SETTINGS, TARGETS, build_table, evaluate, matrix  # noqa: E402


def eval_arith_level(table: pd.DataFrame, guild: str, log_pred: np.ndarray, smear: float = 1.0) -> Dict[str, float]:
    """Median/p90 arithmetic-mean level error in doublings (same metric as town_networks_test.py)."""
    pred_lin = np.maximum(0.0, smear * np.exp(log_pred) - FLOOR)
    errs = []
    for _, idx in table.groupby("site").indices.items():
        y = table[guild].to_numpy()[idx]
        p = pred_lin[idx]
        if y.mean() < 0.02:
            continue
        errs.append(float(np.log2((p.mean() + FLOOR) / (y.mean() + FLOOR))))
    arr = np.abs(errs)
    return {
        "arith_bias_median": float(np.median(errs)),
        "arith_err_median": float(np.median(arr)),
        "arith_err_p90": float(np.percentile(arr, 90)),
    }


def run_cv(
    table: pd.DataFrame,
    guild: str,
    river: bool = False,
    hp: Optional[Dict] = None,
    site_balance: bool = False,
    monotonic: bool = False,
    n_seeds: int = 1,
    poisson: bool = False,
) -> np.ndarray:
    members = learned.river_members(guild) if river else learned.GUILD_MEMBERS[guild]
    y_raw = table[guild].to_numpy()
    target = (y_raw + FLOOR) if poisson else np.log(y_raw + FLOOR)
    groups = table["site"].to_numpy()
    if site_balance:
        counts = table.groupby("site")["site"].transform("count").to_numpy()
        weights = np.minimum(1.0, 120.0 / counts)
    else:
        weights = None

    member_preds: List[np.ndarray] = []
    for names in members:
        x = matrix(table, guild, names)
        mono = None
        if monotonic:
            # Physically non-decreasing predictors in their active ranges
            inc = {"river_brood", "river_week", "model_floodwater", "model_culex", "model_pond"}
            mono = [1 if n in inc else 0 for n in names]
        oof = np.zeros(len(table))
        for train, test in GroupKFold(n_splits=5).split(x, groups=groups):
            fold_preds = []
            for s in range(n_seeds):
                cfg = dict(hp or SETTINGS, random_state=s)
                if poisson:
                    cfg["loss"] = "poisson"
                if mono is not None:
                    cfg["monotonic_cst"] = mono
                reg = HistGradientBoostingRegressor(**cfg)
                if weights is not None:
                    reg.fit(x[train], target[train], sample_weight=weights[train])
                else:
                    reg.fit(x[train], target[train])
                pred = reg.predict(x[test])
                fold_preds.append(np.log(np.maximum(1e-6, pred)) if poisson else pred)
            oof[test] = np.mean(fold_preds, axis=0)
        member_preds.append(oof)
    return np.mean(member_preds, axis=0)


def main() -> None:
    table = build_table()
    lats = {s.key: s.lat for s in load_sites()}
    print(f"Loaded {len(table)} site-nights across {table['site'].nunique()} NEON sites\n")

    reg_hp = dict(
        max_iter=350,
        learning_rate=0.03,
        max_leaf_nodes=12,
        min_samples_leaf=30,
        l2_regularization=3.0,
        max_features=0.8,
    )
    configs = [
        ("baseline", dict(hp=SETTINGS, site_balance=False, monotonic=False, n_seeds=1)),
        ("site_bal", dict(hp=SETTINGS, site_balance=True, monotonic=False, n_seeds=1)),
        ("reg_smooth", dict(hp=reg_hp, site_balance=False, monotonic=False, n_seeds=1)),
        ("reg+bal", dict(hp=reg_hp, site_balance=True, monotonic=False, n_seeds=1)),
        ("reg+bal+mono", dict(hp=reg_hp, site_balance=True, monotonic=True, n_seeds=1)),
        ("reg+bal+3seed", dict(hp=reg_hp, site_balance=True, monotonic=False, n_seeds=3)),
        ("reg+bal+mono+3s", dict(hp=reg_hp, site_balance=True, monotonic=True, n_seeds=3)),
        ("reg_l2_5", dict(hp=dict(reg_hp, l2_regularization=6.0, max_leaf_nodes=10), site_balance=True, monotonic=False, n_seeds=3)),
        ("poisson_reg", dict(hp=reg_hp, site_balance=True, monotonic=False, n_seeds=1, poisson=True)),
    ]

    for guild in TARGETS:
        use_river = guild in learned.RIVER_GUILDS
        label = f"{guild}{'+river' if use_river else ''}"
        print(f"=== {label} ===")
        print(f"  {'variant':<18s}{'within':>8s}{'warm':>8s}{'between':>9s}{'log_med':>9s}{'log_p90':>9s}{'ar_bias':>9s}{'ar_med':>8s}{'smear':>7s}{'sm_med':>8s}")
        y_log = np.log(table[guild].to_numpy() + FLOOR)
        for name, kw in configs:
            oof = run_cv(table, guild, river=use_river, **kw)
            ev = evaluate(table, guild, oof, lats)
            al = eval_arith_level(table, guild, oof, smear=1.0)
            # Out-of-fold Duan smearing estimator (winsorized at 99th pct to avoid single-outlier blowup)
            resid = y_log - oof
            smear = float(np.mean(np.exp(np.clip(resid, -4.0, 3.0))))
            al_sm = eval_arith_level(table, guild, oof, smear=smear)
            print(
                f"  {name:<18s}{ev['within_site']:>+8.3f}{ev['warm_season']:>+8.3f}"
                f"{ev['between_sites']:>+9.3f}{ev['level_error_doublings_median']:>9.2f}"
                f"{ev['level_error_doublings_p90']:>9.2f}{al['arith_bias_median']:>+9.2f}"
                f"{al['arith_err_median']:>8.2f}{smear:>7.2f}{al_sm['arith_err_median']:>8.2f}"
            )
        print()


if __name__ == "__main__":
    main()
