"""Stage 2 peer-review benchmark: Domain-Grouped Spatial Block CV, Zero-Inflated/Count GBDTs, and Conformal UQ.

Addresses three statistical gaps identified in the peer-review audit:
  1. Spatial CV leakage: 18/25 NEON site pairs <150 km apart are split across train/test
     under site-ID GroupKFold. Grouping by official NEON Eco-Climatic Domain (D01-D20)
     eliminates within-domain spatial leakage (Roberts et al. 2017, Ecography).
  2. Zero-inflation & site imbalance: 51-78% of NEON site-nights are exact zeros and
     site counts vary 12.3x. Benchmarks:
       - baseline:      current log(y + 0.01) L2 GBDT + active Duan smearing
       - site_bal:      same with inverse-capped site weights (min(1, 120 / n_site))
       - hurdle:        2-stage Hurdle GBDT: P(y > 0 | x) * E[y | y > 0, x]
       - hurdle_bal:    Hurdle GBDT with site-balanced weights
       - poisson:       HistGradientBoostingRegressor(loss="poisson") (exact E[y|x], no smear)
       - poisson_bal:   Poisson-deviance GBDT with site-balanced weights
  3. Uncertainty Quantification: computes out-of-domain conformal 80% prediction intervals
     on the log2(y + FLOOR) scale and reports empirical coverage, median half-width (index pts),
     and Winkler interval score.

    .venv/bin/python validation/stage2_spatial_cv_benchmark.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from mosquitomap import learned  # noqa: E402
from neon_common import load_sites, spearman  # noqa: E402
from train_abundance import FLOOR, SETTINGS, TARGETS, build_table, duan_smear, evaluate, matrix  # noqa: E402

# Official NEON Eco-Climatic Domains (D01-D20) for all 47 terrestrial NEON sites.
NEON_DOMAIN: Dict[str, str] = {
    "HARV": "D01", "BART": "D01",
    "SCBI": "D02", "SERC": "D02", "BLAN": "D02",
    "OSBS": "D03", "DSNY": "D03", "JERC": "D03",
    "GUAN": "D04", "LAJA": "D04",
    "UNDE": "D05", "STEI": "D05", "TREE": "D05",
    "KONZ": "D06", "KONA": "D06", "UKFS": "D06",
    "ORNL": "D07", "GRSM": "D07", "MLBS": "D07",
    "TALL": "D08", "DELA": "D08", "LENO": "D08",
    "WOOD": "D09", "DCFS": "D09", "NOGP": "D09",
    "CPER": "D10", "STER": "D10",
    "CLBJ": "D11", "OAES": "D11",
    "YELL": "D12",
    "NIWO": "D13", "RMNP": "D13", "MOAB": "D13",
    "SRER": "D14", "JORN": "D14",
    "ONAQ": "D15",
    "WREF": "D16", "ABBY": "D16",
    "SJER": "D17", "SOAP": "D17", "TEAK": "D17",
    "TOOL": "D18", "BARR": "D18",
    "BONA": "D19", "DEJU": "D19", "HEAL": "D19",
    "PUUM": "D20",
}


def site_weights(table: pd.DataFrame, cap: float = 120.0) -> np.ndarray:
    counts = table.groupby("site")["site"].transform("count").to_numpy(dtype=float)
    return np.minimum(1.0, cap / counts)


def log2_metrics(y_raw: np.ndarray, y_pred_lin: np.ndarray, groups: np.ndarray) -> Dict[str, float]:
    """Proper scoring & nested out-of-group conformal 80% interval evaluation on log2(y + FLOOR)."""
    y_l2 = np.log2(np.maximum(0.0, y_raw) + FLOOR)
    p_l2 = np.log2(np.maximum(0.0, y_pred_lin) + FLOOR)
    err = np.abs(y_l2 - p_l2)

    # Nested leave-one-group-out conformal calibration of 80% half-width (alpha = 0.20)
    alpha = 0.20
    covered = np.zeros(len(y_raw), dtype=bool)
    widths = np.zeros(len(y_raw), dtype=float)
    winkler = np.zeros(len(y_raw), dtype=float)
    unique_g = np.unique(groups)
    for g in unique_g:
        te = groups == g
        cal = ~te
        q = float(np.quantile(err[cal], min(1.0, (1.0 - alpha) * (1.0 + 1.0 / cal.sum()))))
        lo = p_l2[te] - q
        hi = p_l2[te] + q
        y_t = y_l2[te]
        covered[te] = (y_t >= lo) & (y_t <= hi)
        widths[te] = q
        miss = np.maximum(0.0, lo - y_t) + np.maximum(0.0, y_t - hi)
        winkler[te] = 2.0 * q + (2.0 / alpha) * miss

    return {
        "mae_doublings": float(np.mean(err)),
        "rmse_doublings": float(np.sqrt(np.mean((y_l2 - p_l2) ** 2))),
        "pi80_halfwidth": float(np.median(widths)),
        "pi80_coverage": float(np.mean(covered)),
        "winkler80": float(np.mean(winkler)),
    }


def arith_level_metrics(table: pd.DataFrame, guild: str, y_pred_lin: np.ndarray) -> Dict[str, float]:
    errs = []
    for _, idx in table.groupby("site").indices.items():
        y = table[guild].to_numpy()[idx]
        p = y_pred_lin[idx]
        if y.mean() < 0.02:
            continue
        errs.append(float(np.log2((p.mean() + FLOOR) / (y.mean() + FLOOR))))
    arr = np.abs(errs)
    return {
        "arith_bias_med": float(np.median(errs)),
        "arith_err_med": float(np.median(arr)),
        "arith_err_p90": float(np.percentile(arr, 90)),
    }


def cv_log_l2(
    table: pd.DataFrame,
    guild: str,
    groups: np.ndarray,
    n_splits: int,
    river: bool = False,
    balanced: bool = False,
    hp: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (oof_log_pred, oof_linear_pred) for log(y + FLOOR) L2 GBDT + OOF Duan smear."""
    members = learned.river_members(guild) if river else learned.GUILD_MEMBERS[guild]
    y_raw = table[guild].to_numpy()
    target = np.log(y_raw + FLOOR)
    w = site_weights(table) if balanced else None
    cfg = dict(hp or SETTINGS)
    member_oof = []
    for names in members:
        x = matrix(table, guild, names)
        oof = np.zeros(len(table))
        for tr, te in GroupKFold(n_splits=n_splits).split(x, groups=groups):
            reg = HistGradientBoostingRegressor(**cfg)
            if w is not None:
                reg.fit(x[tr], target[tr], sample_weight=w[tr])
            else:
                reg.fit(x[tr], target[tr])
            oof[te] = reg.predict(x[te])
        member_oof.append(oof)
    log_pred = np.mean(member_oof, axis=0)
    sm = duan_smear(target, log_pred)
    lin_pred = sm * np.maximum(0.0, np.exp(log_pred) - FLOOR)
    return log_pred, lin_pred


def cv_hurdle(
    table: pd.DataFrame,
    guild: str,
    groups: np.ndarray,
    n_splits: int,
    river: bool = False,
    balanced: bool = False,
    hp: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Two-stage Hurdle GBDT: P(y > 0 | x) * E[y | y > 0, x]."""
    members = learned.river_members(guild) if river else learned.GUILD_MEMBERS[guild]
    y_raw = table[guild].to_numpy()
    y_pos_flag = (y_raw > 0.0).astype(int)
    w = site_weights(table) if balanced else None
    cfg = dict(hp or SETTINGS)
    member_lin = []
    for names in members:
        x = matrix(table, guild, names)
        oof_p = np.zeros(len(table))
        oof_log_pos = np.zeros(len(table))
        oof_pos_smear = np.ones(len(table))
        for tr, te in GroupKFold(n_splits=n_splits).split(x, groups=groups):
            clf = HistGradientBoostingClassifier(**cfg)
            if w is not None:
                clf.fit(x[tr], y_pos_flag[tr], sample_weight=w[tr])
            else:
                clf.fit(x[tr], y_pos_flag[tr])
            oof_p[te] = clf.predict_proba(x[te])[:, 1]

            tr_pos = tr[y_raw[tr] > 0.0]
            reg = HistGradientBoostingRegressor(**cfg)
            y_tr_log = np.log(y_raw[tr_pos])
            if w is not None:
                reg.fit(x[tr_pos], y_tr_log, sample_weight=w[tr_pos])
            else:
                reg.fit(x[tr_pos], y_tr_log)
            oof_log_pos[te] = reg.predict(x[te])
            # In-fold positive smearing (winsorized for robustness against single-night swarms)
            resid_tr = y_tr_log - reg.predict(x[tr_pos])
            oof_pos_smear[te] = float(np.clip(np.mean(np.exp(np.clip(resid_tr, -4.0, 3.0))), 1.0, 5.0))
        member_lin.append(oof_p * oof_pos_smear * np.exp(oof_log_pos))
    # Geometric average across members on log(y + FLOOR) scale to preserve ensemble smoothing
    lin_pred = np.maximum(0.0, np.exp(np.mean([np.log(m + FLOOR) for m in member_lin], axis=0)) - FLOOR)
    log_pred = np.log(lin_pred + FLOOR)
    return log_pred, lin_pred


def cv_poisson(
    table: pd.DataFrame,
    guild: str,
    groups: np.ndarray,
    n_splits: int,
    river: bool = False,
    balanced: bool = False,
    hp: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Poisson-deviance GBDT with log link: natively handles exact zeros and predicts E[y | x]."""
    members = learned.river_members(guild) if river else learned.GUILD_MEMBERS[guild]
    y_raw = table[guild].to_numpy()
    w = site_weights(table) if balanced else None
    cfg = dict(hp or SETTINGS, loss="poisson")
    member_lin = []
    for names in members:
        x = matrix(table, guild, names)
        oof = np.zeros(len(table))
        for tr, te in GroupKFold(n_splits=n_splits).split(x, groups=groups):
            reg = HistGradientBoostingRegressor(**cfg)
            if w is not None:
                reg.fit(x[tr], y_raw[tr], sample_weight=w[tr])
            else:
                reg.fit(x[tr], y_raw[tr])
            oof[te] = np.maximum(0.0, reg.predict(x[te]))
        member_lin.append(oof)
    lin_pred = np.maximum(0.0, np.exp(np.mean([np.log(m + FLOOR) for m in member_lin], axis=0)) - FLOOR)
    log_pred = np.log(lin_pred + FLOOR)
    return log_pred, lin_pred


def main() -> None:
    table = build_table()
    missing = set(table["site"].unique()) - set(NEON_DOMAIN)
    assert not missing, f"Sites missing domain mapping: {missing}"
    table["domain"] = table["site"].map(NEON_DOMAIN)
    table["year"] = pd.to_datetime(table["date"]).dt.year
    lats = {s.key: s.lat for s in load_sites()}

    print(
        f"Loaded {len(table)} site-nights across {table['site'].nunique()} NEON sites, "
        f"{table['domain'].nunique()} domains, {table['year'].nunique()} years.\n"
    )

    site_groups = table["site"].to_numpy()
    dom_groups = table["domain"].to_numpy()
    year_groups = table["year"].to_numpy()
    n_doms = int(table["domain"].nunique())

    # 1. Quantify Spatial Leakage: Site-ID 5-fold CV vs Domain-Grouped 5-fold CV vs LODO vs LOYO
    print("=== 1. SPATIAL LEAKAGE AUDIT (Current Model: log-L2 + Duan Smearing) ===")
    print(f"  {'guild':<12s}{'cv_scheme':<18s}{'within':>8s}{'warm':>8s}{'between':>9s}{'log_med':>9s}{'log_p90':>9s}{'ar_med':>8s}{'pi80_hw':>9s}{'cov80':>7s}")
    leakage_report: Dict = {}
    for guild in TARGETS:
        use_river = guild in learned.RIVER_GUILDS
        leakage_report[guild] = {}
        for label, grp, k in [
            ("site_5fold (old)", site_groups, 5),
            ("domain_5fold", dom_groups, 5),
            ("LODO (20-dom)", dom_groups, n_doms),
            ("LOYO (temporal)", year_groups, int(table["year"].nunique())),
        ]:
            log_p, lin_p = cv_log_l2(table, guild, grp, k, river=use_river)
            ev = evaluate(table, guild, log_p, lats)
            al = arith_level_metrics(table, guild, lin_p)
            pm = log2_metrics(table[guild].to_numpy(), lin_p, grp)
            leakage_report[guild][label] = {**ev, **al, **pm}
            print(
                f"  {guild:<12s}{label:<18s}{ev['within_site']:>+8.3f}{ev['warm_season']:>+8.3f}"
                f"{ev['between_sites']:>+9.3f}{ev['level_error_doublings_median']:>9.2f}"
                f"{ev['level_error_doublings_p90']:>9.2f}{al['arith_err_med']:>8.2f}"
                f"{pm['pi80_halfwidth']:>9.2f}{pm['pi80_coverage']:>7.2f}"
            )
        print()

    # 2. Model Comparison under STRICT Domain-Grouped Spatial Block CV (5-fold & LODO)
    print("=== 2. MODEL COMPARISON UNDER STRICT NEON DOMAIN-GROUPED CV (5-fold) ===")
    reg_hp = dict(
        max_iter=350, learning_rate=0.03, max_leaf_nodes=12,
        min_samples_leaf=30, l2_regularization=3.0, max_features=0.8, random_state=0,
    )
    variants = [
        ("log_l2_base", lambda g, r: cv_log_l2(table, g, dom_groups, 5, river=r, balanced=False)),
        ("log_l2_bal", lambda g, r: cv_log_l2(table, g, dom_groups, 5, river=r, balanced=True)),
        ("log_l2_reg_bal", lambda g, r: cv_log_l2(table, g, dom_groups, 5, river=r, balanced=True, hp=reg_hp)),
        ("hurdle_base", lambda g, r: cv_hurdle(table, g, dom_groups, 5, river=r, balanced=False)),
        ("hurdle_bal", lambda g, r: cv_hurdle(table, g, dom_groups, 5, river=r, balanced=True)),
        ("hurdle_reg_bal", lambda g, r: cv_hurdle(table, g, dom_groups, 5, river=r, balanced=True, hp=reg_hp)),
        ("poisson_base", lambda g, r: cv_poisson(table, g, dom_groups, 5, river=r, balanced=False)),
        ("poisson_bal", lambda g, r: cv_poisson(table, g, dom_groups, 5, river=r, balanced=True)),
        ("poisson_reg_bal", lambda g, r: cv_poisson(table, g, dom_groups, 5, river=r, balanced=True, hp=reg_hp)),
    ]
    model_report: Dict = {}
    for guild in TARGETS:
        use_river = guild in learned.RIVER_GUILDS
        model_report[guild] = {}
        print(f"--- {guild}{'+river' if use_river else ''} ---")
        print(
            f"  {'variant':<16s}{'within':>8s}{'warm':>8s}{'between':>9s}"
            f"{'log_med':>8s}{'ar_med':>8s}{'ar_bias':>8s}{'mae_l2':>8s}{'pi80_hw':>8s}{'wink80':>8s}"
        )
        for name, fn in variants:
            log_p, lin_p = fn(guild, use_river)
            ev = evaluate(table, guild, log_p, lats)
            al = arith_level_metrics(table, guild, lin_p)
            pm = log2_metrics(table[guild].to_numpy(), lin_p, dom_groups)
            model_report[guild][name] = {**ev, **al, **pm}
            print(
                f"  {name:<16s}{ev['within_site']:>+8.3f}{ev['warm_season']:>+8.3f}"
                f"{ev['between_sites']:>+9.3f}{ev['level_error_doublings_median']:>8.2f}"
                f"{al['arith_err_med']:>8.2f}{al['arith_bias_med']:>+8.2f}"
                f"{pm['mae_doublings']:>8.2f}{pm['pi80_halfwidth']:>8.2f}{pm['winkler80']:>8.2f}"
            )
        print()

    out = HERE / "results" / "stage2_spatial_cv_benchmark.json"
    out.write_text(json.dumps({"leakage": leakage_report, "models": model_report}, indent=1) + "\n")
    print(f"wrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
