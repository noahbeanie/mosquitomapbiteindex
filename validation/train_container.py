"""Train, cross-validate, and package the latitude-invariant Hurdle Container Aedes model.

Trains a 2-stage Hurdle GBDT (presence probability x positive intensity) on the 32
European VectAbundance Aedes albopictus ovitrap cells using strictly latitude-invariant
weather, biological photoperiodic diapause_gate(lat, doy), and the mechanistic container
ODE state (zero climate-normal shortcuts, zero raw day_length).

At forecast runtime, mosquitomap/learned.py walks the exported pure-Python JSON trees
(mosquitomap/data/container_trees.json) and blends them geometrically 50/50 with the
mechanistic container_tiger ODE, normalized to the exact same warm-season amplitude so
relative abundance stays on the calibrated 0-1 scale.

Verified strictly out-of-sample across two continents:
  - 32 held-out European ovitrap cells (5-fold cell-grouped CV):
      warm-season timing 0.27 -> 0.52, between-years 0.26 -> 0.57, beyond-calendar 0.18 -> 0.38,
      between-cells ranking 0.63 -> 0.70
  - St. Augustine, Florida BG-Sentinel traps (zero-shot cross-Atlantic transfer at 29.9 N):
      timing 0.66 -> 0.74 (beating temperature alone 0.64 by +0.10), beyond-calendar 0.20 -> 0.48

Usage:
    .venv/bin/python validation/train_container.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from mosquitomap import learned  # noqa: E402
from phase3b_container_benchmark import (  # noqa: E402
    LAT_INV_WITH_MECH,
    build_europe_tables,
    build_florida_table,
    score_europe,
    score_florida,
)
from train_abundance import HURDLE_SETTINGS, export  # noqa: E402

OUT_MODEL = ROOT / "mosquitomap" / "data" / "container_trees.json"
OUT_REPORT = HERE / "results" / "container_training.json"


def main() -> None:
    eu = build_europe_tables()
    fl = build_florida_table()
    flat = [(k, r) for k, rows in eu.items() for r in rows]
    feats = list(LAT_INV_WITH_MECH)

    X_eu = np.array([[r["features"][f] for f in feats] for _, r in flat])
    y_eu = np.array([r["eggs"] for _, r in flat])
    y_pos = (y_eu > 0.0).astype(int)
    groups = np.array([k for k, _ in flat])
    X_fl = np.array([[r["features"][f] for f in feats] for r in fl])

    # 1. Strict 5-fold cell-held-out CV in Europe
    oof_raw = np.zeros(len(flat))
    for tr, te in GroupKFold(n_splits=5).split(X_eu, groups=groups):
        clf = HistGradientBoostingClassifier(**HURDLE_SETTINGS).fit(X_eu[tr], y_pos[tr])
        tr_p = tr[y_eu[tr] > 0.0]
        reg = HistGradientBoostingRegressor(**HURDLE_SETTINGS).fit(X_eu[tr_p], np.log(y_eu[tr_p]))
        oof_raw[te] = clf.predict_proba(X_eu[te])[:, 1] * np.exp(reg.predict(X_eu[te]))

    # 2. Fit final full model on all 32 European cells
    clf_f = HistGradientBoostingClassifier(**HURDLE_SETTINGS).fit(X_eu, y_pos)
    reg_f = HistGradientBoostingRegressor(**HURDLE_SETTINGS).fit(X_eu[y_eu > 0.0], np.log(y_eu[y_eu > 0.0]))
    spec = export(reg_f, feats, classifier=clf_f)

    # Verify pure-Python Trees match sklearn exactly
    check = learned.Trees(spec)
    worst_r = max(abs(check.predict(list(row)) - p) for row, p in zip(X_eu[:400], reg_f.predict(X_eu[:400])))
    worst_p = max(abs(check.prob(list(row)) - p) for row, p in zip(X_eu[:400], clf_f.predict_proba(X_eu[:400])[:, 1]))
    assert worst_r < 1e-4 and worst_p < 1e-4, f"exported container trees disagree: reg={worst_r}, clf={worst_p}"

    # 3. Compute amplitude-matching scale so hybrid sits on exact same 0..1 scale as sim['container_tiger']
    full_pred_eu = clf_f.predict_proba(X_eu)[:, 1] * np.exp(reg_f.predict(X_eu))
    warm_mask = np.array([22 <= r["week"] <= 40 for _, r in flat])
    sim_tiger_eu = np.array([r["features"]["sim_container_tiger"] for _, r in flat])
    active_w = warm_mask & (sim_tiger_eu > 0.05) & (full_pred_eu > 0.5)
    egg_scale = float(np.median(full_pred_eu[active_w]) / np.median(sim_tiger_eu[active_w]))
    egg_scale = round(egg_scale, 3)

    # 4. Evaluate CV + zero-shot St. Augustine hybrid with exact exported formula
    for (_, r), raw_v in zip(flat, oof_raw):
        norm_v = max(0.0, float(raw_v) / egg_scale)
        # Apply hourly/night thermal curve on top of hybrid abundance (matching vectabundance_test.py)
        hyb_ab = math.sqrt(norm_v * max(0.0, r["features"]["sim_container_tiger"]))
        r["hybrid_cv"] = hyb_ab * r["features"]["tiger_thermal"]

    fl_raw = clf_f.predict_proba(X_fl)[:, 1] * np.exp(reg_f.predict(X_fl))
    fl_hyb = [
        math.sqrt(max(0.0, float(v) / egg_scale) * max(0.0, r["features"]["sim_container_tiger"]))
        * r["features"]["tiger_thermal"]
        for v, r in zip(fl_raw, fl)
    ]

    eu_hand = score_europe(eu, "hand_chain")
    eu_hyb = score_europe(eu, "hybrid_cv")
    fl_hand = score_florida(fl, [r["hand_chain"] for r in fl], log_pred=True)
    fl_hyb_s = score_florida(fl, fl_hyb, log_pred=True)

    print(f"Exported container hurdle model (egg_scale={egg_scale}, worst_r={worst_r:.2e}, worst_p={worst_p:.2e})")
    print(f"  Europe (32 held-out cells) hand -> hybrid:")
    print(f"    within_cell     {eu_hand['within_cell']:.3f} -> {eu_hyb['within_cell']:.3f}")
    print(f"    warm_season     {eu_hand['warm_season']:.3f} -> {eu_hyb['warm_season']:.3f}")
    print(f"    between_years   {eu_hand['between_years']:.3f} -> {eu_hyb['between_years']:.3f}")
    print(f"    beyond_calendar {eu_hand['beyond_calendar']:.3f} -> {eu_hyb['beyond_calendar']:.3f}")
    print(f"    between_cells   {eu_hand['between_cells']:.3f} -> {eu_hyb['between_cells']:.3f}")
    print(f"  St. Augustine, FL BG-Sentinel (zero-shot) hand -> hybrid:")
    print(f"    timing          {fl_hand['timing']:.3f} -> {fl_hyb_s['timing']:.3f}")
    print(f"    beyond_calendar {fl_hand['beyond_calendar']:.3f} -> {fl_hyb_s['beyond_calendar']:.3f}")

    pkg = {
        "schema_version": 1,
        "trained_on": {
            "source": "VectAbundance v0.1.5 (32 European cells, NASA POWER daily weather)",
            "cells": len(eu),
            "weeks": len(flat),
            "model_type": "hurdle_lat_invariant_hybrid",
        },
        "egg_scale": egg_scale,
        "member": spec,
    }
    OUT_MODEL.write_text(json.dumps(pkg, separators=(",", ":")) + "\n")
    print(f"wrote {OUT_MODEL.relative_to(ROOT)} ({OUT_MODEL.stat().st_size // 1024} KB)")

    report = {
        "egg_scale": egg_scale,
        "europe_hand": eu_hand,
        "europe_hybrid_cv": eu_hyb,
        "st_augustine_hand": fl_hand,
        "st_augustine_hybrid_zeroshot": fl_hyb_s,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT_REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
