"""Train, cross-validate and package the learned abundance model.

Gradient-boosted trees predict the night catch of a CO2-baited trap (females per
trap-hour) for the flood guild and the standing-water guild, from weather summaries,
climate normals and, for the flood guild, the mechanistic model's outputs. The
features are built by the package itself (mosquitomap/learned.py), so training
and use cannot drift apart.

The flood guild's weather-only trees get a twin that also reads the flow of the
nearest river (fetch_rivers.py --neon). The guild is scored both ways and both are
packaged: the package uses the twin where it is given a river record.

  cross-validation  five folds with whole sites held out; every score reported is
                    for sites the trees never saw
  packaged model    then refitted on all sites and written, as plain JSON, to
                    mosquitomap/data/abundance_trees.json

    pip install numpy pandas scikit-learn
    python validation/fetch_neon_weather.py
    python validation/fetch_rivers.py --neon
    python validation/train_abundance.py            # cross-validate, refit, export
    python validation/train_abundance.py --no-export
"""
from __future__ import annotations

import json
import sys
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from fetch_rivers import load_flow
from neon_common import HERE, NEON_DOMAIN, TRAP_GUILDS, load_bouts, load_sites, load_weather, spearman
from neon_transfer import MIN_BOUTS, MIN_NONZERO, night_rows

from mosquitomap import index as mm_index, learned  # noqa: E402
from mosquitomap.abundance import simulate_all, water_balance  # noqa: E402

FLOOR = 0.01   # females per trap-hour added before taking logs
TARGETS = tuple(g.key for g in learned.LEARNED_GUILDS)
MECHANISTIC = {g.key: g for g in learned.LEARNED_GUILDS}
BANDS = (("south of 32 N", -90.0, 32.0), ("32-40 N", 32.0, 40.0),
         ("40-50 N", 40.0, 50.0), ("north of 50 N", 50.0, 90.0))
SETTINGS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                l2_regularization=1.0, random_state=0)
HURDLE_SETTINGS = dict(max_iter=250, learning_rate=0.04, max_leaf_nodes=12, min_samples_leaf=25,
                       l2_regularization=3.0, max_features=0.8, random_state=0)
SITE_WEIGHT_CAP = 120.0   # cap per-site training weight so large SE sites do not dominate loss


def build_table() -> pd.DataFrame:
    """One row per site-night: catches, the package's features, and the mechanistic prediction."""
    bouts = load_bouts()
    records: List[Dict] = []
    for site in load_sites():
        days = load_weather(site.key)
        if days is None:
            continue
        nights = night_rows(bouts[site.key], days)
        if len(nights) < MIN_BOUTS:
            continue
        climate = learned.climate_from_days(days, lat=site.lat)
        water = water_balance(days, site.lat)
        sim = simulate_all(days, site.lat)
        river = learned.flow_ranks(load_flow(f"neon {site.key}"))
        builder = learned.FeatureBuilder(days, site.lat, climate, water, sim, river)
        for i, bout in nights:
            row = builder.row(i - 1)   # the night that began the evening before collection
            if row is None:
                continue
            # The flood guild is trained on summer flood species only; snowmelt species
            # are their own guild. Likewise genus Culex and the marsh genera, which were
            # one standing-water guild ("standing", kept to score their sum).
            # Marsh mosquitoes and Culex are counted in bites: each species weighted by how
            # readily it bites people (taxonomy.bite_weight). All Aedes count 1.
            row.update(site=site.key, date=bout.day.isoformat(), floodwater=bout.catch["summer_flood"],
                       snowmelt=bout.catch["snowmelt"], marsh=bout.catch["bite_marsh"],
                       culex=bout.catch["bite_culex"],
                       standing=bout.catch["bite_marsh"] + bout.catch["bite_culex"])
            for key in TARGETS + ("standing",):
                source = "floodwater" if key in ("floodwater", "snowmelt") else "culex"   # nearest mechanistic guild
                thermal = round(learned.activity.thermal_factor(MECHANISTIC[source], row["t_night"]), 6)
                row[f"thermal_{key}"] = thermal
                row[f"mechanistic_{key}"] = sim[source][i] * thermal
                # Nights on which the guild can be flying, for the warm-season score.
                row[f"active_{key}"] = row["t_night"] >= 8.0 if key == "snowmelt" else thermal > 0.25
            records.append(row)
    return pd.DataFrame.from_records(records)


def matrix(table: pd.DataFrame, guild: str, names: Sequence[str]) -> np.ndarray:
    return np.column_stack([table[f"thermal_{guild}" if n == "thermal" else n].to_numpy() for n in names])


def site_weights(table: pd.DataFrame, cap: float = SITE_WEIGHT_CAP) -> np.ndarray:
    """Inverse-capped site weights preventing high-bout southeastern sites from dominating loss."""
    counts = table.groupby("site")["site"].transform("count").to_numpy(dtype=float)
    return np.minimum(1.0, cap / counts)


def held_out(table: pd.DataFrame, guild: str, names: Sequence[str], target: np.ndarray,
             groups: np.ndarray | None = None, n_splits: int = 5) -> np.ndarray:
    x = matrix(table, guild, names)
    grp = table["site"].to_numpy() if groups is None else groups
    out = np.zeros(len(table))
    for train, test in GroupKFold(n_splits=n_splits).split(x, groups=grp):
        out[test] = HistGradientBoostingRegressor(**SETTINGS).fit(x[train], target[train]).predict(x[test])
    return out


def duan_smear(target: np.ndarray, oof: np.ndarray) -> float:
    """Out-of-fold Duan smearing factor on active predicted nights (corrects Jensen's log-retransformation bias)."""
    mask = oof > (np.log(FLOOR) + 0.5)
    resid = (target[mask] - oof[mask]) if int(mask.sum()) >= 20 else (target - oof)
    return round(float(np.clip(np.mean(np.exp(np.clip(resid, -4.0, 3.0))), 1.0, 5.0)), 4)


def positive_smear(y_raw: np.ndarray, oof_log_pos: np.ndarray) -> float:
    """Out-of-fold Duan smearing factor on positive nights (y > 0) for the Hurdle positive stage."""
    pos = y_raw > 0.0
    resid = np.log(y_raw[pos]) - oof_log_pos[pos]
    return round(float(np.clip(np.mean(np.exp(np.clip(resid, -4.0, 3.0))), 1.0, 5.0)), 4)


def held_out_ensemble(table: pd.DataFrame, guild: str, target: np.ndarray, river: bool = False,
                      groups: np.ndarray | None = None, n_splits: int = 5) -> np.ndarray:
    """Held-out predictions of the legacy log-L2 design: mean of members on log(y + FLOOR)."""
    members = learned.river_members(guild) if river else learned.GUILD_MEMBERS[guild]
    return np.mean([held_out(table, guild, names, target, groups=groups, n_splits=n_splits) for names in members], axis=0)


def held_out_hurdle(table: pd.DataFrame, guild: str, names: Sequence[str],
                    groups: np.ndarray | None = None, n_splits: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold (P(y > 0 | x), E[log(y) | y > 0, x]) for one Hurdle member."""
    x = matrix(table, guild, names)
    y_raw = table[guild].to_numpy()
    y_pos = (y_raw > 0.0).astype(int)
    w = site_weights(table)
    grp = table["site"].to_numpy() if groups is None else groups
    oof_p = np.zeros(len(table))
    oof_lp = np.zeros(len(table))
    for train, test in GroupKFold(n_splits=n_splits).split(x, groups=grp):
        clf = HistGradientBoostingClassifier(**HURDLE_SETTINGS).fit(x[train], y_pos[train], sample_weight=w[train])
        oof_p[test] = clf.predict_proba(x[test])[:, 1]
        tr_pos = train[y_raw[train] > 0.0]
        reg = HistGradientBoostingRegressor(**HURDLE_SETTINGS).fit(
            x[tr_pos], np.log(y_raw[tr_pos]), sample_weight=w[tr_pos])
        oof_lp[test] = reg.predict(x[test])
    return oof_p, oof_lp


def held_out_hurdle_ensemble(table: pd.DataFrame, guild: str, river: bool = False,
                             groups: np.ndarray | None = None, n_splits: int = 5
                             ) -> tuple[np.ndarray, np.ndarray, float]:
    """Held-out (log_pred, linear_pred, smear) for the 2-stage Hurdle ensemble."""
    members = learned.river_members(guild) if river else learned.GUILD_MEMBERS[guild]
    outs = [held_out_hurdle(table, guild, names, groups=groups, n_splits=n_splits) for names in members]
    p_avg = np.mean([o[0] for o in outs], axis=0)
    lp_avg = np.mean([o[1] for o in outs], axis=0)
    sm = positive_smear(table[guild].to_numpy(), lp_avg)
    lin = p_avg * sm * np.exp(lp_avg)
    return np.log(lin + FLOOR), lin, sm


def conformal_index_uncertainty(table: pd.DataFrame, ood_catch: Dict[str, np.ndarray],
                                dom_groups: np.ndarray) -> Dict[str, float]:
    """Calibrate split-conformal prediction intervals on the 0-10 index scale via nested LODO CV."""
    obs_tot = sum(table[g].to_numpy() for g in TARGETS)
    pred_tot = sum(ood_catch[g] for g in TARGETS)

    def to_idx(catch_arr: np.ndarray) -> np.ndarray:
        bp = 0.35 * (catch_arr / learned.CATCH_REFERENCE["floodwater"])
        return np.where(bp <= 0.0, 0.0, np.clip(10.0 + np.log2(np.maximum(bp, 1e-12) / mm_index.B10), 0.0, 10.0))

    i_obs, i_pred = to_idx(obs_tot), to_idx(pred_tot)
    err = np.abs(i_obs - i_pred)
    active = (i_obs > 0.0) | (i_pred > 0.0)
    err_act = err[active]
    # Nested leave-one-domain-out check for finite-sample 80% coverage guarantee
    alpha = 0.20
    covs = []
    for dom in np.unique(dom_groups):
        te = (dom_groups == dom) & active
        cal = (dom_groups != dom) & active
        if te.sum() == 0 or cal.sum() < 10:
            continue
        q = float(np.quantile(err[cal], min(1.0, (1.0 - alpha) * (1.0 + 1.0 / cal.sum()))))
        covs.append(float(np.mean(err[te] <= q)))
    # Mondrian regime-adaptive 80% conformal bins on predicted 0-10 score
    bin_edges = (2.0, 4.0, 6.0, 10.1)
    adaptive_q80 = []
    lo = -1.0
    for hi in bin_edges:
        m = active & (i_pred >= lo) & (i_pred < hi)
        q = float(np.quantile(err[m], 0.80)) if int(m.sum()) >= 20 else float(np.quantile(err_act, 0.80))
        adaptive_q80.append([float(hi), round(q, 2)])
        lo = hi
    return {
        "conformal_q50_index": round(float(np.quantile(err_act, 0.50)), 2),
        "conformal_q80_index": round(float(np.quantile(err_act, 0.80)), 2),
        "conformal_q90_index": round(float(np.quantile(err_act, 0.90)), 2),
        "adaptive_q80": adaptive_q80,
        "domain_mae_index": round(float(np.mean(err_act)), 2),
        "domain_lodo_coverage_80": round(float(np.mean(covs)), 3) if covs else float("nan"),
        "active_site_nights": int(active.sum()),
    }


def evaluate(table: pd.DataFrame, guild: str, prediction: np.ndarray, lats: Dict[str, float],
             lo: float = -90.0, hi: float = 90.0) -> Dict[str, float]:
    within, warm, obs_mean, pred_mean, level = [], [], [], [], []
    for site, idx in table.groupby("site").indices.items():
        if not lo <= lats[site] < hi:
            continue
        y, p = table[guild].to_numpy()[idx], prediction[idx]
        obs_mean.append(y.mean())
        pred_mean.append(p.mean())
        level.append((p.mean() - np.log(y + FLOOR).mean()) / np.log(2.0))
        if (y > 0).sum() < MIN_NONZERO or np.std(p) == 0.0:
            continue
        within.append(spearman(y, p))
        active = table[f"active_{guild}"].to_numpy()[idx]
        if active.sum() >= MIN_BOUTS:
            warm.append(spearman(y[active], p[active]))
    warm = [w for w in warm if np.isfinite(w)]
    return {"sites": len(within),
            "within_site": float(np.median(within)) if within else float("nan"),
            "warm_season": float(np.median(warm)) if warm else float("nan"),
            "between_sites": spearman(obs_mean, pred_mean) if len(obs_mean) > 3 else float("nan"),
            "level_error_doublings_median": float(np.median(np.abs(level))),
            "level_error_doublings_p90": float(np.percentile(np.abs(level), 90))}


def _extract_trees(estimator) -> List[Dict]:
    trees = []
    for (predictor,) in estimator._predictors:
        nodes = predictor.nodes
        leaf = nodes["is_leaf"].astype(bool)
        trees.append({
            "f": [-1 if is_leaf else int(f) for f, is_leaf in zip(nodes["feature_idx"], leaf)],
            # Thresholds are kept at full precision: some sit exactly on a data value.
            "t": [0.0 if is_leaf else float(t) for t, is_leaf in zip(nodes["num_threshold"], leaf)],
            "l": [int(v) for v in nodes["left"]], "r": [int(v) for v in nodes["right"]],
            "v": [float(f"{v:.6g}") for v in nodes["value"]],
        })
    return trees


def export(estimator: HistGradientBoostingRegressor, names: Sequence[str],
           classifier: HistGradientBoostingClassifier | None = None) -> Dict:
    spec: Dict = {
        "features": list(names), "floor": FLOOR,
        "baseline": float(np.ravel(estimator._baseline_prediction)[0]),
        "trees": _extract_trees(estimator),
    }
    if classifier is not None:
        spec["clf_baseline"] = float(np.ravel(classifier._baseline_prediction)[0])
        spec["clf_trees"] = _extract_trees(classifier)
    return spec


def main() -> None:
    legacy = "--legacy-log" in sys.argv
    table = build_table()
    lats = {s.key: s.lat for s in load_sites()}
    report: Dict = {"site_nights": len(table), "sites": int(table["site"].nunique()),
                    "model_type": "log_l2" if legacy else "hurdle_reg_bal", "scores": {}}
    package: Dict = {"trained_on": {"site_nights": len(table), "sites": int(table["site"].nunique()),
                                    "model_type": "log_l2" if legacy else "hurdle_reg_bal",
                                    "source": "NEON DP1.10043.001 RELEASE-2026 night CO2-trap catches"},
                     "guilds": {}}
    with_river = int(table.loc[table["river_brood"] != learned.NO_RIVER, "site"].nunique())
    report["sites_with_a_river_record"] = with_river
    print(f"{len(table)} site-nights at {table['site'].nunique()} sites, {with_river} of them with a river record "
          f"({'legacy log-L2' if legacy else '2-stage Hurdle GBDT'})\n")
    held_out_catch: Dict[str, np.ndarray] = {}
    domain_oof_catch: Dict[str, np.ndarray] = {}
    dom_groups = table["site"].map(NEON_DOMAIN).to_numpy()
    report["domain_cv"] = {}
    w_all = site_weights(table)
    for guild in TARGETS:
        members = learned.GUILD_MEMBERS[guild]
        y_raw = table[guild].to_numpy()
        target = np.log(y_raw + FLOOR)
        if legacy:
            predictions = {
                "mechanistic model": table[f"mechanistic_{guild}"].to_numpy(),
                "learned, weather only": held_out(table, guild, members[0], target),
                "learned, with climate": held_out(table, guild, members[1], target),
                "learned model": held_out_ensemble(table, guild, target),
            }
            if guild in learned.RIVER_GUILDS:
                predictions["learned model, with the river"] = held_out_ensemble(table, guild, target, river=True)
            smear = duan_smear(target, predictions["learned model"])
            river_smear = duan_smear(target, predictions["learned model, with the river"]) if guild in learned.RIVER_GUILDS else None
            held_out_catch[guild] = np.maximum(0.0, np.exp(predictions["learned model"]) - FLOOR)
            dom_oof = held_out_ensemble(table, guild, target, river=guild in learned.RIVER_GUILDS,
                                        groups=dom_groups, n_splits=5)
            dom_smear = duan_smear(target, dom_oof)
            domain_oof_catch[guild] = dom_smear * np.maximum(0.0, np.exp(dom_oof) - FLOOR)
            report["domain_cv"][guild] = evaluate(table, guild, dom_oof, lats)
        else:
            p0, lp0 = held_out_hurdle(table, guild, members[0])
            p1, lp1 = held_out_hurdle(table, guild, members[1])
            p_ens, lp_ens = 0.5 * (p0 + p1), 0.5 * (lp0 + lp1)
            # evaluate() compares p.mean() against mean(log(y + FLOOR)) (geometric scale),
            # so pass un-smeared log predictions to evaluate() just like legacy log-L2, while
            # arithmetic catches (conformal UQ, town_networks_test, export) apply positive_smear.
            predictions = {
                "mechanistic model": table[f"mechanistic_{guild}"].to_numpy(),
                "learned, weather only": np.log(p0 * np.exp(lp0) + FLOOR),
                "learned, with climate": np.log(p1 * np.exp(lp1) + FLOOR),
                "learned model": np.log(p_ens * np.exp(lp_ens) + FLOOR),
            }
            if guild in learned.RIVER_GUILDS:
                pr0, lpr0 = held_out_hurdle(table, guild, learned.river_members(guild)[0])
                p_riv, lp_riv = 0.5 * (pr0 + p1), 0.5 * (lpr0 + lp1)
                predictions["learned model, with the river"] = np.log(p_riv * np.exp(lp_riv) + FLOOR)
            held_out_catch[guild] = p_ens * np.exp(lp_ens)
            # Strict NEON Eco-Climatic Domain spatial block CV (zero within-domain spatial leakage)
            dp0, dlp0 = held_out_hurdle(table, guild, members[0], groups=dom_groups, n_splits=5)
            dp1, dlp1 = held_out_hurdle(table, guild, members[1], groups=dom_groups, n_splits=5)
            dp_base, dlp_base = 0.5 * (dp0 + dp1), 0.5 * (dlp0 + dlp1)
            smear = positive_smear(y_raw, dlp_base)
            river_smear = None
            if guild in learned.RIVER_GUILDS:
                dpr0, dlpr0 = held_out_hurdle(table, guild, learned.river_members(guild)[0],
                                              groups=dom_groups, n_splits=5)
                dp_riv, dlp_riv = 0.5 * (dpr0 + dp1), 0.5 * (dlpr0 + dlp1)
                river_smear = positive_smear(y_raw, dlp_riv)
                dom_lin = dp_riv * river_smear * np.exp(dlp_riv)
                dom_log_geo = np.log(dp_riv * np.exp(dlp_riv) + FLOOR)
            else:
                dom_lin = dp_base * smear * np.exp(dlp_base)
                dom_log_geo = np.log(dp_base * np.exp(dlp_base) + FLOOR)
            domain_oof_catch[guild] = dom_lin
            report["domain_cv"][guild] = evaluate(table, guild, dom_log_geo, lats)

        report["scores"][guild] = {}
        print(f"{guild}: scores on held-out sites (smear={smear:.2f}"
              + (f", river_smear={river_smear:.2f})" if river_smear is not None else ")"))
        print(f"  {'':<34}{'sites':>6}{'within site':>13}{'warm season':>13}{'between sites':>15}")
        for name, prediction in predictions.items():
            report["scores"][guild][name] = {}
            bands = (("all sites", -90.0, 90.0),) + (BANDS if name in ("mechanistic model", "learned model",
                                                                      "learned model, with the river") else ())
            for band, lo, hi in bands:
                s = evaluate(table, guild, prediction, lats, lo, hi)
                report["scores"][guild][name][band] = s
                between = f"{s['between_sites']:>+15.2f}" if band == "all sites" else ""
                print(f"  {name + ', ' + band:<34}{s['sites']:>6}{s['within_site']:>+13.2f}"
                      f"{s['warm_season']:>+13.2f}{between}")
        s = report["scores"][guild]["learned model"]["all sites"]
        print(f"  a held-out site's typical level is off by {s['level_error_doublings_median']:.1f} doublings "
              f"at the median site and {s['level_error_doublings_p90']:.1f} at the 90th percentile\n")

        def fitted(names: Sequence[str]) -> Dict:
            x = matrix(table, guild, names)
            if legacy:
                final = HistGradientBoostingRegressor(**SETTINGS).fit(x, target)
                spec = export(final, names)
                check = learned.Trees(spec)
                worst = max(abs(check.predict(list(row)) - p) for row, p in zip(x[:400], final.predict(x[:400])))
                assert worst < 1e-4, f"exported trees disagree with the fitted model by {worst}"
                return spec
            y_pos = (y_raw > 0.0).astype(int)
            clf = HistGradientBoostingClassifier(**HURDLE_SETTINGS).fit(x, y_pos, sample_weight=w_all)
            pos_mask = y_raw > 0.0
            reg = HistGradientBoostingRegressor(**HURDLE_SETTINGS).fit(
                x[pos_mask], np.log(y_raw[pos_mask]), sample_weight=w_all[pos_mask])
            spec = export(reg, names, classifier=clf)
            check = learned.Trees(spec)
            worst_r = max(abs(check.predict(list(row)) - p) for row, p in zip(x[:400], reg.predict(x[:400])))
            worst_p = max(abs(check.prob(list(row)) - p) for row, p in zip(x[:400], clf.predict_proba(x[:400])[:, 1]))
            assert worst_r < 1e-4 and worst_p < 1e-4, f"exported hurdle trees disagree: reg={worst_r}, clf={worst_p}"
            return spec

        package["guilds"][guild] = {"members": [fitted(names) for names in members], "smear": smear}
        if guild in learned.RIVER_GUILDS:   # only the weather-only member changes; the rest are shared
            package["guilds"][guild]["river_member"] = fitted(learned.river_members(guild)[0])
            package["guilds"][guild]["river_smear"] = river_smear

    # Marsh mosquitoes and Culex were one guild until they were split. Their summed
    # prediction is scored against their summed catch so the split can be compared
    # with what it replaced.
    total = np.log(np.maximum(held_out_catch["marsh"] + held_out_catch["culex"], 0.0) + FLOOR)
    report["scores"]["standing-water total"] = {"learned model": {
        band: evaluate(table, "standing", total, lats, lo, hi)
        for band, lo, hi in (("all sites", -90.0, 90.0),) + BANDS}}
    s = report["scores"]["standing-water total"]["learned model"]["all sites"]
    print(f"marsh + culex against their summed catch: within {s['within_site']:+.2f}, warm season "
          f"{s['warm_season']:+.2f}, between sites {s['between_sites']:+.2f}, level error "
          f"{s['level_error_doublings_median']:.1f} / {s['level_error_doublings_p90']:.1f} doublings\n")

    unc = conformal_index_uncertainty(table, domain_oof_catch, dom_groups)
    report["uncertainty"] = unc
    package["uncertainty"] = unc
    print(f"domain-grouped conformal UQ (0-10 index, active nights): MAE {unc['domain_mae_index']:.2f}, "
          f"q80 ±{unc['conformal_q80_index']:.2f} pts (LODO coverage {unc['domain_lodo_coverage_80']:.3f})\n")

    out = HERE / "results" / "abundance_training.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {out.relative_to(HERE.parent)}")
    if "--no-export" not in sys.argv:
        learned.MODEL_PATH.parent.mkdir(exist_ok=True)
        learned.MODEL_PATH.write_text(json.dumps(package, separators=(",", ":")) + "\n")
        print(f"wrote {learned.MODEL_PATH.relative_to(HERE.parent)} "
              f"({learned.MODEL_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
