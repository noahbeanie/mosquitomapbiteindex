"""How accurate could a weather-driven mosquito model be?

Two yardsticks for the packaged model, both from NEON night catches.

1. Noise ceiling. Each site-night is the mean of about ten traps. Splitting the traps
   at random into two halves and correlating the half-means across nights shows how
   repeatable a site-night is. No model can match the catches better than the
   catches match themselves.

2. Machine-learning benchmark. Gradient-boosted trees are trained on plain weather
   summaries (temperature and rain over many windows, snow, day length, climate
   normals) for four fifths of the sites and scored on the remaining fifth, rotating
   so every site is scored while held out. This shows what a flexible model can get
   from the same inputs, and whether adding the mechanistic model's outputs helps.

Scores, all on held-out sites:
  within site   median rank correlation between prediction and catch across nights
  warm season   the same, on nights warm enough for the guild to be active
  between sites rank correlation between sites' mean catch and mean prediction

    pip install numpy pandas scikit-learn
    python validation/fetch_neon_weather.py
    python validation/neon_prepare.py <path to neonDivData data_mosquito.rda>
    python validation/neon_benchmark.py
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from neon_common import CACHE, HERE, spearman
from neon_transfer import MIN_BOUTS, MIN_NONZERO
from train_abundance import FLOOR, TARGETS as TRAP_GUILDS, build_table, held_out

from mosquitomap import learned  # noqa: E402


def noise_ceiling() -> Dict[str, Dict[str, float]]:
    traps = pd.read_csv(CACHE / "neon_traps.csv.gz")
    traps = traps[traps["night_or_day"] == "night"].copy()
    traps["floodwater"] -= traps["snowmelt"]   # the flood guild is summer flood species only
    traps["marsh"] = traps["culex"] - traps["culex_genus"]   # the standing-water genera other than Culex
    traps["culex"] = traps["culex_genus"]
    rng = np.random.default_rng(0)
    out: Dict[str, Dict[str, float]] = {}
    for guild in TRAP_GUILDS:
        ceilings = []
        for _, site in traps.groupby("site"):
            nights = [g[guild].to_numpy() for _, g in site.groupby("date") if len(g) >= 6]
            if len(nights) < MIN_BOUTS or sum(n.mean() > 0 for n in nights) < MIN_NONZERO:
                continue
            halves = []
            for _ in range(20):
                a, b = [], []
                for values in nights:
                    order = rng.permutation(len(values))
                    half = len(values) // 2
                    a.append(values[order[:half]].mean())
                    b.append(values[order[half:2 * half]].mean())
                halves.append(spearman(a, b))
            r = float(np.nanmean(halves))
            reliability = 2.0 * r / (1.0 + r) if r > 0 else 0.0   # Spearman-Brown, full set of traps
            ceilings.append(math.sqrt(reliability))
        out[guild] = {"sites": len(ceilings), "median_ceiling": float(np.median(ceilings)),
                      "low_quartile": float(np.percentile(ceilings, 25)),
                      "high_quartile": float(np.percentile(ceilings, 75))}
    return out


def evaluate(table: pd.DataFrame, guild: str, prediction: np.ndarray) -> Dict[str, float]:
    within, warm, obs_mean, pred_mean = [], [], [], []
    for _, idx in table.groupby("site").indices.items():
        y = table[guild].to_numpy()[idx]
        p = prediction[idx]
        obs_mean.append(y.mean())
        pred_mean.append(p.mean())
        if (y > 0).sum() < MIN_NONZERO or np.std(p) == 0.0:   # a constant prediction has no timing
            continue
        within.append(spearman(y, p))
        active = table[f"active_{guild}"].to_numpy()[idx]
        if active.sum() >= MIN_BOUTS:
            warm.append(spearman(y[active], p[active]))
    finite = [w for w in warm if np.isfinite(w)]
    return {"within_site": float(np.median(within)) if within else float("nan"),
            "warm_season": float(np.median(finite)) if finite else float("nan"),
            "between_sites": spearman(obs_mean, pred_mean), "sites": len(within)}


def held_out_predictions(table: pd.DataFrame, guild: str, features: Sequence[str],
                         target: np.ndarray) -> np.ndarray:
    return held_out(table, guild, features, target)


def main() -> None:
    ceiling = noise_ceiling()
    table = build_table()
    weather, climate, outputs = (learned.WEATHER_FEATURES, learned.CLIMATE_FEATURES,
                                 learned.MECHANISTIC_FEATURES)
    report: Dict = {"noise_ceiling": ceiling, "site_nights": len(table), "weather_features": weather,
                    "scores": {}}
    print(f"{len(table)} site-nights at {table['site'].nunique()} sites; {len(weather)} weather features\n")
    for guild in TRAP_GUILDS:
        c = ceiling[guild]
        print(f"{guild}: noise ceiling {c['median_ceiling']:.2f} "
              f"(middle half of sites {c['low_quartile']:.2f}-{c['high_quartile']:.2f}, {c['sites']} sites)")
        log_catch = np.log(table[guild].to_numpy() + FLOOR)
        centred = log_catch - table.groupby("site")[guild].transform(lambda v: np.log(v + FLOOR).mean()).to_numpy()
        variants = {
            "packaged mechanistic model": table[f"mechanistic_{guild}"].to_numpy(),
            "temperature alone": table[f"thermal_{guild}"].to_numpy(),
            "trees: weather, timing only": held_out_predictions(table, guild, weather, centred),
            "trees: weather + mechanistic outputs, timing only":
                held_out_predictions(table, guild, weather + outputs, centred),
            "trees: weather + site climate": held_out_predictions(table, guild, weather + climate, log_catch),
            "trees: weather + site climate + mechanistic outputs":
                held_out_predictions(table, guild, weather + climate + outputs, log_catch),
            "trees: site climate only": held_out_predictions(table, guild, climate, log_catch),
        }
        report["scores"][guild] = {}
        print(f"  {'':<52}{'within site':>12}{'warm season':>13}{'between sites':>15}")
        for name, prediction in variants.items():
            s = evaluate(table, guild, prediction)
            report["scores"][guild][name] = s
            between = "" if "timing only" in name else f"{s['between_sites']:>+15.2f}"
            print(f"  {name:<52}{s['within_site']:>+12.2f}{s['warm_season']:>+13.2f}{between}")
        print()
    out = HERE / "results" / "neon_benchmark.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
