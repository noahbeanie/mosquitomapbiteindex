"""Calibrate the rain -> adults constants on half the NEON sites; score on the other half.

The water-balance constants, development-speed multipliers, baselines and field
mortality started as judgement. This script fits them to night trap catches and
reports whether the fit helps at sites it never saw.

  split      sites sorted by latitude, alternately assigned to "train" and "test",
             so both halves span Puerto Rico to Alaska
  objective  mean rank correlation between modelled and observed night catch,
             over the training sites and the two trappable guilds
  search     coordinate pattern search from the initial guesses

Three parameter sets are scored on both halves:

  initial    the values the model was first built with
  fitted     all twelve parameters as fitted on the training half
  adopted    what the package now ships: the six water-balance constants from the
             fit, everything else left at its initial value (see docs/SCIENCE.md 5.4)

    python validation/neon_calibrate.py                  # search (about 25 minutes), then score
    python validation/neon_calibrate.py --evaluate-only  # re-score using the saved fit
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

import numpy as np

from neon_common import HERE, TRAP_GUILDS, load_bouts, load_sites, load_weather
from neon_transfer import site_scores

from mosquitomap import abundance  # noqa: E402
from mosquitomap.abundance import DEFAULT_HYDROLOGY  # noqa: E402
from mosquitomap.guilds import CULEX, FIELD_MORTALITY_PER_DAY, FLOODWATER  # noqa: E402

# name: (initial guess, lower bound, upper bound)
PARAMETERS: Dict[str, Tuple[float, float, float]] = {
    "soil_capacity_mm": (60.0, 10.0, 200.0),
    "pond_evap_fraction": (0.6, 0.1, 1.5),
    "pond_drain_per_day": (0.10, 0.01, 0.6),
    "pond_reference_mm": (100.0, 20.0, 400.0),
    "flood_memory_days": (10.0, 2.0, 30.0),
    "stranding_depth_mm": (10.0, 0.5, 40.0),
    "melt_mm_per_degree_day": (3.0, 0.5, 8.0),
    "floodwater_dev_scale": (1.5, 0.5, 5.0),
    "culex_dev_scale": (1.5, 0.5, 5.0),
    "floodwater_baseline": (0.003, 0.0002, 0.1),
    "culex_baseline": (0.15, 0.01, 0.8),
    "field_mortality_per_day": (0.10, 0.03, 0.5),
}
NAMES = list(PARAMETERS)
METRICS = ("model", "temperature", "abundance_given_temperature", "model_in_season",
           "temperature_in_season")


def configure(theta: Sequence[float]):
    p = dict(zip(NAMES, theta))
    hydrology = replace(
        DEFAULT_HYDROLOGY,
        soil_capacity_mm=p["soil_capacity_mm"], pond_evap_fraction=p["pond_evap_fraction"],
        pond_drain_per_day=p["pond_drain_per_day"], pond_reference_mm=p["pond_reference_mm"],
        pond_capacity_mm=1.5 * p["pond_reference_mm"],
        flood_memory_days=int(round(p["flood_memory_days"])),
        stranding_depth_mm=p["stranding_depth_mm"],
        melt_mm_per_degree_day=p["melt_mm_per_degree_day"])
    guilds = (replace(FLOODWATER, dev_scale=p["floodwater_dev_scale"],
                      baseline_habitat=p["floodwater_baseline"]),
              replace(CULEX, dev_scale=p["culex_dev_scale"], baseline_habitat=p["culex_baseline"]))
    abundance.FIELD_MORTALITY_PER_DAY = p["field_mortality_per_day"]
    return hydrology, guilds


class Evaluator:
    def __init__(self) -> None:
        bouts = load_bouts()
        sites = sorted(load_sites(), key=lambda s: s.lat)
        self.data = {s.key: (load_weather(s.key), bouts[s.key], s.lat) for s in sites}
        self.train = [s.key for s in sites[0::2]]
        self.test = [s.key for s in sites[1::2]]

    def scores(self, theta: Sequence[float], keys: Sequence[str]) -> Dict[str, Dict]:
        hydrology, guilds = configure(theta)
        return {k: site_scores(self.data[k][0], self.data[k][1], self.data[k][2], hydrology, guilds)
                for k in keys}

    def objective(self, theta: Sequence[float]) -> float:
        per_site = self.scores(theta, self.train)
        values = [s[g]["model"] for s in per_site.values() for g in TRAP_GUILDS
                  if g in s and np.isfinite(s[g]["model"])]
        return float(np.mean(values))

    def table(self, theta: Sequence[float], keys: Sequence[str]) -> Dict[str, Dict[str, float]]:
        per_site = self.scores(theta, keys)
        out: Dict[str, Dict[str, float]] = {}
        for g in TRAP_GUILDS:
            out[g] = {}
            for m in METRICS:
                values = [s[g][m] for s in per_site.values() if g in s and np.isfinite(s[g][m])]
                out[g][m] = float(np.median(values))
            out[g]["sites"] = sum(1 for s in per_site.values() if g in s)
        return out


def search(evaluator: Evaluator, start: Sequence[float]) -> np.ndarray:
    lower = np.array([PARAMETERS[n][1] for n in NAMES])
    upper = np.array([PARAMETERS[n][2] for n in NAMES])
    theta = np.array(start, float)
    best = evaluator.objective(theta)
    factor = 1.6
    print(f"start objective {best:.4f}", flush=True)
    while factor > 1.04:
        improved = False
        for i in range(len(theta)):
            for step in (factor, 1.0 / factor):
                trial = theta.copy()
                trial[i] = float(np.clip(trial[i] * step, lower[i], upper[i]))
                if trial[i] == theta[i]:
                    continue
                value = evaluator.objective(trial)
                if value > best + 1e-4:
                    theta, best, improved = trial, value, True
        print(f"  step x{factor:.2f}: objective {best:.4f}", flush=True)
        if not improved:
            factor = factor ** 0.5
    return theta


def adopted() -> List[float]:
    """The parameter values the package currently ships."""
    h = DEFAULT_HYDROLOGY
    current = {
        "soil_capacity_mm": h.soil_capacity_mm, "pond_evap_fraction": h.pond_evap_fraction,
        "pond_drain_per_day": h.pond_drain_per_day, "pond_reference_mm": h.pond_reference_mm,
        "flood_memory_days": float(h.flood_memory_days), "stranding_depth_mm": h.stranding_depth_mm,
        "melt_mm_per_degree_day": h.melt_mm_per_degree_day,
        "floodwater_dev_scale": FLOODWATER.dev_scale, "culex_dev_scale": CULEX.dev_scale,
        "floodwater_baseline": FLOODWATER.baseline_habitat, "culex_baseline": CULEX.baseline_habitat,
        "field_mortality_per_day": FIELD_MORTALITY_PER_DAY,
    }
    return [current[n] for n in NAMES]


def main() -> None:
    out = HERE / "results" / "neon_calibration.json"
    evaluator = Evaluator()
    initial = [PARAMETERS[n][0] for n in NAMES]
    shipped = adopted()
    if "--evaluate-only" in sys.argv:
        saved = json.loads(out.read_text())["parameters"]
        fitted = np.array([saved[n]["fitted"] for n in NAMES])
    else:
        fitted = search(evaluator, initial)
    report: Dict = {
        "train_sites": evaluator.train, "test_sites": evaluator.test,
        "parameters": {n: {"initial": PARAMETERS[n][0], "fitted": round(float(v), 4), "adopted": a}
                       for n, v, a in zip(NAMES, fitted, shipped)},
        "scores": {},
    }
    print("\nparameter                   initial    fitted   adopted")
    for n, v, a in zip(NAMES, fitted, shipped):
        print(f"  {n:<26}{PARAMETERS[n][0]:>8.3f}{v:>10.3f}{a:>10.3f}")
    for split, keys in (("train", evaluator.train), ("test", evaluator.test)):
        for label, theta in (("initial", initial), ("fitted", fitted), ("adopted", shipped)):
            report["scores"][f"{split}_{label}"] = evaluator.table(theta, keys)
    print("\nmedian rank correlation with night catch")
    print(f"  {'':<28}{'model':>8}{'temp':>8}{'abund|temp':>12}{'model, warm':>13}{'temp, warm':>12}")
    for name, table in report["scores"].items():
        for g in TRAP_GUILDS:
            t = table[g]
            print(f"  {name + ' ' + g + ' (' + str(t['sites']) + ')':<28}{t['model']:>+8.2f}"
                  f"{t['temperature']:>+8.2f}{t['abundance_given_temperature']:>+12.2f}"
                  f"{t['model_in_season']:>+13.2f}{t['temperature_in_season']:>+12.2f}")
    configure(shipped)  # leave the module as packaged
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
