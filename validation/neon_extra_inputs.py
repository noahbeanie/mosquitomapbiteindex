"""Would more weather inputs make the learned abundance model better?

The packaged trees see temperature, rain, snow, evaporation and day length. Reanalysis
also offers soil moisture, humidity, wind, sunshine, cloud and soil temperature. Each
group is added to the packaged inputs in turn and the trees are scored on held-out
sites exactly as in train_abundance.py. Nothing here changes the package.

Each variable enters as its mean over the trap evening and over the 7 and 28 days up
to it. The two shallow soil-moisture layers are also given relative to the site's own
5th-95th percentile range, which can be computed anywhere from a multi-year record.

    pip install numpy pandas scikit-learn
    python validation/fetch_neon_weather.py --extra
    python validation/neon_extra_inputs.py
"""
from __future__ import annotations

import json
import warnings
from datetime import date, timedelta
from typing import Dict, List, Tuple

import numpy as np

from neon_common import CACHE, HERE, load_sites
from train_abundance import FLOOR, TARGETS, build_table, evaluate, held_out

from mosquitomap import learned  # noqa: E402

VARIABLES = {
    "rh": "relative_humidity_2m_mean", "dew": "dew_point_2m_mean",
    "vpd": "vapour_pressure_deficit_max", "wind": "wind_speed_10m_mean",
    "rad": "shortwave_radiation_sum", "cloud": "cloud_cover_mean",
    "sm7": "soil_moisture_0_to_7cm_mean", "sm28": "soil_moisture_7_to_28cm_mean",
    "sm100": "soil_moisture_0_to_100cm_mean", "st": "soil_temperature_0_to_7cm_mean",
}
SLOW = ("sm100", "st", "cloud")   # no single-evening value for these
GROUPS = {
    "humidity": ("rh_", "dew_", "vpd_"),
    "wind": ("wind_",),
    "sunshine and cloud": ("rad_", "cloud_"),
    "soil moisture": ("sm7_", "sm28_", "sm100_"),
    "soil temperature": ("st_",),
}


def add_columns(table) -> List[str]:
    """Append the candidate inputs to the training table; returns their names."""
    series: Dict[str, Tuple[Dict[str, int], Dict[str, np.ndarray]]] = {}
    for site in table["site"].unique():
        daily = json.loads((CACHE / f"neon_daily_extra_{site}.json").read_text())["daily"]
        index = {day: i for i, day in enumerate(daily["time"])}
        series[site] = (index, {key: np.array([np.nan if v is None else v for v in daily[name]], float)
                                for key, name in VARIABLES.items()})
    # A trap collected on day d fished through the evening of d - 1.
    evenings = [(date.fromisoformat(d) - timedelta(days=1)).isoformat() for d in table["date"]]
    names: List[str] = []
    for key in VARIABLES:
        for days in ((7, 28) if key in SLOW else (1, 7, 28)):
            values = []
            for site, evening in zip(table["site"], evenings):
                index, arrays = series[site]
                i = index[evening]
                values.append(float(np.nanmean(arrays[key][max(0, i - days + 1): i + 1])))
            table[f"{key}_{days}"] = values
            names.append(f"{key}_{days}")
    for key in ("sm7", "sm28"):
        name = f"{key}_rel_7"
        table[name] = np.nan
        for site in table["site"].unique():
            low, high = np.nanpercentile(series[site][1][key], [5, 95])
            rows = table["site"] == site
            table.loc[rows, name] = (table.loc[rows, f"{key}_7"] - low) / max(high - low, 1e-6)
        names.append(name)
    return names


def main() -> None:
    warnings.filterwarnings("ignore")   # all-missing windows at a few sites
    table = build_table()
    names = add_columns(table)
    lats = {s.key: s.lat for s in load_sites()}
    variants: Dict[str, List[str]] = {"packaged inputs": []}
    for group, prefixes in GROUPS.items():
        variants[f"+ {group}"] = [n for n in names if n.startswith(prefixes)]
    variants["+ humidity, wind and sunshine"] = (variants["+ humidity"] + variants["+ wind"]
                                                 + variants["+ sunshine and cloud"])
    variants["+ all of them"] = names
    report: Dict = {"site_nights": len(table), "sites": int(table["site"].nunique()), "scores": {}}
    print(f"{len(table)} site-nights at {table['site'].nunique()} sites; held-out sites throughout\n")
    print(f"{'':<32}" + "".join(f"{g + ': within, warm, between':>36}" for g in TARGETS))
    for name, extra in variants.items():
        line = f"{name:<32}"
        report["scores"][name] = {}
        for guild in TARGETS:
            target = np.log(table[guild].to_numpy() + FLOOR)
            prediction = np.mean([held_out(table, guild, list(member) + extra, target)
                                  for member in learned.GUILD_MEMBERS[guild]], axis=0)
            s = evaluate(table, guild, prediction, lats)
            report["scores"][name][guild] = {k: s[k] for k in ("within_site", "warm_season", "between_sites")}
            line += f"{s['within_site']:>18.2f}{s['warm_season']:>9.2f}{s['between_sites']:>9.2f}"
        print(line)
    out = HERE / "results" / "neon_extra_inputs.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
