"""Condense NEON mosquito trapping into one row per site, collection date and night/day.

Source: NEON "Mosquitoes sampled from CO2 traps" (DP1.10043.001, RELEASE-2026) as
cleaned in the neonDivData package (Li et al. 2022, Ecosphere 13:e4141; CC0):
47 sites, 2014-2024, CO2-baited CDC light traps, catch per trap-hour.

    git clone --depth 1 https://github.com/daijiang/neonDivData
    pip install pyreadr pandas
    python validation/neon_prepare.py neonDivData/data/data_mosquito.rda

Writes validation/data/neon_site_bouts.csv, neon_sites.csv and neon_plots.csv, plus a
per-trap table in validation/cache/. Only females are
counted. Traps that caught nothing count as zeros. `collected_utc` is the mean
collection time of the traps; each ran for `trap_hours` before that.

A fifth of the flood-type Aedes are identified only to genus, mostly at northern
sites where the species are hard to tell apart. They are shared between the snowmelt
and summer flood columns in the proportions of the identified Aedes caught at the
same site on the same date, or failing that in the same month, or at the site.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pyreadr

HERE = Path(__file__).resolve().parent

from taxonomy import SNOWMELT_AEDES, bite_weight, guild_of  # noqa: F401  (species lists live in taxonomy.py)


MIN_IDENTIFIED = 20   # identified individuals needed before their mix is trusted


def split_genus_only_aedes(frame: pd.DataFrame) -> pd.DataFrame:
    """Share Aedes identified only to genus between the snowmelt and summer flood guilds.

    The share going to snowmelt is that guild's share of the flood-type Aedes that were
    identified to species: at the same site and date if at least MIN_IDENTIFIED of
    them were, else at the site in that calendar month over all years, else at the
    site. With no identified Aedes at a site they stay summer flood.
    """
    is_aedes = frame["taxon_name"].astype(str).str.startswith("Aedes ")
    unknown = frame["taxon_name"].astype(str) == "Aedes sp."
    known = frame[is_aedes & ~unknown & frame["guild"].isin(["snowmelt", "floodwater"])].copy()
    known["n"] = known["value"] * known["trapHours"]
    known["n_snow"] = known["n"].where(known["guild"] == "snowmelt", 0.0)
    known["month"] = pd.to_datetime(known["date"]).dt.month

    share = pd.Series(float("nan"), index=frame.index[unknown])
    rows = frame.loc[unknown, ["siteID", "date"]].copy()
    rows["month"] = pd.to_datetime(rows["date"]).dt.month
    for keys in (["siteID", "date"], ["siteID", "month"], ["siteID"]):
        pool = known.groupby(keys)[["n", "n_snow"]].sum()
        pool = (pool["n_snow"] / pool["n"])[pool["n"] >= MIN_IDENTIFIED].rename("share")
        found = rows.join(pool, on=keys)["share"]
        share = share.fillna(found)
    share = share.fillna(0.0)

    snow = frame.loc[unknown].copy()
    snow["guild"] = "snowmelt"
    snow["value"] = snow["value"] * share
    frame = frame.copy()
    frame.loc[unknown, "value"] = frame.loc[unknown, "value"] * (1.0 - share)
    total = float(snow["value"].sum() + frame.loc[unknown, "value"].sum())
    print(f"Aedes identified only to genus: {100 * snow['value'].sum() / total:.0f} % assigned to snowmelt, "
          f"{100 * frame.loc[unknown, 'value'].sum() / total:.0f} % to summer flood")
    return pd.concat([frame, snow], ignore_index=True)


def main() -> None:
    frame = next(iter(pyreadr.read_r(sys.argv[1]).values()))
    frame = frame[(frame["sex"] == "F") | frame["taxon_id"].isna()].copy()
    frame = frame[frame["nightOrDay"].isin(["night", "day"])]
    frame["guild"] = frame["taxon_name"].map(guild_of)
    # Collection time is UTC; shift by longitude to get the local calendar date.
    local = frame["observation_datetime"] + pd.to_timedelta(frame["longitude"] / 15.0, unit="h")
    frame["date"] = local.dt.date
    sites = frame.groupby("siteID").agg(
        latitude=("latitude", "mean"), longitude=("longitude", "mean"), elevation=("elevation", "mean"),
        first=("date", "min"), last=("date", "max")).round(4).reset_index().rename(columns={"siteID": "site"})
    sites.to_csv(HERE / "data" / "neon_sites.csv", index=False)
    frame = split_genus_only_aedes(frame)

    keys = ["siteID", "date", "nightOrDay", "unique_sample_id"]
    per_trap = (frame.pivot_table(index=keys, columns="guild", values="value", aggfunc="sum", fill_value=0.0)
                .reindex(columns=["floodwater", "snowmelt", "culex", "container", "other"], fill_value=0.0))
    per_trap["floodwater"] += per_trap["snowmelt"]   # the guild total includes snowmelt species
    # The part of the standing-water guild that is genus Culex; the rest is marsh and
    # pond genera, mostly Coquillettidia perturbans.
    is_culex = frame["taxon_name"].astype(str).str.startswith("Culex ")
    per_trap["culex_genus"] = frame[is_culex].groupby(keys)["value"].sum().reindex(per_trap.index, fill_value=0.0)
    # The same two parts with each species weighted by how readily it bites people
    # (taxonomy.bite_weight): what the learned model is trained to predict.
    frame["bites"] = frame["value"] * frame["taxon_name"].map(bite_weight)
    standing = frame["guild"] == "culex"
    per_trap["bite_culex"] = frame[standing & is_culex].groupby(keys)["bites"].sum().reindex(per_trap.index, fill_value=0.0)
    per_trap["bite_marsh"] = frame[standing & ~is_culex].groupby(keys)["bites"].sum().reindex(per_trap.index, fill_value=0.0)
    per_trap["trap_hours"] = frame.groupby(keys)["trapHours"].first()
    per_trap["collected"] = frame.groupby(keys)["observation_datetime"].first().astype("int64")
    per_trap = per_trap.reset_index()

    bout_keys = ["siteID", "date", "nightOrDay"]
    bouts = per_trap.groupby(bout_keys).agg(
        n_traps=("unique_sample_id", "nunique"), trap_hours=("trap_hours", "mean"),
        collected_utc=("collected", "mean"),
        floodwater=("floodwater", "mean"), snowmelt=("snowmelt", "mean"), culex=("culex", "mean"),
        culex_genus=("culex_genus", "mean"), bite_culex=("bite_culex", "mean"), bite_marsh=("bite_marsh", "mean"),
        container=("container", "mean"), other=("other", "mean")).reset_index()
    bouts = bouts.rename(columns={"siteID": "site", "nightOrDay": "night_or_day"})
    unit = pd.Timedelta(1, frame["observation_datetime"].dt.unit)
    bouts["collected_utc"] = (pd.Timestamp(0) + bouts["collected_utc"].round() * unit).dt.strftime("%Y-%m-%dT%H:%M")
    for col in ("floodwater", "snowmelt", "culex", "culex_genus", "bite_culex", "bite_marsh", "container", "other",
                "trap_hours"):
        bouts[col] = bouts[col].round(4)
    bouts.to_csv(HERE / "data" / "neon_site_bouts.csv", index=False)

    # One row per trap sample, for the noise-ceiling and plot-level analyses. Too big
    # to commit, so it goes to the cache.
    meta = frame.groupby("unique_sample_id").agg(
        plot=("location_id", "first"), nlcd=("nlcdClass", "first"), latitude=("latitude", "first"),
        longitude=("longitude", "first"), elevation=("elevation", "first"))
    traps = per_trap.merge(meta, left_on="unique_sample_id", right_index=True)
    traps = traps.rename(columns={"siteID": "site", "nightOrDay": "night_or_day"}).drop(columns=["collected"])
    (HERE / "cache").mkdir(exist_ok=True)
    traps.round(5).to_csv(HERE / "cache" / "neon_traps.csv.gz", index=False)

    # One row per trap location: where it is, what it sits in, and its mean night catch.
    nights = traps[traps["night_or_day"] == "night"]
    plots = nights.groupby(["site", "plot"]).agg(
        nlcd=("nlcd", "first"), latitude=("latitude", "first"), longitude=("longitude", "first"),
        elevation=("elevation", "first"), night_samples=("unique_sample_id", "nunique"),
        floodwater=("floodwater", "mean"), snowmelt=("snowmelt", "mean"),
        culex=("culex", "mean"), culex_genus=("culex_genus", "mean")).round(4).reset_index()
    plots.to_csv(HERE / "data" / "neon_plots.csv", index=False)
    print(f"{len(plots)} trap locations; land cover:", plots["nlcd"].value_counts().head(8).to_dict())
    print(f"{len(bouts)} site-date-period rows, {len(sites)} sites, "
          f"{int(per_trap['unique_sample_id'].nunique())} trap samples")
    print(bouts.groupby("night_or_day")[["floodwater", "snowmelt", "culex", "container", "other"]].mean().round(3))


if __name__ == "__main__":
    main()
