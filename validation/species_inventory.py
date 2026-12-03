"""Which mosquito species do the town trap networks catch, and how does the model treat each?

The model sorts about 200 US species into five groups by where they breed, and
counts each trapped female as some fraction of a bite on a person
(validation/taxonomy.py). This lists the species the town networks actually caught
(fetch_vecdyn.py keeps a table of species totals for every dataset), ranked by how
much of the catch each is, with the group and the bite weight the model gives it.

A species' share is taken inside each network first and then averaged over the
networks, so one network with enormous catches does not decide the ranking. CO2
traps and unbaited light traps are both counted.

    python validation/fetch_vecdyn.py
    python validation/species_inventory.py

Writes validation/results/species_inventory.json: shares and counts of networks,
no trap positions.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict

from fetch_vecdyn import FOLDER, catalogue, host_seeking, light_only
from taxonomy import bite_weight, guild5, plain_name

HERE = Path(__file__).resolve().parent
MIN_CAUGHT = 2000      # a network with fewer mosquitoes on record is left out
PRESENT = 0.01         # a species counts as present in a network at 1 % of its catch


def by_network() -> Dict[str, Counter]:
    """Mosquitoes caught, by species, in each network's CO2 and light traps."""
    caught: Dict[str, Counter] = defaultdict(Counter)
    for e in catalogue():
        path = FOLDER / f"{e['dataset']}_species.csv"
        if not path.exists():
            continue
        with open(path, newline="") as handle:
            for r in csv.DictReader(handle):
                if host_seeking(r["method"]) or light_only(r["method"]):
                    name = " ".join(plain_name(r["species"]).replace("/", " ").split()[:2])
                    caught[e["network"]][name] += float(r["total"] or 0.0)
    return {name: counts for name, counts in caught.items() if sum(counts.values()) >= MIN_CAUGHT}


def main() -> None:
    networks = by_network()
    shares: Dict[str, Dict[str, float]] = defaultdict(dict)
    for network, counts in networks.items():
        total = sum(counts.values())
        for species, n in counts.items():
            shares[species][network] = n / total
    rows = []
    for species, found in shares.items():
        top = max(found, key=found.get)
        rows.append({"species": species, "group": guild5(species), "bite_weight": bite_weight(species),
                     "mean_share": sum(found.values()) / len(networks),
                     "networks_present": sum(1 for v in found.values() if v >= PRESENT),
                     "largest_in": top, "largest_share": found[top]})
    rows.sort(key=lambda r: -r["mean_share"])
    named = [r for r in rows if len(r["species"].split()) == 2 and not r["species"].split()[1].startswith(("spp", "sp.", "unknown"))
             and r["species"].split()[0] not in ("Unknown", "BLANK")]
    running, needed = 0.0, {}
    for k, r in enumerate(rows, 1):
        running += r["mean_share"]
        r["running_share"] = running
        for mark in (0.5, 0.9, 0.95):
            needed.setdefault(mark, k if running >= mark else None)
            if needed[mark] is None and running >= mark:
                needed[mark] = k
    groups = Counter()
    for r in rows:
        groups[r["group"]] += r["mean_share"]
    print(f"{len(networks)} networks, {len(named)} named species\n")
    print(f"{'species':<30}{'group':<11}{'bites per female':>17}{'share':>8}{'running':>9}{'networks':>10}   most of the catch at")
    for r in rows[:40]:
        print(f"{r['species']:<30}{r['group']:<11}{r['bite_weight']:>17.2f}{r['mean_share']:>8.1%}{r['running_share']:>9.1%}"
              f"{r['networks_present']:>10}   {r['largest_in'].split(',')[0]} ({r['largest_share']:.0%})")
    print("\nspecies needed for half, nine tenths and 95 % of the average catch: "
          + ", ".join(str(needed[m]) for m in (0.5, 0.9, 0.95)))
    print("share of the average catch by group: " + ", ".join(f"{g} {v:.1%}" for g, v in groups.most_common()))
    out = HERE / "results" / "species_inventory.json"
    out.write_text(json.dumps({"networks": len(networks), "named_species": len(named), "species_needed": needed,
                               "share_by_group": dict(groups), "species": rows}, indent=1) + "\n")
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
