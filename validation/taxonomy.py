"""Which mosquito species belong to which guild of the model.

Used wherever trap records name species: the NEON tables (neon_prepare.py) and the
mosquito-control-district records (florida_districts_test.py).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

# Aedes that breed in containers and tree holes; every other Aedes is floodwater.
CONTAINER_AEDES = {
    "aegypti", "albopictus", "triseriatus", "hendersoni", "japonicus", "atropalpus",
    "sierrensis", "epactius", "togoi", "notoscriptus", "zoosophus",
}
STANDING_WATER_GENERA = {"Culex", "Anopheles", "Coquillettidia", "Mansonia", "Culiseta", "Uranotaenia"}
# Univoltine Aedes hatching in snowmelt and spring woodland pools. They are part of the
# floodwater guild but are also reported separately. Multi-brood prairie rain-pool species
# (campestris, spencerii, flavescens; docs/SPECIES.md) are intentionally excluded so they
# classify as summer floodwater Aedes.
SNOWMELT_AEDES = {
    "abserratus", "aurifer", "canadensis", "cataphylla", "churchillensis",
    "communis", "decticus", "diantaeus", "euedes", "excrucians", "fitchii",
    "grossbecki", "hexodontus", "impiger", "implicatus", "increpitus", "intrudens",
    "mercurator", "nevadensis", "nigripes", "pionips", "provocans", "pullatus", "punctor",
    "rempeli", "riparius", "stimulans", "tahoensis", "ventrovittis",
}


# Other names the same genera are recorded under. Ochlerotatus is an older name for
# most floodwater Aedes; Melanoconion is a subgenus of Culex.
GENUS_SYNONYMS = {"Ochlerotatus": "Aedes", "Melanoconion": "Culex"}
NCBI_MAP_PATH = Path(__file__).resolve().parent / "data" / "ncbi_taxonomy_map.json"


def plain_name(name: object) -> str:
    """A name as recorded, with "genus Culex" / "Mansonia genus" read cleanly and old genus names updated.

    Some VecDyn uploads give a mosquito identified only to genus as "genus Culex"
    or "Mansonia genus" where others give "Culex spp."; unread, those went uncounted.
    """
    text = str(name).strip()
    if text.lower().startswith("genus "):
        text = text[6:].strip()
    if text.lower().endswith(" genus"):
        text = text[:-6].strip()
    genus, _, rest = text.partition(" ")
    return f"{GENUS_SYNONYMS.get(genus, genus)} {rest}".strip()


@lru_cache(maxsize=1)
def _ncbi_map() -> Dict[str, Dict[str, Optional[str]]]:
    if not NCBI_MAP_PATH.exists():
        return {}
    return json.loads(NCBI_MAP_PATH.read_text()).get("taxa", {})


def ncbi_term(name: object) -> Optional[str]:
    """Official NCBI Taxonomy ``<tax_id> <scientific name>`` for a mosquito taxon, if mapped."""
    raw = str(name).strip()
    taxa = _ncbi_map()
    hit = taxa.get(raw) or taxa.get(plain_name(raw))
    return hit.get("ncbi_term") if hit else None


def guild_of(name: object) -> str:
    parts = plain_name(name).split()
    if len(parts) == 0 or parts[0] == "nan":
        return "none"
    genus = parts[0]
    species = parts[1] if len(parts) > 1 else ""
    if genus == "Aedes":
        if species in CONTAINER_AEDES:
            return "container"
        return "snowmelt" if species in SNOWMELT_AEDES else "floodwater"
    if genus == "Psorophora":
        return "floodwater"
    if genus in STANDING_WATER_GENERA:
        return "culex"
    return "other"


def guild5(name: object) -> str:
    """The package's five guilds: guild_of with the standing-water genera split in two."""
    guild = guild_of(name)
    if guild != "culex":
        return guild
    return "culex" if plain_name(name).split()[0] == "Culex" else "marsh"


# How much one trapped female counts toward bites on people, relative to a flood or
# snowmelt Aedes. The index estimates bites from the mosquitoes that are about, and
# species differ in how readily they bite people far more than they differ in numbers.
#
# Measured [field]: a collector and a CO2 trap side by side for 38 nights (Vaidyanathan
# & Edman 1997). Per trapped female, Coquillettidia perturbans landed on the collector
# at 0.61 of the Aedes rate in the two hours after sunset and Culex salinarius at 0.78.
# With the model's time-of-day curves those become 0.93 and 1.2 over a whole night
# (validation/human_biting_test.py).
#
# From host records [field, direction only]: Cx. pipiens and Cx. restuans took 0.5 %
# and 0 % of their blood meals from people in Connecticut (Molaei et al. 2006) and were
# never caught on human bait where abundant (Jaenson 1988); Culiseta melanura feeds on
# birds, Cx. territans and Uranotaenia on frogs.
#
# Everything else is [assume]: other marsh genera as Coquillettidia; other Culex at a
# third of an Aedes, the value the model began with. Curated primary US PubMed HBI records
# auditing these species assumptions (Cx. quinquefasciatus, Cx. tarsalis, Cx. erythrothorax,
# Cx. erraticus, An. punctipennis, Cq. perturbans) live in validation/data/us_hbi_literature.json.
BITE_WEIGHT_GENUS = {"Aedes": 1.0, "Psorophora": 1.0, "Coquillettidia": 0.93, "Mansonia": 0.93,
                     "Anopheles": 0.93, "Culex": 0.31, "Culiseta": 0.31, "Uranotaenia": 0.0}
BITE_WEIGHT_SPECIES = {"Culex salinarius": 1.2, "Culex pipiens": 0.03, "Culex restuans": 0.03,
                       "Culex territans": 0.0, "Culex stigmatosoma": 0.02, "Culex peccator": 0.02,
                       "Culiseta melanura": 0.02, "Culiseta morsitans": 0.02, "Culiseta inornata": 0.02}


def bite_weight(name: object) -> float:
    """Bites on people per trapped female, relative to an Aedes."""
    parts = plain_name(name).replace("/", " ").split()
    if not parts:
        return 0.0
    species = " ".join(parts[:2])
    if species in BITE_WEIGHT_SPECIES:
        return BITE_WEIGHT_SPECIES[species]
    return BITE_WEIGHT_GENUS.get(parts[0], 0.0)
