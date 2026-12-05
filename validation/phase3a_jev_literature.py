"""Phase 3A: TypeSafe Jev Structured Triage of 57 PubMed Mosquito HBI & Diel Studies.

Runs one bundled text-only TypeSafe Jev call per PubMed abstract (zero image tokens,
~$0.01 total for 57 papers) to identify field-grounded US/North American studies reporting:
  1. Quantitative vertebrate blood-meal shares (HBI / mammal vs avian %)
  2. Side-by-side human landing (HLC) vs CO2-trap ratios
  3. Hourly / crepuscular biting or landing activity timing

Outputs validation/results/phase3a_jev_literature_triage.json with every paper's
calibrated probabilities and prints the highest-evidence papers for human/code audit.

Usage:
    .venv/bin/python validation/phase3a_jev_literature.py
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import score_points_habitat as sph  # noqa: E402

IN_PATH = ROOT / "tmp_pubmed_p3a" / "abstracts.json"
OUT_PATH = HERE / "results" / "phase3a_jev_literature_triage.json"

QUESTIONS = {
    "is_north_america": {
        "type": "noul",
        "instructions": "Was this field study conducted in the United States or Canada?",
        "criteria": {
            "true": "Mosquito sampling took place in one or more US states or Canadian provinces.",
            "false": "Study took place outside North America (Europe, Asia, Africa, South America) or is purely laboratory/review.",
        },
    },
    "has_quant_hbi": {
        "type": "noul",
        "instructions": "Does `abstract` report quantitative field blood-meal host percentages (human, mammal, or avian shares) for named mosquito species?",
        "criteria": {
            "true": "Gives specific numerical percentages or counts of human, mammalian, or avian blood meals from field-collected mosquitoes.",
            "false": "No quantitative field blood-meal host percentages are reported in the abstract.",
        },
    },
    "has_paired_hlc_co2": {
        "type": "noul",
        "instructions": "Does `abstract` compare human landing / human bait catches against CO2-baited light or BG traps in the field?",
        "criteria": {
            "true": "Reports side-by-side human landing/bait catches alongside CO2-baited mosquito traps.",
            "false": "Does not compare human landing/bait catches with CO2 traps.",
        },
    },
    "has_hourly_diel": {
        "type": "noul",
        "instructions": "Does `abstract` report hourly, sunset-relative, or diel (day/dusk/night/dawn) biting or landing timing for mosquitoes?",
        "criteria": {
            "true": "Reports time-of-day biting/landing peaks, crepuscular vs nocturnal curves, or hourly catches.",
            "false": "Does not report time-of-day or diel biting/landing activity patterns.",
        },
    },
    "human_feeding_band": {
        "type": "choice",
        "instructions": "If `abstract` reports a human blood-meal percentage (HBI) for a focal Culex/Anopheles/Aedes/Psorophora species, which band does it fall into?",
        "criteria": {
            "very_low_lt2pct": "Reported human blood-meal share is under 2% (primarily bird, reptile, amphibian, or non-human mammal).",
            "low_2_to_15pct": "Reported human blood-meal share is roughly 2% to 15%.",
            "moderate_15_to_40pct": "Reported human blood-meal share is roughly 15% to 40%.",
            "high_gt40pct": "Reported human blood-meal share exceeds 40% (strongly anthropophilic).",
            "not_reported": "No quantitative human blood-meal percentage is given in the abstract.",
        },
    },
    "calibration_value": {
        "type": "score",
        "instructions": "How directly useful is this paper for calibrating US mosquito human-biting weights or time-of-day biting curves?",
        "criteria": [
            "Irrelevant (laboratory genetics, insecticide assay, or non-North American vector without quantitative rates)",
            "Background context only (mentions host feeding or biting qualitatively without usable numbers)",
            "Useful quantitative field data (US/NA blood-meal shares or diel timing for relevant genera)",
            "Gold-standard calibration data (quantitative US/NA human HBI, paired HLC vs CO2 ratios, or hourly landing curves for key Culex/Anopheles/Aedes/Psorophora species)",
        ],
    },
}


def call_jev_text(api_key: str, rec: Dict) -> Dict:
    req_obj = {
        "model": sph.TYPESAFE_MODEL,
        "state": {
            "pmid": str(rec.get("pmid", "")),
            "title": rec.get("title") or "",
            "journal": rec.get("journal") or "",
            "pubdate": rec.get("pubdate") or "",
            "abstract": (rec.get("abstract") or "")[:3500],
        },
        "questions": QUESTIONS,
    }
    body = json.dumps(req_obj).encode("utf-8")
    req = urllib.request.Request(
        sph.TYPESAFE_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    last_exc = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            ans = res.get("answers") or {}
            return {
                "pmid": str(rec.get("pmid", "")),
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{rec.get('pmid', '')}/",
                "title": rec.get("title") or "",
                "journal": rec.get("journal") or "",
                "pubdate": rec.get("pubdate") or "",
                "is_north_america": round(float((ans.get("is_north_america") or {}).get("noul", 0.0)), 3),
                "has_quant_hbi": round(float((ans.get("has_quant_hbi") or {}).get("noul", 0.0)), 3),
                "has_paired_hlc_co2": round(float((ans.get("has_paired_hlc_co2") or {}).get("noul", 0.0)), 3),
                "has_hourly_diel": round(float((ans.get("has_hourly_diel") or {}).get("noul", 0.0)), 3),
                "human_feeding_band": (ans.get("human_feeding_band") or {}).get("choice"),
                "calibration_value": round(float((ans.get("calibration_value") or {}).get("score", 0.0)), 3),
                "tokens_in": int((res.get("usage") or {}).get("input_tokens", 0)),
                "abstract": rec.get("abstract") or "",
            }
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise last_exc


def main() -> None:
    api_key = sph.load_typesafe_key()
    if not api_key:
        raise SystemExit("TYPESAFE_API_KEY not set")
    raw: List[Dict] = json.loads(IN_PATH.read_text())
    valid = [r for r in raw if r.get("title") and r.get("abstract")]
    print(f"Triaging {len(valid)}/{len(raw)} PubMed abstracts with TypeSafe Jev...", flush=True)

    rows: List[Dict] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(call_jev_text, api_key, r) for r in valid]
        for f in as_completed(futs):
            try:
                rows.append(f.result())
            except Exception as exc:
                print(f"  ERR: {exc}", flush=True)

    rows.sort(key=lambda r: (-r["calibration_value"], -r["is_north_america"]))
    tot_tok = sum(r["tokens_in"] for r in rows)
    OUT_PATH.write_text(json.dumps({"count": len(rows), "total_input_tokens": tot_tok, "papers": rows}, indent=2) + "\n")
    print(f"Scored {len(rows)} papers ({tot_tok:,} input tokens). Top high-evidence papers:\n", flush=True)
    for r in rows[:22]:
        if r["calibration_value"] < 1.8:
            break
        flags = []
        if r["is_north_america"] >= 0.5:
            flags.append("NA")
        if r["has_quant_hbi"] >= 0.5:
            flags.append(f"HBI({r['human_feeding_band']})")
        if r["has_paired_hlc_co2"] >= 0.5:
            flags.append("HLC/CO2")
        if r["has_hourly_diel"] >= 0.5:
            flags.append("DIEL")
        print(f"  [{r['calibration_value']:.2f}] PMID {r['pmid']} ({r['pubdate'][:4]}) {' '.join(flags)}")
        print(f"         {r['title'][:110]}")


if __name__ == "__main__":
    main()
