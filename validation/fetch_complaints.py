"""Download open mosquito complaint and landing-rate series used by the bite check.

    python validation/fetch_complaints.py

Only records with a mosquito-specific category, or a landing-rate count, are
kept. Daily or weekly counts are written to validation/cache/complaints/.
Personal fields (names, phones, emails, street addresses) are not stored.

Sources verified as openly downloadable without an account:
  New York City 311, complaint_type = Mosquitoes (2016-present)
  Baton Rouge MARC, type MOSQUITO or BOTH (2019-present)
  New Orleans 311, Mosquito Control / Mosquito Complaint
  Miami-Dade mosquito control completed service requests (dates only)
  Miami-Dade landing-rate table MSQViewLandingRate
  Chicago-area HLC (Uelmen et al. 2023), dated captures; already used for
  evening-peak timing, re-fetched here only to judge weekly scoring

Licences are recorded in the catalogue written beside the counts.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlencode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_common import CACHE, USER_AGENT, download, get_bytes  # noqa: E402

FOLDER = CACHE / "complaints"
PAGE = 50000


CATALOGUE = [
    {
        "id": "nyc",
        "place": "New York City",
        "kind": "311 complaints",
        "category": "complaint_type = Mosquitoes; descriptor = Large Number of Mosquitoes",
        "portal": "https://data.cityofnewyork.us",
        "datasets": ["76ig-c548 (2010-2019)", "erm2-nwe9 (2020-present)"],
        "license": "NYC Open Data Terms of Use; Open Data Law, no restriction on use of the data",
        "usable": True,
    },
    {
        "id": "baton_rouge",
        "place": "East Baton Rouge Parish",
        "kind": "mosquito control service requests",
        "category": "type = MOSQUITO or BOTH",
        "portal": "https://data.brla.gov/Government/Mosquito-and-Rodent-Service-Requests/bktv-u9ua",
        "datasets": ["bktv-u9ua"],
        "license": "Public Domain",
        "usable": True,
    },
    {
        "id": "new_orleans",
        "place": "New Orleans",
        "kind": "311 complaints",
        "category": "historic issue_type = Mosquito Control; later request_reason = Mosquito Complaint",
        "portal": "https://data.nola.gov",
        "datasets": ["3iz8-nghx (2012-2018)", "2jgv-pqrq (2012-present)"],
        "license": "CC0 1.0 on the current 311 dataset; historic file is public city open data",
        "usable": True,
        "notes": "January 2019 has a one-month spike of 2,481 Mosquito Complaint rows against single digits in neighbouring months; that month is dropped as a category artefact. Counts after 2019 are thin.",
    },
    {
        "id": "miami_dade_sr",
        "place": "Miami-Dade County",
        "kind": "mosquito control service requests",
        "category": "completed mosquito-control service requests",
        "portal": "https://gisweb.miamidade.gov/ArcGIS/rest/services/SolidWaste/MD_MosquitoControlSR/FeatureServer/2",
        "datasets": ["MD_MosquitoControlSR completed layer"],
        "license": "Miami-Dade County public GIS; no separate licence stated on the service",
        "usable": True,
    },
    {
        "id": "miami_dade_lrc",
        "place": "Miami-Dade County",
        "kind": "landing-rate counts",
        "category": "LandRate on trap/inspection activities",
        "portal": "https://gisweb.miamidade.gov/ArcGIS/rest/services/SolidWaste/MSQViewTrapCountsData/MapServer/4",
        "datasets": ["MSQViewLandingRate"],
        "license": "Miami-Dade County public GIS; no separate licence stated on the service",
        "usable": True,
    },
    {
        "id": "chicago_hlc",
        "place": "Northwest Mosquito Abatement District, Chicago suburbs",
        "kind": "human landing catch",
        "category": "dated HLC captures, Uelmen et al. 2023",
        "portal": "https://github.com/juel15401/Chicago-area-HLC",
        "datasets": ["HLC by mosquito.txt"],
        "license": "Paper CC BY 4.0; GitHub deposit has no separate licence file",
        "usable": False,
        "notes": "223 mosquitoes on 28 dates in 2018-2019. Already used for evening-peak timing. Too few dates for a weekly skill test.",
    },
]


def soda_pages(url: str, params: Dict[str, str]) -> Iterable[List[dict]]:
    offset = 0
    while True:
        query = dict(params)
        query["$limit"] = str(PAGE)
        query["$offset"] = str(offset)
        payload = json.loads(get_bytes(url + "?" + urlencode(query), timeout=120.0))
        if not payload:
            break
        yield payload
        if len(payload) < PAGE:
            break
        offset += PAGE
        time.sleep(0.4)


def parse_day(value: object) -> Optional[date]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value) / 1000.0, timezone.utc).date()
    text = str(value).strip()
    if not text:
        return None
    text = text.replace("Z", "")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text[:26], fmt).date()
        except ValueError:
            continue
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def write_daily(path: Path, counts: Dict[date, float], extra_header: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "count"] + (extra_header or []))
        for day in sorted(counts):
            writer.writerow([day.isoformat(), f"{counts[day]:.4f}".rstrip("0").rstrip(".")])


def write_rows(path: Path, header: List[str], rows: Iterable[Sequence]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def cached_daily(path: Path) -> Optional[Dict[str, object]]:
    if not path.exists() or path.stat().st_size < 20:
        return None
    days = []
    n = 0
    years: Counter = Counter()
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            day = date.fromisoformat(row["date"])
            days.append(day)
            n += int(float(row["count"]))
            years[day.year] += int(float(row["count"]))
    if not days:
        return None
    return {"n": n, "first": min(days).isoformat(), "last": max(days).isoformat(),
            "years": dict(sorted(years.items())), "cached": True}


def fetch_nyc() -> Dict[str, object]:
    cached = cached_daily(FOLDER / "nyc_daily.csv")
    if cached:
        return cached
    counts: Counter = Counter()
    years: Counter = Counter()
    for dataset in ("76ig-c548", "erm2-nwe9"):
        url = f"https://data.cityofnewyork.us/resource/{dataset}.json"
        params = {"$select": "created_date,complaint_type,descriptor",
                  "$where": "complaint_type='Mosquitoes'"}
        for page in soda_pages(url, params):
            for row in page:
                day = parse_day(row.get("created_date"))
                if day is None:
                    continue
                counts[day] += 1
                years[day.year] += 1
    write_daily(FOLDER / "nyc_daily.csv", counts)
    return {"n": int(sum(counts.values())), "first": min(counts).isoformat(),
            "last": max(counts).isoformat(), "years": dict(sorted(years.items()))}


def fetch_baton_rouge() -> Dict[str, object]:
    cached = cached_daily(FOLDER / "baton_rouge_daily.csv")
    if cached:
        return cached
    counts: Counter = Counter()
    years: Counter = Counter()
    types: Counter = Counter()
    url = "https://data.brla.gov/resource/bktv-u9ua.json"
    params = {"$select": "call_in_date,type",
              "$where": "type='MOSQUITO' OR type='BOTH'"}
    for page in soda_pages(url, params):
        for row in page:
            day = parse_day(row.get("call_in_date"))
            if day is None:
                continue
            counts[day] += 1
            years[day.year] += 1
            types[row.get("type") or ""] += 1
    write_daily(FOLDER / "baton_rouge_daily.csv", counts)
    return {"n": int(sum(counts.values())), "first": min(counts).isoformat(),
            "last": max(counts).isoformat(), "years": dict(sorted(years.items())),
            "types": dict(types)}


def fetch_new_orleans() -> Dict[str, object]:
    cached = cached_daily(FOLDER / "new_orleans_daily.csv")
    if cached:
        cached["dropped"] = "January 2019 Mosquito Complaint rows"
        return cached
    counts: Counter = Counter()
    years: Counter = Counter()
    # Historic file: mosquito-specific issue type.
    url = "https://data.nola.gov/resource/3iz8-nghx.json"
    params = {"$select": "ticket_created_date_time,issue_type",
              "$where": "issue_type='Mosquito Control'"}
    for page in soda_pages(url, params):
        for row in page:
            day = parse_day(row.get("ticket_created_date_time"))
            if day is None:
                continue
            counts[day] += 1
            years[day.year] += 1
    # Current file: keep only the mosquito-specific reason.
    url = "https://data.nola.gov/resource/2jgv-pqrq.json"
    params = {"$select": "date_created,request_type,request_reason",
              "$where": "request_reason='Mosquito Complaint'"}
    for page in soda_pages(url, params):
        for row in page:
            day = parse_day(row.get("date_created"))
            if day is None:
                continue
            if day.year == 2019 and day.month == 1:
                continue
            counts[day] += 1
            years[day.year] += 1
    write_daily(FOLDER / "new_orleans_daily.csv", counts)
    return {"n": int(sum(counts.values())), "first": min(counts).isoformat() if counts else None,
            "last": max(counts).isoformat() if counts else None,
            "years": dict(sorted(years.items())),
            "dropped": "January 2019 Mosquito Complaint rows"}


def arcgis_pages(url: str, params: Dict[str, str], page_size: int) -> Iterable[List[dict]]:
    offset = 0
    while True:
        query = dict(params)
        query.update(resultOffset=str(offset), resultRecordCount=str(page_size), f="json")
        payload = json.loads(get_bytes(url + "?" + urlencode(query), timeout=120.0))
        if payload.get("error"):
            raise RuntimeError(payload["error"])
        features = payload.get("features") or []
        if not features:
            break
        yield features
        if not payload.get("exceededTransferLimit") and len(features) < page_size:
            break
        offset += len(features)
        time.sleep(0.25)


def fetch_miami_sr() -> Dict[str, object]:
    cached = cached_daily(FOLDER / "miami_dade_sr_daily.csv")
    if cached:
        return cached
    counts: Counter = Counter()
    years: Counter = Counter()
    url = "https://gisweb.miamidade.gov/ArcGIS/rest/services/SolidWaste/MD_MosquitoControlSR/FeatureServer/2/query"
    params = {"where": "1=1", "outFields": "CREATEDDATE", "returnGeometry": "false"}
    for page in arcgis_pages(url, params, 2000):
        for feat in page:
            day = parse_day((feat.get("attributes") or {}).get("CREATEDDATE"))
            if day is None:
                continue
            counts[day] += 1
            years[day.year] += 1
    write_daily(FOLDER / "miami_dade_sr_daily.csv", counts)
    return {"n": int(sum(counts.values())), "first": min(counts).isoformat(),
            "last": max(counts).isoformat(), "years": dict(sorted(years.items()))}


def month_starts(first: date, last: date) -> List[date]:
    out = []
    day = date(first.year, first.month, 1)
    while day <= last:
        out.append(day)
        day = date(day.year + (day.month == 12), 1 if day.month == 12 else day.month + 1, 1)
    return out


def fetch_miami_lrc() -> Dict[str, object]:
    cached_rows = FOLDER / "miami_dade_lrc.csv"
    if cached_rows.exists() and cached_rows.stat().st_size > 100:
        rows = []
        with open(cached_rows, newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append((row["date"], row["trap"], int(row["land_rate"]),
                             row.get("activity") or "", row.get("status") or ""))
        years = Counter(date.fromisoformat(r[0]).year for r in rows)
        days = [date.fromisoformat(r[0]) for r in rows]
        return {"n": len(rows), "nonzero": sum(1 for r in rows if r[2] > 0),
                "first": min(days).isoformat(), "last": max(days).isoformat(),
                "years": dict(sorted(years.items())), "traps": len({r[1] for r in rows}),
                "cached": True}
    rows = []
    years: Counter = Counter()
    nonzero = 0
    url = "https://gisweb.miamidade.gov/ArcGIS/rest/services/SolidWaste/MSQViewTrapCountsData/MapServer/4/query"
    # This table rejects resultOffset and some resultRecordCount combinations.
    # Month windows stay under the 2,000-row transfer cap.
    for start in month_starts(date(2017, 2, 1), date.today()):
        end = date(start.year + (start.month == 12), 1 if start.month == 12 else start.month + 1, 1)
        where = f"ActivityDate >= DATE '{start.isoformat()}' AND ActivityDate < DATE '{end.isoformat()}'"
        query = {"where": where, "outFields": "TRAPID,LandRate,ActivityDate,Activity,STATUS", "f": "json"}
        payload = json.loads(get_bytes(url + "?" + urlencode(query), timeout=120.0))
        if payload.get("error"):
            raise RuntimeError(payload["error"])
        features = payload.get("features") or []
        if payload.get("exceededTransferLimit"):
            raise RuntimeError(f"Miami-Dade landing-rate month {start} exceeded transfer limit")
        for feat in features:
            attr = feat.get("attributes") or {}
            day = parse_day(attr.get("ActivityDate"))
            rate = attr.get("LandRate")
            trap = attr.get("TRAPID")
            if day is None or rate is None or not trap:
                continue
            rows.append((day.isoformat(), trap, int(rate), attr.get("Activity") or "",
                         attr.get("STATUS") or ""))
            years[day.year] += 1
            if int(rate) > 0:
                nonzero += 1
        time.sleep(0.2)
    write_rows(FOLDER / "miami_dade_lrc.csv",
               ["date", "trap", "land_rate", "activity", "status"], rows)
    daily_mean: Dict[date, List[float]] = defaultdict(list)
    for day, _trap, rate, _act, _status in rows:
        daily_mean[date.fromisoformat(day)].append(float(rate))
    write_daily(FOLDER / "miami_dade_lrc_daily.csv",
                {day: sum(vals) / len(vals) for day, vals in daily_mean.items()})
    days = [date.fromisoformat(r[0]) for r in rows]
    return {"n": len(rows), "nonzero": nonzero, "first": min(days).isoformat(),
            "last": max(days).isoformat(), "years": dict(sorted(years.items())),
            "traps": len({r[1] for r in rows})}


def fetch_chicago_hlc() -> Dict[str, object]:
    dest = FOLDER / "chicago_hlc_by_mosquito.csv"
    download("https://raw.githubusercontent.com/juel15401/Chicago-area-HLC/main/HLC%20by%20mosquito.txt",
             dest, pause_s=0.3)
    dates = []
    with open(dest, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            raw = row.get("Date") or row.get("\ufeffDate")
            if not raw:
                continue
            dates.append(datetime.strptime(raw, "%m/%d/%Y").date())
    return {"n": len(dates), "unique_dates": len(set(dates)),
            "first": min(dates).isoformat(), "last": max(dates).isoformat(),
            "scored_weekly": False,
            "reason": "28 collection dates over two summers; already used for evening-peak timing"}


def probe_rejected() -> List[Dict[str, object]]:
    """Record portals that were checked and did not yield a mosquito-specific series."""
    probes = []

    def add(place: str, url: str, finding: str) -> None:
        probes.append({"place": place, "url": url, "finding": finding, "usable": False})

    # Chicago 311: no mosquito request type.
    try:
        payload = json.loads(get_bytes(
            "https://data.cityofchicago.org/resource/v6vf-nfxy.json?"
            + urlencode({"$select": "sr_type,count(*)",
                         "$where": "upper(sr_type) like '%MOSQUITO%'",
                         "$group": "sr_type"}), timeout=90.0))
        add("Chicago", "https://data.cityofchicago.org/resource/v6vf-nfxy.json",
            "no 311 request type containing MOSQUITO" if not payload else str(payload)[:200])
    except Exception as err:
        add("Chicago", "https://data.cityofchicago.org", f"probe failed: {err}")

    try:
        payload = json.loads(get_bytes(
            "https://data.austintexas.gov/resource/xwdj-i9he.json?"
            + urlencode({"$select": "sr_type_desc,count(*)",
                         "$where": "upper(sr_type_desc) like '%MOSQUITO%'",
                         "$group": "sr_type_desc"}), timeout=90.0))
        add("Austin", "https://data.austintexas.gov/resource/xwdj-i9he.json",
            "no 311 type containing MOSQUITO" if not payload else str(payload)[:200])
    except Exception as err:
        add("Austin", "https://data.austintexas.gov", f"probe failed: {err}")

    try:
        payload = json.loads(get_bytes(
            "https://data.seattle.gov/resource/5ngg-rpne.json?"
            + urlencode({"$select": "webintakeservicerequests,count(*)",
                         "$where": "upper(webintakeservicerequests) like '%MOSQUITO%'",
                         "$group": "webintakeservicerequests"}), timeout=90.0))
        add("Seattle", "https://data.seattle.gov/resource/5ngg-rpne.json",
            "no customer-service type containing MOSQUITO" if not payload else str(payload)[:200])
    except Exception as err:
        add("Seattle", "https://data.seattle.gov", f"probe failed: {err}")

    try:
        payload = json.loads(get_bytes(
            "https://phl.carto.com/api/v2/sql?"
            + urlencode({"q": "SELECT service_name, count(*) FROM public_cases_fc "
                              "WHERE service_name ILIKE '%mosquito%' GROUP BY service_name"}),
            timeout=90.0))
        rows = payload.get("rows") or []
        add("Philadelphia", "https://phl.carto.com/api/v2/sql?q=public_cases_fc",
            "no service_name containing mosquito" if not rows else str(rows)[:200])
    except Exception as err:
        add("Philadelphia", "https://phl.carto.com", f"probe failed: {err}")

    add("Houston", "https://311.houstontx.gov/servicerequestdata.html",
        "2024 extract has no mosquito-specific Incident Case Type; mosquito strings appear only in free-text notes")
    add("Washington DC", "https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/ServiceRequests/FeatureServer",
        "S0311 is Rodent Inspection and Treatment; 2025 query for mosquito descriptions returned 0")
    add("Kansas City", "https://data.kcmo.org",
        "current and archive 311 queries for mosquito in type fields returned no rows")
    add("Minneapolis", "https://services.arcgis.com/afSMGVsC7QlRK1kZ/arcgis/rest/services/Public_311_2024/FeatureServer/0",
        "2023 and 2024 Public 311 layers returned 0 rows for mosquito in type/title/reason")
    add("Boston", "https://data.boston.gov/dataset/311-service-requests",
        "Mosquitoes (West Nile) is a real type: 9 complaints in 2023 and 15 in 2024; too thin for weekly skill")
    return probes


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    report = {"catalogue": CATALOGUE, "fetched": {}, "rejected": []}
    jobs = [
        ("nyc", fetch_nyc),
        ("baton_rouge", fetch_baton_rouge),
        ("new_orleans", fetch_new_orleans),
        ("miami_dade_sr", fetch_miami_sr),
        ("miami_dade_lrc", fetch_miami_lrc),
        ("chicago_hlc", fetch_chicago_hlc),
    ]
    for key, fn in jobs:
        print(f"fetching {key}...", flush=True)
        report["fetched"][key] = fn()
        print(f"  {report['fetched'][key]}", flush=True)
    print("probing rejected portals...", flush=True)
    report["rejected"] = probe_rejected()
    out = FOLDER / "catalogue.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
