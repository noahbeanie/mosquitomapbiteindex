"""Parsers and rank scores for held-out US container-Aedes trap series.

Standard library only. The frozen model is applied by container_heldout_test.py.
Raw downloads stay in validation/cache/, which is not committed.
"""
from __future__ import annotations

import csv
import math
import zipfile
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET

from stdlib_stats import mean, median, spearman

MIN_PERIODS = 8
MIN_SEASON_PERIODS = 6
MIN_YEARS = 4
MIN_CALENDAR_YEARS = 3
WARM_MONTHS = (6, 7, 8, 9)
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def parse_iso_day(text: str) -> Optional[date]:
    text = (text or "").strip()
    if not text:
        return None
    text = text.replace("T", " ")[:10]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def parse_dmy(text: str) -> Optional[date]:
    """Marathon dates are day/month/year, including mixed zero-padding."""
    text = (text or "").strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return parse_iso_day(text)


def parse_mdy(text: str) -> Optional[date]:
    text = (text or "").strip()
    for fmt in ("%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def parse_float(text: object) -> Optional[float]:
    if text is None:
        return None
    raw = str(text).strip()
    if raw == "" or raw.upper() in {"NA", "NAN", "NONE", "ND", "."}:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def excel_serial_day(value: object) -> Optional[date]:
    number = parse_float(value)
    if number is None:
        return parse_iso_day(str(value or ""))
    # Excel's 1900 date system, matching the Baltimore workbook.
    return date(1899, 12, 30) + timedelta(days=int(number))


def iso_week_key(day: date) -> Tuple[int, int]:
    iso = day.isocalendar()
    return int(iso[0]), int(iso[1])


def week_bounds(year: int, week: int) -> Tuple[date, date]:
    start = date.fromisocalendar(year, week, 1)
    return start, start + timedelta(days=6)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def _xlsx_shared_strings(archive: zipfile.ZipFile) -> List[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    out = []
    for item in root.findall("m:si", NS):
        out.append("".join((node.text or "") for node in item.findall(".//m:t", NS)))
    return out


def _xlsx_cell(cell: ET.Element, shared: Sequence[str]) -> str:
    kind = cell.attrib.get("t")
    value = cell.find("m:v", NS)
    if value is None:
        inline = cell.find("m:is", NS)
        if inline is None:
            return ""
        return "".join((node.text or "") for node in inline.findall(".//m:t", NS))
    text = value.text or ""
    if kind == "s":
        return shared[int(text)]
    return text


def read_xlsx_sheet(path: Path, sheet: str = "xl/worksheets/sheet1.xml") -> List[List[str]]:
    with zipfile.ZipFile(path) as archive:
        shared = _xlsx_shared_strings(archive)
        root = ET.fromstring(archive.read(sheet))
    rows = []
    for row in root.findall("m:sheetData/m:row", NS):
        rows.append([_xlsx_cell(cell, shared) for cell in row.findall("m:c", NS)])
    return rows


def xlsx_sheet_map(path: Path) -> Dict[str, str]:
    """Sheet name to worksheet path."""
    with zipfile.ZipFile(path) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    rel_ns = {"r": "http://schemas.openxmlformats.org/package/2006/relationships"}
    targets = {}
    for rel in rels.findall("r:Relationship", rel_ns):
        targets[rel.attrib["Id"]] = rel.attrib["Target"]
    out = {}
    for sheet in workbook.findall("m:sheets/m:sheet", NS):
        rid = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        target = targets[rid]
        if not target.startswith("xl/"):
            target = "xl/" + target.lstrip("/")
        out[sheet.attrib["name"]] = target
    return out


def aggregate_norfolk_bg(rows: Iterable[Dict[str, str]]) -> List[Dict[str, object]]:
    """Weekly Ae. albopictus per recorded BG-Sentinel collection.

    A collection is a date and a coordinate rounded to 0.001 degree. Missing
    albopictus on a recorded collection is a zero. Unrecorded empty traps are
    absent. Street addresses are not kept. Years before 2015 are dropped.
    """
    collections: Dict[Tuple[date, str], Dict[str, float]] = {}
    for row in rows:
        trap = " ".join((row.get("trap_type") or "").split()).lower()
        if trap != "bg sentinel":
            continue
        day = parse_iso_day(row.get("date") or "")
        lat, lon = parse_float(row.get("latitude")), parse_float(row.get("longitude"))
        if day is None or lat is None or lon is None or day.year < 2015:
            continue
        key = (day, f"{lat:.3f},{lon:.3f}")
        block = collections.setdefault(key, {"albopictus": 0.0, "aegypti": 0.0})
        species = " ".join((row.get("mosquito_species") or "").split())
        count = parse_float(row.get("number_of_mosquitos_collected")) or 0.0
        if count <= 0:
            continue
        if species == "Aedes albopictus":
            block["albopictus"] += count
        elif species == "Aedes aegypti":
            block["aegypti"] += count
    nights: Dict[date, List[Dict[str, float]]] = defaultdict(list)
    for (day, _loc), counts in collections.items():
        nights[day].append(counts)
    weekly: Dict[Tuple[int, int], List[Dict[str, float]]] = defaultdict(list)
    for day, items in nights.items():
        weekly[iso_week_key(day)].append({
            "day": day,
            "albopictus": mean([item["albopictus"] for item in items]),
            "aegypti": mean([item["aegypti"] for item in items]),
            "collections": float(len(items)),
        })
    out = []
    for (year, week), items in sorted(weekly.items()):
        start, end = week_bounds(year, week)
        out.append({
            "year": year,
            "week": week,
            "month": items[0]["day"].month,
            "start": start,
            "end": end,
            "obs": mean([item["albopictus"] for item in items]),
            "aegypti": mean([item["aegypti"] for item in items]),
            "n_collections": sum(item["collections"] for item in items),
        })
    return out


def aggregate_chicago(rows: Iterable[Dict[str, str]]) -> List[Dict[str, object]]:
    out = []
    for row in rows:
        start = parse_iso_day(row.get("week_start") or "")
        end = parse_iso_day(row.get("week_end") or "")
        females = parse_float(row.get("female"))
        if start is None or end is None or females is None:
            continue
        year, week = iso_week_key(start)
        out.append({
            "year": int(row.get("season_year") or year),
            "week": int(row.get("week") or week),
            "month": start.month,
            "start": start,
            "end": end,
            "obs": females,
        })
    out.sort(key=lambda r: (int(r["year"]), int(r["week"])))
    return out


def aggregate_key_west(path: Path) -> List[Dict[str, object]]:
    rows = read_xlsx_sheet(path)
    if not rows or rows[0][:4] != ["YEAR", "WEEK", "NAME", "AAEG(f)"]:
        raise ValueError("unexpected Key West header")
    buckets: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    for row in rows[1:]:
        if len(row) < 4:
            continue
        year, week = parse_float(row[0]), parse_float(row[1])
        females = parse_float(row[3])
        if year is None or week is None or females is None:
            continue
        buckets[(int(year), int(week))].append(females)
    out = []
    for (year, week), values in sorted(buckets.items()):
        try:
            start, end = week_bounds(year, week)
        except ValueError:
            continue
        out.append({
            "year": year,
            "week": week,
            "month": start.month,
            "start": start,
            "end": end,
            "obs": mean(values),
            "n_traps": float(len(values)),
        })
    return out


def aggregate_marathon_bg(path: Path) -> List[Dict[str, object]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        rows = list(csv.reader(handle))
    buckets: Dict[Tuple[int, int], List[Tuple[date, float, float]]] = defaultdict(list)
    for row in rows[2:]:
        if len(row) < 14 or row[5] != "BG Trap":
            continue
        day = parse_dmy(row[7])
        aegypti = parse_float(row[10])
        albopictus = parse_float(row[13])
        if day is None or aegypti is None:
            continue
        year, week = iso_week_key(day)
        buckets[(year, week)].append((day, aegypti, 0.0 if albopictus is None else albopictus))
    out = []
    for (year, week), items in sorted(buckets.items()):
        start, end = week_bounds(year, week)
        out.append({
            "year": year,
            "week": week,
            "month": items[0][0].month,
            "start": start,
            "end": end,
            "obs": mean([item[1] for item in items]),
            "albopictus": mean([item[2] for item in items]),
            "n_traps": float(len(items)),
        })
    return out


def aggregate_brownsville(rows: Iterable[Dict[str, str]]) -> List[Dict[str, object]]:
    buckets: Dict[Tuple[int, int], List[Tuple[date, float, float]]] = defaultdict(list)
    for row in rows:
        day = parse_mdy(row.get("Date") or "")
        aegypti = parse_float(row.get("y_aeg"))
        albopictus = parse_float(row.get("y_albo"))
        if day is None or aegypti is None or albopictus is None:
            continue
        year, week = iso_week_key(day)
        buckets[(year, week)].append((day, aegypti, albopictus))
    out = []
    for (year, week), items in sorted(buckets.items()):
        start, end = week_bounds(year, week)
        aegypti = mean([item[1] for item in items])
        albopictus = mean([item[2] for item in items])
        out.append({
            "year": year,
            "week": week,
            "month": items[0][0].month,
            "start": start,
            "end": end,
            "obs": aegypti + albopictus,
            "aegypti": aegypti,
            "albopictus": albopictus,
            "n_traps": float(len(items)),
        })
    return out


def aggregate_baltimore(path: Path) -> List[Dict[str, object]]:
    sheets = xlsx_sheet_map(path)
    buckets: Dict[Tuple[int, int], List[Tuple[date, float]]] = defaultdict(list)
    for name, sheet in sheets.items():
        if not name.isdigit():
            continue
        rows = read_xlsx_sheet(path, sheet)
        if not rows:
            continue
        header = rows[0]
        try:
            date_i = header.index("date")
            female_i = header.index("fem.aeal")
        except ValueError as err:
            raise ValueError(f"Baltimore sheet {name} missing columns") from err
        for row in rows[1:]:
            if max(date_i, female_i) >= len(row):
                continue
            day = excel_serial_day(row[date_i])
            females = parse_float(row[female_i])
            if day is None or females is None:
                continue
            year, week = iso_week_key(day)
            buckets[(year, week)].append((day, females))
    out = []
    for (year, week), items in sorted(buckets.items()):
        start, end = week_bounds(year, week)
        out.append({
            "year": year,
            "week": week,
            "month": items[0][0].month,
            "start": start,
            "end": end,
            "obs": mean([item[1] for item in items]),
            "n_traps": float(len(items)),
        })
    return out


def period_mean(days: Sequence[date], values: Sequence[Optional[float]], start: date, end: date
                ) -> Optional[float]:
    picked = [v for d, v in zip(days, values) if v is not None and start <= d <= end]
    if not picked:
        return None
    return sum(picked) / len(picked)


def calendar_baseline(periods: Sequence[Dict[str, object]]) -> List[Optional[float]]:
    """Leave-one-year-out mean observed value for the same week of the year."""
    by_week: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for row in periods:
        by_week[int(row["week"])].append((int(row["year"]), float(row["obs"])))
    out: List[Optional[float]] = []
    for row in periods:
        others = [obs for year, obs in by_week[int(row["week"])] if year != int(row["year"])]
        if len({year for year, _obs in by_week[int(row["week"])] if year != int(row["year"])}) < MIN_CALENDAR_YEARS:
            out.append(None)
        else:
            out.append(mean(others))
    return out


def beyond_calendar(periods: Sequence[Dict[str, object]], pred_key: str) -> float:
    keyed_obs = {(int(p["year"]), int(p["week"])): float(p["obs"]) for p in periods}
    keyed_pred = {(int(p["year"]), int(p["week"])): float(p[pred_key]) for p in periods}
    keys = sorted(keyed_obs)
    log_obs = {k: math.log(keyed_obs[k] + 0.1) for k in keys}
    log_pred = {k: math.log(max(keyed_pred[k], 0.0) + 0.01) for k in keys}
    xs, ys = [], []
    for key in keys:
        year, week = key
        others = [k for k in keys if k[1] == week and k[0] != year]
        if len({k[0] for k in others}) < MIN_CALENDAR_YEARS:
            continue
        xs.append(log_obs[key] - mean([log_obs[k] for k in others]))
        ys.append(log_pred[key] - mean([log_pred[k] for k in others]))
    if len(xs) < MIN_PERIODS:
        return float("nan")
    return spearman(xs, ys)


def score_series(periods: Sequence[Dict[str, object]], pred_key: str) -> Dict[str, object]:
    usable = [p for p in periods if p.get(pred_key) is not None]
    obs = [float(p["obs"]) for p in usable]
    pred = [float(p[pred_key]) for p in usable]
    warm = [p for p in usable if int(p["month"]) in WARM_MONTHS]
    by_season: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    season_obs: Dict[int, List[float]] = defaultdict(list)
    season_pred: Dict[int, List[float]] = defaultdict(list)
    for row in usable:
        by_season[int(row["year"])].append((float(row["obs"]), float(row[pred_key])))
        if int(row["month"]) in WARM_MONTHS:
            season_obs[int(row["year"])].append(float(row["obs"]))
            season_pred[int(row["year"])].append(float(row[pred_key]))
    season_rhos = []
    for pairs in by_season.values():
        if len(pairs) < MIN_SEASON_PERIODS:
            continue
        rho = spearman([a for a, _ in pairs], [b for _, b in pairs])
        if rho == rho:
            season_rhos.append(rho)
    years = sorted(y for y in season_obs if len(season_obs[y]) >= 2 and y in season_pred)
    between = float("nan")
    if len(years) >= MIN_YEARS:
        between = spearman([mean(season_obs[y]) for y in years], [mean(season_pred[y]) for y in years])
    return {
        "n": float(len(usable)),
        "timing": spearman(obs, pred) if len(obs) >= MIN_PERIODS else float("nan"),
        "warm_season": spearman([float(p["obs"]) for p in warm], [float(p[pred_key]) for p in warm])
        if len(warm) >= MIN_PERIODS else float("nan"),
        "within_season_median": median(season_rhos) if season_rhos else float("nan"),
        "between_years": between,
        "between_years_n": float(len(years)),
        "beyond_calendar": beyond_calendar(usable, pred_key),
        "mean_obs": mean(obs) if obs else float("nan"),
    }


def score_calendar(periods: Sequence[Dict[str, object]]) -> Dict[str, object]:
    baseline = calendar_baseline(periods)
    scored = []
    for row, value in zip(periods, baseline):
        if value is None:
            continue
        item = dict(row)
        item["calendar"] = value
        scored.append(item)
    return score_series(scored, "calendar")
