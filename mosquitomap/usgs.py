"""Daily flow of the river beside a place, from US Geological Survey stream gauges.

Flood mosquitoes hatch on ground a rising river covers, and the river rises with
rain and snowmelt far upstream, which the weather at the place itself does not
show. The learned model reads the river's recent flow where a record is supplied
(learned.py). This module finds the gauge and fetches the record. United States
only; elsewhere, or where no gauge is near, the index runs as it did without one.

Source: USGS Water Data OGC API (api.waterdata.usgs.gov/ogcapi/v0) with automatic
fallback to legacy NWIS waterservices.usgs.gov (US government work, public domain).

Standard library only.
"""
from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from typing import Dict, List, Optional

SITES = "https://waterservices.usgs.gov/nwis/site/"
VALUES = "https://waterservices.usgs.gov/nwis/dv/"
OGC_BASE = "https://api.waterdata.usgs.gov/ogcapi/v0"
OGC_DAILY = f"{OGC_BASE}/collections/daily/items"
OGC_LOCATIONS = f"{OGC_BASE}/collections/monitoring-locations/items"
BOX = (0.40, 0.50)        # half-height and half-width of the search box in degrees: about 45 km
NEAR_KM = 25.0            # a gauge this close is preferred to a larger river further off
TRIES = 4                 # gauges tried before a place goes without
CUBIC_FEET = 0.0283168    # cubic metres in a cubic foot
USER_AGENT = "mosquitomap.us"


def _get(url: str, query: Dict[str, str], timeout: float = 120.0) -> bytes:
    full = f"{url}?{urllib.parse.urlencode(query)}" if query else url
    for attempt in range(4):
        try:
            request = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as err:
            if err.code in (400, 401, 403, 404, 429) or attempt == 3:
                raise
            time.sleep(4.0 * (attempt + 1))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(4.0 * (attempt + 1))
    return b""


def _table(text: str) -> List[Dict[str, str]]:
    """Rows of a tab-separated reply: a header line, a line of column widths, then the rows."""
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    if len(lines) < 3:
        return []
    names = lines[0].split("\t")
    return [dict(zip(names, line.split("\t"))) for line in lines[2:]]


def _km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return 111.0 * math.hypot(lat1 - lat2, (lon1 - lon2) * math.cos(math.radians(lat1)))


def gauges_nearby(lat: float, lon: float, first_year: int, last_year: int) -> List[Dict]:
    """Gauges with daily flow from ``first_year`` to ``last_year``: the nearest ring first, largest river first.

    The river that floods a town's bottomland is the one beside it, not a larger one
    an hour's drive away, so gauges within NEAR_KM are offered before the rest.
    """
    box = f"{lon - BOX[1]:.4f},{lat - BOX[0]:.4f},{lon + BOX[1]:.4f},{lat + BOX[0]:.4f}"
    try:
        rows = _table(_get(SITES, {"format": "rdb", "bBox": box, "siteType": "ST", "parameterCd": "00060",
                                   "hasDataTypeCd": "dv", "seriesCatalogOutput": "true", "siteStatus": "all"}).decode())
    except urllib.error.HTTPError:   # the service answers 404 when the box holds no gauge
        return []
    wanted_days = (date(last_year, 12, 31) - date(first_year, 1, 1)).days
    running = {}
    for r in rows:
        if r.get("parm_cd") != "00060" or r.get("data_type_cd") != "dv" or r.get("stat_cd") != "00003":
            continue
        if r["begin_date"][:4] > str(first_year) or r["end_date"][:4] < str(last_year):
            continue
        if int(r["count_nu"] or 0) < 0.8 * wanted_days:
            continue
        running[r["site_no"]] = r
    if not running:
        return []
    detail = _table(_get(SITES, {"format": "rdb", "sites": ",".join(sorted(running)), "siteOutput": "expanded"}).decode())
    found = []
    for d in detail:
        if not d.get("drain_area_va"):
            continue
        r = running[d["site_no"]]
        away = _km(lat, lon, float(r["dec_lat_va"]), float(r["dec_long_va"]))
        found.append({"gauge": d["site_no"], "name": r["station_nm"], "drainage_km2": round(float(d["drain_area_va"]) * 2.59),
                      "km": round(away, 1)})
    return sorted(found, key=lambda g: (g["km"] > NEAR_KM, -g["drainage_km2"]))


def daily_flow_ogc(gauge: str, first: date, last: date) -> Dict[date, float]:
    """Mean daily discharge (m^3/s) from the modern USGS Water Data OGC API."""
    loc_id = gauge if gauge.startswith("USGS-") else f"USGS-{gauge}"
    query = {
        "monitoring_location_id": loc_id,
        "parameter_code": "00060",
        "statistic_id": "00003",
        "time": f"{first.isoformat()}/{last.isoformat()}",
        "f": "json",
        "limit": "10000",
    }
    out: Dict[date, float] = {}
    url: Optional[str] = OGC_DAILY
    params: Optional[Dict[str, str]] = query
    for _ in range(10):   # cap pagination depth
        if url is None:
            break
        raw = _get(url, params) if params is not None else _get(url, {})
        reply = json.loads(raw)
        for feat in reply.get("features", []):
            props = feat.get("properties") or {}
            val = props.get("value")
            day_str = props.get("time") or ""
            if val is None or len(day_str) < 10:
                continue
            try:
                flow = float(val)
            except (TypeError, ValueError):
                continue
            if flow >= 0.0:
                out[date.fromisoformat(day_str[:10])] = round(flow * CUBIC_FEET, 3)
        next_link = next((lnk.get("href") for lnk in reply.get("links", []) if lnk.get("rel") == "next"), None)
        if not next_link:
            break
        url, params = next_link, None
    return out


def _daily_flow_legacy(gauge: str, first: date, last: date) -> Dict[date, float]:
    reply = json.loads(_get(VALUES, {"format": "json", "sites": gauge, "parameterCd": "00060", "statCd": "00003",
                                     "startDT": first.isoformat(), "endDT": last.isoformat()}))
    out: Dict[date, float] = {}
    for series in reply["value"]["timeSeries"]:
        for v in series["values"][0]["value"]:
            flow = float(v["value"])
            if flow >= 0.0:   # missing days are large negative numbers
                out[date.fromisoformat(v["dateTime"][:10])] = round(flow * CUBIC_FEET, 3)
    return out


def daily_flow(gauge: str, first: date, last: date, *, prefer_ogc: Optional[bool] = None) -> Dict[date, float]:
    """Mean flow of each day at a gauge, cubic metres a second. Days the gauge was out are absent.

    Supports both legacy NWIS ``waterservices.usgs.gov`` and the modern USGS Water Data OGC API
    (``api.waterdata.usgs.gov/ogcapi/v0``), automatically failing over when one endpoint is
    retired or unavailable. Set ``prefer_ogc=True`` or ``MOSQUITOMAP_USGS_OGC=1`` to query OGC first.
    """
    use_ogc = (os.environ.get("MOSQUITOMAP_USGS_OGC") == "1") if prefer_ogc is None else prefer_ogc
    primary = daily_flow_ogc if use_ogc else _daily_flow_legacy
    fallback = _daily_flow_legacy if use_ogc else daily_flow_ogc
    try:
        return primary(gauge, first, last)
    except Exception:
        return fallback(gauge, first, last)


def river_record(lat: float, lon: float, first_year: int, last_year: int,
                 earlier_years: int = 5, today: Optional[date] = None) -> Optional[Dict]:
    """The flow record of the main river near a place, or None if no gauge serves the years asked for.

    Returns {"gauge", "name", "km", "drainage_km2", "flow": {day: cubic metres a
    second}}. The record starts ``earlier_years`` before ``first_year`` so that a
    day's flow can be placed against what is normal for that river.
    """
    first = date(first_year - earlier_years, 1, 1)
    last = min(date(last_year, 12, 31), today or date.today())
    wanted_days = (last - date(first_year, 1, 1)).days
    for candidate in gauges_nearby(lat, lon, first_year, last_year)[:TRIES]:
        flow = daily_flow(candidate["gauge"], first, last)
        if sum(1 for day in flow if day.year >= first_year) >= 0.8 * wanted_days:   # the catalogue can promise more than is served
            return dict(candidate, flow=flow)
    return None


def fetch_recent(lat: float, lon: float, years: int = 8, today: Optional[date] = None) -> Optional[Dict]:
    """The river record a forecast needs: the last ``years`` years up to the latest day served."""
    now = today or date.today()
    recent = now - timedelta(days=30)   # a gauge that reported within the month is running
    return river_record(lat, lon, now.year - 3, recent.year, earlier_years=years - 3, today=now)
