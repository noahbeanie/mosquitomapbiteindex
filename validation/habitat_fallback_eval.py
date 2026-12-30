"""Evaluate a free public-data stand-in for the offline Jev habitat priors.

    python validation/habitat_fallback_eval.py --fetch
    python validation/habitat_fallback_eval.py --evaluate

Features, all public domain or commercially usable with attribution:
  - USFWS National Wetlands Inventory, 3 km
  - USGS NLCD annual land cover, 3 km
  - ESA WorldCover 2021, 3 km (CC BY 4.0)
  - USGS MIrAD-US 2017 irrigated agriculture, 3 km (CC0)
  - JRC Global Surface Water occurrence, 3 km, where a tile is already cached

The shipped model is not changed. A fallback is recommended only if it
reconstructs the existing 333 Jev scores well enough to preserve the wetland
and oasis gates, and if applying it would be expected to help held-out towns.
"""
from __future__ import annotations

import csv
import json
import math
import struct
import sys
import time
import urllib.parse
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import cog  # noqa: E402
import fetch_land_cover as worldcover  # noqa: E402
from mosquitomap import habitat  # noqa: E402
from stdlib_stats import mean, median, spearman  # noqa: E402

CACHE = HERE / "cache" / "habitat_fallback"
FEATURE_CSV = CACHE / "public_features.csv"
OUT = HERE / "results" / "habitat_fallback_eval.json"
REPORT = HERE / "results" / "habitat_fallback_eval.md"
PRIORS = ROOT / "mosquitomap" / "data" / "habitat_priors.json"
SITE_POINTS = HERE / "data" / "site_points.json"
CA_POINTS = HERE / "data" / "ca_county_population_points.csv"
MIRAD_TIF = CACHE / "mirad250m_17v4" / "mirad250_17v4.tif"
NWI_URL = "https://fwspublicservices.wim.usgs.gov/wetlandsmapservice/rest/services/Wetlands/MapServer/0/query"
NLCD_EXPORT = ("https://di-nlcd.img.arcgis.com/arcgis/rest/services/"
               "USA_NLCD_Annual_LandCover/ImageServer/exportImage")
RADIUS_M = 3000
NWI_TYPES = {
    "Freshwater Emergent Wetland": "emergent",
    "Freshwater Forested/Shrub Wetland": "forested",
    "Freshwater Pond": "pond",
    "Lake": "lake",
    "Riverine": "riverine",
    "Estuarine and Marine Wetland": "tidal",
    "Estuarine and Marine Deepwater": "sea",
}
NLCD_GROUPS = {
    "water": {11, 12},
    "developed": {21, 22, 23, 24},
    "barren": {31},
    "forest": {41, 42, 43},
    "shrub": {51, 52},
    "grass": {71, 72, 73, 74},
    "pasture": {81},
    "crop": {82},
    "woody_wetland": {90},
    "emergent_wetland": {95},
}
JEV_FIELDS = ("wet", "oasis", "arid", "tidal", "canals", "ret_ponds", "urban")
USER_AGENT = "mosquitomap-validation/1.0 (research; https://github.com/noahbeanie/mosquitomapbiteindex)"


class LocalTiff:
    """Minimal local GeoTIFF reader for 8-bit tiled LZW or uncompressed rasters."""

    def __init__(self, path: Path):
        self.buf = path.read_bytes()
        self.e = "<" if self.buf[:2] == b"II" else ">"
        magic = struct.unpack(self.e + "H", self.buf[2:4])[0]
        if magic != 42:
            raise RuntimeError(f"unsupported TIFF magic in {path}")
        off = struct.unpack(self.e + "I", self.buf[4:8])[0]
        self.ifd = self._ifd(off)
        self.info = {
            "width": self.val(256)[0],
            "height": self.val(257)[0],
            "bits": self.val(258)[0],
            "comp": self.val(259, (1,))[0],
            "tw": (self.val(322) or (None,))[0],
            "th": (self.val(323) or (None,))[0],
            "scale": self.val(33550),
            "tie": self.val(33922),
        }
        self._tiles: Dict[Tuple[int, int], np.ndarray] = {}

    def _ifd(self, off: int) -> Dict:
        n = struct.unpack(self.e + "H", self.buf[off:off + 2])[0]
        tags = {}
        p = off + 2
        types = {1: ("B", 1), 2: ("c", 1), 3: ("H", 2), 4: ("I", 4), 5: ("II", 8), 12: ("d", 8)}
        for i in range(n):
            ent = self.buf[p + i * 12:p + (i + 1) * 12]
            tag, typ, cnt = struct.unpack(self.e + "HHI", ent[:8])
            fmt, sz = types.get(typ, ("B", 1))
            tot = sz * cnt
            data = ent[8:8 + tot] if tot <= 4 else self.buf[struct.unpack(self.e + "I", ent[8:12])[0]:][:tot]
            if typ == 2:
                tags[tag] = data.rstrip(b"\0").decode("latin1")
            elif typ in types:
                tags[tag] = struct.unpack(self.e + fmt[0] * cnt, data)
            else:
                tags[tag] = data
        return tags

    def val(self, tag: int, default=None):
        return self.ifd.get(tag, default)

    def tile(self, tx: int, ty: int) -> np.ndarray:
        key = (tx, ty)
        if key not in self._tiles:
            tw, th = self.info["tw"], self.info["th"]
            across = -(-self.info["width"] // tw)
            idx = ty * across + tx
            off = self.val(324)[idx]
            cnt = self.val(325)[idx]
            raw = self.buf[off:off + cnt]
            if self.info["comp"] == 5:
                raw = cog.lzw_decode(raw)
            elif self.info["comp"] in (8, 32946):
                raw = zlib.decompress(raw)
            elif self.info["comp"] != 1:
                raise NotImplementedError(self.info["comp"])
            arr = np.frombuffer(raw, dtype=np.uint8)
            need = tw * th
            if arr.size < need:
                padded = np.zeros(need, dtype=np.uint8)
                padded[:arr.size] = arr
                arr = padded
            self._tiles[key] = arr[:need].reshape(th, tw)
        return self._tiles[key]

    def sample_window(self, col0: int, row0: int, col1: int, row1: int) -> np.ndarray:
        tw, th = self.info["tw"], self.info["th"]
        col0, row0 = max(0, col0), max(0, row0)
        col1 = min(self.info["width"] - 1, col1)
        row1 = min(self.info["height"] - 1, row1)
        out = np.zeros((row1 - row0 + 1, col1 - col0 + 1), dtype=np.uint8)
        for ty in range(row0 // th, row1 // th + 1):
            for tx in range(col0 // tw, col1 // tw + 1):
                tile = self.tile(tx, ty)
                r0, r1 = max(row0, ty * th), min(row1, ty * th + th - 1)
                c0, c1 = max(col0, tx * tw), min(col1, tx * tw + tw - 1)
                out[r0 - row0:r1 - row0 + 1, c0 - col0:c1 - col0 + 1] = tile[
                    r0 - ty * th:r1 - ty * th + 1, c0 - tx * tw:c1 - tx * tw + 1]
        return out


def laea_forward(lat: float, lon: float, lat0: float = 45.0, lon0: float = -100.0,
                 radius: float = 6370997.0) -> Tuple[float, float]:
    """Spherical Lambert azimuthal equal-area, matching the MIrAD CONUS grid."""
    phi, lam = math.radians(lat), math.radians(lon)
    phi0, lam0 = math.radians(lat0), math.radians(lon0)
    dlam = lam - lam0
    k = math.sqrt(2.0 / (1.0 + math.sin(phi0) * math.sin(phi) +
                         math.cos(phi0) * math.cos(phi) * math.cos(dlam)))
    x = radius * k * math.cos(phi) * math.sin(dlam)
    y = radius * k * (math.cos(phi0) * math.sin(phi) -
                      math.sin(phi0) * math.cos(phi) * math.cos(dlam))
    return x, y


_MIRAD: Optional[LocalTiff] = None


def mirad() -> Optional[LocalTiff]:
    global _MIRAD
    if _MIRAD is None and MIRAD_TIF.exists():
        _MIRAD = LocalTiff(MIRAD_TIF)
    return _MIRAD


def mirad_share(lat: float, lon: float, radius_m: float = RADIUS_M) -> Optional[float]:
    rast = mirad()
    if rast is None:
        return None
    x, y = laea_forward(lat, lon)
    tie = rast.info["tie"]
    scale = rast.info["scale"]
    # GeoTIFF tie is upper-left corner; world file listed pixel centres.
    west, north = tie[3], tie[4]
    dx, dy = scale[0], scale[1]
    col = int((x - west) / dx)
    row = int((north - y) / dy)
    if col < 0 or row < 0 or col >= rast.info["width"] or row >= rast.info["height"]:
        return None
    reach = int(math.ceil(radius_m / dx)) + 1
    row0, col0 = max(0, row - reach), max(0, col - reach)
    block = rast.sample_window(col0, row0, col + reach, row + reach)
    yy, xx = np.ogrid[0:block.shape[0], 0:block.shape[1]]
    cy, cx = row - row0, col - col0
    dist2 = ((yy - cy) * dy) ** 2 + ((xx - cx) * dx) ** 2
    vals = block[dist2 <= radius_m * radius_m]
    vals = vals[vals != 255]
    if vals.size == 0:
        return None
    # MIrAD class 0 = non-irrigated, 1 = irrigated.
    irrigated = vals == 1
    return float(np.mean(irrigated))


def nwi_query(lat: float, lon: float) -> List[Dict]:
    features: List[Dict] = []
    offset = 0
    while True:
        params = {
            "geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "inSR": 4326,
            "spatialRel": "esriSpatialRelIntersects", "distance": RADIUS_M,
            "units": "esriSRUnit_Meter", "outFields": "WETLAND_TYPE,ACRES",
            "returnGeometry": "false", "resultOffset": offset, "f": "json",
        }
        url = NWI_URL + "?" + urllib.parse.urlencode(params)
        last = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=90) as resp:
                    page = json.loads(resp.read())
                if "error" in page:
                    raise RuntimeError(str(page["error"])[:160])
                break
            except Exception as err:
                last = err
                time.sleep(2.0 * (attempt + 1))
        else:
            raise RuntimeError(f"NWI query failed at {lat},{lon}: {last}")
        features += [f["attributes"] for f in page.get("features", [])]
        if not page.get("exceededTransferLimit"):
            return features
        offset = len(features)


def nwi_shares(lat: float, lon: float) -> Dict[str, float]:
    circle_acres = math.pi * RADIUS_M ** 2 / 4046.86
    acres = {name: 0.0 for name in NWI_TYPES.values()}
    for feat in nwi_query(lat, lon):
        name = NWI_TYPES.get(feat.get("WETLAND_TYPE"))
        if name:
            acres[name] += min(float(feat.get("ACRES") or 0.0), circle_acres)
    return {f"nwi_{k}": min(v / circle_acres, 1.0) for k, v in acres.items()}


def nlcd_shares(lat: float, lon: float) -> Dict[str, float]:
    cache = CACHE / "nlcd" / f"{lat:.4f}_{lon:.4f}.tif"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists() or cache.stat().st_size < 200:
        dlat = RADIUS_M / 111320.0
        dlon = RADIUS_M / (111320.0 * max(0.2, math.cos(math.radians(lat))))
        params = {
            "bbox": f"{lon - dlon},{lat - dlat},{lon + dlon},{lat + dlat}",
            "bboxSR": 4326, "imageSR": 4326, "size": "64,64",
            "format": "tiff", "interpolation": "RSP_NearestNeighbor", "f": "image",
        }
        url = NLCD_EXPORT + "?" + urllib.parse.urlencode(params)
        last = None
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                if data[:2] in (b"II", b"MM"):
                    cache.write_bytes(data)
                    break
                raise RuntimeError(data[:120])
            except Exception as err:
                last = err
                time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"NLCD export failed at {lat},{lon}: {last}")
        time.sleep(0.15)
    rast = LocalTiff(cache)
    tile = rast.sample_window(0, 0, rast.info["width"] - 1, rast.info["height"] - 1)
    vals = tile.ravel()
    vals = vals[vals > 0]
    total = float(vals.size) if vals.size else 1.0
    out = {}
    for name, codes in NLCD_GROUPS.items():
        out[f"nlcd_{name}"] = float(np.isin(vals, list(codes)).sum()) / total
    return out


def worldcover_shares(lat: float, lon: float) -> Dict[str, float]:
    shares = worldcover.shares(lat, lon, radii=(RADIUS_M,))[RADIUS_M]
    return {f"wc_{k}": float(shares.get(k, 0.0)) for k in
            ("tree", "shrub", "grass", "crop", "built", "bare", "water", "wetland", "mangrove")}


def load_targets() -> List[Dict]:
    priors = json.loads(PRIORS.read_text())["points"]
    rows = [{"id": p["id"], "lat": float(p["lat"]), "lon": float(p["lon"]), "role": "prior"}
            for p in priors]
    seen = {r["id"] for r in rows}
    for p in json.loads(SITE_POINTS.read_text()):
        if p["id"] not in seen:
            rows.append({"id": p["id"], "lat": float(p["lat"]), "lon": float(p["lon"]), "role": "site_gap"})
            seen.add(p["id"])
    with CA_POINTS.open(newline="") as handle:
        for p in csv.DictReader(handle):
            cid = "ca-" + p["county"].lower().replace(" ", "-")
            if cid not in seen:
                rows.append({"id": cid, "lat": float(p["lat"]), "lon": float(p["lon"]), "role": "ca_county"})
                seen.add(cid)
    return rows


FEATURE_COLUMNS = (
    ["id", "role", "lat", "lon"]
    + [f"nwi_{k}" for k in NWI_TYPES.values()]
    + [f"nlcd_{k}" for k in NLCD_GROUPS]
    + [f"wc_{k}" for k in ("tree", "shrub", "grass", "crop", "built", "bare", "water", "wetland", "mangrove")]
    + ["mirad_irrigated"]
)


def fetch_features() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    done = {}
    if FEATURE_CSV.exists():
        with FEATURE_CSV.open(newline="") as handle:
            done = {r["id"]: r for r in csv.DictReader(handle)}
    targets = load_targets()
    with FEATURE_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FEATURE_COLUMNS)
        writer.writeheader()
        for i, item in enumerate(targets, 1):
            if item["id"] in done and done[item["id"]].get("nwi_emergent") not in (None, ""):
                writer.writerow({k: done[item["id"]].get(k, "") for k in FEATURE_COLUMNS})
                continue
            lat, lon = item["lat"], item["lon"]
            print(f"[{i}/{len(targets)}] {item['id']}", flush=True)
            row = {"id": item["id"], "role": item["role"], "lat": lat, "lon": lon}
            row.update(nwi_shares(lat, lon))
            try:
                row.update(nlcd_shares(lat, lon))
            except Exception as err:
                print(f"  NLCD failed: {err}", flush=True)
            try:
                row.update(worldcover_shares(lat, lon))
            except Exception as err:
                print(f"  WorldCover failed: {err}", flush=True)
            share = mirad_share(lat, lon)
            row["mirad_irrigated"] = "" if share is None else round(share, 5)
            writer.writerow({k: row.get(k, "") for k in FEATURE_COLUMNS})
            handle.flush()
    print(f"wrote {FEATURE_CSV}")


def fnum(row: Dict, key: str) -> float:
    raw = row.get(key, "")
    if raw in ("", None):
        return 0.0
    return float(raw)


def design_row(row: Dict) -> List[float]:
    nwi_wet = fnum(row, "nwi_emergent") + fnum(row, "nwi_forested")
    nlcd_wet = fnum(row, "nlcd_woody_wetland") + fnum(row, "nlcd_emergent_wetland")
    return [
        1.0,
        nwi_wet,
        nlcd_wet,
        fnum(row, "wc_wetland"),
        fnum(row, "nwi_tidal") + fnum(row, "nwi_sea"),
        fnum(row, "nlcd_water") + fnum(row, "wc_water"),
        fnum(row, "nwi_pond"),
        fnum(row, "nlcd_developed") or fnum(row, "wc_built"),
        fnum(row, "mirad_irrigated"),
        fnum(row, "nlcd_crop") + fnum(row, "wc_crop"),
        fnum(row, "nlcd_barren") + fnum(row, "nlcd_shrub") + fnum(row, "wc_bare") + fnum(row, "wc_shrub"),
        fnum(row, "nlcd_forest") + fnum(row, "wc_tree"),
    ]


FEATURE_NAMES = [
    "intercept", "nwi_wet", "nlcd_wet", "wc_wetland", "tidal_water", "open_water",
    "nwi_pond", "developed", "irrigated", "crop", "dry_cover", "forest",
]


def fit_linear(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


def predict_linear(X: np.ndarray, coef: np.ndarray, hi: float = 1.0) -> np.ndarray:
    return np.clip(X @ coef, 0.0, hi)


def gate_flags(scores: Dict[str, float]) -> Dict[str, bool]:
    return {
        "wet_gate": scores["wet"] > 0.50,
        "oasis_gate": scores["oasis"] > 0.25,
        "tidal_spot": scores["tidal"] >= 0.55,
        "wetland_spot": scores["wet"] >= 0.55,
    }


def evaluate() -> None:
    if not FEATURE_CSV.exists():
        raise SystemExit("run --fetch first")
    priors = {p["id"]: p for p in json.loads(PRIORS.read_text())["points"]}
    rows = list(csv.DictReader(FEATURE_CSV.open(newline="")))
    prior_rows = [r for r in rows if r["id"] in priors]
    X = np.array([design_row(r) for r in prior_rows], dtype=float)
    ids = [r["id"] for r in prior_rows]
    # Spatial hold-out: leave out each 5-degree longitude band.
    bands = [int(math.floor(float(priors[i]["lon"]) / 5.0)) for i in ids]
    report = {"n_priors": len(prior_rows), "fields": {}, "gates": {}, "recommendation": ""}
    reconstructed = {i: {} for i in ids}
    for field in JEV_FIELDS:
        y = np.array([float(priors[i][field]) for i in ids], dtype=float)
        hi = 3.0 if field == "urban" else 1.0
        pred = np.zeros_like(y)
        for band in sorted(set(bands)):
            train = np.array([b != band for b in bands])
            test = ~train
            if train.sum() < 20 or test.sum() == 0:
                continue
            coef = fit_linear(X[train], y[train])
            pred[test] = predict_linear(X[test], coef, hi=hi)
        # In-sample fit for the shipped mapping candidate, reported separately.
        coef_all = fit_linear(X, y)
        in_sample = predict_linear(X, coef_all, hi=hi)
        rho = spearman(y.tolist(), pred.tolist())
        mae = float(np.mean(np.abs(y - pred)))
        report["fields"][field] = {
            "holdout_spearman": rho,
            "holdout_mae": mae,
            "insample_spearman": spearman(y.tolist(), in_sample.tolist()),
            "insample_mae": float(np.mean(np.abs(y - in_sample))),
            "coefficients": {name: float(c) for name, c in zip(FEATURE_NAMES, coef_all)},
        }
        for i, value in zip(ids, pred):
            reconstructed[i][field] = float(value)
        print(f"{field}: holdout rho={rho:.3f} mae={mae:.3f}", flush=True)

    agree = {k: 0 for k in ("wet_gate", "oasis_gate", "tidal_spot", "wetland_spot")}
    n = 0
    oasis_true = oasis_pred = 0
    wet_true = wet_pred = 0
    for i in ids:
        truth = gate_flags({k: float(priors[i][k]) for k in JEV_FIELDS})
        guess = gate_flags(reconstructed[i])
        n += 1
        for k in agree:
            agree[k] += int(truth[k] == guess[k])
        oasis_true += int(truth["oasis_gate"])
        oasis_pred += int(guess["oasis_gate"])
        wet_true += int(truth["wet_gate"])
        wet_pred += int(guess["wet_gate"])
    report["gates"] = {
        "n": n,
        "agreement": {k: agree[k] / n for k in agree},
        "wet_gate_true": wet_true,
        "wet_gate_pred": wet_pred,
        "oasis_gate_true": oasis_true,
        "oasis_gate_pred": oasis_pred,
    }

    # Compare with the earlier published WorldCover+NWI wetland correlation of 0.360
    # and Jev's 0.720 against NEON residuals. Here the target is the Jev score itself.
    wet_rho = report["fields"]["wet"]["holdout_spearman"]
    oasis_rho = report["fields"]["oasis"]["holdout_spearman"]
    wet_agree = report["gates"]["agreement"]["wet_gate"]
    oasis_agree = report["gates"]["agreement"]["oasis_gate"]
    wet_base = max(wet_true, n - wet_true) / n
    oasis_base = max(oasis_true, n - oasis_true) / n
    report["gates"]["wet_majority_baseline"] = wet_base
    report["gates"]["oasis_majority_baseline"] = oasis_base
    holds = (wet_rho >= 0.60 and oasis_rho >= 0.60
             and wet_agree >= wet_base + 0.05 and oasis_agree >= oasis_base + 0.05)
    report["holds_up"] = holds
    report["recommendation"] = (
        "Do not ship the public-data fallback. Hold-out reconstruction of the Jev "
        "wet and oasis scores is too weak to preserve the calibrated gates."
        if not holds else
        "Public-data reconstruction is close enough to consider a gated trial, "
        "still requiring a town-network score before shipping."
    )
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    lines = [
        "# Public-data habitat fallback evaluation",
        "",
        "Linear maps from NWI, NLCD, WorldCover, and MIrAD features to the 333",
        "existing Jev scores, with 5-degree longitude hold-out.",
        "",
        "| Field | Hold-out Spearman | Hold-out MAE | In-sample Spearman |",
        "| --- | --- | --- | --- |",
    ]
    for field, s in report["fields"].items():
        lines.append(f"| {field} | {s['holdout_spearman']:.3f} | {s['holdout_mae']:.3f} | {s['insample_spearman']:.3f} |")
    lines += [
        "",
        f"Wet-gate agreement: {wet_agree:.3f} (majority baseline {report['gates']['wet_majority_baseline']:.3f}). "
        f"Oasis-gate agreement: {oasis_agree:.3f} (majority baseline {report['gates']['oasis_majority_baseline']:.3f}).",
        "",
        report["recommendation"],
        "",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(report["recommendation"])


def main() -> None:
    if "--fetch" in sys.argv:
        fetch_features()
    if "--evaluate" in sys.argv or "--fetch" not in sys.argv:
        if FEATURE_CSV.exists():
            evaluate()
        elif "--evaluate" in sys.argv:
            raise SystemExit("no features cached")


if __name__ == "__main__":
    main()
