"""Sun and moon geometry.

Low-precision formulas (accurate to well under a degree, i.e. a few minutes of
sunrise/sunset time) following Meeus, *Astronomical Algorithms*, and the
low-precision lunar series of the *Astronomical Almanac*. No external dependencies.

All times are Unix timestamps (seconds, UTC). Angles are in degrees.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

_RAD = math.pi / 180.0
SUNRISE_ELEVATION = -0.833  # centre of the disc at the horizon, with refraction


def _julian_centuries(ts: float) -> Tuple[float, float]:
    jd = ts / 86400.0 + 2440587.5
    return jd, (jd - 2451545.0) / 36525.0


def _sin(deg: float) -> float:
    return math.sin(deg * _RAD)


def _cos(deg: float) -> float:
    return math.cos(deg * _RAD)


def _sidereal_deg(jd: float, t: float) -> float:
    """Greenwich mean sidereal time, degrees."""
    return (280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * t * t) % 360.0


def _sun_ecliptic_longitude(t: float) -> float:
    l0 = 280.46646 + t * (36000.76983 + 0.0003032 * t)
    m = 357.52911 + t * (35999.05029 - 0.0001537 * t)
    c = (
        _sin(m) * (1.914602 - t * (0.004817 + 0.000014 * t))
        + _sin(2 * m) * (0.019993 - 0.000101 * t)
        + _sin(3 * m) * 0.000289
    )
    omega = 125.04 - 1934.136 * t
    return (l0 + c - 0.00569 - 0.00478 * _sin(omega)) % 360.0


def _obliquity(t: float) -> float:
    return 23.439291 - 0.0130042 * t


def _altitude(ra: float, dec: float, jd: float, t: float, lat: float, lon: float) -> float:
    hour_angle = _sidereal_deg(jd, t) + lon - ra
    s = _sin(lat) * _sin(dec) + _cos(lat) * _cos(dec) * _cos(hour_angle)
    return math.asin(max(-1.0, min(1.0, s))) / _RAD


def _equatorial(lam: float, beta: float, eps: float) -> Tuple[float, float]:
    x = _cos(beta) * _cos(lam)
    y = _cos(eps) * _cos(beta) * _sin(lam) - _sin(eps) * _sin(beta)
    z = _sin(eps) * _cos(beta) * _sin(lam) + _cos(eps) * _sin(beta)
    return math.atan2(y, x) / _RAD, math.asin(max(-1.0, min(1.0, z))) / _RAD


def solar_elevation(ts: float, lat: float, lon: float) -> float:
    """Geometric elevation of the sun's centre above the horizon, degrees."""
    jd, t = _julian_centuries(ts)
    ra, dec = _equatorial(_sun_ecliptic_longitude(t), 0.0, _obliquity(t))
    return _altitude(ra, dec, jd, t, lat, lon)


def _moon_ecliptic(t: float) -> Tuple[float, float]:
    lam = (
        218.32 + 481267.881 * t
        + 6.29 * _sin(135.0 + 477198.87 * t)
        - 1.27 * _sin(259.3 - 413335.36 * t)
        + 0.66 * _sin(235.7 + 890534.22 * t)
        + 0.21 * _sin(269.9 + 954397.74 * t)
        - 0.19 * _sin(357.5 + 35999.05 * t)
        - 0.11 * _sin(186.5 + 966404.03 * t)
    )
    beta = (
        5.13 * _sin(93.3 + 483202.02 * t)
        + 0.28 * _sin(228.2 + 960400.89 * t)
        - 0.28 * _sin(318.3 + 6003.15 * t)
        - 0.17 * _sin(217.6 - 407332.21 * t)
    )
    return lam % 360.0, beta


def moon_illumination(ts: float) -> float:
    """Illuminated fraction of the moon's disc, 0 (new) to 1 (full)."""
    _, t = _julian_centuries(ts)
    lam, beta = _moon_ecliptic(t)
    cos_elong = _cos(beta) * _cos(lam - _sun_ecliptic_longitude(t))
    return (1.0 - cos_elong) / 2.0


def moon_elevation(ts: float, lat: float, lon: float) -> float:
    """Elevation of the moon above the horizon as seen from the surface, degrees."""
    jd, t = _julian_centuries(ts)
    lam, beta = _moon_ecliptic(t)
    ra, dec = _equatorial(lam, beta, _obliquity(t))
    alt = _altitude(ra, dec, jd, t, lat, lon)
    return alt - 0.95 * _cos(alt)  # horizontal parallax


def moonlight(ts: float, lat: float, lon: float, cloud_pct: Optional[float] = None) -> float:
    """Relative moonlight reaching the ground, 0-1.

    Illuminated fraction x sine of the moon's elevation x clear-sky fraction. This
    is a deliberate simplification: true illuminance falls off faster than the
    illuminated fraction away from full moon.
    """
    alt = moon_elevation(ts, lat, lon)
    if alt <= 0.0:
        return 0.0
    clear = 1.0 if cloud_pct is None else 1.0 - min(100.0, max(0.0, cloud_pct)) / 100.0
    return moon_illumination(ts) * _sin(alt) * clear


def _crossing(lo: float, hi: float, lat: float, lon: float) -> Optional[float]:
    """Bisect for the instant the sun crosses the sunrise/sunset elevation."""
    f_lo = solar_elevation(lo, lat, lon) - SUNRISE_ELEVATION
    f_hi = solar_elevation(hi, lat, lon) - SUNRISE_ELEVATION
    if f_lo * f_hi > 0:
        return None  # polar day or night
    for _ in range(24):
        mid = (lo + hi) / 2.0
        f_mid = solar_elevation(mid, lat, lon) - SUNRISE_ELEVATION
        if f_lo * f_mid <= 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2.0


def solar_day_index(ts: float, lon: float) -> int:
    """Whole days since the epoch in local mean solar time (rolls over at solar midnight)."""
    return math.floor((ts + lon * 240.0) / 86400.0)


def sun_events(day_index: int, lat: float, lon: float) -> Tuple[Optional[float], Optional[float]]:
    """(sunrise, sunset) timestamps for a local-mean-solar day; None where the sun does not cross."""
    noon = (day_index + 0.5) * 86400.0 - lon * 240.0
    return _crossing(noon - 43200.0, noon, lat, lon), _crossing(noon, noon + 43200.0, lat, lon)
