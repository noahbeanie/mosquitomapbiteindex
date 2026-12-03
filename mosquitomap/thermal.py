"""Thermal performance curves for mosquito life-history traits.

Functional forms and fitted coefficients come from the trait-based thermal biology
literature (laboratory data fitted with Bayesian models):

* Mordecai et al. 2017, PLoS Negl Trop Dis 11:e0005568 (Aedes aegypti); coefficients
  as tabulated in Huber et al. 2018, PLoS Negl Trop Dis 12:e0006451, Table 1.
* Shocket et al. 2020, eLife 9:e58511, Appendix 1 tables 2, 3 and 7 (Culex
  quinquefasciatus, Cx. pipiens, Aedes vexans, Ae. taeniorhynchus).

Temperatures are in degrees Celsius.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Briere:
    """Asymmetric unimodal response: q * T * (T - tmin) * sqrt(tmax - T)."""

    q: float
    tmin: float
    tmax: float

    def __call__(self, t: float) -> float:
        if t <= self.tmin or t >= self.tmax:
            return 0.0
        return self.q * t * (t - self.tmin) * math.sqrt(self.tmax - t)

    def peak(self) -> float:
        """Maximum value of the curve (found numerically on a 0.01 C grid)."""
        steps = int((self.tmax - self.tmin) * 100)
        return max(self(self.tmin + i / 100.0) for i in range(1, steps))


@dataclass(frozen=True)
class Quadratic:
    """Symmetric unimodal response: -q * (T - tmin) * (T - tmax), optionally capped."""

    q: float
    tmin: float
    tmax: float
    cap: float = math.inf

    def __call__(self, t: float) -> float:
        if t <= self.tmin or t >= self.tmax:
            return 0.0
        return min(self.cap, -self.q * (t - self.tmin) * (t - self.tmax))

    def peak(self) -> float:
        mid = (self.tmin + self.tmax) / 2.0
        return self(mid)


@dataclass(frozen=True)
class LinearLifespan:
    """Monotonically decreasing lifespan: z - m * T, flat below ``plateau_below``.

    Shocket et al. 2020 fit lifespan this way for Culex and Ae. taeniorhynchus and
    hold it constant below the coldest temperature in the data. The paper's tables
    do not list that temperature; ``plateau_below`` is our assumption.
    """

    m: float
    z: float
    plateau_below: float = 16.0

    def __call__(self, t: float) -> float:
        return max(0.0, self.z - self.m * max(t, self.plateau_below))


def saturation_vapor_pressure_kpa(temp_c: float) -> float:
    """Saturation vapour pressure (kPa), Tetens form used by FAO-56 (Allen et al. 1998)."""
    return 0.6108 * math.exp(17.27 * temp_c / (temp_c + 237.3))


def vapor_pressure_deficit_kpa(temp_c: float, rh_pct: float) -> float:
    rh = min(100.0, max(0.0, rh_pct))
    return saturation_vapor_pressure_kpa(temp_c) * (1.0 - rh / 100.0)
