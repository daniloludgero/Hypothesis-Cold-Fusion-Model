"""Redlich-Kister-Lacher thermodynamics and resistivity observables for Pd-D / Pd-H.

Free energy per mole of palladium lattice sites:
    G_m(c, T) = (dH0 - T * dS0) * c
                + R * T * [c * ln(c) + (1 - c) * ln(1 - c)]
                + (1/2) * W2 * c^2 + (1/3) * W3 * c^3 + (1/4) * W4 * c^4

Chemical potential of interstitial isotope X = D or H (relative to 0.5 mol X2 at 1 bar):
    mu_X(c, T) = dH0 - T * dS0 + R * T * ln(c / (1 - c))
                 + W2 * c + W3 * c^2 + W4 * c^3

Equilibrium molecular pressure (bar):
    p_eq(c, T) = exp(2 * mu_X(c, T) / (R * T))

Parameters calibrated simultaneously to Lasser & Klatt (1983), Flanagan & Oates (1991),
and Sharpe et al. (2025) miscibility-gap boundaries, critical temperatures, plateau
pressures (298-393 K), Van 't Hoff enthalpies, and high-loading pressure steepness.
Notice that dS0 is nearly isotope-independent (~ -57 J mol^-1 K^-1), whereas dH0 carries
the isotopic enthalpy shift, matching Lasser & Klatt (1983).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from .calibration import MEASURED
from .constants import R_GAS, T_REF_K


@dataclass(frozen=True)
class ThermoParams:
    """Redlich-Kister-Lacher parameters for Pd-X (SI units: J/mol, J/(mol K))."""

    dH0: float
    dS0: float
    W2: float
    W3: float
    W4: float


THERMO_PARAMS: dict[str, ThermoParams] = {
    "D": ThermoParams(
        dH0=-9758.1641,
        dS0=-57.143431,
        W2=-35577.1068,
        W3=14102.2517,
        W4=22305.2627,
    ),
    "H": ThermoParams(
        dH0=-11524.5322,
        dS0=-57.625482,
        W2=-34246.1517,
        W3=7272.6263,
        W4=29812.2504,
    ),
}

# R/R0(c) anchor points at 298.15 K. They follow no single published calibration. Against the SRI curve in
# McKubre & Tanzella (2006, Fig. 5) they are low by up to 0.10 (D) and 0.18 (H) at loadings of 0.85-0.95
# (data/validation/mckubre2006_resistance_digitised.csv).
_RR_ANCHORS: dict[str, tuple[np.ndarray, np.ndarray, float]] = {
    "D": (
        np.array([0.00, 0.02, 0.10, 0.20, 0.35, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]),
        np.array([1.00, 1.04, 1.15, 1.28, 1.48, 1.69, 1.84, 1.97, 2.00, 1.95, 1.82, 1.64, 1.44, 1.24]),
        0.75,
    ),
    "H": (
        np.array([0.00, 0.02, 0.10, 0.20, 0.35, 0.50, 0.60, 0.70, 0.74, 0.80, 0.85, 0.90, 0.95, 1.00]),
        np.array([1.00, 1.03, 1.13, 1.25, 1.43, 1.61, 1.72, 1.80, 1.81, 1.73, 1.59, 1.41, 1.22, 1.05]),
        0.74,
    ),
}

if MEASURED:  # SRI curve from 0.70 upwards, see calibration.py
    for _iso, _high in (("D", (1.934, 1.957, 1.960, 1.948, 1.892, 1.743, 1.494, 1.244)),
                        ("H", (1.785, 1.807, 1.809, 1.797, 1.740, 1.586, 1.344, 1.067))):
        _low = _RR_ANCHORS[_iso][0] < 0.70
        _RR_ANCHORS[_iso] = (
            np.concatenate([_RR_ANCHORS[_iso][0][_low], [0.70, 0.75, 0.76, 0.80, 0.85, 0.90, 0.95, 1.00]]),
            np.concatenate([_RR_ANCHORS[_iso][1][_low], _high]),
            0.76,
        )

_RR_INTERP: dict[str, PchipInterpolator] = {
    iso: PchipInterpolator(c_pts, rr_pts, extrapolate=False)
    for iso, (c_pts, rr_pts, _) in _RR_ANCHORS.items()
}


def _check_isotope(isotope: str) -> str:
    key = isotope.upper()
    if key not in THERMO_PARAMS:
        raise ValueError(f"Unsupported isotope '{isotope}'. Expected 'D' or 'H'.")
    return key


def free_energy_molar(c: float | np.ndarray, T: float | np.ndarray, isotope: str = "D") -> float | np.ndarray:
    """Molar free energy G_m(c, T) in J per mol Pd."""
    p = THERMO_PARAMS[_check_isotope(isotope)]
    cc = np.clip(c, 1.0e-12, 1.0 - 1.0e-12)
    ideal = R_GAS * T * (cc * np.log(cc) + (1.0 - cc) * np.log(1.0 - cc))
    excess = 0.5 * p.W2 * cc**2 + (1.0 / 3.0) * p.W3 * cc**3 + 0.25 * p.W4 * cc**4
    return (p.dH0 - T * p.dS0) * cc + ideal + excess


def chemical_potential(c: float | np.ndarray, T: float | np.ndarray, isotope: str = "D") -> float | np.ndarray:
    """Chemical potential mu_X(c, T) = dG_m/dc in J per mol atomic X."""
    p = THERMO_PARAMS[_check_isotope(isotope)]
    cc = np.clip(c, 1.0e-6, 1.0 - 1.0e-6)
    return (
        p.dH0
        - T * p.dS0
        + R_GAS * T * np.log(cc / (1.0 - cc))
        + p.W2 * cc
        + p.W3 * cc**2
        + p.W4 * cc**3
    )


def dmu_dc(c: float | np.ndarray, T: float, isotope: str = "D") -> float | np.ndarray:
    """Derivative d(mu_X)/dc in J per mol X."""
    p = THERMO_PARAMS[_check_isotope(isotope)]
    cc = np.clip(c, 1.0e-9, 1.0 - 1.0e-9)
    return R_GAS * T / (cc * (1.0 - cc)) + p.W2 + 2.0 * p.W3 * cc + 3.0 * p.W4 * cc**2


def equilibrium_pressure_bar(c: float | np.ndarray, T: float | np.ndarray, isotope: str = "D", use_maxwell: bool = False) -> float | np.ndarray:
    """Equilibrium molecular X2 pressure (bar) corresponding to mu_X(c, T)."""
    mu = effective_chemical_potential(c, T, isotope=isotope) if use_maxwell else chemical_potential(c, T, isotope=isotope)
    exponent = np.clip(2.0 * mu / (R_GAS * T), -60.0, 60.0)
    return np.exp(exponent)


def critical_point(isotope: str = "D") -> tuple[float, float]:
    """Return (T_c [K], c_c [X/Pd]) where dmu/dc = d^2mu/dc^2 = 0."""
    p = THERMO_PARAMS[_check_isotope(isotope)]
    c_grid = np.linspace(0.01, 0.99, 20000)
    t_vals = -(p.W2 + 2.0 * p.W3 * c_grid + 3.0 * p.W4 * c_grid**2) * c_grid * (1.0 - c_grid) / R_GAS
    idx = int(np.argmax(t_vals))
    return float(t_vals[idx]), float(c_grid[idx])


def maxwell_coexistence(T: float, isotope: str = "D") -> dict[str, float]:
    """Compute exact Maxwell equal-area alpha/beta coexistence at temperature T [K].

    Returns dict with keys: T_K, c_alpha, c_beta, mu_plat, p_plat_bar, area_residual.
    Above T_c, returns a single-phase sentinel (c_alpha == c_beta == c_c).
    """
    iso = _check_isotope(isotope)
    t_c, c_c = critical_point(iso)
    if T >= t_c:
        mu_c = float(chemical_potential(c_c, T, isotope=iso))
        return {
            "T_K": float(T),
            "c_alpha": c_c,
            "c_beta": c_c,
            "mu_plat": mu_c,
            "p_plat_bar": float(np.exp(np.clip(2.0 * mu_c / (R_GAS * T), -60.0, 60.0))),
            "area_residual": 0.0,
        }

    grid = np.linspace(1.0e-5, 0.9999, 4000)
    dmu = np.asarray(dmu_dc(grid, T, isotope=iso))
    neg = np.where(dmu < 0.0)[0]
    if len(neg) == 0:
        mu_c = float(chemical_potential(c_c, T, isotope=iso))
        return {
            "T_K": float(T),
            "c_alpha": c_c,
            "c_beta": c_c,
            "mu_plat": mu_c,
            "p_plat_bar": float(np.exp(np.clip(2.0 * mu_c / (R_GAS * T), -60.0, 60.0))),
            "area_residual": 0.0,
        }

    c_sp1 = float(brentq(lambda c: float(dmu_dc(c, T, isotope=iso)), grid[max(0, neg[0] - 1)], grid[neg[0] + 1]))
    c_sp2 = float(brentq(lambda c: float(dmu_dc(c, T, isotope=iso)), grid[neg[-1]], grid[min(len(grid) - 1, neg[-1] + 2)]))

    mu_lo = float(chemical_potential(c_sp2, T, isotope=iso))
    mu_hi = float(chemical_potential(c_sp1, T, isotope=iso))

    def _equal_area_residual(mu_t: float) -> float:
        ca = float(brentq(lambda c: float(chemical_potential(c, T, isotope=iso)) - mu_t, 1.0e-7, c_sp1))
        cb = float(brentq(lambda c: float(chemical_potential(c, T, isotope=iso)) - mu_t, c_sp2, 1.0 - 1.0e-7))
        g_a = float(free_energy_molar(ca, T, isotope=iso))
        g_b = float(free_energy_molar(cb, T, isotope=iso))
        return (g_b - g_a) - mu_t * (cb - ca)

    # Slight inward bracket safety
    span = mu_hi - mu_lo
    mu_plat = float(brentq(_equal_area_residual, mu_lo + 1.0e-7 * span, mu_hi - 1.0e-7 * span))
    ca = float(brentq(lambda c: float(chemical_potential(c, T, isotope=iso)) - mu_plat, 1.0e-7, c_sp1))
    cb = float(brentq(lambda c: float(chemical_potential(c, T, isotope=iso)) - mu_plat, c_sp2, 1.0 - 1.0e-7))
    res = _equal_area_residual(mu_plat)
    p_plat = float(np.exp(np.clip(2.0 * mu_plat / (R_GAS * T), -60.0, 60.0)))
    return {
        "T_K": float(T),
        "c_alpha": ca,
        "c_beta": cb,
        "mu_plat": mu_plat,
        "p_plat_bar": p_plat,
        "area_residual": float(res),
    }


def plateau_pressure_bar(T: float, isotope: str = "D") -> float:
    """Return exact Maxwell plateau pressure (bar) at temperature T [K]."""
    return maxwell_coexistence(T, isotope=isotope)["p_plat_bar"]


def van_t_hoff_enthalpy_kJ_per_mol_X2(
    isotope: str = "D",
    t_grid_k: tuple[float, ...] = (298.15, 313.15, 323.15, 353.15, 373.15, 393.15),
) -> float:
    """Return Van 't Hoff plateau enthalpy (kJ / mol X2) over the specified temperature range."""
    ts = np.asarray(t_grid_k, dtype=float)
    ln_p = np.array([np.log(plateau_pressure_bar(float(t), isotope=isotope)) for t in ts])
    slope, _ = np.polyfit(1.0 / ts, ln_p, 1)
    return float(slope * R_GAS / 1000.0)


@lru_cache(maxsize=4)
def _build_coexistence_table(isotope: str) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute uniform-grid coexistence lookup arrays for fast vectorized ODE stepping."""
    t_c, _ = critical_point(isotope)
    t_min = 260.0
    t_max = float(min(520.0, t_c - 10.0))
    n_pts = 261
    t_grid = np.linspace(t_min, t_max, n_pts)
    ca_vals = np.empty_like(t_grid)
    cb_vals = np.empty_like(t_grid)
    mu_vals = np.empty_like(t_grid)
    for i, tk in enumerate(t_grid):
        coex = maxwell_coexistence(float(tk), isotope=isotope)
        ca_vals[i] = coex["c_alpha"]
        cb_vals[i] = coex["c_beta"]
        mu_vals[i] = coex["mu_plat"]
    inv_dt = (n_pts - 1) / (t_max - t_min)
    return t_min, t_max, inv_dt, ca_vals, cb_vals, mu_vals


def effective_chemical_potential(
    c: float | np.ndarray,
    T: float | np.ndarray,
    isotope: str = "D",
    delta_mu_hyst: float = 0.0,
) -> float | np.ndarray:
    """Monotone Maxwell-constructed chemical potential used in dynamic kinetics.

    Replaces the unstable van der Waals spinodal loop inside [c_alpha(T), c_beta(T)]
    with the equilibrium plateau potential mu_plat(T) + delta_mu_hyst.
    Supports both scalar and vectorized NumPy array inputs.
    """
    iso = _check_isotope(isotope)
    scalar_input = np.ndim(c) == 0 and np.ndim(T) == 0
    c_arr = np.clip(np.asarray(c, dtype=float), 1.0e-6, 1.0 - 1.0e-6)
    t_arr = np.asarray(T, dtype=float)
    if c_arr.shape != t_arr.shape:
        c_arr, t_arr = np.broadcast_arrays(c_arr, t_arr)

    t_min, t_max, inv_dt, ca_tab, cb_tab, mu_tab = _build_coexistence_table(iso)
    pos = np.clip((t_arr - t_min) * inv_dt, 0.0, len(ca_tab) - 1.000001)
    idx = pos.astype(np.int64)
    frac = pos - idx
    ca = ca_tab[idx] + frac * (ca_tab[idx + 1] - ca_tab[idx])
    cb = cb_tab[idx] + frac * (cb_tab[idx + 1] - cb_tab[idx])
    mu_p = mu_tab[idx] + frac * (mu_tab[idx + 1] - mu_tab[idx]) + delta_mu_hyst

    p = THERMO_PARAMS[iso]
    mu_raw = (
        p.dH0
        - t_arr * p.dS0
        + R_GAS * t_arr * np.log(c_arr / (1.0 - c_arr))
        + p.W2 * c_arr
        + p.W3 * c_arr**2
        + p.W4 * c_arr**3
    )
    in_gap = (t_arr <= t_max) & (c_arr > ca) & (c_arr < cb)
    mu_eff = np.where(in_gap, mu_p, mu_raw)
    if scalar_input:
        return float(mu_eff.item())
    return mu_eff


def resistance_ratio(
    c: float | np.ndarray,
    T: float | np.ndarray = T_REF_K,
    isotope: str = "D",
) -> float | np.ndarray:
    """In-situ electrical resistance ratio R(c, T) / R0(0, 298.15 K).

    Uses PCHIP interpolation across the anchor points above
    at 298.15 K multiplied by a loading-dependent linear temperature coefficient.
    """
    iso = _check_isotope(isotope)
    scalar_input = np.ndim(c) == 0 and np.ndim(T) == 0
    cc = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    tt = np.asarray(T, dtype=float)
    rr_298 = np.asarray(_RR_INTERP[iso](cc), dtype=float)
    alpha_r = 3.8e-3 * (1.0 - 0.45 * cc)
    rr = rr_298 * (1.0 + alpha_r * (tt - T_REF_K))
    if scalar_input:
        return float(rr.item())
    return rr


def invert_resistance_ratio(
    rr_obs: float,
    T: float = T_REF_K,
    isotope: str = "D",
    branch: Literal["high", "low"] = "high",
) -> float:
    """Invert measured resistance ratio R/R0 back to loading c in [0, 1].

    Because R/R0(c) is non-monotonic with a peak near c_peak ~ 0.74-0.75,
    the caller specifies branch='high' (c >= c_peak) or branch='low' (c <= c_peak).
    """
    iso = _check_isotope(isotope)
    _, _, c_peak = _RR_ANCHORS[iso]
    if branch == "high":
        lo, hi = c_peak, 1.0
    elif branch == "low":
        lo, hi = 0.0, c_peak
    else:
        raise ValueError("branch must be 'high' or 'low'.")

    rr_lo = float(resistance_ratio(lo, T, isotope=iso))
    rr_hi = float(resistance_ratio(hi, T, isotope=iso))
    if branch == "high":
        if rr_obs >= rr_lo:
            return lo
        if rr_obs <= rr_hi:
            return hi
    else:
        if rr_obs <= rr_lo:
            return lo
        if rr_obs >= rr_hi:
            return hi

    return float(brentq(lambda c: float(resistance_ratio(c, T, isotope=iso)) - rr_obs, lo, hi))
