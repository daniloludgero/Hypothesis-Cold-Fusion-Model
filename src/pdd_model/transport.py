"""Radial transport primitives for a cylindrical Pd cathode.

Loading c(r, t) is resolved on concentric finite volumes with zero flux at the axis.
The diffusion operator is symmetric in the volume-weighted inner product, so it is
diagonalised once and each step is advanced exactly for a surface flux held constant
over the step. Shells are thinner near the surface, where uptake sets steep gradients.
With a single shell the operator is zero and the lumped (D -> infinity) model follows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_banded

from .calibration import MEASURED
from .constants import R_GAS
from .thermodynamics import THERMO_PARAMS, maxwell_coexistence, resistance_ratio

DEFAULT_OUTER_SHELL_FRACTION: float = 0.005  # outermost shell thickness / cathode radius
TRANSPORT_MODELS: tuple[str, ...] = ("fickian", "front", "front_thermo")
_PHI_T = np.arange(250.0, 421.0, 1.0)
_PHI_NC = 4000  # loading intervals in the flux-potential table


@dataclass(frozen=True)
class DiffusivityParams:
    """Arrhenius bulk interstitial diffusivity D_X(T) = D0 * exp(-E_D / (R*T)) in FCC Pd.

    Against the data of Volkl et al. (1971), read from Kimizuka et al. (2019, Fig. 5b), D_H(298 K) is
    1% low and D_D(298 K) is 12% low (data/validation/volkl1971_pd_diffusivity_digitised.csv).

    Values used:
      - H in Pd: D0 ~ 2.90e-7 m^2/s, E_D ~ 22.2 kJ/mol  -> D_H(298 K) ~ 3.74e-11 m^2/s
      - D in Pd: D0 ~ 1.70e-7 m^2/s, E_D ~ 20.6 kJ/mol  -> D_D(298 K) ~ 4.19e-11 m^2/s
        (classic inverse isotope effect in FCC Pd near room temperature)
    """

    D0_H: float = 2.41e-7 if MEASURED else 2.90e-7  # m^2 s^-1
    E_D_H: float = 21700.0 if MEASURED else 22200.0  # J mol^-1
    D0_D: float = 1.53e-7 if MEASURED else 1.70e-7  # m^2 s^-1
    E_D_D: float = 20020.0 if MEASURED else 20600.0  # J mol^-1
    scale: float = 1.0          # Multiplicative knob for fast-diffusion / Biot sweeps

    def diffusivity(self, T_K, isotope: str = "D"):
        iso = isotope.upper()
        if iso == "D":
            d0, ed = self.D0_D, self.E_D_D
        elif iso == "H":
            d0, ed = self.D0_H, self.E_D_H
        else:
            raise ValueError(f"Unsupported isotope '{isotope}'. Expected 'D' or 'H'.")
        value = self.scale * d0 * np.exp(-ed / (R_GAS * np.clip(T_K, 250.0, 450.0)))
        return float(value) if np.ndim(value) == 0 else value


def _graded_faces(n_r: int, outer_fraction: float) -> np.ndarray:
    """Normalised face radii with geometric grading towards the surface."""
    if outer_fraction * n_r >= 1.0:
        return np.linspace(0.0, 1.0, n_r + 1)
    lo, hi = 1.0, 1.0 / outer_fraction
    for _ in range(200):
        q = 0.5 * (lo + hi)
        total = outer_fraction * float(np.sum(q ** np.arange(n_r)))
        lo, hi = (q, hi) if total < 1.0 else (lo, q)
    widths = outer_fraction * q ** np.arange(n_r)
    faces = 1.0 - np.concatenate([[0.0], np.cumsum(widths)])[::-1]
    faces[0], faces[-1] = 0.0, 1.0
    return faces


def build_cylindrical_grid(
    R_pd: float, n_r: int, outer_fraction: float | None = None
) -> dict[str, np.ndarray]:
    """Radial finite-volume grid on [0, R_pd] with normalised volume weights.

    `outer_fraction=None` gives equal shell thickness; otherwise shells are graded
    geometrically from an outermost thickness of `outer_fraction * R_pd`.
    """
    if n_r < 1:
        raise ValueError(f"n_r must be >= 1, got {n_r}.")
    faces = np.linspace(0.0, 1.0, n_r + 1) if outer_fraction is None else _graded_faces(n_r, outer_fraction)
    r_faces = R_pd * faces
    return {
        "r_faces": r_faces,
        "r_centers": 0.5 * (r_faces[:-1] + r_faces[1:]),
        "w_vol": faces[1:] ** 2 - faces[:-1] ** 2,
    }


@lru_cache(maxsize=32)
def diffusion_modes(n_r: int, outer_fraction: float | None = DEFAULT_OUTER_SHELL_FRACTION):
    """Eigen-decomposition of the radial Laplacian on a unit-radius rod.

    Returns (eigenvalues <= 0, to_shell, to_modal, weights), with
    c_shell = modal @ to_shell.T and modal = c_shell @ to_modal.T.
    """
    grid = build_cylindrical_grid(1.0, n_r, outer_fraction)
    w, rc, rf = grid["w_vol"], grid["r_centers"], grid["r_faces"][1:-1]
    # Conductance between neighbours per unit rod volume: (2 pi r / pi) / dr.
    g = 2.0 * rf / np.diff(rc)
    stiff = np.zeros((n_r, n_r))
    idx = np.arange(n_r - 1)
    stiff[idx, idx] -= g
    stiff[idx + 1, idx + 1] -= g
    stiff[idx, idx + 1] += g
    stiff[idx + 1, idx] += g
    sw = np.sqrt(w)
    lam, u = np.linalg.eigh(stiff / np.outer(sw, sw))
    lam[-1] = 0.0  # uniform mode carries the conserved inventory
    u[:, -1] = sw
    return np.minimum(lam, 0.0), u / sw[:, None], (u * sw[:, None]).T, w


def phi1(z: np.ndarray) -> np.ndarray:
    """(exp(z) - 1) / z, continuous at zero."""
    safe = np.where(z == 0.0, 1.0, z)
    return np.where(z == 0.0, 1.0, np.expm1(safe) / safe)


@lru_cache(maxsize=8)
def _flux_potential_table(isotope: str, thermodynamic: bool) -> np.ndarray:
    """Phi(c, T) = integral of D(c, T)/D_dilute dc, tabulated on (_PHI_T, loading).

    D is zero inside the alpha/beta miscibility gap, where the equilibrium chemical
    potential is flat. Outside it D is the dilute-limit value ("front"), or that value
    times the thermodynamic factor with site-blocked mobility c(1-c) dmu/dc / (R T)
    ("front_thermo"). Each table entry averages D over one loading interval.
    """
    p = THERMO_PARAMS[isotope]
    edges = np.linspace(0.0, 1.0, _PHI_NC + 1)
    c = 0.5 * (edges[:-1] + edges[1:])
    table = np.zeros((_PHI_T.size, _PHI_NC + 1))
    for k, T in enumerate(_PHI_T):
        coex = maxwell_coexistence(float(T), isotope)
        d_rel = np.ones_like(c)
        if thermodynamic:
            d_rel += c * (1.0 - c) * (p.W2 + 2.0 * p.W3 * c + 3.0 * p.W4 * c**2) / (R_GAS * T)
        # Fraction of each interval that lies outside the gap.
        inside = np.clip(np.minimum(edges[1:], coex["c_beta"]) - np.maximum(edges[:-1], coex["c_alpha"]), 0.0, None)
        d_rel = np.maximum(d_rel, 0.0) * (1.0 - inside * _PHI_NC)
        table[k, 1:] = np.cumsum(d_rel) / _PHI_NC
    return table


def flux_potential(c: np.ndarray, T_K: np.ndarray, isotope: str, thermodynamic: bool):
    """Phi and dPhi/dc for shell loadings `c` (n_batch, n_shells) at temperatures `T_K`."""
    table = _flux_potential_table(isotope.upper(), thermodynamic)
    pos_T = np.clip(T_K - _PHI_T[0], 0.0, _PHI_T.size - 1.000001)
    k = pos_T.astype(np.int64)[:, None]
    f = (pos_T - np.floor(pos_T))[:, None]
    pos_c = np.clip(c, 0.0, 1.0 - 1.0e-12) * _PHI_NC
    i = pos_c.astype(np.int64)
    lo = (1.0 - f) * table[k, i] + f * table[k + 1, i]
    hi = (1.0 - f) * table[k, i + 1] + f * table[k + 1, i + 1]
    return lo + (pos_c - i) * (hi - lo), (hi - lo) * _PHI_NC


def _solve_tridiagonal(lower, diag, upper, rhs):
    """Thomas algorithm along the last axis for a batch of systems."""
    n = diag.shape[1]
    if diag.shape[0] == 1:  # one run: LAPACK is much faster than the loop below
        ab = np.zeros((3, n))
        ab[0, 1:], ab[1], ab[2, :-1] = upper[0, :-1], diag[0], lower[0, 1:]
        return solve_banded((1, 1), ab, rhs[0], check_finite=False)[None, :]
    cp, dp = np.empty_like(diag), np.empty_like(diag)
    cp[:, 0] = upper[:, 0] / diag[:, 0]
    dp[:, 0] = rhs[:, 0] / diag[:, 0]
    for i in range(1, n):
        den = diag[:, i] - lower[:, i] * cp[:, i - 1]
        cp[:, i] = upper[:, i] / den
        dp[:, i] = (rhs[:, i] - lower[:, i] * dp[:, i - 1]) / den
    for i in range(n - 2, -1, -1):
        dp[:, i] -= cp[:, i] * dp[:, i + 1]
    return dp


def front_step(
    shells: np.ndarray,
    mean_rate: np.ndarray,
    T_K: np.ndarray,
    rate_D: np.ndarray,
    dt: float,
    isotope: str,
    thermodynamic: bool,
    outer_fraction: float | None = DEFAULT_OUTER_SHELL_FRACTION,
    tol: float = 1.0e-9,
) -> np.ndarray:
    """Backward-Euler step of dc/dt = div(D_dilute grad Phi) with a moving phase front.

    `rate_D` is D_dilute / R^2 for each run. Solved by damped Newton iteration. The
    returned loading is rebuilt from the face fluxes, so inventory is conserved exactly.
    """
    n = shells.shape[1]
    grid = build_cylindrical_grid(1.0, n, outer_fraction)
    w, rc, rf = grid["w_vol"], grid["r_centers"], grid["r_faces"][1:-1]
    g = 2.0 * rf / np.diff(rc)
    g_in, g_out = np.concatenate([[0.0], g]), np.concatenate([g, [0.0]])
    a = dt * np.asarray(rate_D, dtype=float)[:, None]
    base = shells.copy()
    base[:, -1] += dt * mean_rate / w[-1]

    def _update(x):
        phi, slope = flux_potential(x, T_K, isotope, thermodynamic)
        flux = g * np.diff(phi, axis=1)
        div = np.zeros_like(x)
        div[:, :-1] += flux
        div[:, 1:] -= flux
        return base + a * div / w, slope

    x = shells.copy()
    new, slope = _update(x)
    err = np.abs(x - new).max(axis=1)
    damp = np.ones(x.shape[0])
    for _ in range(200):
        if err.max() < tol:
            return new
        lower = -a * g_in / w * np.roll(slope, 1, axis=1)
        upper = -a * g_out / w * np.roll(slope, -1, axis=1)
        diag = 1.0 + a * (g_in + g_out) / w * slope
        step = _solve_tridiagonal(lower, diag, upper, x - new)
        trial = np.clip(x - damp[:, None] * step, 0.0, 1.0)
        new_t, slope_t = _update(trial)
        err_t = np.abs(trial - new_t).max(axis=1)
        # Newton can cycle across the kinks of Phi; shorten the step for those runs.
        ok = (err_t < err) | (damp < 0.02) | (err_t < tol)
        x = np.where(ok[:, None], trial, x)
        new = np.where(ok[:, None], new_t, new)
        slope = np.where(ok[:, None], slope_t, slope)
        err = np.where(ok, err_t, err)
        damp = np.where(ok, np.minimum(1.0, 2.0 * damp), 0.5 * damp)
    raise RuntimeError(f"moving-front step did not converge (residual {err.max():.2e})")


def parallel_resistance_ratio(c_shells, T_K, w_vol: np.ndarray, isotope: str = "D"):
    """Four-probe (R/R0) of concentric shells carrying axial current in parallel.

    The shells form parallel conductors, so the measured ratio is the area-weighted
    harmonic mean [sum_i w_i / (R/R0)(c_i, T)]^-1. Shells are the last axis.
    """
    T = np.asarray(T_K, dtype=float)[..., None]
    rr = np.maximum(np.asarray(resistance_ratio(c_shells, T, isotope=isotope), dtype=float), 1.0e-6)
    out = 1.0 / np.maximum(np.sum(w_vol / rr, axis=-1), 1.0e-12)
    return float(out) if np.ndim(out) == 0 else out


def diffusion_time_s(R_pd: float, D: float) -> float:
    """Diffusion time scale R^2 / D."""
    return float(R_pd**2 / max(D, math.ulp(0.0)))
