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

from .constants import R_GAS
from .thermodynamics import resistance_ratio

DEFAULT_OUTER_SHELL_FRACTION: float = 0.005  # outermost shell thickness / cathode radius


@dataclass(frozen=True)
class DiffusivityParams:
    """Arrhenius bulk interstitial diffusivity D_X(T) = D0 * exp(-E_D / (R*T)) in FCC Pd.

    Reference magnitudes (Volkl & Alefeld 1978; Flanagan & Oates 1991; Lasser 1983):
      - H in Pd: D0 ~ 2.90e-7 m^2/s, E_D ~ 22.2 kJ/mol  -> D_H(298 K) ~ 3.74e-11 m^2/s
      - D in Pd: D0 ~ 1.70e-7 m^2/s, E_D ~ 20.6 kJ/mol  -> D_D(298 K) ~ 4.19e-11 m^2/s
        (classic inverse isotope effect in FCC Pd near room temperature)
    """

    D0_H: float = 2.90e-7       # m^2 s^-1
    E_D_H: float = 22200.0      # J mol^-1
    D0_D: float = 1.70e-7       # m^2 s^-1
    E_D_D: float = 20600.0      # J mol^-1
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
