"""Radial view of a single cathode run: profiles, resistance inversion and closure checks.

The transport itself lives in `transport.py` and is integrated by `model.simulate_batch`.
This module runs one trajectory and reports what the lumped description would miss.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from .constants import DEFAULT_CATHODE_LENGTH_M, DEFAULT_CATHODE_RADIUS_M, get_isotope_props
from .model import ModelParams, PulseProtocol, _sigmoid, simulate_single, with_cathode_radius
from .thermodynamics import invert_resistance_ratio, resistance_ratio
from .transport import (
    DEFAULT_OUTER_SHELL_FRACTION,
    DiffusivityParams,
    build_cylindrical_grid,
    diffusion_time_s,
    parallel_resistance_ratio,
)

__all__ = [
    "DiffusivityParams",
    "build_cylindrical_grid",
    "parallel_resistance_ratio",
    "simulate_radial_1d",
]


def _bulk_source_power(p: ModelParams, sim: dict[str, Any], hypothesis: str, isotope: str) -> np.ndarray:
    """Source power obtained by putting the mean loading and mean rate in the H1 window."""
    if hypothesis != "H1" or get_isotope_props(isotope)["delta_D"] <= 0.0:
        return np.zeros_like(sim["t"])
    ratio = np.maximum(sim["Df"], 1.0e-8) / p.Df_star
    return (
        p.Q0
        * _sigmoid((sim["c"] - p.c_crit) / p.delta_c)
        * _sigmoid((np.abs(sim["dc_dt"]) - p.J_crit) / p.delta_J)
        * ratio * np.exp(1.0 - ratio)
        * (1.0 - sim["theta_pass"])
    )


def simulate_radial_1d(
    params: ModelParams | None = None,
    pulse: PulseProtocol | None = None,
    R_pd: float = DEFAULT_CATHODE_RADIUS_M,
    L_pd: float = DEFAULT_CATHODE_LENGTH_M,
    n_r: int | None = None,
    diff_scale: float = 1.0,
    isotope: str = "D",
    hypothesis: str = "H1",
    seed: int = 2026,
    n_snapshots: int = 121,
) -> dict[str, Any]:
    """Simulate one run and add radial diagnostics to its traces."""
    p = params if params is not None else ModelParams()
    if (R_pd, L_pd) != (DEFAULT_CATHODE_RADIUS_M, DEFAULT_CATHODE_LENGTH_M):
        p = with_cathode_radius(p, R_pd, L_pd)
    p = replace(p, D_scale=diff_scale, n_shells=n_r if n_r is not None else p.n_shells)
    u = pulse if pulse is not None else PulseProtocol()
    hyp = hypothesis.upper()
    sim = simulate_single(p, u, isotope=isotope, hypothesis=hyp, seed=seed)

    t, c_bar, shells = sim["t"], sim["c"], sim["c_shells"]
    grid = build_cylindrical_grid(R_pd, p.n_shells, DEFAULT_OUTER_SHELL_FRACTION)
    D_X = DiffusivityParams(scale=diff_scale).diffusivity(sim["T_K"], isotope)
    q_bulk = _bulk_source_power(p, sim, hyp, isotope)
    rr_bulk = np.asarray(resistance_ratio(c_bar, sim["T_K"], isotope=isotope), dtype=float)
    rr_par = sim["R_R0"]

    # Loading an experimenter infers by inverting the measured resistance with the
    # calibration curve of a uniformly loaded rod.
    peak = int(np.argmax(rr_par))
    c_naive = np.array([
        invert_resistance_ratio(float(rr_par[k]), float(sim["T_K"][k]), isotope=isotope, branch="high" if k > peak else "low")
        for k in range(len(t))
    ])
    bias = c_naive - c_bar
    grad = sim["c_surf"] - sim["c_core"]
    snap = np.unique(np.linspace(0, len(t) - 1, min(n_snapshots, len(t))).astype(int))
    post = t >= 0.5 * p.t_end
    return {
        **{k: v for k, v in sim.items() if isinstance(v, np.ndarray) and k != "c_shells"},
        "r_centers_m": grid["r_centers"],
        "r_norm": grid["r_centers"] / R_pd,
        "w_vol": grid["w_vol"],
        "t_snaps": t[snap],
        "c_snaps": shells[snap],
        "c_bar": c_bar,
        "grad_c": grad,
        "D_X": D_X,
        "Q_anom_shell": sim["Q_anom"],
        "Q_anom_bulk": q_bulk,
        "R_R0_bulk": rr_bulk,
        "R_R0_parallel": rr_par,
        "c_inferred_naive": c_naive,
        "c_inversion_bias": bias,
        "summary": {
            "isotope": isotope.upper(),
            "hypothesis": hyp,
            "R_pd_m": float(R_pd),
            "n_r": int(p.n_shells),
            "diff_scale": float(diff_scale),
            "tau_D_298K_s": diffusion_time_s(R_pd, float(D_X[0])),
            "t_crit_s": sim["t_crit"],
            "c_bar_max": float(np.max(c_bar)),
            "c_surf_max": float(np.max(sim["c_surf"])),
            "c_core_max": float(np.max(sim["c_core"])),
            "c_bar_final": float(c_bar[-1]),
            "c_surf_final": float(sim["c_surf"][-1]),
            "c_core_final": float(sim["c_core"][-1]),
            "grad_c_max": float(np.max(np.abs(grad))),
            "T_max_C": sim["T_max_C"],
            "Q_shell_mean_post_W": float(np.mean(sim["Q_anom"][post])),
            "Q_bulk_mean_post_W": float(np.mean(q_bulk[post])),
            "Q_shell_max_W": sim["Q_ex_max"],
            "RR_peak_bulk": float(np.max(rr_bulk)),
            "RR_peak_parallel": float(np.max(rr_par)),
            "max_abs_RR_diff": float(np.max(np.abs(rr_par - rr_bulk))),
            "max_abs_c_inversion_bias": float(np.max(np.abs(bias))),
            "final_c_inversion_bias": float(bias[-1]),
            "rmse_c_inversion_bias": float(np.sqrt(np.mean(bias**2))),
            "energy_rel_err": sim["energy_rel_err"],
        },
    }
