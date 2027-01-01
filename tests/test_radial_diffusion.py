"""Unit tests for the conservative 1D cylindrical radial diffusion solver."""

from __future__ import annotations

import numpy as np

from pdd_model.model import ModelParams, PulseProtocol, simulate_single
from pdd_model.radial_diffusion import (
    DiffusivityParams,
    build_cylindrical_grid,
    simulate_radial_1d,
)


def test_cylindrical_grid_volume_weights_sum_to_one():
    grid = build_cylindrical_grid(R_pd=1.0e-3, n_r=32)
    assert np.isclose(np.sum(grid["w_vol"]), 1.0, atol=1.0e-14)
    assert np.all(grid["w_vol"] > 0.0)
    assert np.all(np.diff(grid["r_centers"]) > 0.0)


def test_radial_mass_and_energy_conservation_under_h0():
    p = ModelParams(t_end=3600.0, dt=2.0)
    u = PulseProtocol()
    res = simulate_radial_1d(p, u, n_r=24, isotope="D", hypothesis="H0", seed=2026)
    s = res["summary"]

    assert s["mass_balance_abs_err"] < 1.0e-12
    assert s["energy_rel_err"] < 1.0e-3
    assert np.all(res["c_snaps"] >= 1.0e-6)
    assert np.all(res["c_snaps"] <= 1.0 - 1.0e-6)
    assert np.allclose(res["Q_anom_shell"], 0.0)
    assert np.allclose(res["Q_anom_bulk"], 0.0)


def test_radial_gradient_and_unconditional_stability():
    p = ModelParams(t_end=3600.0, dt=2.0)
    u = PulseProtocol()
    # Physical Pd diffusivity at R=1.0 mm over 1 h must show pronounced surface > core gradient
    res = simulate_radial_1d(p, u, n_r=40, isotope="D", hypothesis="H1", seed=2026)
    assert np.all(np.isfinite(res["c_bar"]))
    assert np.all(np.isfinite(res["T_C"]))
    assert res["summary"]["grad_c_max"] > 0.05
    assert res["summary"]["c_surf_max"] > res["summary"]["c_core_max"]


def test_fast_diffusion_limit_converges_to_lumped_model():
    p = ModelParams(t_end=1800.0, dt=2.0)
    u = PulseProtocol(sigma_t=0.0)
    lumped = simulate_single(p, u, isotope="D", hypothesis="H0", seed=2026)
    rad_fast = simulate_radial_1d(
        p, u, diff_params=DiffusivityParams(scale=1.0e6), n_r=20, isotope="D", hypothesis="H0", seed=2026
    )

    # Radial profile must be practically flat and volume-average must match lumped ODE closely
    assert rad_fast["summary"]["grad_c_max"] < 1.0e-4
    max_diff = float(np.max(np.abs(rad_fast["c_bar"] - lumped["c"])))
    assert max_diff < 5.0e-3
