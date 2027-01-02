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


def test_parallel_resistance_ratio_shunting_and_uniform_limit():
    from pdd_model.radial_diffusion import build_cylindrical_grid, parallel_resistance_ratio
    from pdd_model.thermodynamics import resistance_ratio

    grid = build_cylindrical_grid(1.0e-3, 24)
    w = grid["w_vol"]

    # Uniform profile: parallel R/R0 equals single-value resistance_ratio to machine precision
    c_unif = np.full(24, 0.72)
    rr_unif = parallel_resistance_ratio(c_unif, 310.0, w, isotope="D")
    assert abs(rr_unif - float(resistance_ratio(0.72, 310.0, isotope="D"))) < 1.0e-12

    # Non-uniform profile: harmonic mean <= arithmetic mean (Jensen inequality for parallel shunting)
    c_grad = np.linspace(0.55, 0.92, 24)
    rr_shells = np.asarray(resistance_ratio(c_grad, 310.0, isotope="D"), dtype=float)
    rr_par = parallel_resistance_ratio(c_grad, 310.0, w, isotope="D")
    rr_arith = float(np.dot(w, rr_shells))
    assert rr_par < rr_arith

    # Physical 1.0 mm rod must show measurable peak flattening and naive inversion bias
    res = simulate_radial_1d(ModelParams(t_end=3600.0, dt=2.0), PulseProtocol(), n_r=24, isotope="D", hypothesis="H1")
    assert res["summary"]["RR_peak_parallel"] < res["summary"]["RR_peak_bulk"]
    assert res["summary"]["max_abs_c_inversion_bias"] > 0.05



def test_radial_charge_budget_for_multiple_geometries():
    from pdd_model.constants import FARADAY, RHO_PD, M_PD
    for radius in (0.00025, 0.001, 0.002):
        r = simulate_radial_1d(ModelParams(t_end=600.0), PulseProtocol(sigma_t=8.0), R_pd=radius, n_r=24, isotope="D", hypothesis="H0")
        n_pd = RHO_PD * np.pi * radius**2 * 0.03 / M_PD
        charge = np.cumsum(r["I"][:-1] * np.diff(r["t"]))
        assert np.all(FARADAY * n_pd * (r["c_bar"][1:] - r["c_bar"][0]) <= charge + 1e-8)
