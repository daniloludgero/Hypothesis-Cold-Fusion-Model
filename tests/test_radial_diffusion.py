"""Unit tests for radial diffusion in the cylindrical cathode."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from pdd_model.model import ModelParams, PulseProtocol, simulate_single
from pdd_model.radial_diffusion import (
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

    # Mean loading changes only through the recorded surface rate.
    uptake = np.sum(0.5 * (res["dc_dt"][1:] + res["dc_dt"][:-1]) * np.diff(res["t"]))
    assert abs(res["c_bar"][-1] - res["c_bar"][0] - uptake) < 2.0e-3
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
    lumped = simulate_single(replace(p, n_shells=1), u, isotope="D", hypothesis="H0", seed=2026)
    rad_fast = simulate_radial_1d(
        p, u, diff_scale=1.0e6, n_r=20, isotope="D", hypothesis="H0", seed=2026
    )

    # Radial profile must be practically flat and volume-average must match lumped ODE closely
    assert rad_fast["summary"]["grad_c_max"] < 1.0e-4
    max_diff = float(np.max(np.abs(rad_fast["c_bar"] - lumped["c"])))
    assert max_diff < 1.0e-5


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


def test_diffusion_step_conserves_inventory_and_matches_bessel_solution():
    from scipy.special import j0, jn_zeros

    from pdd_model.model import ModelParams as P, _diffuse, _params_to_batch_dict
    from pdd_model.transport import DiffusivityParams, build_cylindrical_grid as grid_of, diffusion_modes

    # Inventory: the mean moves by exactly rate * dt for any profile.
    w = diffusion_modes(32)[3]
    p = _params_to_batch_dict([P()] * 4)
    c = np.random.default_rng(0).uniform(0.1, 0.9, (4, 32))
    rate = np.array([1.0e-4, -5.0e-5, 0.0, 3.0e-4])
    new = _diffuse(c, rate, np.full(4, 310.0), p, "D", 2.0)
    assert np.allclose(new @ w - c @ w, 2.0 * rate, atol=1.0e-14)

    # Transport: the slowest zero-flux mode J0(a r/R) decays as exp(-a^2 D t / R^2).
    # Its derivative is -J1, so a is the first zero of J1.
    a = jn_zeros(1, 1)[0]
    r = grid_of(1.0, 32, 0.005)["r_centers"]
    profile = (0.5 + 0.2 * j0(a * r))[None, :]
    one = _params_to_batch_dict([P()])
    dt = 1800.0
    out = _diffuse(profile, np.zeros(1), np.full(1, 298.15), one, "D", dt)[0]
    decay = np.exp(-a**2 * DiffusivityParams().diffusivity(298.15, "D") * dt / 1.0e-3**2)
    assert np.allclose(out, 0.5 + 0.2 * decay * j0(a * r), atol=3.0e-3)


def test_nominal_power_is_converged_in_shells_and_step():
    q = [simulate_single(ModelParams(n_shells=n, dt=dt), PulseProtocol())["Q_ex_mean"] for n, dt in ((32, 2.0), (48, 2.0), (32, 1.0))]
    assert max(q) - min(q) < 0.01 * q[0]


def test_lumped_model_cannot_describe_a_radial_control():
    """A lumped fit to a radial light-water control leaves residuals far above the noise."""
    from pdd_model.falsification import calibrate_layer1_from_controls

    plant = ModelParams(t_end=3600.0)
    lumped = calibrate_layer1_from_controls(plant, PulseProtocol(), fit_shells=1)
    radial = calibrate_layer1_from_controls(plant, PulseProtocol())
    assert radial["h2o_rr_rmse"] < 0.006
    assert lumped["h2o_rr_rmse"] > 5.0 * radial["h2o_rr_rmse"]
