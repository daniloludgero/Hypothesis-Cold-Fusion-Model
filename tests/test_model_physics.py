"""Physics invariants, energy conservation, and single-vs-batch equivalence tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from pdd_model import ModelParams, PulseProtocol, simulate_batch, simulate_single


def test_single_matches_batch_to_machine_precision():
    p = ModelParams(t_end=600.0, dt=2.0)
    u = PulseProtocol(sigma_t=8.0)
    single = simulate_single(p, u, isotope="D", hypothesis="H1", seed=1234)
    batch = simulate_batch(p, u, isotope="D", hypothesis="H1", n_batch=1, seed=1234, record_traces=True)

    assert np.isclose(single["c_max"], batch["c_max"][0], atol=1.0e-11, rtol=1.0e-11)
    assert np.isclose(single["T_max_C"], batch["T_max_C"][0], atol=1.0e-11, rtol=1.0e-11)
    assert np.isclose(single["Q_ex_mean"], batch["Q_ex_mean"][0], atol=1.0e-11, rtol=1.0e-11)
    assert np.allclose(single["c"], batch["traces"]["c"][:, 0], atol=1.0e-11)
    assert np.allclose(single["T_K"], batch["traces"]["T_K"][:, 0], atol=1.0e-11)


def test_energy_conservation_and_state_bounds_under_h0():
    p = ModelParams(t_end=3600.0, dt=2.0)
    u = PulseProtocol(sigma_t=0.0)
    r = simulate_single(p, u, isotope="D", hypothesis="H0", seed=2026)

    assert r["energy_rel_err"] < 0.005
    assert np.all((r["c"] > 0.0) & (r["c"] < 1.0))
    assert np.all((r["theta_pass"] >= 0.0) & (r["theta_pass"] <= 1.0))
    assert np.all((r["Df"] >= 0.0) & (r["Df"] <= 1.0))
    assert np.all(r["T_K"] > 273.15)
    assert np.all(r["Q_anom"] == 0.0)
    # Non-zero transient sorption heat during loading
    assert np.max(np.abs(r["P_sorp"])) > 0.05


def test_h2o_control_identical_under_h0_and_h1():
    p = ModelParams(t_end=1800.0, dt=2.0, Q0=1.5)
    u = PulseProtocol(sigma_t=0.0)
    h0 = simulate_single(p, u, isotope="H", hypothesis="H0", seed=99)
    h1 = simulate_single(p, u, isotope="H", hypothesis="H1", seed=99)

    assert np.allclose(h0["T_K"], h1["T_K"], atol=1.0e-12)
    assert np.allclose(h0["c"], h1["c"], atol=1.0e-12)
    assert np.all(h1["Q_anom"] == 0.0)


def test_deterministic_reproducibility():
    p = ModelParams(t_end=1200.0, dt=2.0)
    u = PulseProtocol(sigma_t=10.0)
    r1 = simulate_single(p, u, isotope="D", hypothesis="H1", seed=42)
    r2 = simulate_single(p, u, isotope="D", hypothesis="H1", seed=42)
    r3 = simulate_single(replace(p), replace(u), isotope="D", hypothesis="H1", seed=43)

    assert np.array_equal(r1["c"], r2["c"])
    assert np.array_equal(r1["T_K"], r2["T_K"])
    assert not np.array_equal(r1["j"], r3["j"])
