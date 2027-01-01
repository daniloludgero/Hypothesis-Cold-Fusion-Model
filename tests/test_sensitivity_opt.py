"""Tests for Saltelli-Sobol sensitivity indices, timing-jitter sweep, and robust optimization."""

from __future__ import annotations

import numpy as np

from pdd_model.constants import T_SAFE_MAX_C
from pdd_model.optimization import run_operational_window_and_optimization
from pdd_model.sensitivity import run_sensitivity_suite


def test_sobol_indices_and_jitter_dispersion():
    res = run_sensitivity_suite(
        n_mc=64,
        n_sobol=32,
        m_inner_sobol=4,
        n_jitter_mc=40,
        seed=2026,
        output_dir=None,
    )
    df_s = res["df_sobol"]
    assert np.all(np.isfinite(df_s["S1"]))
    assert np.all(np.isfinite(df_s["ST"]))
    # Total effect must be >= first-order effect (allowing small Monte Carlo noise at n=32)
    assert np.all(df_s["ST"] >= df_s["S1"] - 0.15)

    # Near-boundary jitter must strictly increase dispersion SD[Q_ex_mean] from sigma_t=0 to 30 s
    s = res["summary"]
    assert s["jitter_nb_sd_at_30"] > s["jitter_nb_sd_at_0"]
    assert s["cooling_T_max_at_min_UA"] > s["cooling_T_max_at_max_UA"]


def test_robust_optimization_respects_thermal_safety():
    res = run_operational_window_and_optimization(
        n_duty=5,
        n_period=5,
        m_grid_mc=4,
        n_audit_mc=40,
        seed=2026,
        output_dir=None,
    )
    df_st = res["df_stages"].set_index("stage")
    rob = df_st.loc["Robust optimum"]
    bnd = df_st.loc["Sub-threshold boundary"]

    assert rob["det_T_max_C"] <= T_SAFE_MAX_C
    assert rob["mc_T_max_C_P95"] <= T_SAFE_MAX_C + 2.0
    assert rob["mc_P_cross"] >= bnd["mc_P_cross"]
