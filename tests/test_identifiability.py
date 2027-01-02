"""Unit tests for practical identifiability (FIM, CRLB, channel ablation, and Profile Likelihoods)."""

from __future__ import annotations

import numpy as np

from pdd_model.identifiability import (
    PARAM_NAMES,
    compute_fim_analysis,
    compute_profile_likelihoods,
)
from pdd_model.model import ModelParams, PulseProtocol


def test_fim_positive_semidefinite_and_channel_monotone():
    bp = ModelParams(t_end=3600.0, dt=2.0)
    bu = PulseProtocol(sigma_t=0.0)

    fim_rr = compute_fim_analysis(bp, bu, channels=("R_R0",), isotope="H", stride_s=30.0)
    fim_full = compute_fim_analysis(bp, bu, channels=("V", "T_K", "R_R0"), isotope="H", stride_s=30.0)

    assert np.allclose(fim_full["FIM"], fim_full["FIM"].T, atol=1.0e-10)
    assert min(fim_full["eigvals"]) > 0.0
    assert np.isfinite(fim_full["condition_number"])
    # Adding V and T channels must strictly reduce (or match) CRLB variance vs R/R0 alone
    for nm in PARAM_NAMES:
        assert fim_full["rse_pct"][nm] <= fim_rr["rse_pct"][nm] + 1.0e-9
        assert fim_full["vif"][nm] >= 1.0 - 1.0e-9


def test_profile_likelihoods_practically_identifiable_with_three_channels():
    bp = ModelParams(t_end=3600.0, dt=2.0)
    bu = PulseProtocol(sigma_t=0.0)

    pl = compute_profile_likelihoods(
        bp, bu, channels=("V", "T_K", "R_R0"), isotope="H",
        stride_s=40.0, n_grid=7, seed=2026,
    )
    for nm in PARAM_NAMES:
        pr = pl["profiles"][nm]
        assert pr["status"] == "PRACTICALLY_IDENTIFIABLE"
        assert np.isfinite(pr["ci95_pl_lo_log10"])
        assert np.isfinite(pr["ci95_pl_hi_log10"])
        assert pr["ci95_pl_lo_log10"] < pr["theta_mle_log10"] < pr["ci95_pl_hi_log10"]
        assert min(pr["delta_chi2"]) == 0.0
        # The scan window must resolve the interval: it should agree with the
        # local Gaussian (Cramer-Rao) estimate for this near-linear problem.
        gauss_half = 1.96 * pr["rse_fim_pct"]
        assert abs(pr["ci95_pl_rel_pct_half"] / gauss_half - 1.0) < 0.25


def test_extended_5param_identifiability_nuisances():
    from pdd_model.identifiability import compute_extended_fim_5p

    bp = ModelParams(t_end=3600.0, dt=2.0, dUA_dmL=2.0e-3, evap_rate_mL_s=5.0e-4)
    bu = PulseProtocol(sigma_t=0.0)

    fim_full = compute_extended_fim_5p(bp, bu, channels=("V", "T_K", "R_R0"), isotope="H", stride_s=30.0)
    fim_tonly = compute_extended_fim_5p(bp, bu, channels=("T_K",), isotope="H", stride_s=30.0)

    assert fim_full["FIM"].shape == (5, 5)
    assert min(fim_full["eigvals"]) > 0.0
    # Additional independent channels must add information and reduce each
    # marginal uncertainty, without assuming a fixed percentage precision.
    for name in ("k_abs_0_rse_pct", "k_des_0_rse_pct", "k_pass_ox_rse_pct", "eta_rec_se", "dUA_dmL_se_mW_K_mL"):
        assert 0.0 < fim_full["phys_se"][name] < fim_tonly["phys_se"][name]
    assert fim_full["CORR"][3, 4] < -0.3
    assert fim_full["condition_number"] < fim_tonly["condition_number"]
    assert fim_full["vif"]["eta_rec"] < fim_tonly["vif"]["eta_rec"]

