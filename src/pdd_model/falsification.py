"""Calorimetric residual estimator, control-only Layer-1 calibration, and blind H0 vs H1 falsification.

This module enforces strict epistemic separation:
1. Stage A (Control-only calibration): Recovers calorimeter constants (C_th, UA) from a
   blank Joule heater step-response run and loading kinetics (k_abs_0, k_des_0) from a
   matched H2O control run using only noisy synthetic sensor channels.
2. Stage B (Blind hypothesis comparison): Freezes the calibrated Layer-1 parameters and
   evaluates four blind scenarios (H0_clean, H0_artifact_no_sorp, H1_weak, H1_strong)
   plus a matched H2O isotope control. The conventional heat comes from the measured
   current and voltage; recombination fraction, UA, C_th and UA drift are integrated
   out, constrained by a paired H2O control run. Residuals are averaged in 60 s blocks,
   which reduces but does not remove serial dependence.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from .charge_balance import recombination_current
from .constants import DEFAULT_T_BATH_K, Q_DET_W, T_ZERO_C_K, get_isotope_props
from .model import ModelParams, PulseProtocol, simulate_batch, simulate_single


def generate_noisy_observations(
    sim: dict[str, Any],
    seed: int = 2026,
    sigma_T_K: float = 0.025,
    sigma_I_rel: float = 0.002,
    sigma_V_V: float = 0.003,
    sigma_RR: float = 0.004,
) -> dict[str, np.ndarray]:
    """Generate realistic noisy benchtop sensor channels from a simulated trajectory."""
    rng = np.random.default_rng(seed)
    T_true = np.asarray(sim["T_K"], dtype=float)
    I_true = np.asarray(sim["I"], dtype=float)
    V_true = np.asarray(sim["V"], dtype=float)
    RR_true = np.asarray(sim["R_R0"], dtype=float)

    T_meas = T_true + rng.normal(0.0, sigma_T_K, size=len(T_true))
    I_meas = np.maximum(0.0, I_true + rng.normal(0.0, np.maximum(1.0e-5, sigma_I_rel * I_true)))
    V_meas = np.maximum(0.0, V_true + rng.normal(0.0, sigma_V_V, size=len(V_true)))
    RR_meas = np.maximum(0.5, RR_true + rng.normal(0.0, sigma_RR, size=len(RR_true)))

    return {
        "t": np.asarray(sim["t"], dtype=float),
        "j": np.asarray(sim["j"], dtype=float),
        "T_meas_K": T_meas,
        "T_meas_C": T_meas - T_ZERO_C_K,
        "I_meas": I_meas,
        "V_meas": V_meas,
        "RR_meas": RR_meas,
    }


def estimate_excess_power(
    obs: dict[str, np.ndarray],
    C_th_hat: float,
    UA_hat: float,
    n_pd: float,
    isotope: str = "D",
    T_bath: float = DEFAULT_T_BATH_K,
    eta_rec: float = 0.12,
    dc_dt_hat: np.ndarray | None = None,
    include_sorption: bool = True,
    Q_det: float = Q_DET_W,
) -> dict[str, Any]:
    """Estimate instantaneous excess power Q_ex_hat(t) from noisy calorimeter channels.

    Applies a Savitzky-Golay smoothing filter to T_meas before differentiation.
    When `include_sorption=False`, the hydride absorption/desorption enthalpy P_sorp
    is omitted, reproducing the classic transient calorimetry artifact in pulsed cells.
    """
    iso_props = get_isotope_props(isotope)
    t = obs["t"]
    dt = float(t[1] - t[0]) if len(t) > 1 else 1.0
    T_meas = obs["T_meas_K"]
    I_meas = obs["I_meas"]
    V_meas = obs["V_meas"]

    # Choose odd smoothing window ~ 45-61 s
    win = max(7, int(round(50.0 / dt)))
    if win % 2 == 0:
        win += 1
    win = min(win, len(T_meas) if len(T_meas) % 2 == 1 else len(T_meas) - 1)

    # Use clean first-order finite difference on smoothed T for plotting, avoiding
    # polynomial-derivative Gibbs spikes across pulse edges.
    T_smooth = savgol_filter(T_meas, window_length=win, polyorder=2)
    dT_dt_hat = np.gradient(T_smooth, dt)

    estimated_rate = dc_dt_hat if dc_dt_hat is not None else np.zeros_like(I_meas)
    I_rec = recombination_current(I_meas, estimated_rate, n_pd, eta_rec)
    P_conv_hat = I_meas * V_meas - (I_meas - I_rec) * iso_props["E_th"]
    if include_sorption and dc_dt_hat is not None:
        P_sorp_hat = (-iso_props["delta_H_abs"]) * n_pd * dc_dt_hat
    else:
        P_sorp_hat = np.zeros_like(T_smooth)

    Q_ex_hat = C_th_hat * dT_dt_hat + UA_hat * (T_smooth - T_bath) - P_conv_hat - P_sorp_hat
    # Exact integral over full trajectory avoids derivative ringing completely
    E_ex_hat = float(
        C_th_hat * (T_smooth[-1] - T_smooth[0])
        + np.trapezoid(UA_hat * (T_smooth - T_bath) - P_conv_hat - P_sorp_hat, t)
    )

    t_end = float(t[-1])
    post_mask = t >= 0.5 * t_end
    early_mask = (t >= 30.0) & (t <= 600.0)
    Q_ex_mean_post = float(np.mean(Q_ex_hat[post_mask]))
    Q_ex_mean_early = float(np.mean(Q_ex_hat[early_mask]))
    Q_ex_max_early = float(np.max(Q_ex_hat[early_mask]))

    return {
        "T_smooth_K": T_smooth,
        "dT_dt_hat": dT_dt_hat,
        "P_conv_hat": P_conv_hat,
        "P_sorp_hat": P_sorp_hat,
        "Q_ex_hat": Q_ex_hat,
        "x_obs_hat": Q_ex_hat / Q_det,
        "E_ex_hat_J": E_ex_hat,
        "Q_ex_mean_post_W": Q_ex_mean_post,
        "Q_ex_mean_early_W": Q_ex_mean_early,
        "Q_ex_max_early_W": Q_ex_max_early,
    }


def calibrate_layer1_from_controls(
    true_params: ModelParams,
    base_pulse: PulseProtocol,
    seed: int = 2026,
    fit_shells: int | None = None,
    fit_transport: str | None = None,
) -> dict[str, Any]:
    """Stage A: recover (C_th, UA) from a blank Joule heater run and (k_abs_0, k_des_0) from H2O.

    `fit_shells` and `fit_transport` set the radial resolution and transport law of the
    fitted model when they should differ from the plant (for example, a Fickian model
    fitted to a cell with a moving phase boundary).

    Uses only conventional, non-anomalous control measurements with realistic sensor noise.
    """
    rng = np.random.default_rng(seed)

    # 1. Blank Joule heater step-response calibration (no electrolysis, I = 0)
    t_cal_end = 3600.0
    dt_cal = true_params.dt
    p_cal = replace(true_params, t_end=t_cal_end, dt=dt_cal)
    n_steps = int(round(t_cal_end / dt_cal)) + 1
    t_cal = np.linspace(0.0, t_cal_end, n_steps)
    heater = np.where((t_cal >= 180.0) & (t_cal < 2100.0), 3.0, 0.0)
    j_zero = np.zeros(n_steps, dtype=float)

    sim_heater = simulate_single(
        p_cal, base_pulse, isotope="H", hypothesis="H0", seed=seed + 1,
        heater_power_trace=heater, j_override=j_zero,
    )
    obs_heater = generate_noisy_observations(sim_heater, seed=seed + 2)
    T_meas_h = obs_heater["T_meas_K"]

    def _heater_residuals(x: np.ndarray) -> np.ndarray:
        c_th_try, ua_try = float(x[0]), float(x[1])
        T_mod = np.empty(n_steps, dtype=float)
        T_mod[0] = p_cal.T0
        for i in range(n_steps - 1):
            dT1 = (heater[i] - ua_try * (T_mod[i] - p_cal.T_bath)) / c_th_try
            T_p = T_mod[i] + dt_cal * dT1
            dT2 = (heater[i + 1] - ua_try * (T_p - p_cal.T_bath)) / c_th_try
            T_mod[i + 1] = T_mod[i] + 0.5 * dt_cal * (dT1 + dT2)
        return (T_mod - T_meas_h) / 0.025

    sol_h = least_squares(
        _heater_residuals,
        x0=np.array([135.0, 0.22]),
        bounds=([50.0, 0.05], [400.0, 1.0]),
    )
    C_th_hat, UA_hat = float(sol_h.x[0]), float(sol_h.x[1])
    J_h = sol_h.jac
    dof_h = max(1, len(T_meas_h) - 2)
    s2_h = float(np.sum(sol_h.fun ** 2)) / dof_h
    cov_h = np.linalg.pinv(J_h.T @ J_h) * s2_h
    C_th_se, UA_se = float(np.sqrt(max(0.0, cov_h[0, 0]))), float(np.sqrt(max(0.0, cov_h[1, 1])))
    heater_rmse_K = float(np.sqrt(np.mean((sol_h.fun * 0.025) ** 2)))

    # 2. H2O pulsed loading control calibration (recover k_abs_0, k_des_0 from R/R0 and T)
    u_ctrl = replace(base_pulse, sigma_t=0.0)
    sim_h2o = simulate_single(true_params, u_ctrl, isotope="H", hypothesis="H0", seed=seed + 3)
    obs_h2o = generate_noisy_observations(sim_h2o, seed=seed + 4)
    # Downsample to 20 s spacing during least-squares fitting for speed and statistical honesty
    stride = max(1, int(round(20.0 / true_params.dt)))

    def _h2o_residuals(x: np.ndarray) -> np.ndarray:
        k_abs_try = float(10.0 ** x[0])
        k_des_try = float(10.0 ** x[1])
        p_try = replace(true_params, C_th=C_th_hat, UA=UA_hat, k_abs_0=k_abs_try, k_des_0=k_des_try,
                        n_shells=fit_shells or true_params.n_shells,
                        transport=fit_transport or true_params.transport)
        sim_try = simulate_single(p_try, u_ctrl, isotope="H", hypothesis="H0", seed=seed + 3)
        rr_res = (sim_try["R_R0"][::stride] - obs_h2o["RR_meas"][::stride]) / 0.004
        t_res = (sim_try["T_K"][::stride] - obs_h2o["T_meas_K"][::stride]) / 0.025
        return np.concatenate([rr_res, t_res])

    sol_k = least_squares(
        _h2o_residuals,
        x0=np.array([np.log10(true_params.k_abs_0 * 0.85), np.log10(true_params.k_des_0 * 1.15)]),
        bounds=([-4.5, -6.5], [-1.2, -3.0]),
        diff_step=2.0e-3,
        max_nfev=20,
    )
    k_abs_hat = float(10.0 ** sol_k.x[0])
    k_des_hat = float(10.0 ** sol_k.x[1])
    h2o_rr_rmse = float(np.sqrt(np.mean((sol_k.fun[: len(obs_h2o["RR_meas"][::stride])] * 0.004) ** 2)))
    h2o_T_rmse = float(np.sqrt(np.mean((sol_k.fun[len(obs_h2o["RR_meas"][::stride]) :] * 0.025) ** 2)))

    calibrated_params = replace(
        true_params,
        C_th=C_th_hat,
        UA=UA_hat,
        k_abs_0=k_abs_hat,
        k_des_0=k_des_hat,
        n_shells=fit_shells or true_params.n_shells,
        transport=fit_transport or true_params.transport,
    )

    return {
        "calibrated_params": calibrated_params,
        "C_th_true": float(true_params.C_th),
        "C_th_hat": C_th_hat,
        "C_th_se": C_th_se,
        "C_th_rel_err_pct": 100.0 * (C_th_hat - true_params.C_th) / true_params.C_th,
        "UA_true": float(true_params.UA),
        "UA_hat": UA_hat,
        "UA_se": UA_se,
        "UA_rel_err_pct": 100.0 * (UA_hat - true_params.UA) / true_params.UA,
        "k_abs_0_true": float(true_params.k_abs_0),
        "k_abs_0_hat": k_abs_hat,
        "k_abs_0_rel_err_pct": 100.0 * (k_abs_hat - true_params.k_abs_0) / true_params.k_abs_0,
        "k_des_0_true": float(true_params.k_des_0),
        "k_des_0_hat": k_des_hat,
        "k_des_0_rel_err_pct": 100.0 * (k_des_hat - true_params.k_des_0) / true_params.k_des_0,
        "heater_rmse_K": heater_rmse_K,
        "h2o_rr_rmse": h2o_rr_rmse,
        "h2o_T_rmse_K": h2o_T_rmse,
        "heater_trace": {
            "t": obs_heater["t"],
            "T_meas_C": obs_heater["T_meas_C"],
            "T_true_C": sim_heater["T_C"],
            "residual_K": (sol_h.fun * 0.025),
        },
        "h2o_trace": {
            "t": obs_h2o["t"],
            "RR_meas": obs_h2o["RR_meas"],
            "RR_true": sim_h2o["R_R0"],
            "T_meas_C": obs_h2o["T_meas_C"],
            "T_true_C": sim_h2o["T_C"],
        },
    }


NUISANCE_NAMES: tuple[str, ...] = ("eta_rec", "UA_frac", "C_th_frac", "UA_drift_frac")

# Gaussian prior widths for the Stage B nuisance parameters, in NUISANCE_NAMES order.
# They are stated design assumptions, not measurements, and were fixed before the
# robustness sweep was run.
#   calibration: how far a cell may sit from the Stage A values before any control.
#   transfer: how far the test run may differ from its paired H2O control.
PRIOR_SD_CALIBRATION: tuple[float, ...] = (0.10, 0.03, 0.02, 0.03)
PRIOR_SD_TRANSFER: tuple[float, ...] = (0.01, 0.005, 0.002, 0.005)

# "model_voltage": earlier rule, conventional heat from the model's own voltage.
# "fixed": measured I and V, nuisances fixed at their Stage A values.
# "marginal": measured I and V, nuisances integrated over the calibration prior.
# "paired": as "marginal", with the prior updated by a paired H2O control run.
STAGE_B_RULES: tuple[str, ...] = ("model_voltage", "fixed", "marginal", "paired")

_BLOCK_S = 60.0
_SIGMA_T_MEAS_K = 0.025
_DISCREPANCY_K = 0.04
# 0.02 W steps, well below the Q_det threshold applied to the fitted amplitude.
_Q0_GRID = np.linspace(0.02, 2.20, 110)
_CC_GRID = np.array([0.81, 0.83, 0.85, 0.87, 0.89])


def _block_mean(arr: np.ndarray, block_len: int) -> np.ndarray:
    """Average consecutive samples (axis 0) in non-overlapping blocks."""
    n_blk = arr.shape[0] // block_len
    return arr[: n_blk * block_len].reshape(n_blk, block_len, *arr.shape[1:]).mean(axis=1)


def forward_temperature(
    params: ModelParams,
    isotope: str,
    current_A: np.ndarray,
    voltage_V: np.ndarray,
    loading_rate: np.ndarray,
    theta: np.ndarray,
    include_sorption: bool = True,
) -> np.ndarray:
    """H0 calorimeter temperature driven by measured current and voltage.

    Inputs have shape (n_t, n_run). `theta` holds offsets in NUISANCE_NAMES order,
    shape (n_theta, 4). The UA drift is a linear change over the run, expressed as a
    fraction of UA. Returns shape (n_t, n_theta, n_run).
    """
    props = get_isotope_props(isotope)
    n_t, n_run = current_A.shape
    theta = np.atleast_2d(theta)
    eta = np.clip(params.eta_rec + theta[:, 0], 0.0, 1.0)[None, :, None]
    i_rec = recombination_current(current_A[:, None, :], loading_rate[:, None, :], params.n_pd, eta)
    power = current_A[:, None, :] * voltage_V[:, None, :] - (current_A[:, None, :] - i_rec) * props["E_th"]
    if include_sorption:
        power = power + ((-props["delta_H_abs"]) * params.n_pd * loading_rate)[:, None, :]
    elapsed = np.linspace(0.0, 1.0, n_t)[:, None]
    ua = (params.UA * (1.0 + theta[:, 1][None, :] + theta[:, 3][None, :] * elapsed))[:, :, None]
    c_th = (params.C_th * (1.0 + theta[:, 2]))[:, None]

    T = np.empty_like(power)
    T[0] = params.T0
    dt = float(params.dt)
    for i in range(n_t - 1):
        d1 = (power[i] - ua[i] * (T[i] - params.T_bath)) / c_th
        d2 = (power[i + 1] - ua[i + 1] * (T[i] + dt * d1 - params.T_bath)) / c_th
        T[i + 1] = T[i] + 0.5 * dt * (d1 + d2)
    return T


def _stage_b_linearise(
    p_cal: ModelParams,
    isotope: str,
    batch: dict[str, Any],
    noise_seeds: list[int],
    include_sorption: bool,
    measured_voltage: bool = True,
) -> dict[str, Any]:
    """Block residuals (n_blk, n_run) and their nuisance sensitivities (n_blk, 4, n_run)."""
    tr = batch["traces"]
    n_run = tr["T_K"].shape[1]
    obs = [
        generate_noisy_observations(
            {"t": tr["t"], "j": tr["j"][:, k], "T_K": tr["T_K"][:, k], "I": tr["I"][:, k],
             "V": tr["V"][:, k], "R_R0": tr["R_R0"][:, k]},
            seed=noise_seeds[k], sigma_T_K=_SIGMA_T_MEAS_K,
        )
        for k in range(n_run)
    ]
    T_obs = np.stack([o["T_meas_K"] for o in obs], axis=1)
    I_meas = np.stack([o["I_meas"] for o in obs], axis=1)
    V_meas = np.stack([o["V_meas"] for o in obs], axis=1)

    # Matched H0 run conditioned on the logged current: supplies dc/dt (and model V).
    matched = simulate_batch(
        p_cal, PulseProtocol(), isotope=isotope, hypothesis="H0", n_batch=n_run,
        record_traces=True, j_override=I_meas / p_cal.A_pd,
    )["traces"]
    loading_rate = matched["dc_dt"]
    voltage = V_meas if measured_voltage else matched["V"]

    steps = np.array([0.01, 0.01, 0.01, 0.01])
    theta = np.vstack([np.zeros(4), np.diag(steps)])
    T_pred = forward_temperature(p_cal, isotope, I_meas, voltage, loading_rate, theta, include_sorption)

    block_len = max(1, int(round(_BLOCK_S / p_cal.dt)))
    pred_blk = _block_mean(T_pred, block_len)
    jac = (pred_blk[:, 1:, :] - pred_blk[:, :1, :]) / steps[None, :, None]
    return {
        "residual": _block_mean(T_obs, block_len) - pred_blk[:, 0, :],
        "jacobian": jac,
        "T_obs": T_obs,
        "I_meas": I_meas,
        "V_meas": V_meas,
        "loading_rate": loading_rate,
    }


def _source_templates(p_cal: ModelParams, pulse: PulseProtocol, measured_voltage: bool = True) -> np.ndarray:
    """Block temperature response to a 1 W-scale source for each c_crit, shape (n_cc, n_blk).

    Conditional on a measured voltage, the source only passes through the calorimeter
    (C_th, UA). With a model voltage, warming also lowers the modelled ohmic heating,
    so the response is the full H1 minus H0 temperature difference.
    """
    block_len = max(1, int(round(_BLOCK_S / p_cal.dt)))
    params = [replace(p_cal, Q0=1.0, c_crit=float(cc)) for cc in _CC_GRID]
    u = replace(pulse, sigma_t=0.0)
    h1 = simulate_batch(params, u, isotope="D", hypothesis="H1", n_batch=len(_CC_GRID), record_traces=True)["traces"]
    if measured_voltage:
        q = h1["Q_anom"]
        response = np.zeros_like(q)
        for i in range(q.shape[0] - 1):
            d1 = (q[i] - p_cal.UA * response[i]) / p_cal.C_th
            d2 = (q[i + 1] - p_cal.UA * (response[i] + p_cal.dt * d1)) / p_cal.C_th
            response[i + 1] = response[i] + 0.5 * p_cal.dt * (d1 + d2)
    else:
        h0 = simulate_batch(params, u, isotope="D", hypothesis="H0", n_batch=len(_CC_GRID), record_traces=True)
        response = h1["T_K"] - h0["traces"]["T_K"]
    return _block_mean(response, block_len).T


def _decide(
    test: dict[str, Any],
    control: dict[str, Any] | None,
    templates: np.ndarray,
    rule: str,
    block_len: int,
    q_det: float,
) -> list[dict[str, float]]:
    """Apply one Stage B rule to every run. The Gaussian marginal over nuisances is exact
    for the linearised temperature response."""
    if rule not in STAGE_B_RULES:
        raise ValueError(f"unknown Stage B rule '{rule}'")
    var = _SIGMA_T_MEAS_K**2 / block_len + _DISCREPANCY_K**2
    prior_q = np.exp(-0.5 * _Q0_GRID**2)
    prior_q /= prior_q.sum()
    log_prior = np.log(prior_q / len(_CC_GRID))[:, None] + np.zeros((1, len(_CC_GRID)))
    # Signals: one column per (q, c_crit) pair.
    signals = (_Q0_GRID[None, :, None] * templates.T[:, None, :]).reshape(templates.shape[1], -1)
    cal_cov = np.diag(np.square(PRIOR_SD_CALIBRATION))
    out = []
    for k in range(test["residual"].shape[1]):
        r = test["residual"][:, k]
        J = test["jacobian"][:, :, k]
        cov_theta = np.zeros((4, 4))
        if rule == "marginal":
            cov_theta = cal_cov
        elif rule == "paired":
            if control is None:
                raise ValueError("the paired rule needs an H2O control run")
            Jc = control["jacobian"][:, :, k]
            post = np.linalg.inv(np.linalg.inv(cal_cov) + Jc.T @ Jc / var)
            mean = post @ Jc.T @ control["residual"][:, k] / var
            r = r - J @ mean
            cov_theta = post + np.diag(np.square(PRIOR_SD_TRANSFER))
        chol = np.linalg.cholesky(var * np.eye(len(r)) + J @ cov_theta @ J.T)
        white_r = np.linalg.solve(chol, r)
        white_s = np.linalg.solve(chol, signals)
        ll0 = -0.5 * float(white_r @ white_r)
        ll = -0.5 * np.sum((white_r[:, None] - white_s) ** 2, axis=0).reshape(len(_Q0_GRID), len(_CC_GRID))
        terms = ll + log_prior
        top = float(terms.max())
        two_ln_bf = 2.0 * (top + float(np.log(np.exp(terms - top).sum())) - ll0)
        iq, ic = np.unravel_index(int(np.argmax(ll)), ll.shape)
        better = ll[iq, ic] > ll0
        q_hat = float(_Q0_GRID[iq]) if better else 0.0
        best_ll1 = max(float(ll[iq, ic]), ll0)
        out.append({
            "ll0": ll0,
            "ll1": best_ll1,
            "q0_hat_W": q_hat,
            "c_crit_hat": float(_CC_GRID[ic]) if better else 0.85,
            "n_eff_blocks": len(r),
            "two_ln_B10": float(two_ln_bf),
            "detected_H1": bool(two_ln_bf > 6.0 and q_hat > q_det),
        })
    return out


def evaluate_stage_b_case(
    p_cal: ModelParams,
    plant_test: ModelParams,
    plant_control: ModelParams,
    pulse: PulseProtocol,
    isotope: str = "D",
    hypothesis: str = "H0",
    rules: tuple[str, ...] = STAGE_B_RULES,
    n_replicates: int = 25,
    seed: int = 2026,
    include_sorption: bool = True,
    sigma_t: float = 6.0,
    templates: dict[bool, np.ndarray] | None = None,
) -> dict[str, list[dict[str, float]]]:
    """Simulate test and paired H2O control runs, then apply the requested Stage B rules."""
    if templates is None:
        templates = {m: _source_templates(p_cal, pulse, m) for m in (True, False)}
    u = replace(pulse, sigma_t=sigma_t)
    block_len = max(1, int(round(_BLOCK_S / p_cal.dt)))
    test_batch = simulate_batch(
        plant_test, u, isotope=isotope, hypothesis=hypothesis,
        n_batch=n_replicates, seed=seed, record_traces=True,
    )
    noise = [seed + 7 * k + 1 for k in range(n_replicates)]
    test = _stage_b_linearise(p_cal, isotope, test_batch, noise, include_sorption)
    control = None
    if "paired" in rules:
        control_batch = simulate_batch(
            plant_control, u, isotope="H", hypothesis="H0",
            n_batch=n_replicates, seed=seed + 50_000, record_traces=True,
        )
        control = _stage_b_linearise(p_cal, "H", control_batch, [x + 50_000 for x in noise], include_sorption)
    old = None
    if "model_voltage" in rules:
        old = _stage_b_linearise(p_cal, isotope, test_batch, noise, include_sorption, measured_voltage=False)
    return {
        rule: _decide(
            old if rule == "model_voltage" else test, control, templates[rule != "model_voltage"],
            rule, block_len, p_cal.Q_det,
        )
        for rule in rules
    }


def _compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC without external sklearn dependency."""
    y_b = np.asarray(y_true, dtype=bool)
    pos = scores[y_b]
    neg = scores[~y_b]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
    return float(wins / (len(pos) * len(neg)))


def run_blind_falsification_suite(
    base_params: ModelParams | None = None,
    base_pulse: PulseProtocol | None = None,
    n_replicates: int = 25,
    seed: int = 2026,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Stage A control calibration and Stage B blind H0 vs H1 discrimination suite."""
    bp = base_params if base_params is not None else ModelParams()
    bu = base_pulse if base_pulse is not None else PulseProtocol()

    # True plant parameters perturbed relative to nominal initial guesses
    true_params = replace(
        bp,
        C_th=bp.C_th * 1.05,
        UA=bp.UA * 0.96,
        k_abs_0=bp.k_abs_0 * 1.06,
        k_des_0=bp.k_des_0 * 0.94,
    )

    calib = calibrate_layer1_from_controls(true_params, bu, seed=seed)
    p_cal: ModelParams = calib["calibrated_params"]

    block_len = max(1, int(round(_BLOCK_S / bp.dt)))
    scenarios = [
        ("H0_clean", "D", "H0", 0.0, True),
        ("H0_artifact_no_sorp", "D", "H0", 0.0, False),
        ("H1_weak", "D", "H1", 0.45, True),
        ("H1_strong", "D", "H1", 1.20, True),
        ("H2O_control", "H", "H1", 1.20, True),
    ]
    templates = _source_templates(p_cal, bu)
    run_rows: list[dict[str, Any]] = []
    artifact_comparison: dict[str, Any] = {}

    for sc_idx, (scen_name, iso, hyp, q0_true, inc_sorp) in enumerate(scenarios):
        sc_seed = int(seed + 1000 + sc_idx * 100)
        u_sc = replace(bu, sigma_t=0.0 if scen_name == "H0_artifact_no_sorp" else 6.0)
        batch_sc = simulate_batch(
            replace(true_params, Q0=q0_true), u_sc, isotope=iso, hypothesis=hyp,
            n_batch=n_replicates, seed=sc_seed, record_traces=True,
        )
        control_sc = simulate_batch(
            true_params, u_sc, isotope="H", hypothesis="H0",
            n_batch=n_replicates, seed=sc_seed + 50_000, record_traces=True,
        )
        noise = [sc_seed + 7 * k + 1 for k in range(n_replicates)]
        test = _stage_b_linearise(p_cal, iso, batch_sc, noise, inc_sorp)
        control = _stage_b_linearise(p_cal, "H", control_sc, [x + 50_000 for x in noise], inc_sorp)
        decisions = _decide(test, control, templates, "paired", block_len, p_cal.Q_det)

        if scen_name == "H0_clean":
            # Noiseless matched-model curve: the sorption term on its own.
            t_arr = batch_sc["traces"]["t"]
            p_sorp = simulate_single(p_cal, replace(bu, sigma_t=0.0), isotope=iso, hypothesis="H0")["P_sorp"]
            zeros = np.zeros_like(t_arr)
            early = (t_arr >= 30.0) & (t_arr <= 600.0)
            artifact_comparison = {
                "t": t_arr,
                "Q_ex_with_sorp": zeros,
                "Q_ex_without_sorp": p_sorp.copy(),
                "early_max_with_sorp_W": 0.0,
                "early_max_without_sorp_W": float(np.max(p_sorp[early])),
                "early_mean_with_sorp_W": 0.0,
                "early_mean_without_sorp_W": float(np.mean(p_sorp[early])),
            }

        for rep, dec in enumerate(decisions):
            est = estimate_excess_power(
                {"t": batch_sc["traces"]["t"], "T_meas_K": test["T_obs"][:, rep],
                 "I_meas": test["I_meas"][:, rep], "V_meas": test["V_meas"][:, rep]},
                C_th_hat=p_cal.C_th, UA_hat=p_cal.UA, n_pd=p_cal.n_pd, isotope=iso,
                T_bath=p_cal.T_bath, eta_rec=p_cal.eta_rec,
                dc_dt_hat=test["loading_rate"][:, rep], include_sorption=inc_sorp, Q_det=p_cal.Q_det,
            )
            delta_aic = 2.0 * 2 - 2.0 * (dec["ll1"] - dec["ll0"])
            delta_bic = 2.0 * np.log(dec["n_eff_blocks"]) - 2.0 * (dec["ll1"] - dec["ll0"])
            run_rows.append({
                "scenario": scen_name,
                "isotope": iso,
                "true_hyp": hyp,
                "q0_true_W": q0_true,
                "include_sorption": inc_sorp,
                "replicate": rep,
                **dec,
                "delta_AIC": float(delta_aic),
                "delta_BIC": float(delta_bic),
                "Q_ex_mean_post_W": est["Q_ex_mean_post_W"],
                "Q_ex_max_early_W": est["Q_ex_max_early_W"],
                "E_ex_hat_J": est["E_ex_hat_J"],
            })

    df_runs = pd.DataFrame(run_rows)

    # Aggregate summary metrics by scenario
    scen_summary_rows: list[dict[str, Any]] = []
    for scen_name, _, _, q0_true, inc_sorp in scenarios:
        sub = df_runs[df_runs["scenario"] == scen_name]
        det_rate = float(sub["detected_H1"].mean())
        scen_summary_rows.append({
            "scenario": scen_name,
            "q0_true_W": q0_true,
            "include_sorption": inc_sorp,
            "n_replicates": int(len(sub)),
            "detection_rate": det_rate,
            "median_2lnB10": float(sub["two_ln_B10"].median()),
            "iqr_2lnB10": float(sub["two_ln_B10"].quantile(0.75) - sub["two_ln_B10"].quantile(0.25)),
            "median_delta_BIC": float(sub["delta_BIC"].median()),
            "q0_hat_mean_W": float(sub["q0_hat_W"].mean()),
            "q0_hat_rmse_W": float(np.sqrt(np.mean((sub["q0_hat_W"] - q0_true) ** 2))),
            "Q_ex_post_mean_W": float(sub["Q_ex_mean_post_W"].mean()),
        })
    df_scen = pd.DataFrame(scen_summary_rows)

    # ROC-AUC: H1_strong vs H0_clean, and all H1 (weak+strong) vs H0_clean
    sub_h0 = df_runs[df_runs["scenario"] == "H0_clean"]
    sub_h1w = df_runs[df_runs["scenario"] == "H1_weak"]
    sub_h1s = df_runs[df_runs["scenario"] == "H1_strong"]
    sub_h2o = df_runs[df_runs["scenario"] == "H2O_control"]
    sub_h0art = df_runs[df_runs["scenario"] == "H0_artifact_no_sorp"]

    roc_strong = _compute_roc_auc(
        np.concatenate([np.zeros(len(sub_h0)), np.ones(len(sub_h1s))]),
        np.concatenate([sub_h0["two_ln_B10"].to_numpy(), sub_h1s["two_ln_B10"].to_numpy()]),
    )
    roc_all = _compute_roc_auc(
        np.concatenate([np.zeros(len(sub_h0)), np.ones(len(sub_h1w) + len(sub_h1s))]),
        np.concatenate([
            sub_h0["two_ln_B10"].to_numpy(),
            sub_h1w["two_ln_B10"].to_numpy(),
            sub_h1s["two_ln_B10"].to_numpy(),
        ]),
    )

    metrics = {
        "calibration": {
            k: calib[k]
            for k in (
                "C_th_true", "C_th_hat", "C_th_se", "C_th_rel_err_pct",
                "UA_true", "UA_hat", "UA_se", "UA_rel_err_pct",
                "k_abs_0_true", "k_abs_0_hat", "k_abs_0_rel_err_pct",
                "k_des_0_true", "k_des_0_hat", "k_des_0_rel_err_pct",
                "heater_rmse_K", "h2o_rr_rmse", "h2o_T_rmse_K",
            )
        },
        "n_replicates": n_replicates,
        "fpr_H0_clean": float(sub_h0["detected_H1"].mean()),
        "fpr_H0_artifact_no_sorp": float(sub_h0art["detected_H1"].mean()),
        "fpr_H2O_control": float(sub_h2o["detected_H1"].mean()),
        "tpr_H1_weak": float(sub_h1w["detected_H1"].mean()),
        "tpr_H1_strong": float(sub_h1s["detected_H1"].mean()),
        "median_2lnB10_H0_clean": float(sub_h0["two_ln_B10"].median()),
        "median_2lnB10_H1_weak": float(sub_h1w["two_ln_B10"].median()),
        "median_2lnB10_H1_strong": float(sub_h1s["two_ln_B10"].median()),
        "median_2lnB10_H2O_control": float(sub_h2o["two_ln_B10"].median()),
        "median_2lnB10_H0_artifact": float(
            df_runs.loc[df_runs["scenario"] == "H0_artifact_no_sorp", "two_ln_B10"].median()
        ),
        "q0_rmse_H1_weak_W": float(
            np.sqrt(np.mean((df_runs.loc[df_runs["scenario"] == "H1_weak", "q0_hat_W"] - 0.45) ** 2))
        ),
        "q0_rmse_H1_strong_W": float(np.sqrt(np.mean((sub_h1s["q0_hat_W"] - 1.20) ** 2))),
        "roc_auc_strong": roc_strong,
        "roc_auc_all": roc_all,
        "sorption_early_max_with_W": float(artifact_comparison["early_max_with_sorp_W"]),
        "sorption_early_max_without_W": float(artifact_comparison["early_max_without_sorp_W"]),
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        df_runs.to_csv(out / "blind_falsification_runs.csv", index=False)
        df_scen.to_csv(out / "blind_falsification_summary.csv", index=False)
        with open(out / "falsification_metrics.json", "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)

    return {
        "calibration": calib,
        "df_runs": df_runs,
        "df_summary": df_scen,
        "artifact_comparison": artifact_comparison,
        "metrics": metrics,
    }
