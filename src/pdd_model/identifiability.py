"""Practical identifiability analysis via Fisher Information Matrix (FIM) and Profile Likelihoods.

Quantifies the extent to which the three core kinetic/surface parameters
    theta = [log10(k_abs_0), log10(k_des_0), log10(k_pass_ox)]
are practically separable using only realistic benchtop observables V(t), T(t), and R/R0(t)
under conventional H0 control dynamics.

Implements:
1. Scale-invariant log10 Fisher Information Matrix (FIM), Cramér-Rao lower bounds (CRLB),
   eigenvalue spectrum, condition number kappa(FIM), pairwise correlation matrix, and
   Variance Inflation Factors (VIF).
2. Channel ablation study across sensor subsets:
   `T_only`, `V_only`, `RR_only`, `T_plus_RR`, `V_plus_T_plus_RR`, plus a direct
   comparison of pulsed galvanostatic vs. steady-DC excitation.
3. Exact nonlinear Profile Likelihoods (Raue et al. 2009, Bioinformatics 25:1923-1929)
   with 95% chi-squared confidence threshold (Delta chi^2 = 3.8415) and automatic
   practical-identifiability classification.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .falsification import generate_noisy_observations
from .model import ModelParams, PulseProtocol, simulate_batch, simulate_single

PARAM_NAMES: tuple[str, ...] = ("k_abs_0", "k_des_0", "k_pass_ox")
PARAM_LABELS: dict[str, str] = {
    "k_abs_0": r"$k_{\mathrm{abs},0}$",
    "k_des_0": r"$k_{\mathrm{des},0}$",
    "k_pass_ox": r"$k_{\mathrm{pass,ox}}$",
}
CHANNEL_NOISE_DEFAULT: dict[str, float] = {
    "V": 0.003,      # V (3 mV DVM noise)
    "T_K": 0.025,    # K (25 mK thermistor noise)
    "R_R0": 0.004,   # dimensionless 4-probe resistance ratio noise
}
CHI2_95_1DOF: float = 3.841458820694124  # scipy.stats.chi2.ppf(0.95, df=1)


def _theta_from_params(p: ModelParams) -> np.ndarray:
    return np.array([math.log10(p.k_abs_0), math.log10(p.k_des_0), math.log10(p.k_pass_ox)], dtype=float)


def _params_from_theta(base: ModelParams, theta: np.ndarray) -> ModelParams:
    return replace(
        base,
        k_abs_0=float(10.0 ** theta[0]),
        k_des_0=float(10.0 ** theta[1]),
        k_pass_ox=float(10.0 ** theta[2]),
    )


def compute_fim_analysis(
    base_params: ModelParams | None = None,
    pulse: PulseProtocol | None = None,
    channels: tuple[str, ...] = ("V", "T_K", "R_R0"),
    channel_sigmas: dict[str, float] | None = None,
    isotope: str = "H",
    stride_s: float = 20.0,
    fd_step: float = 1.0e-3,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute log10 Fisher Information Matrix, CRLB, eigenvalues, correlations, and VIFs."""
    bp = base_params if base_params is not None else ModelParams()
    bu = replace(pulse if pulse is not None else PulseProtocol(), sigma_t=0.0)
    sigmas = dict(CHANNEL_NOISE_DEFAULT)
    if channel_sigmas is not None:
        sigmas.update(channel_sigmas)

    theta0 = _theta_from_params(bp)
    d = len(PARAM_NAMES)

    # Evaluate all 2*d central-difference perturbations in one vectorized batch
    p_list: list[ModelParams] = []
    u_list: list[PulseProtocol] = []
    for i in range(d):
        tp = theta0.copy()
        tm = theta0.copy()
        tp[i] += fd_step
        tm[i] -= fd_step
        p_list.append(_params_from_theta(bp, tp))
        p_list.append(_params_from_theta(bp, tm))
        u_list.extend([bu, bu])

    batch = simulate_batch(p_list, u_list, isotope=isotope, hypothesis="H0", seed=seed, record_traces=True)
    traces = batch["traces"]
    stride = max(1, int(round(stride_s / bp.dt)))

    fim_total = np.zeros((d, d), dtype=float)
    fim_by_channel: dict[str, np.ndarray] = {}

    for ch in channels:
        arr = traces[ch][::stride, :]  # (n_obs, 2*d)
        jac = np.empty((arr.shape[0], d), dtype=float)
        for i in range(d):
            jac[:, i] = (arr[:, 2 * i] - arr[:, 2 * i + 1]) / (2.0 * fd_step)
        fim_ch = (jac.T @ jac) / (sigmas[ch] ** 2)
        fim_by_channel[ch] = fim_ch
        fim_total += fim_ch

    eigvals = np.linalg.eigvalsh(fim_total)[::-1]  # descending
    lam_max = float(eigvals[0])
    lam_min = float(max(eigvals[-1], 0.0))
    cond_num = float(lam_max / lam_min) if lam_min > 1.0e-18 else float("inf")

    cov = np.linalg.pinv(fim_total)
    sd_log10 = np.sqrt(np.maximum(0.0, np.diag(cov)))
    # Relative standard error in linear parameter space: d(k)/k = ln(10) * sd(log10 k)
    rse_pct = 100.0 * math.log(10.0) * sd_log10
    ci95_half_log10 = 1.959963984540054 * sd_log10

    denom = np.outer(sd_log10, sd_log10)
    corr = np.where(denom > 1.0e-30, cov / np.maximum(denom, 1.0e-30), 0.0)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)

    # Variance Inflation Factor: VIF_i = Cov_ii * FIM_ii (>= 1; 1 = orthogonal)
    vif = np.diag(cov) * np.diag(fim_total)

    # Per-channel fractional information share on the diagonal
    diag_total = np.maximum(np.diag(fim_total), 1.0e-30)
    ch_shares = {
        ch: {PARAM_NAMES[i]: float(fim_by_channel[ch][i, i] / diag_total[i]) for i in range(d)}
        for ch in channels
    }

    return {
        "channels": list(channels),
        "isotope": isotope,
        "stride_s": float(stride_s),
        "n_obs_per_channel": int(traces[channels[0]][::stride, 0].shape[0]),
        "theta0_log10": theta0.tolist(),
        "FIM": fim_total,
        "COV": cov,
        "CORR": corr,
        "eigvals": eigvals.tolist(),
        "condition_number": cond_num,
        "sd_log10": {PARAM_NAMES[i]: float(sd_log10[i]) for i in range(d)},
        "rse_pct": {PARAM_NAMES[i]: float(rse_pct[i]) for i in range(d)},
        "ci95_half_log10": {PARAM_NAMES[i]: float(ci95_half_log10[i]) for i in range(d)},
        "vif": {PARAM_NAMES[i]: float(vif[i]) for i in range(d)},
        "channel_info_share": ch_shares,
    }


def compute_profile_likelihoods(
    base_params: ModelParams | None = None,
    pulse: PulseProtocol | None = None,
    channels: tuple[str, ...] = ("V", "T_K", "R_R0"),
    channel_sigmas: dict[str, float] | None = None,
    isotope: str = "H",
    stride_s: float = 20.0,
    n_grid: int = 13,
    span_factor: float = 4.5,
    min_half_span_log10: float = 0.03,
    max_half_span_log10: float = 0.35,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute Raue et al. (2009) profile likelihoods for [k_abs_0, k_des_0, k_pass_ox]."""
    bp = base_params if base_params is not None else ModelParams()
    bu = replace(pulse if pulse is not None else PulseProtocol(), sigma_t=0.0)
    sigmas = dict(CHANNEL_NOISE_DEFAULT)
    if channel_sigmas is not None:
        sigmas.update(channel_sigmas)

    # First compute FIM to size scan windows sensibly around CRLB
    fim_res = compute_fim_analysis(
        bp, bu, channels=channels, channel_sigmas=sigmas,
        isotope=isotope, stride_s=stride_s, seed=seed,
    )

    # Generate one realistic noisy benchmark trajectory under H0
    sim_true = simulate_single(bp, bu, isotope=isotope, hypothesis="H0", seed=seed)
    obs = generate_noisy_observations(
        sim_true,
        seed=seed + 10,
        sigma_T_K=sigmas["T_K"],
        sigma_V_V=sigmas["V"],
        sigma_RR=sigmas["R_R0"],
    )
    stride = max(1, int(round(stride_s / bp.dt)))
    obs_map = {
        "V": obs["V_meas"][::stride],
        "T_K": obs["T_meas_K"][::stride],
        "R_R0": obs["RR_meas"][::stride],
    }

    theta_true = _theta_from_params(bp)
    lo_all = theta_true - 1.5
    hi_all = theta_true + 1.5

    def _eval_res_and_jac(theta: np.ndarray, free_idx: list[int], h: float = 2.0e-3) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate residual vector and forward-difference Jacobian in ONE vectorized batch."""
        p_l = [_params_from_theta(bp, theta)]
        u_l = [bu]
        for k in free_idx:
            tp = theta.copy()
            tp[k] += h
            p_l.append(_params_from_theta(bp, tp))
            u_l.append(bu)
        b = simulate_batch(p_l, u_l, isotope=isotope, hypothesis="H0", seed=seed, record_traces=True)
        tr = b["traces"]
        res_parts = []
        jac_parts = []
        for ch in channels:
            arr = tr[ch][::stride, :]  # (n_obs, 1 + len(free_idx))
            r0 = (arr[:, 0] - obs_map[ch]) / sigmas[ch]
            res_parts.append(r0)
            j_ch = (arr[:, 1:] - arr[:, 0:1]) / (h * sigmas[ch])
            jac_parts.append(j_ch)
        return np.concatenate(res_parts), np.vstack(jac_parts)

    def _fit_gn(
        theta_init: np.ndarray,
        free_idx: list[int],
        max_iter: int = 8,
        tol: float = 1.0e-4,
    ) -> tuple[np.ndarray, float]:
        """Damped Gauss-Newton (Levenberg-Marquardt) using batched Jacobians."""
        th = theta_init.copy()
        r, J = _eval_res_and_jac(th, free_idx)
        chi2 = float(np.dot(r, r))
        lam = 1.0e-3
        for _ in range(max_iter):
            H = J.T @ J
            g = J.T @ r
            diag_H = np.maximum(np.diag(H), 1.0e-8)
            try:
                step = -np.linalg.solve(H + lam * np.diag(diag_H), g)
            except np.linalg.LinAlgError:
                break
            th_try = th.copy()
            for j_pos, k in enumerate(free_idx):
                th_try[k] = float(np.clip(th[k] + step[j_pos], lo_all[k], hi_all[k]))
            r_try, J_try = _eval_res_and_jac(th_try, free_idx)
            chi2_try = float(np.dot(r_try, r_try))
            if chi2_try < chi2:
                rel_imp = (chi2 - chi2_try) / max(chi2, 1.0)
                th, r, J, chi2 = th_try, r_try, J_try, chi2_try
                lam = max(1.0e-6, lam * 0.3)
                if rel_imp < tol and float(np.max(np.abs(step))) < 5.0e-4:
                    break
            else:
                lam = min(1.0e3, lam * 5.0)
        return th, chi2

    # Global MLE fit starting from a perturbed guess (+-12%)
    rng = np.random.default_rng(seed + 20)
    x0_mle = theta_true + rng.uniform(-0.05, 0.05, size=3)
    theta_mle, chi2_mle = _fit_gn(x0_mle, [0, 1, 2], max_iter=10)

    profiles: dict[str, dict[str, Any]] = {}
    profile_rows: list[dict[str, Any]] = []

    for i, nm in enumerate(PARAM_NAMES):
        sd_i = fim_res["sd_log10"][nm]
        half_span = float(np.clip(span_factor * sd_i, min_half_span_log10, max_half_span_log10))
        grid_vals = np.linspace(theta_mle[i] - half_span, theta_mle[i] + half_span, n_grid)
        mid = n_grid // 2
        grid_vals[mid] = theta_mle[i]

        nuis_idx = [k for k in range(3) if k != i]
        chi2_vals = np.empty(n_grid, dtype=float)
        nuis_trajs = np.empty((n_grid, 2), dtype=float)

        # Warm-start outward from MLE in both directions
        chi2_vals[mid] = chi2_mle
        nuis_trajs[mid] = theta_mle[nuis_idx]

        for direction in (+1, -1):
            prev_th = theta_mle.copy()
            indices = range(mid + 1, n_grid) if direction > 0 else range(mid - 1, -1, -1)
            for idx_g in indices:
                prev_th[i] = float(grid_vals[idx_g])
                th_opt, c2_opt = _fit_gn(prev_th, nuis_idx, max_iter=6)
                prev_th = th_opt
                chi2_vals[idx_g] = c2_opt
                nuis_trajs[idx_g] = th_opt[nuis_idx]

        delta_chi2 = np.maximum(0.0, chi2_vals - chi2_mle)

        # Interpolate 95% profile-likelihood CI bounds where delta_chi2 crosses CHI2_95_1DOF
        left_d = delta_chi2[: mid + 1]
        left_g = grid_vals[: mid + 1]
        right_d = delta_chi2[mid:]
        right_g = grid_vals[mid:]

        ci_lo = float("nan")
        if np.any(left_d >= CHI2_95_1DOF):
            # Walk left from MLE until crossing
            for k in range(mid - 1, -1, -1):
                if left_d[k] >= CHI2_95_1DOF and left_d[k + 1] < CHI2_95_1DOF:
                    frac = (CHI2_95_1DOF - left_d[k + 1]) / max(left_d[k] - left_d[k + 1], 1.0e-12)
                    ci_lo = float(left_g[k + 1] + frac * (left_g[k] - left_g[k + 1]))
                    break

        ci_hi = float("nan")
        if np.any(right_d >= CHI2_95_1DOF):
            for k in range(1, len(right_d)):
                if right_d[k] >= CHI2_95_1DOF and right_d[k - 1] < CHI2_95_1DOF:
                    frac = (CHI2_95_1DOF - right_d[k - 1]) / max(right_d[k] - right_d[k - 1], 1.0e-12)
                    ci_hi = float(right_g[k - 1] + frac * (right_g[k] - right_g[k - 1]))
                    break

        if np.isfinite(ci_lo) and np.isfinite(ci_hi):
            status = "PRACTICALLY_IDENTIFIABLE"
        elif np.isfinite(ci_lo) or np.isfinite(ci_hi):
            status = "ONE_SIDED_BOUND"
        else:
            status = "PRACTICALLY_NON_IDENTIFIABLE"

        profiles[nm] = {
            "theta_true_log10": float(theta_true[i]),
            "theta_mle_log10": float(theta_mle[i]),
            "k_true": float(10.0 ** theta_true[i]),
            "k_mle": float(10.0 ** theta_mle[i]),
            "ci95_pl_lo_log10": ci_lo,
            "ci95_pl_hi_log10": ci_hi,
            "ci95_fim_lo_log10": float(theta_mle[i] - fim_res["ci95_half_log10"][nm]),
            "ci95_fim_hi_log10": float(theta_mle[i] + fim_res["ci95_half_log10"][nm]),
            "ci95_pl_rel_pct_half": (
                100.0 * math.log(10.0) * 0.5 * (ci_hi - ci_lo)
                if (np.isfinite(ci_lo) and np.isfinite(ci_hi))
                else float("nan")
            ),
            "rse_fim_pct": fim_res["rse_pct"][nm],
            "vif": fim_res["vif"][nm],
            "status": status,
            "grid_log10": grid_vals.tolist(),
            "delta_chi2": delta_chi2.tolist(),
            "nuisance_names": [PARAM_NAMES[k] for k in nuis_idx],
            "nuisance_traj_log10": nuis_trajs.tolist(),
        }
        for g_v, d_c2 in zip(grid_vals, delta_chi2):
            profile_rows.append({
                "parameter": nm,
                "theta_log10": float(g_v),
                "theta_offset_log10": float(g_v - theta_mle[i]),
                "delta_chi2": float(d_c2),
            })

    return {
        "fim": fim_res,
        "theta_true_log10": theta_true.tolist(),
        "theta_mle_log10": theta_mle.tolist(),
        "chi2_mle": chi2_mle,
        "chi2_threshold_95": CHI2_95_1DOF,
        "profiles": profiles,
        "df_profiles": pd.DataFrame(profile_rows),
    }


def run_identifiability_suite(
    base_params: ModelParams | None = None,
    base_pulse: PulseProtocol | None = None,
    isotope: str = "H",
    stride_s: float = 20.0,
    n_grid: int = 13,
    seed: int = 2026,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run full FIM channel-ablation, pulsed-vs-DC comparison, and Profile Likelihood suite."""
    bp = base_params if base_params is not None else ModelParams()
    bu = base_pulse if base_pulse is not None else PulseProtocol()

    configs: list[tuple[str, tuple[str, ...], PulseProtocol]] = [
        ("T_only_pulsed", ("T_K",), replace(bu, sigma_t=0.0)),
        ("V_only_pulsed", ("V",), replace(bu, sigma_t=0.0)),
        ("RR_only_pulsed", ("R_R0",), replace(bu, sigma_t=0.0)),
        ("T_plus_RR_pulsed", ("T_K", "R_R0"), replace(bu, sigma_t=0.0)),
        ("V_T_RR_steady_DC", ("V", "T_K", "R_R0"), replace(bu, duty=1.0, sigma_t=0.0)),
        ("V_T_RR_pulsed", ("V", "T_K", "R_R0"), replace(bu, sigma_t=0.0)),
    ]

    ablation_rows: list[dict[str, Any]] = []
    fim_details: dict[str, dict[str, Any]] = {}
    for label, chs, u_cfg in configs:
        res = compute_fim_analysis(bp, u_cfg, channels=chs, isotope=isotope, stride_s=stride_s, seed=seed)
        fim_details[label] = res
        ablation_rows.append({
            "design": label,
            "channels": "+".join(chs),
            "duty": float(u_cfg.duty),
            "cond_FIM": res["condition_number"],
            "eig_min": res["eigvals"][-1],
            "rse_k_abs_0_pct": res["rse_pct"]["k_abs_0"],
            "rse_k_des_0_pct": res["rse_pct"]["k_des_0"],
            "rse_k_pass_ox_pct": res["rse_pct"]["k_pass_ox"],
            "vif_k_abs_0": res["vif"]["k_abs_0"],
            "vif_k_des_0": res["vif"]["k_des_0"],
            "vif_k_pass_ox": res["vif"]["k_pass_ox"],
            "corr_abs_des": float(res["CORR"][0, 1]),
            "corr_abs_pass": float(res["CORR"][0, 2]),
            "corr_des_pass": float(res["CORR"][1, 2]),
        })
    df_ablation = pd.DataFrame(ablation_rows)

    pl_res = compute_profile_likelihoods(
        bp, bu, channels=("V", "T_K", "R_R0"), isotope=isotope,
        stride_s=stride_s, n_grid=n_grid, seed=seed,
    )

    full_fim = fim_details["V_T_RR_pulsed"]
    dc_fim = fim_details["V_T_RR_steady_DC"]
    summary = {
        "isotope": isotope,
        "stride_s": float(stride_s),
        "pulsed_cond_FIM": full_fim["condition_number"],
        "steady_DC_cond_FIM": dc_fim["condition_number"],
        "pulsed_vs_DC_cond_ratio": float(dc_fim["condition_number"] / max(full_fim["condition_number"], 1.0e-12)),
        "pulsed_rse_pct": full_fim["rse_pct"],
        "steady_DC_rse_pct": dc_fim["rse_pct"],
        "pulsed_vif": full_fim["vif"],
        "pulsed_corr_matrix": full_fim["CORR"].tolist(),
        "channel_info_share_pulsed": full_fim["channel_info_share"],
        "profile_likelihood_status": {nm: pl_res["profiles"][nm]["status"] for nm in PARAM_NAMES},
        "profile_likelihood_ci95_rel_pct_half": {
            nm: pl_res["profiles"][nm]["ci95_pl_rel_pct_half"] for nm in PARAM_NAMES
        },
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        df_ablation.to_csv(out / "identifiability_fim_ablation.csv", index=False)
        pl_res["df_profiles"].to_csv(out / "identifiability_profile_likelihoods.csv", index=False)
        pd.DataFrame(full_fim["CORR"], index=PARAM_NAMES, columns=PARAM_NAMES).to_csv(
            out / "identifiability_posterior_corr.csv"
        )
        with open(out / "identifiability_summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    return {
        "df_ablation": df_ablation,
        "fim_details": fim_details,
        "profile_likelihoods": pl_res,
        "summary": summary,
    }
