"""Operational window mapping and constrained robust multi-stage optimization.

Replaces the ungrounded Table 2 narrative stages of the v0 preprint with three
strictly reproducible, thermally constrained optimization stages evaluated under
300-run Monte Carlo audits with timing jitter (sigma_t = 12 s) and +-10% parametric
uncertainty:
  1. Sub-threshold boundary state (demonstrating proximity alone is insufficient).
  2. Nominal deterministic optimum (constrained by T_max <= 85 C).
  3. Stochastically robust optimum (constrained by T_max <= 82 C, maximizing
     lower-tail excess power and crossing probability P_cross).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from .constants import T_SAFE_MAX_C
from .model import ModelParams, PulseProtocol, simulate_batch


def _mc_audit(
    base_params: ModelParams,
    j_on: float,
    duty: float,
    period_s: float,
    UA: float,
    sigma_t: float = 12.0,
    n_mc: int = 300,
    param_rel_unc: float = 0.08,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run n_mc Monte Carlo trajectories with timing jitter and parametric uncertainty."""
    rng = np.random.default_rng(seed)
    p_list: list[ModelParams] = []
    u_list: list[PulseProtocol] = []
    for _ in range(n_mc):
        p_i = replace(
            base_params,
            UA=float(UA) * float(rng.uniform(1.0 - param_rel_unc, 1.0 + param_rel_unc)),
            k_abs_0=base_params.k_abs_0 * float(rng.uniform(1.0 - param_rel_unc, 1.0 + param_rel_unc)),
            k_des_0=base_params.k_des_0 * float(rng.uniform(1.0 - param_rel_unc, 1.0 + param_rel_unc)),
            k_pass_ox=base_params.k_pass_ox * float(rng.uniform(1.0 - param_rel_unc, 1.0 + param_rel_unc)),
        )
        u_i = PulseProtocol(
            j_on=float(j_on),
            j_low=base_params.j_ref * 0.10,
            period_s=float(period_s),
            duty=float(duty),
            sigma_t=float(sigma_t),
        )
        p_list.append(p_i)
        u_list.append(u_i)

    res = simulate_batch(p_list, u_list, isotope="D", hypothesis="H1", seed=seed + 1)
    q_mean = res["Q_ex_mean"]
    t_max = res["T_max_C"]
    t_crit = res["t_crit"]
    valid_tc = t_crit[np.isfinite(t_crit)]
    return {
        "n_mc": n_mc,
        "Q_ex_mean_E": float(np.mean(q_mean)),
        "Q_ex_mean_SD": float(np.std(q_mean, ddof=1)),
        "Q_ex_mean_P10": float(np.percentile(q_mean, 10)),
        "Q_ex_max_E": float(np.mean(res["Q_ex_max"])),
        "T_max_C_E": float(np.mean(t_max)),
        "T_max_C_P95": float(np.percentile(t_max, 95)),
        "c_max_E": float(np.mean(res["c_max"])),
        "P_cross": float(np.mean(res["crossed"])),
        "P_safe": float(np.mean(t_max <= T_SAFE_MAX_C)),
        "t_crit_median_s": float(np.median(valid_tc)) if len(valid_tc) else float("nan"),
    }


def run_operational_window_and_optimization(
    base_params: ModelParams | None = None,
    base_pulse: PulseProtocol | None = None,
    n_duty: int = 17,
    n_period: int = 15,
    m_grid_mc: int = 16,
    n_audit_mc: int = 300,
    seed: int = 2026,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Scan 2D (duty, period) operational window and run 3-stage constrained optimization."""
    bp = base_params if base_params is not None else ModelParams()
    bu = base_pulse if base_pulse is not None else PulseProtocol()

    # 1. 2D controllable operational window scan: duty x period
    duty_vals = np.linspace(0.15, 0.95, n_duty)
    period_vals = np.linspace(30.0, 600.0, n_period)

    grid_rows: list[dict[str, Any]] = []
    p_cross_mat = np.zeros((n_period, n_duty), dtype=float)
    q_mean_mat = np.zeros((n_period, n_duty), dtype=float)
    t_max_mat = np.zeros((n_period, n_duty), dtype=float)
    c_max_mat = np.zeros((n_period, n_duty), dtype=float)

    u_scan_list: list[PulseProtocol] = []
    p_scan_list: list[ModelParams] = []
    for tau in period_vals:
        for d_val in duty_vals:
            u_pt = PulseProtocol(
                j_on=bu.j_on,
                j_low=bu.j_low,
                period_s=float(tau),
                duty=float(d_val),
                sigma_t=10.0,
            )
            u_scan_list.extend([u_pt] * m_grid_mc)
            p_scan_list.extend([bp] * m_grid_mc)

    res_grid = simulate_batch(p_scan_list, u_scan_list, isotope="D", hypothesis="H1", seed=seed + 300)
    idx = 0
    for ip, tau in enumerate(period_vals):
        for idu, d_val in enumerate(duty_vals):
            sl = slice(idx, idx + m_grid_mc)
            idx += m_grid_mc
            pc = float(np.mean(res_grid["crossed"][sl]))
            qm = float(np.mean(res_grid["Q_ex_mean"][sl]))
            tm = float(np.mean(res_grid["T_max_C"][sl]))
            cm = float(np.mean(res_grid["c_max"][sl]))
            p_cross_mat[ip, idu] = pc
            q_mean_mat[ip, idu] = qm
            t_max_mat[ip, idu] = tm
            c_max_mat[ip, idu] = cm
            grid_rows.append({
                "period_s": float(tau),
                "duty": float(d_val),
                "P_cross": pc,
                "Q_ex_mean_W": qm,
                "T_max_C": tm,
                "c_max": cm,
            })
    df_grid = pd.DataFrame(grid_rows)

    # 2. Three-stage optimization over x = [j_on, duty, period_s, UA]
    bounds = [
        (2200.0, 4800.0),   # j_on [A m^-2]
        (0.25, 0.90),       # duty
        (40.0, 480.0),      # period_s [s]
        (0.18, 0.45),       # UA [W K^-1]
    ]

    # Stage 1: Sub-threshold boundary state (explicitly near threshold: det_crossed=False, intermediate MC P_cross)
    stage1_x = (2400.0, 0.25, 240.0, 0.25)

    lows = np.array([b[0] for b in bounds], dtype=float)
    highs = np.array([b[1] for b in bounds], dtype=float)
    rng_opt = np.random.default_rng(seed + 401)

    # Stage 2: Vectorized deterministic global + local refinement (T_max <= 85 C)
    def _eval_det_pop(pop: np.ndarray) -> np.ndarray:
        p_l = [replace(bp, UA=float(x[3])) for x in pop]
        u_l = [PulseProtocol(j_on=float(x[0]), j_low=bu.j_low, period_s=float(x[2]), duty=float(x[1]), sigma_t=0.0) for x in pop]
        r = simulate_batch(p_l, u_l, isotope="D", hypothesis="H1", seed=seed + 400)
        pen = 5.0 * np.maximum(0.0, r["T_max_C"] - T_SAFE_MAX_C) ** 2
        return -r["Q_ex_mean"] + pen

    # Round 1: global random search (120 candidates in one batch!)
    pop_det = lows + rng_opt.random((120, 4)) * (highs - lows)
    scores_det = _eval_det_pop(pop_det)
    best_det = pop_det[int(np.argmin(scores_det))].copy()
    # Round 2: local refinement around best (60 candidates in one batch!)
    span = 0.20 * (highs - lows)
    pop_det2 = np.clip(best_det + rng_opt.normal(0.0, 1.0, size=(60, 4)) * span, lows, highs)
    pop_det2[0] = best_det
    scores_det2 = _eval_det_pop(pop_det2)
    stage2_x = tuple(float(v) for v in pop_det2[int(np.argmin(scores_det2))])

    # Stage 3: Vectorized stochastically robust search (sigma_t=12 s, +-8% param unc, T_p95 <= 82 C)
    def _eval_robust_pop(pop: np.ndarray, n_eval: int = 12) -> np.ndarray:
        n_c = pop.shape[0]
        p_l: list[ModelParams] = []
        u_l: list[PulseProtocol] = []
        rng_l = np.random.default_rng(seed + 450)
        for x in pop:
            for _ in range(n_eval):
                p_l.append(replace(
                    bp,
                    UA=float(x[3]) * float(rng_l.uniform(0.92, 1.08)),
                    k_abs_0=bp.k_abs_0 * float(rng_l.uniform(0.92, 1.08)),
                    k_des_0=bp.k_des_0 * float(rng_l.uniform(0.92, 1.08)),
                    k_pass_ox=bp.k_pass_ox * float(rng_l.uniform(0.92, 1.08)),
                ))
                u_l.append(PulseProtocol(j_on=float(x[0]), j_low=bu.j_low, period_s=float(x[2]), duty=float(x[1]), sigma_t=12.0))
        r = simulate_batch(p_l, u_l, isotope="D", hypothesis="H1", seed=seed + 451)
        q_mat = r["Q_ex_mean"].reshape(n_c, n_eval)
        c_mat = r["crossed"].astype(float).reshape(n_c, n_eval)
        t_mat = r["T_max_C"].reshape(n_c, n_eval)
        q_p10 = np.percentile(q_mat, 10, axis=1)
        p_cross = np.mean(c_mat, axis=1)
        t_p95 = np.percentile(t_mat, 95, axis=1)
        pen = 5.0 * np.maximum(0.0, t_p95 - 82.0) ** 2
        return -(q_p10 + 0.25 * p_cross) + pen

    # Round 1: top 24 candidates from deterministic pool + 24 fresh random = 48 candidates
    top_idx = np.argsort(scores_det)[:24]
    pop_rob = np.vstack([pop_det[top_idx], lows + rng_opt.random((24, 4)) * (highs - lows)])
    scores_rob = _eval_robust_pop(pop_rob, n_eval=12)
    best_rob = pop_rob[int(np.argmin(scores_rob))].copy()
    # Round 2: local refinement (32 candidates)
    pop_rob2 = np.clip(best_rob + rng_opt.normal(0.0, 1.0, size=(32, 4)) * (0.15 * (highs - lows)), lows, highs)
    pop_rob2[0] = best_rob
    scores_rob2 = _eval_robust_pop(pop_rob2, n_eval=16)
    stage3_x = tuple(float(v) for v in pop_rob2[int(np.argmin(scores_rob2))])

    # 300-run Monte Carlo audit for every stage (deterministic + stochastic)
    stage_rows: list[dict[str, Any]] = []
    stage_defs = [
        ("Sub-threshold boundary", stage1_x),
        ("Deterministic optimum", stage2_x),
        ("Robust optimum", stage3_x),
    ]
    for k, (label, (j_on, duty, tau, ua)) in enumerate(stage_defs):
        p_det = replace(bp, UA=ua)
        u_det = PulseProtocol(j_on=j_on, j_low=bu.j_low, period_s=tau, duty=duty, sigma_t=0.0)
        r_det = simulate_batch(p_det, u_det, isotope="D", hypothesis="H1", n_batch=1, seed=seed + 500 + k)
        audit = _mc_audit(bp, j_on, duty, tau, ua, sigma_t=12.0, n_mc=n_audit_mc, seed=seed + 600 + k * 10)
        stage_rows.append({
            "stage": label,
            "j_on_A_m2": j_on,
            "duty": duty,
            "period_s": tau,
            "UA_W_per_K": ua,
            "det_Q_ex_mean_W": float(r_det["Q_ex_mean"][0]),
            "det_Q_ex_max_W": float(r_det["Q_ex_max"][0]),
            "det_T_max_C": float(r_det["T_max_C"][0]),
            "det_c_max": float(r_det["c_max"][0]),
            "det_t_crit_s": float(r_det["t_crit"][0]),
            "det_crossed": bool(r_det["crossed"][0]),
            **{f"mc_{key}": val for key, val in audit.items()},
        })
    df_stages = pd.DataFrame(stage_rows)

    summary = {
        "n_audit_mc": n_audit_mc,
        "duty_range": [float(duty_vals[0]), float(duty_vals[-1])],
        "period_range_s": [float(period_vals[0]), float(period_vals[-1])],
        "stages": stage_rows,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        df_grid.to_csv(out / "operational_window_grid.csv", index=False)
        df_stages.to_csv(out / "optimization_stages.csv", index=False)
        with open(out / "optimization_summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    return {
        "df_grid": df_grid,
        "duty_vals": duty_vals,
        "period_vals": period_vals,
        "P_cross_mat": p_cross_mat,
        "Q_mean_mat": q_mean_mat,
        "T_max_mat": t_max_mat,
        "c_max_mat": c_max_mat,
        "df_stages": df_stages,
        "summary": summary,
    }
