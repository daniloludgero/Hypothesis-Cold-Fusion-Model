"""Conservative 1D cylindrical radial diffusion extension for the Pd-D / Pd-H cathode.

Extends the lumped v1.0 model (`model.py`) by resolving the internal radial loading
profile c(r, t) for r in [0, R_pd] using a conservative Finite-Volume Method (FVM)
with an unconditionally stable Backward-Euler tridiagonal diffusion solve coupled
to the identical Redlich-Kister-Lacher thermodynamics, passivation, defect, pulse-
jitter, and isoperibol calorimetric balance equations.

Mathematical properties:
  1. Exact zero-flux symmetry BC at r = 0 (J_{-1/2} = 0).
  2. Exact mass conservation: sum_i w_i * dc_i/dt == r_net(c_s, ...), where
     w_i = V_i / V_pd are the normalized concentric shell volume weights.
  3. Exact lumped-model limit: as D_0 -> inf (small mass Biot number Bi_m << 1),
     the volume-averaged loading c_bar(t) converges to `simulate_single`.
  4. Resolves surface-to-core lag (c_s - c_0), diffusive relaxation time
     tau_D = R_pd^2 / D_X(T), and compares bulk-evaluated vs. locally integrated
     shell-resolved H1 operational-window power (`Q_anom_bulk` vs. `Q_anom_shell`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.linalg import solve_banded

from .charge_balance import recombination_current
from .constants import (
    DEFAULT_CATHODE_LENGTH_M,
    DEFAULT_CATHODE_RADIUS_M,
    FARADAY,
    M_PD,
    R_GAS,
    RHO_PD,
    T_REF_K,
    T_ZERO_C_K,
    get_isotope_props,
)
from .model import ModelParams, PulseProtocol, _build_pulse_train_batch, _sigmoid
from .thermodynamics import effective_chemical_potential, invert_resistance_ratio, resistance_ratio


def parallel_resistance_ratio(
    c_vec: np.ndarray,
    T_K: float,
    w_vol: np.ndarray,
    isotope: str = "D",
) -> float:
    """Effective axial resistance ratio (R/R0)_parallel of concentric cylindrical Pd shells.

    Because axial current flows in parallel through concentric shells of cross-sectional
    area fraction w_i = (r_{i+1/2}^2 - r_{i-1/2}^2) / R_pd^2 and local resistivity ratio
    rho_i / rho_0 = (R/R0)(c_i, T), the effective macroscopically measured 4-probe ratio is
    the area-weighted harmonic mean:
        (R/R0)_parallel = [ sum_i w_i / (R/R0)(c_i, T) ]^{-1}.
    """
    rr_shells = np.asarray(resistance_ratio(c_vec, T_K, isotope=isotope), dtype=float)
    rr_shells = np.maximum(rr_shells, 1.0e-6)
    g_eff = float(np.dot(w_vol, 1.0 / rr_shells))
    return float(1.0 / max(g_eff, 1.0e-12))



@dataclass(frozen=True)
class DiffusivityParams:
    """Arrhenius bulk interstitial diffusivity D_X(T) = D0 * exp(-E_D / (R*T)) in FCC Pd.

    Reference magnitudes (Volkl & Alefeld 1978; Flanagan & Oates 1991; Lasser 1983):
      - H in Pd: D0 ~ 2.90e-7 m^2/s, E_D ~ 22.2 kJ/mol  -> D_H(298 K) ~ 3.74e-11 m^2/s
      - D in Pd: D0 ~ 1.70e-7 m^2/s, E_D ~ 20.6 kJ/mol  -> D_D(298 K) ~ 4.19e-11 m^2/s
        (classic inverse isotope effect in FCC Pd near room temperature)
    """

    D0_H: float = 2.90e-7       # m^2 s^-1
    E_D_H: float = 22200.0      # J mol^-1
    D0_D: float = 1.70e-7       # m^2 s^-1
    E_D_D: float = 20600.0      # J mol^-1
    scale: float = 1.0          # Multiplicative knob for fast-diffusion / Biot sweeps

    def diffusivity(self, T_K: float, isotope: str = "D") -> float:
        iso = isotope.upper()
        if iso == "D":
            d0, ed = self.D0_D, self.E_D_D
        elif iso == "H":
            d0, ed = self.D0_H, self.E_D_H
        else:
            raise ValueError(f"Unsupported isotope '{isotope}'. Expected 'D' or 'H'.")
        T_safe = float(np.clip(T_K, 250.0, 450.0))
        return float(self.scale * d0 * math.exp(-ed / (R_GAS * T_safe)))


def build_cylindrical_grid(R_pd: float, n_r: int) -> dict[str, np.ndarray]:
    """Construct uniform radial finite-volume grid on [0, R_pd] with normalized volume weights."""
    if n_r < 2:
        raise ValueError(f"n_r must be >= 2, got {n_r}.")
    r_faces = np.linspace(0.0, R_pd, n_r + 1)
    dr = float(r_faces[1] - r_faces[0])
    r_centers = 0.5 * (r_faces[:-1] + r_faces[1:])
    # Area factors (per unit length) and normalized volume weights
    r2_diff = r_faces[1:] ** 2 - r_faces[:-1] ** 2
    w_vol = r2_diff / (R_pd**2)
    # Internal face conductance geometry coefficients:
    # g_{i+1/2} = (2 * r_{i+1/2}) / (r2_diff[i] * dr) for shell i
    # and (2 * r_{i+1/2}) / (r2_diff[i+1] * dr) for shell i+1
    # Check: V_i = pi * L * r2_diff[i], A_{i+1/2} = 2*pi*L*r_{i+1/2}
    # => A_{i+1/2} / (V_i * dr) = 2 * r_{i+1/2} / (r2_diff[i] * dr)
    r_int = r_faces[1:-1]  # length n_r - 1
    coef_right = (2.0 * r_int) / (r2_diff[:-1] * dr)
    coef_left = (2.0 * r_int) / (r2_diff[1:] * dr)
    return {
        "r_faces": r_faces,
        "r_centers": r_centers,
        "dr": np.array(dr),
        "r2_diff": r2_diff,
        "w_vol": w_vol,
        "coef_right": coef_right,
        "coef_left": coef_left,
    }


def _implicit_radial_step(
    c_star: np.ndarray,
    D_X: float,
    dt: float,
    coef_right: np.ndarray,
    coef_left: np.ndarray,
) -> np.ndarray:
    """Solve (I - dt * D_X * L_cyl) c_new = c_star via banded Thomas algorithm (O(N_r))."""
    n_r = len(c_star)
    if D_X <= 0.0:
        return c_star.copy()

    sub = -dt * D_X * coef_left       # (n_r - 1,) lower diagonal
    sup = -dt * D_X * coef_right      # (n_r - 1,) upper diagonal
    diag = np.ones(n_r, dtype=float)
    diag[:-1] += dt * D_X * coef_right
    diag[1:] += dt * D_X * coef_left

    ab = np.zeros((3, n_r), dtype=float)
    ab[0, 1:] = sup
    ab[1, :] = diag
    ab[2, :-1] = sub
    return solve_banded((1, 1), ab, c_star, overwrite_ab=True, overwrite_b=False, check_finite=False)


def simulate_radial_1d(
    params: ModelParams | None = None,
    pulse: PulseProtocol | None = None,
    diff_params: DiffusivityParams | None = None,
    R_pd: float = DEFAULT_CATHODE_RADIUS_M,
    L_pd: float = DEFAULT_CATHODE_LENGTH_M,
    n_r: int = 24,
    isotope: str = "D",
    hypothesis: str = "H1",
    seed: int = 2026,
    n_snapshots: int = 121,
    q_mode: str = "shell",  # "shell" (locally integrated) or "bulk" (evaluated at c_bar)
) -> dict[str, Any]:
    """Simulate coupled 1D radial diffusion + electrochemistry + calorimetry in cylindrical Pd."""
    p = params if params is not None else ModelParams()
    if p.sigma_proc != 0.0:
        raise ValueError("sigma_proc is unsupported by the charge-conserving energy balance; use pulse timing jitter instead")
    if not np.isfinite(p.eta_rec) or not 0.0 <= p.eta_rec <= 1.0:
        raise ValueError("eta_rec must be between 0 and 1")
    u = pulse if pulse is not None else PulseProtocol()
    dp = diff_params if diff_params is not None else DiffusivityParams()
    iso_props = get_isotope_props(isotope)
    hyp = hypothesis.upper()
    if hyp not in ("H0", "H1"):
        raise ValueError(f"Unsupported hypothesis '{hypothesis}'. Expected 'H0' or 'H1'.")

    # Update geometry-consistent A_pd and n_pd if custom R_pd/L_pd were provided
    if (R_pd != DEFAULT_CATHODE_RADIUS_M) or (L_pd != DEFAULT_CATHODE_LENGTH_M):
        A_pd = 2.0 * math.pi * R_pd * L_pd
        V_pd = math.pi * (R_pd**2) * L_pd
        n_pd = RHO_PD * V_pd / M_PD
    else:
        A_pd = p.A_pd
        n_pd = p.n_pd

    grid = build_cylindrical_grid(R_pd, n_r)
    w_vol = grid["w_vol"]
    coef_right = grid["coef_right"]
    coef_left = grid["coef_left"]

    dt = p.dt
    n_steps = int(round(p.t_end / dt)) + 1
    t = np.linspace(0.0, p.t_end, n_steps)
    rng = np.random.default_rng(seed)
    j_trace = _build_pulse_train_batch(t, 1, u, rng)[:, 0]

    # State initialization
    c = np.full(n_r, float(np.clip(p.c0, 1.0e-6, 1.0 - 1.0e-6)), dtype=float)
    theta_pass = float(p.theta_pass0)
    Df = float(p.Df0)
    T = float(p.T0)
    E_ex_shell = 0.0
    E_ex_bulk = 0.0

    # Time series outputs
    c_bar_arr = np.empty(n_steps, dtype=float)
    c_surf_arr = np.empty(n_steps, dtype=float)
    c_core_arr = np.empty(n_steps, dtype=float)
    tp_arr = np.empty(n_steps, dtype=float)
    df_arr = np.empty(n_steps, dtype=float)
    T_arr = np.empty(n_steps, dtype=float)
    V_arr = np.empty(n_steps, dtype=float)
    I_arr = np.empty(n_steps, dtype=float)
    P_conv_arr = np.empty(n_steps, dtype=float)
    P_sorp_arr = np.empty(n_steps, dtype=float)
    P_loss_arr = np.empty(n_steps, dtype=float)
    Q_anom_shell_arr = np.empty(n_steps, dtype=float)
    Q_anom_bulk_arr = np.empty(n_steps, dtype=float)
    D_X_arr = np.empty(n_steps, dtype=float)
    dc_dt_bar_arr = np.empty(n_steps, dtype=float)
    rr_arr = np.empty(n_steps, dtype=float)
    rr_par_arr = np.empty(n_steps, dtype=float)

    # Mass-balance bookkeeping: cumulative moles absorbed via surface BC vs change in solid inventory
    cum_uptake_frac = 0.0
    c_bar_init = float(np.dot(w_vol, c))

    # Snapshot indices for radial heatmap
    snap_idx = np.unique(np.linspace(0, n_steps - 1, min(n_snapshots, n_steps)).astype(int))
    snap_set = {int(k): pos for pos, k in enumerate(snap_idx)}
    t_snaps = t[snap_idx].copy()
    c_snaps = np.empty((len(snap_idx), n_r), dtype=float)

    def _surface_rates(c_s: float, tp: float, df: float, T_k: float, j_val: float) -> tuple[float, float, float, float, float]:
        c_s_safe = float(np.clip(c_s, 1.0e-6, 1.0 - 1.0e-6))
        tp_safe = float(np.clip(tp, 0.0, 1.0))
        df_safe = float(np.clip(df, 0.0, 1.0))
        T_safe = float(np.clip(T_k, 250.0, 420.0))
        theta_act = 1.0 - tp_safe
        inv_dT = (1.0 / T_safe) - (1.0 / T_REF_K)

        mu_X = float(effective_chemical_potential(c_s_safe, T_safe, isotope=isotope))
        mu_surf = p.mu_surf0 + p.alpha_ec * R_GAS * T_safe * math.log1p(j_val / p.j0_ec) * theta_act

        phi_trap = (1.0 + p.beta_1 * df_safe) / (1.0 + p.beta_2 * df_safe**2)
        psi_degas = 1.0 + p.gamma_crack * df_safe**2

        k_abs = p.k_abs_0 * math.exp(-p.E_a_abs / R_GAS * inv_dT)
        k_des = p.k_des_0 * math.exp(-p.E_a_des / R_GAS * inv_dT)
        k_ann = p.k_anneal_0 * math.exp(-p.E_a_ann / R_GAS * inv_dT)
        k_pass = p.k_pass_ox * math.exp(-p.E_a_pass / R_GAS * inv_dT)

        drive_in = 1.0 / (1.0 + math.exp(float(np.clip((mu_X - mu_surf) / (R_GAS * T_safe), -40.0, 40.0))))
        rate_in = k_abs * theta_act * phi_trap * (j_val / p.j_ref) * ((1.0 - c_s_safe) ** 2) * drive_in
        drive_out = math.exp(float(np.clip((mu_X - p.mu_ref) / (2.0 * R_GAS * T_safe), -30.0, 30.0)))
        rate_in = min(rate_in, max(j_val, 0.0) * A_pd / (FARADAY * n_pd))
        rate_out = k_des * psi_degas * c_s_safe * drive_out
        r_net = rate_in - rate_out

        is_off = 1.0 if j_val <= u.j_low * 1.05 else 0.0
        dtp_dt = k_pass * (1.0 + p.lambda_off * is_off) * (1.0 - tp_safe) - p.k_depass * (j_val / p.j_ref) * tp_safe
        w_ab = math.exp(-0.5 * ((c_s_safe - 0.31) / 0.22) ** 2)
        ddf_dt = (p.k_def_phase * w_ab * abs(r_net) + p.k_def_load * c_s_safe) * ((1.0 - df_safe) ** 2) - k_ann * df_safe

        I_cell = j_val * A_pd
        R_sol = p.R_sol_0 * (1.0 + 0.15 * tp_safe) * max(0.4, 1.0 - 0.012 * (T_safe - T_REF_K))
        eta_bv = (R_GAS * T_safe / (p.alpha_T * FARADAY)) * math.asinh(j_val / (2.0 * p.j_ex))
        V_cell = (iso_props["E_rev"] + eta_bv + I_cell * R_sol) if j_val > 0.0 else 0.0
        P_conv = I_cell * V_cell - (I_cell - recombination_current(I_cell, r_net, n_pd, p.eta_rec)) * iso_props["E_th"]
        return r_net, dtp_dt, ddf_dt, V_cell, P_conv

    def _q_anom_values(
        c_vec: np.ndarray,
        dc_vec: np.ndarray,
        c_bar: float,
        dc_bar: float,
        df: float,
        tp: float,
    ) -> tuple[float, float]:
        if hyp != "H1" or iso_props["delta_D"] <= 0.0:
            return 0.0, 0.0
        theta_act = 1.0 - float(np.clip(tp, 0.0, 1.0))
        df_ratio = max(float(np.clip(df, 0.0, 1.0)), 1.0e-8) / p.Df_star
        gate_df = df_ratio * math.exp(1.0 - df_ratio)
        # Locally integrated over radial shells
        gc_vec = _sigmoid((c_vec - p.c_crit) / p.delta_c)
        gJ_vec = _sigmoid((np.abs(dc_vec) - p.J_crit) / p.delta_J)
        q_shell = float(p.Q0 * theta_act * gate_df * np.dot(w_vol, gc_vec * gJ_vec))
        # Lumped bulk equivalent
        gc_b = float(_sigmoid((c_bar - p.c_crit) / p.delta_c))
        gJ_b = float(_sigmoid((abs(dc_bar) - p.J_crit) / p.delta_J))
        q_bulk = float(p.Q0 * theta_act * gate_df * gc_b * gJ_b)
        return q_shell, q_bulk

    # Store t=0
    c_bar_prev = float(np.dot(w_vol, c))
    c_prev = c.copy()
    dc_vec_prev = np.zeros(n_r, dtype=float)
    r_net0, _, _, V0, P_conv0 = _surface_rates(c[-1], theta_pass, Df, T, j_trace[0])
    D0_val = dp.diffusivity(T, isotope=isotope)
    c_bar_arr[0] = c_bar_prev
    c_surf_arr[0] = c[-1]
    c_core_arr[0] = c[0]
    tp_arr[0] = theta_pass
    df_arr[0] = Df
    T_arr[0] = T
    V_arr[0] = V0
    I_arr[0] = j_trace[0] * A_pd
    P_conv_arr[0] = P_conv0
    P_sorp_arr[0] = (-iso_props["delta_H_abs"]) * n_pd * r_net0
    P_loss_arr[0] = p.UA * (T - p.T_bath)
    qs0, qb0 = _q_anom_values(c, np.full(n_r, r_net0 / w_vol[-1]) * 0.0, c_bar_prev, r_net0, Df, theta_pass)
    Q_anom_shell_arr[0] = qs0
    Q_anom_bulk_arr[0] = qb0
    D_X_arr[0] = D0_val
    dc_dt_bar_arr[0] = r_net0
    rr_arr[0] = float(resistance_ratio(c_bar_prev, T, isotope=isotope))
    rr_par_arr[0] = parallel_resistance_ratio(c, T, w_vol, isotope=isotope)
    if 0 in snap_set:
        c_snaps[snap_set[0]] = c.copy()

    # Main time integration loop (operator-split: explicit surface flux -> implicit FVM diffusion)
    w_surf = float(w_vol[-1])
    for i in range(n_steps - 1):
        j_i = float(j_trace[i])
        r_net_i, dtp_dt_i, ddf_dt_i, _, P_conv_i = _surface_rates(c[-1], theta_pass, Df, T, j_i)

        # Surface uptake applied to outermost shell with exact volume scaling
        c_star = c.copy()
        c_star[-1] = float(np.clip(c_star[-1] + dt * r_net_i / w_surf, 1.0e-6, 1.0 - 1.0e-6))
        actual_dr_bar = float(np.dot(w_vol, c_star - c)) / dt
        cum_uptake_frac += actual_dr_bar * dt
        I_i = j_i * A_pd
        P_conv_i += iso_props["E_th"] * (recombination_current(I_i, actual_dr_bar, n_pd, p.eta_rec) - recombination_current(I_i, r_net_i, n_pd, p.eta_rec))

        # Unconditionally stable Backward-Euler cylindrical radial diffusion step
        D_X_i = dp.diffusivity(T, isotope=isotope)
        c_next = np.clip(_implicit_radial_step(c_star, D_X_i, dt, coef_right, coef_left), 1.0e-6, 1.0 - 1.0e-6)

        dc_vec = (c_next - c) / dt
        c_bar_next = float(np.dot(w_vol, c_next))
        dc_bar = (c_bar_next - c_bar_prev) / dt

        # Update passivation, defect density, and calorimeter temperature (midpoint)
        tp_next = float(np.clip(theta_pass + dt * dtp_dt_i, 0.0, 1.0))
        df_next = float(np.clip(Df + dt * ddf_dt_i, 0.0, 1.0))

        P_sorp_i = (-iso_props["delta_H_abs"]) * n_pd * actual_dr_bar
        qs_i, qb_i = _q_anom_values(c_next, dc_vec, c_bar_next, dc_bar, Df, theta_pass)
        Q_active = qs_i if q_mode == "shell" else qb_i

        dT1 = (P_conv_i + P_sorp_i - p.UA * (T - p.T_bath) + Q_active) / p.C_th
        T_mid = float(np.clip(T + dt * dT1, 250.0, 420.0))
        dT2 = (P_conv_i + P_sorp_i - p.UA * (T_mid - p.T_bath) + Q_active) / p.C_th
        T_next = float(np.clip(T + 0.5 * dt * (dT1 + dT2), 250.0, 420.0))

        E_ex_shell += dt * qs_i
        E_ex_bulk += dt * qb_i

        # Advance state
        c = c_next
        c_bar_prev = c_bar_next
        theta_pass = tp_next
        Df = df_next
        T = T_next

        # Record step i+1
        idx = i + 1
        j_next = float(j_trace[idx])
        _, _, _, V_n, P_conv_n = _surface_rates(c[-1], theta_pass, Df, T, j_next)
        c_bar_arr[idx] = c_bar_next
        c_surf_arr[idx] = c[-1]
        c_core_arr[idx] = c[0]
        tp_arr[idx] = theta_pass
        df_arr[idx] = Df
        T_arr[idx] = T
        V_arr[idx] = V_n
        I_arr[idx] = j_next * A_pd
        P_conv_arr[idx] = P_conv_n
        P_sorp_arr[idx] = P_sorp_i
        P_loss_arr[idx] = p.UA * (T - p.T_bath)
        Q_anom_shell_arr[idx] = qs_i
        Q_anom_bulk_arr[idx] = qb_i
        D_X_arr[idx] = dp.diffusivity(T, isotope=isotope)
        dc_dt_bar_arr[idx] = actual_dr_bar
        rr_arr[idx] = float(resistance_ratio(c_bar_next, T, isotope=isotope))
        rr_par_arr[idx] = parallel_resistance_ratio(c, T, w_vol, isotope=isotope)
        if idx in snap_set:
            c_snaps[snap_set[idx]] = c.copy()

    # Radial-shunting inversion bias: what an experimentalist infers by inverting
    # the physically measured (R/R0)_parallel using the naive uniform-rod calibration curve
    idx_peak_par = int(np.argmax(rr_par_arr))
    c_inferred_naive = np.empty(n_steps, dtype=float)
    for k in range(n_steps):
        branch = "high" if k > idx_peak_par else "low"
        c_inferred_naive[k] = float(
            invert_resistance_ratio(float(rr_par_arr[k]), float(T_arr[k]), isotope=isotope, branch=branch)
        )
    c_inversion_bias = c_inferred_naive - c_bar_arr

    # Mass & energy closure checks
    mass_balance_err = float(abs((c_bar_arr[-1] - c_bar_init) - cum_uptake_frac))
    e_in = float(np.trapezoid(P_conv_arr + P_sorp_arr + (Q_anom_shell_arr if q_mode == "shell" else Q_anom_bulk_arr), t))
    e_out = float(np.trapezoid(P_loss_arr, t))
    e_stored = float(p.C_th * (T_arr[-1] - T_arr[0]))
    energy_rel_err = float(abs(e_in - e_out - e_stored) / max(abs(e_in), 1.0))

    post_mask = t >= 0.5 * p.t_end
    grad_arr = c_surf_arr - c_core_arr
    tau_D_init_s = float((R_pd**2) / max(D_X_arr[0], 1.0e-30))
    tau_D_mean_s = float((R_pd**2) / max(float(np.mean(D_X_arr)), 1.0e-30))
    Bi_m = float((p.k_abs_0 * R_pd) / max(D_X_arr[0], 1.0e-30))

    return {
        "t": t,
        "j": j_trace,
        "I": I_arr,
        "V": V_arr,
        "r_centers_m": grid["r_centers"],
        "r_norm": grid["r_centers"] / R_pd,
        "w_vol": w_vol,
        "t_snaps": t_snaps,
        "c_snaps": c_snaps,
        "c_bar": c_bar_arr,
        "c_surf": c_surf_arr,
        "c_core": c_core_arr,
        "grad_c": grad_arr,
        "theta_pass": tp_arr,
        "Df": df_arr,
        "T_K": T_arr,
        "T_C": T_arr - T_ZERO_C_K,
        "P_conv": P_conv_arr,
        "P_sorp": P_sorp_arr,
        "P_loss": P_loss_arr,
        "Q_anom_shell": Q_anom_shell_arr,
        "Q_anom_bulk": Q_anom_bulk_arr,
        "D_X": D_X_arr,
        "dc_dt_bar": dc_dt_bar_arr,
        "R_R0": rr_arr,
        "R_R0_bulk": rr_arr,
        "R_R0_parallel": rr_par_arr,
        "c_inferred_naive": c_inferred_naive,
        "c_inversion_bias": c_inversion_bias,
        "summary": {
            "isotope": isotope.upper(),
            "hypothesis": hyp,
            "R_pd_m": float(R_pd),
            "L_pd_m": float(L_pd),
            "n_r": int(n_r),
            "diff_scale": float(dp.scale),
            "tau_D_298K_s": tau_D_init_s,
            "tau_D_mean_s": tau_D_mean_s,
            "Bi_m_298K": Bi_m,
            "c_bar_max": float(np.max(c_bar_arr)),
            "c_surf_max": float(np.max(c_surf_arr)),
            "c_core_max": float(np.max(c_core_arr)),
            "c_bar_final": float(c_bar_arr[-1]),
            "c_surf_final": float(c_surf_arr[-1]),
            "c_core_final": float(c_core_arr[-1]),
            "grad_c_max": float(np.max(np.abs(grad_arr))),
            "T_max_C": float(np.max(T_arr - T_ZERO_C_K)),
            "Q_shell_mean_post_W": float(np.mean(Q_anom_shell_arr[post_mask])),
            "Q_bulk_mean_post_W": float(np.mean(Q_anom_bulk_arr[post_mask])),
            "Q_shell_max_W": float(np.max(Q_anom_shell_arr)),
            "Q_bulk_max_W": float(np.max(Q_anom_bulk_arr)),
            "E_ex_shell_J": float(E_ex_shell),
            "E_ex_bulk_J": float(E_ex_bulk),
            "RR_peak_bulk": float(np.max(rr_arr)),
            "RR_peak_parallel": float(np.max(rr_par_arr)),
            "max_abs_RR_diff": float(np.max(np.abs(rr_par_arr - rr_arr))),
            "max_abs_c_inversion_bias": float(np.max(np.abs(c_inversion_bias))),
            "final_c_inversion_bias": float(c_inversion_bias[-1]),
            "rmse_c_inversion_bias": float(np.sqrt(np.mean(c_inversion_bias**2))),
            "mass_balance_abs_err": mass_balance_err,
            "energy_rel_err": energy_rel_err,
        },
    }
