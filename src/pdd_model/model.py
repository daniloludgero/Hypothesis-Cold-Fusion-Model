"""SI-grounded coupled electrochemical, defect, passivation, and calorimetric model.

State vector y(t):
    c(r, t)       : Interstitial loading ratio X/Pd in (0, 1), on radial shells
    theta_pass(t) : Surface passivation coverage fraction in [0, 1]
    Df(t)         : Normalized structural defect density (dislocations/vacancies) in [0, 1]
    T(t)          : Effective isoperibol calorimeter temperature [K]
    E_ex(t)       : Cumulative anomalous energy integral [J]

Both `simulate_single` and vectorized `simulate_batch` share identical derivative
equations and pulse-edge timing jitter generation, ensuring agreement to machine precision.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Any

import numpy as np

from .charge_balance import recombination_current
from .constants import (
    DEFAULT_A_PD,
    DEFAULT_C_TH,
    DEFAULT_CATHODE_LENGTH_M,
    DEFAULT_CATHODE_RADIUS_M,
    DEFAULT_N_PD,
    DEFAULT_T_BATH_K,
    DEFAULT_UA,
    FARADAY,
    M_PD,
    Q_DET_W,
    R_GAS,
    RHO_PD,
    T_REF_K,
    T_ZERO_C_K,
    get_isotope_props,
)
from .thermodynamics import effective_chemical_potential
from .transport import (
    TRANSPORT_MODELS,
    DiffusivityParams,
    diffusion_modes,
    front_step,
    parallel_resistance_ratio,
    phi1,
)

_DIFFUSIVITY = DiffusivityParams()


@dataclass
class PulseProtocol:
    """Pulsed galvanostatic current protocol with explicit edge-timing jitter."""

    j_on: float = 3500.0        # A m^-2 (0.35 A cm^-2)
    j_low: float = 350.0        # A m^-2 (0.035 A cm^-2)
    period_s: float = 240.0     # s pulse period tau
    duty: float = 0.65          # on-phase fraction d in (0, 1)
    sigma_t: float = 0.0        # s pulse-edge timing jitter (SD of Gaussian shift)


@dataclass
class ModelParams:
    """Complete SI parameter set for the unified Pd-D / Pd-H dynamical model."""

    # Geometry & calorimetry
    A_pd: float = DEFAULT_A_PD          # m^2 cathode surface area
    n_pd: float = DEFAULT_N_PD          # mol Pd in cathode
    C_th: float = DEFAULT_C_TH          # J K^-1 calorimeter thermal capacitance
    UA: float = DEFAULT_UA              # W K^-1 overall heat-transfer conductance
    dUA_dmL: float = 0.0                # W K^-1 mL^-1 linear conductance drift with electrolyte volume change
    evap_rate_mL_s: float = 0.0         # mL s^-1 passive evaporative electrolyte loss rate (open cell)
    T_bath: float = DEFAULT_T_BATH_K    # K thermostat bath temperature
    R_sol_0: float = 32.0               # Ohm solution resistance at 298.15 K
    alpha_T: float = 0.5                # Butler-Volmer charge-transfer symmetry factor
    j_ex: float = 10.0                  # A m^-2 exchange current density
    eta_rec: float = 0.12               # fraction of instantaneous stoichiometric gas pairs recombining

    # Electrochemical loading kinetics
    k_abs_0: float = 1.2e-2             # s^-1 base absorption rate constant at 298.15 K
    k_des_0: float = 1.0e-5             # s^-1 base desorption rate constant at 298.15 K
    E_a_abs: float = 22000.0            # J mol^-1 absorption activation energy
    E_a_des: float = 32000.0            # J mol^-1 desorption activation energy
    j_ref: float = 3500.0               # A m^-2 reference current density
    j0_ec: float = 20.0                 # A m^-2 electrochemical potential scale
    alpha_ec: float = 3.2               # effective cathodic overpotential coupling factor
    mu_surf0: float = 6000.0            # J mol^-1 baseline surface potential offset
    mu_ref: float = 0.0                 # J mol^-1 standard reference chemical potential

    # Defect dual-role coupling
    beta_1: float = 1.8                 # moderate-defect trapping enhancement
    beta_2: float = 2.4                 # high-defect blocking penalty
    gamma_crack: float = 2.6            # high-defect crack-assisted degassing multiplier
    k_def_phase: float = 3.0            # defect generation per unit phase-transition strain |dc/dt|
    k_def_load: float = 9.5e-5          # s^-1 slow loading-induced defect generation
    k_anneal_0: float = 1.1e-4          # s^-1 thermal annealing rate at 298.15 K
    E_a_ann: float = 28000.0            # J mol^-1 annealing activation energy

    # Surface passivation kinetics
    k_pass_ox: float = 8.5e-5           # s^-1 oxide/blocking growth rate at 298.15 K
    E_a_pass: float = 16000.0           # J mol^-1 passivation activation energy
    lambda_off: float = 2.8             # off-phase oxidation enhancement factor
    k_depass: float = 1.6e-3            # s^-1 cathodic reduction/depassivation rate

    # Optional continuous Itô process noise (distinct from timing jitter sigma_t)
    sigma_proc: float = 0.0             # s^-1/2 additive state noise scale on c

    # Hypothesis H1 operational anomaly parameters (inactive when hypothesis='H0' or isotope='H')
    Q0: float = 1.20                    # W anomalous source scale factor
    c_crit: float = 0.85                # D/Pd loading threshold center
    delta_c: float = 0.015              # D/Pd logistic transition width
    J_crit: float = 6.0e-5              # s^-1 critical |dc/dt| flux threshold
    delta_J: float = 2.0e-5             # s^-1 logistic flux transition width
    Df_star: float = 0.35               # optimal normalized defect density

    # Initial state
    c0: float = 0.02
    theta_pass0: float = 0.05
    Df0: float = 0.05
    T0: float = DEFAULT_T_BATH_K

    # Numerical integration & operational window criteria
    t_end: float = 7200.0               # s (2 hours)
    dt: float = 2.0                     # s integration step
    n_shells: int = 32                  # radial shells in the cathode; 1 gives the lumped model
    transport: str = "fickian"          # "fickian", "front" or "front_thermo" (moving alpha/beta boundary)
    R_pd: float = DEFAULT_CATHODE_RADIUS_M  # m cathode radius used for diffusion
    D_scale: float = 1.0                # multiplier on the bulk diffusivity
    Q_det: float = Q_DET_W              # W detection threshold (3 * sigma_Q)
    sustain_s: float = 120.0            # s required duration above Q_det for threshold crossing

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters to a plain dictionary."""
        return asdict(self)


def with_cathode_radius(params: ModelParams, R_pd: float, L_pd: float = DEFAULT_CATHODE_LENGTH_M) -> ModelParams:
    """Return params with radius, active area and Pd inventory of a rod of the given size."""
    return replace(
        params,
        R_pd=R_pd,
        A_pd=2.0 * math.pi * R_pd * L_pd,
        n_pd=RHO_PD * math.pi * R_pd**2 * L_pd / M_PD,
    )


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def _build_pulse_train_batch(
    t: np.ndarray,
    n_batch: int,
    pulse: PulseProtocol,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate shape (n_steps, n_batch) current density array with edge timing jitter sigma_t.

    Each cycle k has perturbed edges:
        t_on[k]  = k * tau + N(0, sigma_t^2)
        t_off[k] = (k + d) * tau + N(0, sigma_t^2)
    with ordering enforced (t_on[k] + min_w <= t_off[k] <= t_on[k+1] - min_w) and a small
    first-cycle start locked at t_on[0] = 0.
    """
    n_steps = len(t)
    t_end = float(t[-1])
    tau = max(1.0, float(pulse.period_s))
    duty = float(np.clip(pulse.duty, 0.0, 1.0))
    sigma_t = max(0.0, float(pulse.sigma_t))

    if duty <= 0.0:
        return np.full((n_steps, n_batch), float(pulse.j_low), dtype=float)
    if duty >= 1.0:
        return np.full((n_steps, n_batch), float(pulse.j_on), dtype=float)

    n_cycles = int(math.ceil(t_end / tau)) + 2
    cycle_idx = np.arange(n_cycles, dtype=float)[:, None]  # (n_cycles, 1)

    t_on = cycle_idx * tau
    t_off = (cycle_idx + duty) * tau

    if sigma_t > 0.0:
        jitter_on = rng.normal(0.0, sigma_t, size=(n_cycles, n_batch))
        jitter_off = rng.normal(0.0, sigma_t, size=(n_cycles, n_batch))
        jitter_on[0, :] = 0.0
        t_on = t_on + jitter_on
        t_off = t_off + jitter_off
        # Enforce strictly increasing edges with at least 1 s pulse/gap floor
        min_gap = min(1.0, 0.05 * tau)
        for k in range(n_cycles):
            if k > 0:
                t_on[k] = np.maximum(t_on[k], t_off[k - 1] + min_gap)
            t_off[k] = np.maximum(t_off[k], t_on[k] + min_gap)
            if k < n_cycles - 1:
                next_nom = (k + 1) * tau
                t_off[k] = np.minimum(t_off[k], np.maximum(t_on[k] + min_gap, next_nom + sigma_t * 3.0))
    else:
        t_on = np.broadcast_to(t_on, (n_cycles, n_batch)).copy()
        t_off = np.broadcast_to(t_off, (n_cycles, n_batch)).copy()

    # Build event mask via cumulative difference on step indices (O(n_cycles * n_batch), fast!)
    j_arr = np.full((n_steps, n_batch), float(pulse.j_low), dtype=float)
    dt = float(t[1] - t[0]) if n_steps > 1 else 1.0
    diff = np.zeros((n_steps + 1, n_batch), dtype=np.int32)
    i_on = np.clip(np.rint(t_on / dt).astype(np.int64), 0, n_steps)
    i_off = np.clip(np.rint(t_off / dt).astype(np.int64), 0, n_steps)
    valid = i_off > i_on
    cyc_grid, batch_grid = np.nonzero(valid)
    np.add.at(diff, (i_on[cyc_grid, batch_grid], batch_grid), 1)
    np.add.at(diff, (i_off[cyc_grid, batch_grid], batch_grid), -1)
    is_on = np.cumsum(diff[:-1, :], axis=0) > 0
    j_arr[is_on] = float(pulse.j_on)
    return j_arr


def _diffuse(
    shells: np.ndarray,
    mean_rate: np.ndarray,
    T_K: np.ndarray,
    p_dict: dict[str, np.ndarray],
    isotope: str,
    dt: float,
) -> np.ndarray:
    """Advance shell loadings by dt for a surface flux that fills the rod at `mean_rate`."""
    lam, to_shell, to_modal, weights = diffusion_modes(shells.shape[1])
    if shells.shape[1] == 1:
        return shells + dt * mean_rate[:, None]
    D_X = p_dict["D_scale"] * _DIFFUSIVITY.diffusivity(T_K, isotope)
    if p_dict["transport"] != "fickian":
        return front_step(shells, mean_rate, T_K, D_X / p_dict["R_pd"] ** 2, dt, isotope,
                          p_dict["transport"] == "front_thermo")
    z = (dt * D_X / p_dict["R_pd"] ** 2)[:, None] * lam[None, :]
    modal = (shells @ to_modal.T) * np.exp(z)
    modal += dt * mean_rate[:, None] * phi1(z) * (to_modal[:, -1] / weights[-1])
    return modal @ to_shell.T


def _shell_rate(shells, mean_rate, T_K, p_dict, isotope, dt) -> np.ndarray:
    """Local loading rate in each shell, averaged over one step at the current flux."""
    if shells.shape[1] == 1:
        return mean_rate[:, None]
    return (_diffuse(shells, mean_rate, T_K, p_dict, isotope, dt) - shells) / dt


def _rhs_vec(
    shells: np.ndarray,
    theta_pass: np.ndarray,
    Df: np.ndarray,
    T: np.ndarray,
    j: np.ndarray,
    p_dict: dict[str, np.ndarray],
    isotope: str,
    iso_props: dict[str, float],
    hypothesis: str,
    j_low_ref: np.ndarray,
    heater_power: np.ndarray | float = 0.0,
    dV_mL: np.ndarray | float = 0.0,
    dt: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized right-hand side shared identically by simulate_single and simulate_batch.

    `shells` is the radial loading, shape (n_batch, n_shells), surface last. Uptake,
    desorption and defect generation see the surface loading. The returned dc_dt is
    the rate of the volume-averaged loading.
    """
    c_safe = np.clip(shells[:, -1], 1.0e-6, 1.0 - 1.0e-6)
    tp_safe = np.clip(theta_pass, 0.0, 1.0)
    df_safe = np.clip(Df, 0.0, 1.0)
    T_safe = np.clip(T, 250.0, 420.0)
    theta_act = 1.0 - tp_safe

    inv_dT = (1.0 / T_safe) - (1.0 / T_REF_K)

    # Thermodynamic chemical potential (Maxwell plateau inside alpha/beta gap)
    mu_X = np.asarray(effective_chemical_potential(c_safe, T_safe, isotope=isotope), dtype=float)
    mu_surf = p_dict["mu_surf0"] + p_dict["alpha_ec"] * R_GAS * T_safe * np.log1p(j / p_dict["j0_ec"]) * theta_act

    # Defect dual role: moderate trapping helps absorption, excessive defects block & degas
    phi_trap = (1.0 + p_dict["beta_1"] * df_safe) / (1.0 + p_dict["beta_2"] * df_safe**2)
    psi_degas = 1.0 + p_dict["gamma_crack"] * df_safe**2

    # Arrhenius kinetic rates
    k_abs = p_dict["k_abs_0"] * np.exp(-p_dict["E_a_abs"] / R_GAS * inv_dT)
    k_des = p_dict["k_des_0"] * np.exp(-p_dict["E_a_des"] / R_GAS * inv_dT)
    k_ann = p_dict["k_anneal_0"] * np.exp(-p_dict["E_a_ann"] / R_GAS * inv_dT)
    k_pass = p_dict["k_pass_ox"] * np.exp(-p_dict["E_a_pass"] / R_GAS * inv_dT)

    # Absorption and desorption rates
    drive_in = 1.0 / (1.0 + np.exp(np.clip((mu_X - mu_surf) / (R_GAS * T_safe), -40.0, 40.0)))
    rate_in = k_abs * theta_act * phi_trap * (j / p_dict["j_ref"]) * (1.0 - c_safe) ** 2 * drive_in
    drive_out = np.exp(np.clip((mu_X - p_dict["mu_ref"]) / (2.0 * R_GAS * T_safe), -30.0, 30.0))
    rate_out = k_des * psi_degas * c_safe * drive_out
    # At most one inserted atom per electron, with unit insertion efficiency as an upper bound.
    rate_in = np.minimum(rate_in, np.maximum(j, 0.0) * p_dict["A_pd"] / (FARADAY * p_dict["n_pd"]))
    dc_dt = rate_in - rate_out

    # Passivation coverage evolution (enhanced during low/off phase)
    is_off = (j <= j_low_ref * 1.05).astype(float)
    dtp_dt = k_pass * (1.0 + p_dict["lambda_off"] * is_off) * (1.0 - tp_safe) - p_dict["k_depass"] * (j / p_dict["j_ref"]) * tp_safe

    # Defect density evolution (phase-transition misfit strain peak around c ~ 0.31)
    w_ab = np.exp(-0.5 * ((c_safe - 0.31) / 0.22) ** 2)
    ddf_dt = (p_dict["k_def_phase"] * w_ab * np.abs(dc_dt) + p_dict["k_def_load"] * c_safe) * (1.0 - df_safe) ** 2 - k_ann * df_safe

    # Electrochemistry & first-principles calorimetry
    I_cell = j * p_dict["A_pd"]
    R_sol = p_dict["R_sol_0"] * (1.0 + 0.15 * tp_safe) * np.maximum(0.4, 1.0 - 0.012 * (T_safe - T_REF_K))
    eta_bv = (R_GAS * T_safe / (p_dict["alpha_T"] * FARADAY)) * np.arcsinh(j / (2.0 * p_dict["j_ex"]))
    V_cell = np.where(j > 0.0, iso_props["E_rev"] + eta_bv + I_cell * R_sol, 0.0)
    I_rec = recombination_current(I_cell, dc_dt, p_dict["n_pd"], p_dict["eta_rec"])
    P_conv = I_cell * V_cell - (I_cell - I_rec) * iso_props["E_th"]
    P_sorp = (-iso_props["delta_H_abs"]) * p_dict["n_pd"] * dc_dt

    # Anomalous thermal source (strictly 0 under H0 or H2O control)
    if hypothesis == "H1" and iso_props["delta_D"] > 0.0:
        # Loading and loading-rate gates act locally and are averaged over shell volume.
        weights = diffusion_modes(shells.shape[1])[3]
        local_rate = _shell_rate(shells, dc_dt, T_safe, p_dict, isotope, dt)
        gate_c = _sigmoid((shells - p_dict["c_crit"][:, None]) / p_dict["delta_c"][:, None])
        gate_J = _sigmoid((np.abs(local_rate) - p_dict["J_crit"][:, None]) / p_dict["delta_J"][:, None])
        window = (gate_c * gate_J) @ weights
        df_ratio = np.maximum(df_safe, 1.0e-8) / p_dict["Df_star"]
        gate_df = df_ratio * np.exp(1.0 - df_ratio)
        Q_anom = p_dict["Q0"] * window * gate_df * theta_act
    else:
        Q_anom = np.zeros_like(c_safe)

    UA_eff = np.maximum(1.0e-4, p_dict["UA"] + p_dict["dUA_dmL"] * dV_mL)
    P_loss = UA_eff * (T_safe - p_dict["T_bath"])
    dT_dt = (P_conv + P_sorp - P_loss + Q_anom + heater_power) / p_dict["C_th"]
    return dc_dt, dtp_dt, ddf_dt, dT_dt, V_cell, P_conv, P_sorp, Q_anom


def _params_to_batch_dict(params_list: list[ModelParams]) -> dict[str, Any]:
    keys = [
        "A_pd", "n_pd", "C_th", "UA", "dUA_dmL", "evap_rate_mL_s", "T_bath", "R_sol_0", "alpha_T", "j_ex", "eta_rec",
        "k_abs_0", "k_des_0", "E_a_abs", "E_a_des", "j_ref", "j0_ec", "alpha_ec", "mu_surf0", "mu_ref",
        "beta_1", "beta_2", "gamma_crack", "k_def_phase", "k_def_load", "k_anneal_0", "E_a_ann",
        "k_pass_ox", "E_a_pass", "lambda_off", "k_depass", "sigma_proc",
        "R_pd", "D_scale", "Q0", "c_crit", "delta_c", "J_crit", "delta_J", "Df_star",
        "c0", "theta_pass0", "Df0", "T0", "Q_det", "sustain_s",
    ]
    out: dict[str, Any] = {k: np.array([getattr(p, k) for p in params_list], dtype=float) for k in keys}
    transports = {p.transport for p in params_list}
    if len(transports) != 1 or not transports <= set(TRANSPORT_MODELS):
        raise ValueError(f"all runs in a batch must use the same transport, one of {TRANSPORT_MODELS}")
    out["transport"] = transports.pop()
    return out


def simulate_batch(
    params_list: list[ModelParams] | ModelParams,
    pulse_list: list[PulseProtocol] | PulseProtocol,
    isotope: str = "D",
    hypothesis: str = "H1",
    n_batch: int | None = None,
    seed: int = 2026,
    record_traces: bool = False,
    heater_power_trace: np.ndarray | None = None,
    j_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Vectorized RK2/Heun + Euler-Maruyama simulator over a batch of trajectories.

    If `params_list` and/or `pulse_list` are single instances, they are broadcast to `n_batch`.
    Returns summary arrays of shape (n_batch,), and optionally full traces (n_steps, n_batch).
    """
    iso = isotope.upper()
    iso_props = get_isotope_props(iso)
    hyp = hypothesis.upper()
    if hyp not in ("H0", "H1"):
        raise ValueError(f"hypothesis must be 'H0' or 'H1', got '{hypothesis}'.")

    if isinstance(params_list, ModelParams):
        if n_batch is None:
            n_batch = len(pulse_list) if isinstance(pulse_list, list) else 1
        p_list = [params_list] * n_batch
    else:
        p_list = list(params_list)
        n_batch = len(p_list) if n_batch is None else n_batch
        if len(p_list) != n_batch:
            raise ValueError("len(params_list) must match n_batch.")

    if isinstance(pulse_list, PulseProtocol):
        u_list = [pulse_list] * n_batch
    else:
        u_list = list(pulse_list)
        if len(u_list) != n_batch:
            raise ValueError("len(pulse_list) must match n_batch.")

    t_end = float(p_list[0].t_end)
    dt = float(p_list[0].dt)
    n_steps = int(round(t_end / dt)) + 1
    t = np.linspace(0.0, t_end, n_steps)

    p_dict = _params_to_batch_dict(p_list)
    if np.any(~np.isfinite(p_dict["eta_rec"])) or np.any((p_dict["eta_rec"] < 0) | (p_dict["eta_rec"] > 1)):
        raise ValueError("eta_rec must be between 0 and 1")
    rng = np.random.default_rng(seed)

    # Pre-generate pulse trains (matching per-trajectory RNG draws when uniform)
    if j_override is not None:
        j_mat = np.asarray(j_override, dtype=float)
        if j_mat.ndim == 1:
            j_mat = np.broadcast_to(j_mat[:, None], (n_steps, n_batch)).copy()
    else:
        # Group identical pulse protocols? No — generate cleanly per unique spec or directly
        j_mat = np.empty((n_steps, n_batch), dtype=float)
        all_same = all(u == u_list[0] for u in u_list)
        if all_same:
            j_mat = _build_pulse_train_batch(t, n_batch, u_list[0], rng)
        else:
            for b, u in enumerate(u_list):
                j_mat[:, b] = _build_pulse_train_batch(t, 1, u, rng)[:, 0]

    j_low_ref = np.array([u.j_low for u in u_list], dtype=float)

    if heater_power_trace is not None:
        hp = np.asarray(heater_power_trace, dtype=float)
        if hp.ndim == 1:
            hp = np.broadcast_to(hp[:, None], (n_steps, n_batch))
    else:
        hp = None

    # Direct state noise has no associated charge, mass or heat balance.
    if np.any(p_dict["sigma_proc"] != 0.0):
        raise ValueError("sigma_proc is unsupported by the charge-conserving energy balance; use pulse timing jitter instead")

    shell_counts = {int(p.n_shells) for p in p_list}
    if len(shell_counts) != 1:
        raise ValueError("all runs in a batch must use the same n_shells")
    n_shells = shell_counts.pop()
    w_vol = diffusion_modes(n_shells)[3]
    c = np.repeat(p_dict["c0"][:, None], n_shells, axis=1)
    tp = p_dict["theta_pass0"].copy()
    df = p_dict["Df0"].copy()
    T = p_dict["T0"].copy()
    dV_mL = np.zeros(n_batch, dtype=float)
    E_ex = np.zeros(n_batch, dtype=float)
    E_conv = np.zeros(n_batch, dtype=float)
    E_sorp = np.zeros(n_batch, dtype=float)
    E_loss = np.zeros(n_batch, dtype=float)
    E_heater = np.zeros(n_batch, dtype=float)

    # Running summary trackers
    c_max = c @ w_vol
    T_max = T.copy()
    Q_anom_max = np.zeros(n_batch, dtype=float)
    Q_anom_sum = np.zeros(n_batch, dtype=float)
    Q_post_sum = np.zeros(n_batch, dtype=float)
    Q_post_count = 0
    post_start = 0.5 * t_end
    consec_above = np.zeros(n_batch, dtype=float)
    t_crit = np.full(n_batch, np.nan, dtype=float)
    crossed = np.zeros(n_batch, dtype=bool)
    dc_abs_sum = np.zeros(n_batch, dtype=float)

    if record_traces:
        c_tr = np.empty((n_steps, n_batch, n_shells), dtype=float)
        tp_tr = np.empty((n_steps, n_batch), dtype=float)
        df_tr = np.empty((n_steps, n_batch), dtype=float)
        T_tr = np.empty((n_steps, n_batch), dtype=float)
        V_tr = np.empty((n_steps, n_batch), dtype=float)
        I_tr = np.empty((n_steps, n_batch), dtype=float)
        Pc_tr = np.empty((n_steps, n_batch), dtype=float)
        Ps_tr = np.empty((n_steps, n_batch), dtype=float)
        Qa_tr = np.empty((n_steps, n_batch), dtype=float)
        dc_tr = np.empty((n_steps, n_batch), dtype=float)
        E_ex_tr = np.empty((n_steps, n_batch), dtype=float)
        dV_tr = np.empty((n_steps, n_batch), dtype=float)

    # Molar volume of liquid H2O/D2O ~ 18.07 mL/mol (2e- per mol water)
    faraday_mL_per_C = 18.07 / (2.0 * FARADAY)

    for i in range(n_steps):
        ji = j_mat[i]
        hpi = hp[i] if hp is not None else 0.0
        dc1, dtp1, ddf1, dT1, V1, Pc1, Ps1, Qa1 = _rhs_vec(
            c, tp, df, T, ji, p_dict, iso, iso_props, hyp, j_low_ref, hpi, dV_mL, dt
        )
        dV1 = -((ji * p_dict["A_pd"] - recombination_current(ji * p_dict["A_pd"], dc1, p_dict["n_pd"], p_dict["eta_rec"])) * faraday_mL_per_C + p_dict["evap_rate_mL_s"])

        # Update summaries at time t[i]
        c_max = np.maximum(c_max, c @ w_vol)
        T_max = np.maximum(T_max, T)
        Q_anom_max = np.maximum(Q_anom_max, Qa1)
        Q_anom_sum += Qa1
        dc_abs_sum += np.abs(dc1)
        if t[i] >= post_start:
            Q_post_sum += Qa1
            Q_post_count += 1

        above = Qa1 >= p_dict["Q_det"]
        consec_above = np.where(above, consec_above + dt, 0.0)
        newly_crossed = (~crossed) & (consec_above >= p_dict["sustain_s"])
        t_crit = np.where(newly_crossed, t[i], t_crit)
        crossed = crossed | newly_crossed

        if record_traces:
            c_tr[i] = c
            tp_tr[i] = tp
            df_tr[i] = df
            T_tr[i] = T
            V_tr[i] = V1
            I_tr[i] = ji * p_dict["A_pd"]
            Pc_tr[i] = Pc1
            Ps_tr[i] = Ps1
            Qa_tr[i] = Qa1
            dc_tr[i] = dc1
            E_ex_tr[i] = E_ex
            dV_tr[i] = dV_mL

        if i == n_steps - 1:
            break

        # RK2 / Heun step
        j_next = j_mat[i + 1]
        hp_next = hp[i + 1] if hp is not None else 0.0
        c_pred = np.clip(_diffuse(c, dc1, T, p_dict, iso, dt), 1.0e-6, 1.0 - 1.0e-6)
        tp_pred = np.clip(tp + dt * dtp1, 0.0, 1.0)
        df_pred = np.clip(df + dt * ddf1, 0.0, 1.0)
        T_pred = np.clip(T + dt * dT1, 250.0, 420.0)
        dV_pred = dV_mL + dt * dV1

        dc2, dtp2, ddf2, dT2, _, Pc2, Ps2, Qa2 = _rhs_vec(
            c_pred, tp_pred, df_pred, T_pred, j_next, p_dict, iso, iso_props, hyp, j_low_ref, hp_next, dV_pred, dt
        )
        dV2 = -((j_next * p_dict["A_pd"] - recombination_current(j_next * p_dict["A_pd"], dc2, p_dict["n_pd"], p_dict["eta_rec"])) * faraday_mL_per_C + p_dict["evap_rate_mL_s"])

        T_prev = T.copy()
        dV_prev = dV_mL.copy()
        # The discrete loading increment cannot exceed the charge supplied.
        charge_increment = 0.5 * dt * (np.maximum(ji, 0.0) + np.maximum(j_next, 0.0)) * p_dict["A_pd"] / (FARADAY * p_dict["n_pd"])
        loading_increment = np.minimum(0.5 * dt * (dc1 + dc2), charge_increment)
        c = np.clip(_diffuse(c, loading_increment / dt, 0.5 * (T + T_pred), p_dict, iso, dt), 1.0e-6, 1.0 - 1.0e-6)
        tp = np.clip(tp + 0.5 * dt * (dtp1 + dtp2), 0.0, 1.0)
        df = np.clip(df + 0.5 * dt * (ddf1 + ddf2), 0.0, 1.0)
        T = np.clip(T + 0.5 * dt * (dT1 + dT2), 250.0, 420.0)
        dV_mL = dV_mL + 0.5 * dt * (dV1 + dV2)

        # Trapezoidal energy integrals for conservation audit
        E_ex += 0.5 * dt * (Qa1 + Qa2)
        E_conv += 0.5 * dt * (Pc1 + Pc2)
        E_sorp += 0.5 * dt * (Ps1 + Ps2)
        ua_prev = np.maximum(1.0e-4, p_dict["UA"] + p_dict["dUA_dmL"] * dV_prev)
        ua_next = np.maximum(1.0e-4, p_dict["UA"] + p_dict["dUA_dmL"] * dV_mL)
        P_loss_prev = ua_prev * (T_prev - p_dict["T_bath"])
        P_loss_next = ua_next * (T - p_dict["T_bath"])
        E_loss += 0.5 * dt * (P_loss_prev + P_loss_next)
        E_heater += 0.5 * dt * (hpi + hp_next)

    dU_stored = p_dict["C_th"] * (T - p_dict["T0"])
    E_in_total = E_conv + E_sorp + E_ex + E_heater
    E_out_total = dU_stored + E_loss
    energy_rel_err = np.abs(E_in_total - E_out_total) / np.maximum(np.abs(E_conv) + np.abs(E_heater), 1.0)

    out: dict[str, Any] = {
        "c_final": c @ w_vol,
        "c_max": c_max,
        "theta_pass_final": tp,
        "Df_final": df,
        "T_final_C": T - T_ZERO_C_K,
        "T_max_C": T_max - T_ZERO_C_K,
        "Q_ex_mean": Q_post_sum / max(1, Q_post_count),
        "Q_ex_total_mean": Q_anom_sum / n_steps,
        "Q_ex_max": Q_anom_max,
        "E_ex": E_ex,
        "E_conv": E_conv,
        "E_sorp": E_sorp,
        "E_loss": E_loss,
        "dU_stored": dU_stored,
        "energy_rel_err": energy_rel_err,
        "crossed": crossed,
        "t_crit": t_crit,
        "dc_abs_mean": dc_abs_sum / n_steps,
    }
    if record_traces:
        c_mean = c_tr @ w_vol
        RR_tr = parallel_resistance_ratio(c_tr, T_tr, w_vol, isotope=iso)
        out["traces"] = {
            "t": t,
            "j": j_mat,
            "I": I_tr,
            "I_rec": recombination_current(I_tr, dc_tr, p_dict["n_pd"], p_dict["eta_rec"]),
            "I_gas": np.maximum(I_tr - FARADAY * p_dict["n_pd"] * dc_tr, 0.0),
            "delta_volume_mL": dV_tr,
            "V": V_tr,
            "c": c_mean,
            "c_surf": c_tr[:, :, -1],
            "c_core": c_tr[:, :, 0],
            "c_shells": c_tr,
            "theta_pass": tp_tr,
            "Df": df_tr,
            "T_K": T_tr,
            "T_C": T_tr - T_ZERO_C_K,
            "P_conv": Pc_tr,
            "P_sorp": Ps_tr,
            "Q_anom": Qa_tr,
            "dc_dt": dc_tr,
            "R_R0": RR_tr,
            "E_ex": E_ex_tr,
        }
    return out


def simulate_single(
    params: ModelParams,
    pulse: PulseProtocol,
    isotope: str = "D",
    hypothesis: str = "H1",
    seed: int = 2026,
    heater_power_trace: np.ndarray | None = None,
    j_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run a single trajectory and return scalar summaries plus full 1D time-series traces."""
    res = simulate_batch(
        params_list=params,
        pulse_list=pulse,
        isotope=isotope,
        hypothesis=hypothesis,
        n_batch=1,
        seed=seed,
        record_traces=True,
        heater_power_trace=heater_power_trace,
        j_override=j_override,
    )
    single: dict[str, Any] = {k: (bool(v[0]) if v.dtype == bool else float(v[0])) for k, v in res.items() if k != "traces"}
    for k, arr in res["traces"].items():
        single[k] = arr[:, 0] if arr.ndim >= 2 else arr.copy()
    single["x_obs"] = single["Q_anom"] / params.Q_det
    single["isotope"] = isotope.upper()
    single["hypothesis"] = hypothesis.upper()
    return single
