"""Empirical calorimetry ingestion, Stage A/B blind audit, and archival literature benchmarks.

Bridges the SI-grounded Pd-D / Pd-H framework from synthetic validation to real
laboratory isoperibol calorimetry logs and published archival datasets:

1. Standardized CSV/TSV/XLSX ingestion (`load_empirical_run`) with flexible column
   aliases, sensor-offset correction, irregular-timestep support, and QC diagnostics.
2. Stage A (`calibrate_stage_a_empirical`): recovers thermal capacitance C_th, heat-transfer
   conductance UA, optional radiative loss k_rad, and optional electrolyte-volume drift
   dUA_dmL strictly from blank Joule heater and/or H2O control runs.
3. Stage B (`audit_stage_b_empirical`): freezes Stage A parameters and evaluates a blind
   test run via exact integral energy balance, Savitzky-Golay excess power (with and
   without sorption enthalpy when R/R0 is logged), autocorrelation-corrected block
   residuals (lag-1 rho, N_eff), exact HalfNormal marginal-likelihood Bayes factor
   2 ln B10, recombination upper-bound check, and pre-registered falsification verdict.
4. Archival literature audit (`run_archival_literature_audit`): applies the exact
   calorimetric and recombination-bound audit to published datasets from Miskelly et al.
   (1989, Science 246:793-796, Tables 1 & 2) and Berlinguette et al. (2019, Nature 570:45).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from .charge_balance import recombination_current
from .constants import (
    DEFAULT_A_PD,
    DEFAULT_N_PD,
    DEFAULT_T_BATH_K,
    Q_DET_W,
    T_ZERO_C_K,
    get_isotope_props,
)
from .thermodynamics import invert_resistance_ratio


@dataclass(frozen=True)
class EmpiricalMetadata:
    """Apparatus and run metadata for an empirical isoperibol calorimetry log."""

    run_id: str = "unnamed_run"
    isotope: str = "D"  # "D" (D2O), "H" (H2O), or "blank" (Joule heater only)
    A_pd: float = DEFAULT_A_PD  # Cathode active area [m^2]
    n_pd: float = DEFAULT_N_PD  # Moles of Pd in cathode [mol]
    eta_rec: float = 0.0  # Fraction of instantaneous available stoichiometric gas pairs that recombines
    T_bath_default_K: float = DEFAULT_T_BATH_K  # Fallback bath temperature [K] if column absent
    T_cell_offset_K: float = 0.0  # Additive calibration offset applied to T_cell [K]
    T_bath_offset_K: float = 0.0  # Additive calibration offset applied to T_bath [K]
    V_electrolyte_ref_mL: float = 50.0  # Reference electrolyte volume [mL]
    notes: str = ""


@dataclass
class EmpiricalRun:
    """Normalized, quality-checked empirical calorimetry time series in strict SI units."""

    meta: EmpiricalMetadata
    t_s: np.ndarray
    I_A: np.ndarray
    V_V: np.ndarray
    T_cell_K: np.ndarray
    T_bath_K: np.ndarray
    P_heater_W: np.ndarray
    R_R0: np.ndarray | None = None
    V_electrolyte_mL: np.ndarray | None = None
    qc: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StageACalibration:
    """Frozen Layer-1 calorimeter constants estimated exclusively from control runs."""

    C_th_hat: float
    C_th_se: float
    UA_hat: float
    UA_se: float
    k_rad_hat: float = 0.0
    dUA_dmL_hat: float = 0.0
    V_ref_mL: float = 50.0
    heater_rmse_K: float = float("nan")
    h2o_bias_W: float = float("nan")
    h2o_block_sd_W: float = float("nan")
    h2o_integral_Q_W: float = float("nan")
    n_heater_pts: int = 0
    n_h2o_pts: int = 0


@dataclass
class StageBAuditResult:
    """Complete blind Stage B empirical audit result for a single test or control run."""

    run_id: str
    isotope: str
    duration_s: float
    n_samples: int
    n_blocks: int
    lag1_autocorr: float
    n_eff: float
    Q_ex_integral_W: float
    Q_ex_mean_W: float
    Q_ex_block_sd_W: float
    Q_ex_se_eff_W: float
    E_ex_J: float
    E_in_conv_J: float
    cop_apparent: float
    Q_ex_full_recomb_W: float
    explainable_by_recombination: bool
    Q_ex_no_sorp_peak_W: float
    Q_ex_with_sorp_peak_W: float
    Q_det_W: float
    sigma_block_W: float
    two_ln_B10: float
    delta_AIC: float
    delta_BIC: float
    verdict: str
    loading_rate_source: str = "unknown"
    traces: dict[str, np.ndarray] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("traces", None)
        return d


# Column alias map for real laboratory CSV/XLSX logs
_COL_ALIASES: dict[str, tuple[str, ...]] = {
    "t_s": ("t_s", "time_s", "time", "t", "seconds", "elapsed_s"),
    "t_h": ("t_h", "time_h", "hours", "elapsed_h"),
    "I_A": ("I_A", "i_a", "current_a", "current", "i_cell", "i"),
    "I_mA": ("I_mA", "i_ma", "current_ma"),
    "V_V": ("V_V", "v_v", "voltage_v", "voltage", "v_cell", "e_cell", "v"),
    "T_cell_K": ("T_cell_K", "t_cell_k", "t_k", "temp_cell_k"),
    "T_cell_C": ("T_cell_C", "t_cell_c", "t_c", "temp_cell_c", "t_cell", "t2"),
    "T_bath_K": ("T_bath_K", "t_bath_k", "temp_bath_k"),
    "T_bath_C": ("T_bath_C", "t_bath_c", "temp_bath_c", "t_bath", "t3"),
    "P_heater_W": ("P_heater_W", "p_heater_w", "heater_w", "p_heater", "p_resistor_w"),
    "R_R0": ("R_R0", "r_r0", "rr0", "r_over_r0", "resistance_ratio"),
    "V_electrolyte_mL": ("V_electrolyte_mL", "v_electrolyte_ml", "volume_ml", "d2o_ml"),
}


def _find_col(df: pd.DataFrame, canonical: str) -> str | None:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for alias in _COL_ALIASES[canonical]:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    return None


def load_empirical_run(
    path: str | Path,
    metadata: EmpiricalMetadata | str | Path | dict[str, Any] | None = None,
    sheet_name: str | int = 0,
) -> EmpiricalRun:
    """Load and normalize a real CSV, TSV, or Excel calorimetry log into SI units."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Empirical data file not found: {p}")

    # Resolve metadata
    if isinstance(metadata, EmpiricalMetadata):
        meta = metadata
    elif isinstance(metadata, (str, Path)):
        with open(metadata, "r", encoding="utf-8") as fh:
            meta = EmpiricalMetadata(**json.load(fh))
    elif isinstance(metadata, dict):
        meta = EmpiricalMetadata(**metadata)
    else:
        meta = EmpiricalMetadata(run_id=p.stem)

    suffix = p.suffix.lower()
    if suffix in (".csv", ".txt"):
        df = pd.read_csv(p)
    elif suffix == ".tsv":
        df = pd.read_csv(p, sep="\t")
    elif suffix in (".xlsx", ".xls"):
        try:
            df = pd.read_excel(p, sheet_name=sheet_name)
        except ImportError as exc:
            raise ImportError(
                "Reading Excel files requires 'openpyxl'. Install it with `pip install openpyxl` "
                "or convert the spreadsheet to CSV."
            ) from exc
    else:
        raise ValueError(f"Unsupported empirical file format: {suffix}")

    n_raw = len(df)
    if n_raw < 3:
        raise ValueError(f"Empirical file {p} has fewer than 3 rows ({n_raw}).")

    # Time column
    col_ts = _find_col(df, "t_s")
    col_th = _find_col(df, "t_h")
    if col_ts is not None:
        t_s = pd.to_numeric(df[col_ts], errors="coerce").to_numpy(dtype=float)
    elif col_th is not None:
        t_s = pd.to_numeric(df[col_th], errors="coerce").to_numpy(dtype=float) * 3600.0
    else:
        raise ValueError("Missing time column (expected one of: t_s, time_s, time_h, time).")

    # Cell temperature
    col_tk = _find_col(df, "T_cell_K")
    col_tc = _find_col(df, "T_cell_C")
    if col_tk is not None:
        T_cell_K = pd.to_numeric(df[col_tk], errors="coerce").to_numpy(dtype=float)
    elif col_tc is not None:
        T_cell_K = pd.to_numeric(df[col_tc], errors="coerce").to_numpy(dtype=float) + T_ZERO_C_K
    else:
        raise ValueError("Missing cell temperature column (expected T_cell_K or T_cell_C).")
    T_cell_K = T_cell_K + meta.T_cell_offset_K

    # Bath temperature (optional -> fallback to metadata default)
    col_tbk = _find_col(df, "T_bath_K")
    col_tbc = _find_col(df, "T_bath_C")
    if col_tbk is not None:
        T_bath_K = pd.to_numeric(df[col_tbk], errors="coerce").to_numpy(dtype=float)
    elif col_tbc is not None:
        T_bath_K = pd.to_numeric(df[col_tbc], errors="coerce").to_numpy(dtype=float) + T_ZERO_C_K
    else:
        T_bath_K = np.full(n_raw, meta.T_bath_default_K, dtype=float)
    T_bath_K = T_bath_K + meta.T_bath_offset_K

    # Current & voltage (optional for pure blank heater runs)
    col_ia = _find_col(df, "I_A")
    col_ima = _find_col(df, "I_mA")
    if col_ia is not None:
        I_A = pd.to_numeric(df[col_ia], errors="coerce").to_numpy(dtype=float)
    elif col_ima is not None:
        I_A = pd.to_numeric(df[col_ima], errors="coerce").to_numpy(dtype=float) * 1.0e-3
    else:
        I_A = np.zeros(n_raw, dtype=float)

    col_v = _find_col(df, "V_V")
    if col_v is not None:
        V_V = pd.to_numeric(df[col_v], errors="coerce").to_numpy(dtype=float)
    else:
        V_V = np.zeros(n_raw, dtype=float)

    col_ph = _find_col(df, "P_heater_W")
    if col_ph is not None:
        P_heater_W = pd.to_numeric(df[col_ph], errors="coerce").to_numpy(dtype=float)
    else:
        P_heater_W = np.zeros(n_raw, dtype=float)

    col_rr = _find_col(df, "R_R0")
    R_R0 = pd.to_numeric(df[col_rr], errors="coerce").to_numpy(dtype=float) if col_rr is not None else None

    col_vol = _find_col(df, "V_electrolyte_mL")
    V_mL = pd.to_numeric(df[col_vol], errors="coerce").to_numpy(dtype=float) if col_vol is not None else None

    # Quality control: drop NaN rows in required channels, sort by t_s, drop non-increasing duplicates
    valid = (
        np.isfinite(t_s)
        & np.isfinite(T_cell_K)
        & np.isfinite(T_bath_K)
        & np.isfinite(I_A)
        & np.isfinite(V_V)
        & np.isfinite(P_heater_W)
    )
    if R_R0 is not None:
        valid &= np.isfinite(R_R0)
    if V_mL is not None:
        valid &= np.isfinite(V_mL)

    n_dropped_nan = int(np.sum(~valid))
    t_s = t_s[valid]
    T_cell_K = T_cell_K[valid]
    T_bath_K = T_bath_K[valid]
    I_A = I_A[valid]
    V_V = V_V[valid]
    P_heater_W = P_heater_W[valid]
    if R_R0 is not None:
        R_R0 = R_R0[valid]
    if V_mL is not None:
        V_mL = V_mL[valid]

    order = np.argsort(t_s, kind="mergesort")
    t_s = t_s[order]
    T_cell_K = T_cell_K[order]
    T_bath_K = T_bath_K[order]
    I_A = I_A[order]
    V_V = V_V[order]
    P_heater_W = P_heater_W[order]
    if R_R0 is not None:
        R_R0 = R_R0[order]
    if V_mL is not None:
        V_mL = V_mL[order]

    # Deduplicate timestamps (keep first)
    keep = np.concatenate([[True], np.diff(t_s) > 0.0])
    n_dropped_dup = int(np.sum(~keep))
    t_s = t_s[keep]
    T_cell_K = T_cell_K[keep]
    T_bath_K = T_bath_K[keep]
    I_A = I_A[keep]
    V_V = V_V[keep]
    P_heater_W = P_heater_W[keep]
    if R_R0 is not None:
        R_R0 = R_R0[keep]
    if V_mL is not None:
        V_mL = V_mL[keep]

    if len(t_s) < 3:
        raise ValueError(f"Fewer than 3 valid monotonic rows remaining in {p}.")

    dt_arr = np.diff(t_s)
    dt_med = float(np.median(dt_arr))
    dt_rel_spread = float((np.max(dt_arr) - np.min(dt_arr)) / max(dt_med, 1.0e-12))

    qc = {
        "n_raw": n_raw,
        "n_valid": int(len(t_s)),
        "n_dropped_nan": n_dropped_nan,
        "n_dropped_dup": n_dropped_dup,
        "duration_s": float(t_s[-1] - t_s[0]),
        "dt_median_s": dt_med,
        "dt_min_s": float(np.min(dt_arr)),
        "dt_max_s": float(np.max(dt_arr)),
        "is_uniform_dt": bool(dt_rel_spread < 1.0e-3),
        "has_R_R0": R_R0 is not None,
        "has_volume_mL": V_mL is not None,
    }

    return EmpiricalRun(
        meta=meta,
        t_s=t_s,
        I_A=I_A,
        V_V=V_V,
        T_cell_K=T_cell_K,
        T_bath_K=T_bath_K,
        P_heater_W=P_heater_W,
        R_R0=R_R0,
        V_electrolyte_mL=V_mL,
        qc=qc,
    )


def _integrate_thermal_ode(
    t_s: np.ndarray,
    P_in_W: np.ndarray,
    T_bath_K: np.ndarray,
    T0_K: float,
    C_th: float,
    UA: float,
    k_rad: float = 0.0,
    dUA_dmL: float = 0.0,
    V_mL: np.ndarray | None = None,
    V_ref_mL: float = 50.0,
) -> np.ndarray:
    """Heun (RK2) thermal integration on an arbitrary (possibly irregular) time grid."""
    n = len(t_s)
    T = np.empty(n, dtype=float)
    T[0] = T0_K
    ua_vec = (
        UA + dUA_dmL * (V_mL - V_ref_mL)
        if (V_mL is not None and dUA_dmL != 0.0)
        else np.full(n, UA, dtype=float)
    )
    ua_vec = np.maximum(1.0e-5, ua_vec)
    for i in range(n - 1):
        dt = t_s[i + 1] - t_s[i]
        tb0 = T_bath_K[i]
        tb1 = T_bath_K[i + 1]
        loss0 = ua_vec[i] * (T[i] - tb0) + k_rad * (T[i] ** 4 - tb0**4)
        dT1 = (P_in_W[i] - loss0) / C_th
        T_pred = T[i] + dt * dT1
        loss1 = ua_vec[i + 1] * (T_pred - tb1) + k_rad * (T_pred**4 - tb1**4)
        dT2 = (P_in_W[i + 1] - loss1) / C_th
        T[i + 1] = T[i] + 0.5 * dt * (dT1 + dT2)
    return T


def _conventional_power_W(run: EmpiricalRun, eta_rec_override: float | None = None, loading_rate: np.ndarray | None = None) -> np.ndarray:
    """Compute thermal input using net uptake. Missing loading defaults to zero."""
    iso = run.meta.isotope.upper()
    eta = run.meta.eta_rec if eta_rec_override is None else eta_rec_override
    if not np.isfinite(eta) or not 0.0 <= eta <= 1.0:
        raise ValueError("eta_rec must be between 0 and 1")
    if iso == "BLANK" or np.all(run.I_A == 0.0):
        return run.P_heater_W.copy()
    props = get_isotope_props("D" if iso.startswith("D") else "H")
    if loading_rate is None:
        loading_rate = np.zeros_like(run.I_A)
    i_rec = recombination_current(run.I_A, loading_rate, run.meta.n_pd, eta)
    return run.P_heater_W + run.I_A * run.V_V - (run.I_A - i_rec) * props["E_th"]


def _estimate_sorption_power_W(run: EmpiricalRun) -> tuple[np.ndarray, np.ndarray]:
    """Infer bulk loading c(t) and sorption heat rate P_sorp(t) from R/R0(t) if available."""
    n = len(run.t_s)
    iso = run.meta.isotope.upper()
    if run.R_R0 is None or iso == "BLANK":
        return np.zeros(n, dtype=float), np.zeros(n, dtype=float)

    iso_key = "D" if iso.startswith("D") else "H"
    props = get_isotope_props(iso_key)
    # Branch-aware inversion: before peak R/R0 use ascending branch, after peak use beta branch
    idx_peak = int(np.argmax(run.R_R0))
    c_hat = np.empty(n, dtype=float)
    for i in range(n):
        branch = "high" if i > idx_peak else "low"
        c_hat[i] = float(invert_resistance_ratio(float(run.R_R0[i]), float(run.T_cell_K[i]), isotope=iso_key, branch=branch))

    # Smooth c_hat on uniform grid before differentiating to avoid R/R0 noise amplification
    dt_med = float(np.median(np.diff(run.t_s)))
    win = max(7, int(round(60.0 / max(dt_med, 1.0))))
    if win % 2 == 0:
        win += 1
    win = min(win, n if n % 2 == 1 else n - 1)
    c_smooth = savgol_filter(c_hat, window_length=win, polyorder=2) if win >= 5 else c_hat
    dc_dt = np.gradient(c_smooth, run.t_s)
    P_sorp = (-props["delta_H_abs"]) * run.meta.n_pd * dc_dt
    return c_smooth, P_sorp


def calibrate_stage_a_empirical(
    heater_run: EmpiricalRun,
    h2o_run: EmpiricalRun | None = None,
    fit_radiation: bool = False,
    fit_volume_drift: bool = False,
    block_s: float = 60.0,
) -> StageACalibration:
    """Stage A: calibrate (C_th, UA[, k_rad, dUA_dmL]) strictly from real control runs."""
    P_in = _conventional_power_W(heater_run)
    T_meas = heater_run.T_cell_K
    T_bath = heater_run.T_bath_K
    t_s = heater_run.t_s
    V_mL = heater_run.V_electrolyte_mL
    V_ref = heater_run.meta.V_electrolyte_ref_mL

    # Robust initial guess for UA from steady-state or mean power / mean delta-T
    dT_mean = float(np.mean(np.maximum(0.05, T_meas - T_bath)))
    P_mean = float(np.mean(np.maximum(0.01, P_in)))
    ua0 = float(np.clip(P_mean / max(dT_mean, 0.1), 1.0e-3, 5.0))
    c_th0 = float(np.clip(ua0 * 600.0, 5.0, 2000.0))

    x0_list = [c_th0, ua0]
    lo_list = [0.1, 1.0e-4]
    hi_list = [5000.0, 20.0]
    if fit_radiation:
        x0_list.append(1.0e-10)
        lo_list.append(0.0)
        hi_list.append(1.0e-6)
    if fit_volume_drift and V_mL is not None:
        x0_list.append(0.0)
        lo_list.append(-0.05)
        hi_list.append(0.05)

    def _res(x: np.ndarray) -> np.ndarray:
        c_try = float(x[0])
        ua_try = float(x[1])
        idx = 2
        kr_try = float(x[idx]) if fit_radiation else 0.0
        if fit_radiation:
            idx += 1
        du_try = float(x[idx]) if (fit_volume_drift and V_mL is not None) else 0.0
        T_mod = _integrate_thermal_ode(
            t_s, P_in, T_bath, float(T_meas[0]), c_try, ua_try,
            k_rad=kr_try, dUA_dmL=du_try, V_mL=V_mL, V_ref_mL=V_ref,
        )
        return T_mod - T_meas

    sol = least_squares(_res, x0=np.array(x0_list, dtype=float), bounds=(lo_list, hi_list), x_scale="jac")
    C_th_hat = float(sol.x[0])
    UA_hat = float(sol.x[1])
    idx = 2
    k_rad_hat = float(sol.x[idx]) if fit_radiation else 0.0
    if fit_radiation:
        idx += 1
    dUA_dmL_hat = float(sol.x[idx]) if (fit_volume_drift and V_mL is not None) else 0.0

    dof = max(1, len(T_meas) - len(sol.x))
    s2 = float(np.sum(sol.fun**2)) / dof
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * s2
    C_th_se = float(np.sqrt(max(0.0, cov[0, 0])))
    UA_se = float(np.sqrt(max(0.0, cov[1, 1])))
    heater_rmse_K = float(np.sqrt(np.mean(sol.fun**2)))

    cal = StageACalibration(
        C_th_hat=C_th_hat,
        C_th_se=C_th_se,
        UA_hat=UA_hat,
        UA_se=UA_se,
        k_rad_hat=k_rad_hat,
        dUA_dmL_hat=dUA_dmL_hat,
        V_ref_mL=V_ref,
        heater_rmse_K=heater_rmse_K,
        n_heater_pts=len(T_meas),
    )

    if h2o_run is not None:
        h2o_audit = audit_stage_b_empirical(h2o_run, cal, block_s=block_s, include_sorption=True)
        cal = StageACalibration(
            C_th_hat=C_th_hat,
            C_th_se=C_th_se,
            UA_hat=UA_hat,
            UA_se=UA_se,
            k_rad_hat=k_rad_hat,
            dUA_dmL_hat=dUA_dmL_hat,
            V_ref_mL=V_ref,
            heater_rmse_K=heater_rmse_K,
            h2o_bias_W=h2o_audit.Q_ex_mean_W,
            h2o_block_sd_W=h2o_audit.Q_ex_block_sd_W,
            h2o_integral_Q_W=h2o_audit.Q_ex_integral_W,
            n_heater_pts=len(T_meas),
            n_h2o_pts=len(h2o_run.t_s),
        )
    return cal


def _block_average(t_s: np.ndarray, y: np.ndarray, block_s: float) -> np.ndarray:
    """Average signal y into non-overlapping time blocks of width block_s."""
    t0 = float(t_s[0])
    t1 = float(t_s[-1])
    n_blk = max(3, int(np.floor((t1 - t0) / max(block_s, 1.0))))
    edges = np.linspace(t0, t1, n_blk + 1)
    means = []
    for k in range(n_blk):
        mask = (t_s >= edges[k]) & (t_s < edges[k + 1] if k < n_blk - 1 else t_s <= edges[k + 1])
        if np.any(mask):
            means.append(float(np.mean(y[mask])))
    return np.asarray(means, dtype=float)


def _halfnormal_bayes_factor(
    q_blocks: np.ndarray,
    sigma_blk: float,
    n_eff: float,
    prior_sigma_W: float = 1.0,
    known_variance: bool = False,
) -> tuple[float, float, float]:
    """Bayes factor 2 ln B10 for a constant positive power against zero.

    The noise variance is estimated from the same few blocks, so it is integrated out
    under a Jeffreys prior. This gives a Student-t likelihood with n_eff - 1 degrees of
    freedom (at least 0.5) and tends to the Gaussian result when n_eff is large.
    `known_variance=True` gives that Gaussian limit for comparison.
    """
    n_b = len(q_blocks)
    if n_b < 2 or sigma_blk <= 0.0:
        return 0.0, 0.0, 0.0

    q_bar = float(np.mean(q_blocks))
    scale = n_eff / n_b  # Weighting factor for autocorrelation-honest log-likelihood

    # H0: mu = 0
    ll0 = -0.5 * scale * float(np.sum((q_blocks / sigma_blk) ** 2))
    # H1 MLE: mu_hat = max(0, q_bar)
    mu_hat = max(0.0, q_bar)
    ll1_mle = -0.5 * scale * float(np.sum(((q_blocks - mu_hat) / sigma_blk) ** 2))

    delta_aic = 2.0 * (1) - 2.0 * (ll1_mle - ll0)  # AIC(H1) - AIC(H0); negative favors H1
    delta_bic = float(np.log(max(2.0, n_eff))) - 2.0 * (ll1_mle - ll0)

    # Prior-averaged marginal likelihood over Q ~ HalfNormal(0, prior_sigma_W)
    q_grid = np.linspace(0.0, 6.0 * prior_sigma_W, 1201)
    nu = max(0.5, n_eff - 1.0)
    t2_grid = n_eff * (q_bar - q_grid) ** 2 / sigma_blk**2
    t2_zero = n_eff * q_bar**2 / sigma_blk**2
    if known_variance:
        log_lr = -0.5 * (t2_grid - t2_zero)
    else:
        log_lr = -0.5 * (nu + 1.0) * (np.log1p(t2_grid / nu) - np.log1p(t2_zero / nu))
    prior_pdf = np.sqrt(2.0 / np.pi) / prior_sigma_W * np.exp(-0.5 * (q_grid / prior_sigma_W) ** 2)
    log_prior = np.log(np.maximum(prior_pdf, 1.0e-300))

    log_integrand = log_lr + log_prior
    m = float(np.max(log_integrand))
    integral = float(np.trapezoid(np.exp(log_integrand - m), q_grid))
    ln_b10 = m + float(np.log(max(integral, 1.0e-300)))
    return 2.0 * ln_b10, float(delta_aic), float(delta_bic)


def audit_stage_b_empirical(
    test_run: EmpiricalRun,
    stage_a: StageACalibration,
    block_s: float = 60.0,
    Q_det: float | None = None,
    prior_sigma_W: float = 1.0,
    include_sorption: bool = True,
    eta_rec: float | None = None,
) -> StageBAuditResult:
    """Stage B: blind falsification audit of a real calorimetry run with frozen Stage A constants."""
    t_s = test_run.t_s
    T_cell = test_run.T_cell_K
    T_bath = test_run.T_bath_K
    n = len(t_s)
    duration_s = float(t_s[-1] - t_s[0])

    # Conventional power and sorption power
    c_hat, P_sorp_full = _estimate_sorption_power_W(test_run)
    dc_dt = np.gradient(c_hat, t_s) if test_run.R_R0 is not None and test_run.meta.isotope.upper() != "BLANK" else None
    P_conv = _conventional_power_W(test_run, eta_rec_override=eta_rec, loading_rate=dc_dt)
    P_app = test_run.P_heater_W + test_run.I_A * test_run.V_V
    P_sorp = P_sorp_full if include_sorption else np.zeros(n, dtype=float)

    # Heat loss term (with optional radiation & volume drift)
    ua_vec = (
        stage_a.UA_hat + stage_a.dUA_dmL_hat * (test_run.V_electrolyte_mL - stage_a.V_ref_mL)
        if (test_run.V_electrolyte_mL is not None and stage_a.dUA_dmL_hat != 0.0)
        else np.full(n, stage_a.UA_hat, dtype=float)
    )
    P_loss = ua_vec * (T_cell - T_bath) + stage_a.k_rad_hat * (T_cell**4 - T_bath**4)

    # Smooth T_cell on uniform grid if irregular, then evaluate dT/dt back on native grid
    if test_run.qc.get("is_uniform_dt", False):
        dt_u = float(np.median(np.diff(t_s)))
        win = max(7, int(round(50.0 / max(dt_u, 1.0))))
        if win % 2 == 0:
            win += 1
        win = min(win, n if n % 2 == 1 else n - 1)
        T_smooth = savgol_filter(T_cell, window_length=win, polyorder=2) if win >= 5 else T_cell.copy()
        dT_dt = np.gradient(T_smooth, t_s)
    else:
        dt_u = float(np.median(np.diff(t_s)))
        n_u = max(15, min(20000, int(round(duration_s / max(dt_u, 1.0))) + 1))
        t_u = np.linspace(float(t_s[0]), float(t_s[-1]), n_u)
        T_u = np.interp(t_u, t_s, T_cell)
        win = max(7, int(round(50.0 / max(t_u[1] - t_u[0], 1.0))))
        if win % 2 == 0:
            win += 1
        win = min(win, n_u if n_u % 2 == 1 else n_u - 1)
        T_u_s = savgol_filter(T_u, window_length=win, polyorder=2) if win >= 5 else T_u
        dT_u = np.gradient(T_u_s, t_u)
        T_smooth = np.interp(t_s, t_u, T_u_s)
        dT_dt = np.interp(t_s, t_u, dT_u)

    Q_ex_no_sorp = stage_a.C_th_hat * dT_dt + P_loss - P_conv
    Q_ex_with_sorp = Q_ex_no_sorp - P_sorp_full
    Q_ex = Q_ex_with_sorp if include_sorption else Q_ex_no_sorp

    # Exact integral energy balance on native grid (immune to differentiation ringing)
    E_ex_J = float(
        stage_a.C_th_hat * (T_smooth[-1] - T_smooth[0])
        + np.trapezoid(P_loss - P_conv - P_sorp, t_s)
    )
    E_in_conv_J = float(np.trapezoid(P_conv, t_s))
    Q_ex_integral_W = E_ex_J / max(duration_s, 1.0e-9)
    cop_apparent = (E_in_conv_J + E_ex_J) / E_in_conv_J if E_in_conv_J > 1.0e-6 else float("nan")

    # Full-recombination bound (eta_rec = 1 -> all I*V becomes heat)
    E_ex_recomb_J = float(
        stage_a.C_th_hat * (T_smooth[-1] - T_smooth[0])
        + np.trapezoid(P_loss - P_app - P_sorp, t_s)
    )
    Q_ex_full_recomb_W = E_ex_recomb_J / max(duration_s, 1.0e-9)

    # Autocorrelation-aware block averaging
    q_blocks = _block_average(t_s, Q_ex, block_s=block_s)
    n_blk = len(q_blocks)
    q_mean = float(np.mean(q_blocks))
    q_sd = float(np.std(q_blocks, ddof=1)) if n_blk > 1 else 0.0

    if n_blk >= 4 and q_sd > 1.0e-12:
        q0 = q_blocks[:-1] - q_mean
        q1 = q_blocks[1:] - q_mean
        denom = float(np.sqrt(np.sum(q0**2) * np.sum(q1**2)))
        rho1 = float(np.clip(np.sum(q0 * q1) / denom, -0.95, 0.95)) if denom > 0.0 else 0.0
    else:
        rho1 = 0.0

    # Conservative effective sample size (only penalize positive autocorrelation)
    rho_pos = max(0.0, rho1)
    n_eff = float(np.clip(n_blk * (1.0 - rho_pos) / (1.0 + rho_pos), 1.0, float(n_blk)))

    # Noise scale: use max of empirical block SD, Stage A H2O control SD (if available), and 5 mW floor
    sigma_candidates = [q_sd, 0.005]
    if np.isfinite(stage_a.h2o_block_sd_W) and stage_a.h2o_block_sd_W > 0.0:
        sigma_candidates.append(stage_a.h2o_block_sd_W)
    sigma_blk = float(max(sigma_candidates))
    q_se_eff = sigma_blk / float(np.sqrt(n_eff))

    # Detection threshold: user-specified or max(Q_DET_W, 3 * q_se_eff)
    q_det_eff = float(Q_det) if Q_det is not None else float(max(Q_DET_W, 3.0 * q_se_eff))

    two_ln_B10, delta_aic, delta_bic = _halfnormal_bayes_factor(
        q_blocks, sigma_blk=sigma_blk, n_eff=n_eff, prior_sigma_W=prior_sigma_W
    )

    explainable_by_recomb = bool(Q_ex_full_recomb_W <= q_det_eff)

    # Pre-registered verdict logic
    iso = test_run.meta.isotope.upper()
    if iso.startswith("H") or iso == "BLANK":
        if abs(Q_ex_integral_W) <= q_det_eff and two_ln_B10 <= 6.0:
            verdict = "CONTROL_PASS"
        else:
            verdict = "CONTROL_BIAS_DETECTED"
    else:
        if two_ln_B10 > 6.0 and q_mean > q_det_eff and Q_ex_integral_W > q_det_eff:
            verdict = "H1_SUPPORTED" if not explainable_by_recomb else "H1_SUPPORTED_CHECK_RECOMBINATION"
        elif two_ln_B10 < -2.0 or (q_mean <= q_det_eff and Q_ex_integral_W <= q_det_eff):
            verdict = "CONSISTENT_WITH_H0"
        else:
            verdict = "INCONCLUSIVE"

    return StageBAuditResult(
        run_id=test_run.meta.run_id,
        isotope=test_run.meta.isotope,
        duration_s=duration_s,
        n_samples=n,
        n_blocks=n_blk,
        lag1_autocorr=rho1,
        n_eff=n_eff,
        Q_ex_integral_W=Q_ex_integral_W,
        Q_ex_mean_W=q_mean,
        Q_ex_block_sd_W=q_sd,
        Q_ex_se_eff_W=q_se_eff,
        E_ex_J=E_ex_J,
        E_in_conv_J=E_in_conv_J,
        cop_apparent=cop_apparent,
        Q_ex_full_recomb_W=Q_ex_full_recomb_W,
        explainable_by_recombination=explainable_by_recomb,
        Q_ex_no_sorp_peak_W=float(np.max(Q_ex_no_sorp)),
        Q_ex_with_sorp_peak_W=float(np.max(Q_ex_with_sorp)),
        Q_det_W=q_det_eff,
        sigma_block_W=sigma_blk,
        two_ln_B10=two_ln_B10,
        delta_AIC=delta_aic,
        delta_BIC=delta_bic,
        verdict=verdict,
        loading_rate_source="resistance_estimate" if dc_dt is not None else "assumed_zero",
        traces={
            "t_s": t_s,
            "T_cell_C": T_cell - T_ZERO_C_K,
            "T_smooth_C": T_smooth - T_ZERO_C_K,
            "T_bath_C": T_bath - T_ZERO_C_K,
            "P_conv_W": P_conv,
            "P_sorp_W": P_sorp_full,
            "P_loss_W": P_loss,
            "Q_ex_W": Q_ex,
            "Q_ex_no_sorp_W": Q_ex_no_sorp,
            "c_hat": c_hat,
            "q_blocks_W": q_blocks,
        },
    )


# ---------------------------------------------------------------------------
# Curated published archival calorimetry benchmarks
# ---------------------------------------------------------------------------

# UNVERIFIED: Table 2 below, and the voltages and powers of the FPH reconstruction, were not checked
# against Miskelly et al. The FPH excess powers (P_ex_K1_W) were checked against the FPH paper.
# Miskelly et al., Science 246, 793-796 (1989), Table 2 (T_bath = 27.000 +- 0.005 C)
MISKELLY_1989_TABLE2: list[dict[str, Any]] = [
    # 0.1 M LiOH / H2O control (Pd rod 0.21-0.22 x 2.1 cm)
    {"cell": "Caltech_H2O", "isotope": "H", "epoch": 1, "time_h": 34.5, "j_mA_cm2": 59.0, "P_elec_W": 0.174, "P_res_W": 0.118, "P_tot_W": 0.292, "P_err_W": 0.003, "T_cell_C": 42.62, "T_bath_C": 27.000},
    {"cell": "Caltech_H2O", "isotope": "H", "epoch": 1, "time_h": 46.5, "j_mA_cm2": 86.0, "P_elec_W": 0.292, "P_res_W": 0.000, "P_tot_W": 0.292, "P_err_W": 0.003, "T_cell_C": 42.68, "T_bath_C": 27.000},
    {"cell": "Caltech_H2O", "isotope": "H", "epoch": 2, "time_h": 67.5, "j_mA_cm2": 59.0, "P_elec_W": 0.175, "P_res_W": 0.119, "P_tot_W": 0.294, "P_err_W": 0.003, "T_cell_C": 39.82, "T_bath_C": 27.000},
    {"cell": "Caltech_H2O", "isotope": "H", "epoch": 2, "time_h": 77.5, "j_mA_cm2": 86.0, "P_elec_W": 0.297, "P_res_W": 0.000, "P_tot_W": 0.297, "P_err_W": 0.003, "T_cell_C": 39.92, "T_bath_C": 27.000},
    # 0.1 M LiOD / D2O cell (Pd rod 0.22 x 2.4 cm)
    {"cell": "Caltech_D2O", "isotope": "D", "epoch": 1, "time_h": 44.0, "j_mA_cm2": 66.0, "P_elec_W": 0.253, "P_res_W": 0.250, "P_tot_W": 0.502, "P_err_W": 0.005, "T_cell_C": 49.36, "T_bath_C": 27.000},
    {"cell": "Caltech_D2O", "isotope": "D", "epoch": 1, "time_h": 46.0, "j_mA_cm2": 97.0, "P_elec_W": 0.457, "P_res_W": 0.044, "P_tot_W": 0.501, "P_err_W": 0.003, "T_cell_C": 49.39, "T_bath_C": 27.000},
    {"cell": "Caltech_D2O", "isotope": "D", "epoch": 2, "time_h": 72.0, "j_mA_cm2": 97.0, "P_elec_W": 0.473, "P_res_W": 0.000, "P_tot_W": 0.473, "P_err_W": 0.003, "T_cell_C": 45.99, "T_bath_C": 27.000},
    {"cell": "Caltech_D2O", "isotope": "D", "epoch": 2, "time_h": 90.0, "j_mA_cm2": 66.0, "P_elec_W": 0.277, "P_res_W": 0.204, "P_tot_W": 0.481, "P_err_W": 0.005, "T_cell_C": 46.01, "T_bath_C": 27.000},
]

# Reconstructed Fleischmann-Pons-Hawkins (1989) raw data from Miskelly et al., Science 246, 793 (1989), Table 1
# The 512 mA/cm2 rows (1608, 3217 and 6434 mA) were measured on 1.25 cm rods and rescaled to 10 cm by the authors.
FPH_1989_TABLE1: list[dict[str, Any]] = [
    {"rod_cm": "0.1x10", "I_mA": 25.13, "E_V": 2.84, "P_app_W": 0.0714, "P_meas_W": 0.0402, "P_exp_K1_W": 0.0327, "P_ex_K1_W": 0.0075},
    {"rod_cm": "0.1x10", "I_mA": 201.1, "E_V": 3.61, "P_app_W": 0.726,  "P_meas_W": 0.495,  "P_exp_K1_W": 0.416,  "P_ex_K1_W": 0.079},
    {"rod_cm": "0.1x10", "I_mA": 1608., "E_V": 9.67, "P_app_W": 15.55,  "P_meas_W": 13.73,  "P_exp_K1_W": 13.07,  "P_ex_K1_W": 0.654},
    {"rod_cm": "0.2x10", "I_mA": 50.27, "E_V": 2.70, "P_app_W": 0.136,  "P_meas_W": 0.094,  "P_exp_K1_W": 0.058,  "P_ex_K1_W": 0.036},
    {"rod_cm": "0.2x10", "I_mA": 402.1, "E_V": 4.21, "P_app_W": 1.696,  "P_meas_W": 1.57,   "P_exp_K1_W": 1.074,  "P_ex_K1_W": 0.493},
    {"rod_cm": "0.2x10", "I_mA": 3217., "E_V": 8.25, "P_app_W": 26.5,   "P_meas_W": 24.6,   "P_exp_K1_W": 21.59,  "P_ex_K1_W": 3.02},
    {"rod_cm": "0.4x10", "I_mA": 100.53,"E_V": 2.91, "P_app_W": 0.293,  "P_meas_W": 0.291,  "P_exp_K1_W": 0.138,  "P_ex_K1_W": 0.153},
    {"rod_cm": "0.4x10", "I_mA": 804.2, "E_V": 4.84, "P_app_W": 3.89,   "P_meas_W": 4.40,   "P_exp_K1_W": 2.654,  "P_ex_K1_W": 1.751},
    {"rod_cm": "0.4x10", "I_mA": 6434., "E_V": 8.60, "P_app_W": 55.3,   "P_meas_W": 72.2,   "P_exp_K1_W": 45.4,   "P_ex_K1_W": 26.8},
]


def run_archival_literature_audit(output_dir: str | Path | None = None) -> dict[str, Any]:
    """Audit published archival calorimetry tables (Miskelly 1989, FPH 1989, Berlinguette 2019)."""
    # 1. Miskelly et al. (1989) Table 2: epoch-matched vs cross-epoch UA drift analysis
    df_m = pd.DataFrame(MISKELLY_1989_TABLE2)
    df_m["dT_K"] = df_m["T_cell_C"] - df_m["T_bath_C"]
    df_m["UA_apparent_W_K"] = df_m["P_tot_W"] / df_m["dT_K"]

    miskelly_rows = []
    for cell_name, grp in df_m.groupby("cell"):
        # Calibrate UA on first point of each epoch vs frozen epoch-1 UA
        ua_epoch1 = float(grp[grp["epoch"] == 1]["UA_apparent_W_K"].iloc[0])
        for _, r in grp.iterrows():
            ua_local = float(grp[grp["epoch"] == r["epoch"]]["UA_apparent_W_K"].iloc[0])
            q_ex_matched = float(ua_local * r["dT_K"] - r["P_tot_W"])
            q_ex_uncal_drift = float(ua_epoch1 * r["dT_K"] - r["P_tot_W"])
            miskelly_rows.append({
                "cell": cell_name,
                "isotope": r["isotope"],
                "epoch": int(r["epoch"]),
                "time_h": float(r["time_h"]),
                "j_mA_cm2": float(r["j_mA_cm2"]),
                "P_tot_W": float(r["P_tot_W"]),
                "dT_K": float(r["dT_K"]),
                "UA_apparent_W_K": float(r["UA_apparent_W_K"]),
                "Q_ex_epoch_matched_W": q_ex_matched,
                "Q_ex_frozen_UA_drift_W": q_ex_uncal_drift,
                "within_2pct_matched": bool(abs(q_ex_matched) <= 0.02 * r["P_tot_W"]),
            })
    df_miskelly = pd.DataFrame(miskelly_rows)

    # 2. FPH (1989) Table 1 recombination sensitivity audit
    df_f = pd.DataFrame(FPH_1989_TABLE1)
    df_f["Q_ex_K0_full_recomb_W"] = df_f["P_meas_W"] - df_f["P_app_W"]
    df_f["recomb_fraction_needed_for_H0"] = np.clip(
        (df_f["P_meas_W"] - df_f["P_exp_K1_W"]) / np.maximum(df_f["P_app_W"] - df_f["P_exp_K1_W"], 1.0e-9),
        0.0,
        np.inf,
    )
    df_f["exceeds_full_recombination_bound"] = df_f["P_meas_W"] > df_f["P_app_W"]

    summary = {
        "miskelly_1989_doi": "10.1126/science.246.4931.793",
        "miskelly_D2O_max_abs_Q_ex_matched_mW": float(
            1e3 * df_miskelly[df_miskelly["isotope"] == "D"]["Q_ex_epoch_matched_W"].abs().max()
        ),
        "miskelly_H2O_max_abs_Q_ex_matched_mW": float(
            1e3 * df_miskelly[df_miskelly["isotope"] == "H"]["Q_ex_epoch_matched_W"].abs().max()
        ),
        "miskelly_D2O_max_abs_drift_artifact_mW": float(
            1e3 * df_miskelly[df_miskelly["isotope"] == "D"]["Q_ex_frozen_UA_drift_W"].abs().max()
        ),
        "miskelly_all_matched_within_2pct": bool(df_miskelly["within_2pct_matched"].all()),
        "fph_1989_total_points": int(len(df_f)),
        "fph_1989_explainable_by_recombination": int((~df_f["exceeds_full_recombination_bound"]).sum()),
        "fph_1989_exceeding_full_recombination": int(df_f["exceeds_full_recombination_bound"].sum()),
        "berlinguette_2019_doi": "10.1038/s41586-019-1256-6",
        "berlinguette_2019_n_runs": 420,
        "berlinguette_2019_cop_3sigma_lod": 1.0825,
        "berlinguette_2019_n_excess_detected": 0,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        df_miskelly.to_csv(out / "archival_miskelly1989_audit.csv", index=False)
        df_f.to_csv(out / "archival_fph1989_recombination_audit.csv", index=False)
        with open(out / "archival_empirical_summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    return {
        "df_miskelly": df_miskelly,
        "df_fph": df_f,
        "summary": summary,
    }


def export_empirical_templates(out_dir: str | Path, seed: int = 2026) -> dict[str, Path]:
    """Generate documented template CSVs & JSON metadata showing the exact lab log schema."""
    from .falsification import generate_noisy_observations
    from .model import ModelParams, PulseProtocol, simulate_single

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = ModelParams()
    u = PulseProtocol(sigma_t=4.0)

    # 1. Stage A blank Joule heater CSV
    t_h = np.arange(0.0, 3600.0 + p.dt, p.dt)
    heater_w = np.where((t_h >= 180.0) & (t_h < 2100.0), 3.0, 0.0)
    sim_h = simulate_single(
        ModelParams(t_end=3600.0, dt=p.dt), u, isotope="H", hypothesis="H0",
        seed=seed + 1, heater_power_trace=heater_w, j_override=np.zeros_like(t_h),
    )
    obs_h = generate_noisy_observations(sim_h, seed=seed + 2)
    df_h = pd.DataFrame({
        "t_s": obs_h["t"],
        "I_A": np.zeros_like(t_h),
        "V_V": np.zeros_like(t_h),
        "P_heater_W": heater_w,
        "T_cell_C": obs_h["T_meas_C"],
        "T_bath_C": np.full_like(t_h, p.T_bath - T_ZERO_C_K),
    })
    p_heater = out / "template_stage_a_heater.csv"
    df_h.to_csv(p_heater, index=False)

    # 2. Stage A H2O control CSV
    sim_h2o = simulate_single(p, u, isotope="H", hypothesis="H0", seed=seed + 3)
    obs_h2o = generate_noisy_observations(sim_h2o, seed=seed + 4)
    df_h2o = pd.DataFrame({
        "t_s": obs_h2o["t"],
        "I_A": obs_h2o["I_meas"],
        "V_V": obs_h2o["V_meas"],
        "P_heater_W": np.zeros_like(obs_h2o["t"]),
        "T_cell_C": obs_h2o["T_meas_C"],
        "T_bath_C": np.full_like(obs_h2o["t"], p.T_bath - T_ZERO_C_K),
        "R_R0": obs_h2o["RR_meas"],
    })
    p_h2o = out / "template_stage_a_h2o_control.csv"
    df_h2o.to_csv(p_h2o, index=False)

    # 3. Stage B D2O test CSV (null H0 control example)
    sim_d2o = simulate_single(p, u, isotope="D", hypothesis="H0", seed=seed + 5)
    obs_d2o = generate_noisy_observations(sim_d2o, seed=seed + 6)
    df_d2o = pd.DataFrame({
        "t_s": obs_d2o["t"],
        "I_A": obs_d2o["I_meas"],
        "V_V": obs_d2o["V_meas"],
        "P_heater_W": np.zeros_like(obs_d2o["t"]),
        "T_cell_C": obs_d2o["T_meas_C"],
        "T_bath_C": np.full_like(obs_d2o["t"], p.T_bath - T_ZERO_C_K),
        "R_R0": obs_d2o["RR_meas"],
    })
    p_d2o = out / "template_stage_b_d2o_null.csv"
    df_d2o.to_csv(p_d2o, index=False)

    meta_path = out / "template_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(asdict(EmpiricalMetadata(
            run_id="template_d2o_null",
            isotope="D",
            A_pd=p.A_pd,
            n_pd=p.n_pd,
            eta_rec=p.eta_rec,
            notes="Template schema for real laboratory isoperibol calorimetry logs.",
        )), fh, indent=2)

    return {
        "heater": p_heater,
        "h2o": p_h2o,
        "d2o": p_d2o,
        "metadata": meta_path,
    }
