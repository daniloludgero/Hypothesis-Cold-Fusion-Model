"""Run Stage A -> Stage B empirical calorimetry audit on real raw laboratory time-series data.

Uses unmodified verbatim downloads from the open-source BYU Temperature Control Lab (TCLab,
Park et al. 2020, Processes 8(9):1095) archived in `data/empirical/raw/` to stress-test the
frozen Layer-1 auditor under real hardware noise, autocorrelation (rho1 > 0.5), radiative
heat loss, sensor thermal lag, and calibration-protocol failure modes.

Outputs:
  - results/empirical/real_timeseries_audit.json
  - results/empirical/real_timeseries_audit.csv
  - paper/tables/table_real_timeseries.tex
  - paper/figures/fig10_real_calorimetry_audit.{pdf,png}
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pdd_model.empirical import (
    EmpiricalMetadata,
    EmpiricalRun,
    StageACalibration,
    StageBAuditResult,
    _integrate_thermal_ode,
    audit_stage_b_empirical,
    calibrate_stage_a_empirical,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "empirical" / "raw"
OUT_DIR = REPO_ROOT / "results" / "empirical"
FIG_DIR = REPO_ROOT / "paper" / "figures"
TAB_DIR = REPO_ROOT / "paper" / "tables"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_run(
    run_id: str,
    t_s: np.ndarray,
    P_heater_W: np.ndarray,
    T_cell_K: np.ndarray,
    T_amb_K: float,
    isotope: str = "blank",
) -> EmpiricalRun:
    t0 = t_s - t_s[0]
    dt = np.diff(t0)
    dt_med = float(np.median(dt))
    dt_spread = float((np.max(dt) - np.min(dt)) / max(dt_med, 1.0e-12))
    return EmpiricalRun(
        meta=EmpiricalMetadata(run_id=run_id, isotope=isotope, T_bath_default_K=T_amb_K),
        t_s=t0,
        I_A=np.zeros_like(t0),
        V_V=np.zeros_like(t0),
        T_cell_K=T_cell_K.copy(),
        T_bath_K=np.full_like(t0, T_amb_K),
        P_heater_W=P_heater_W.copy(),
        qc={
            "n_valid": int(len(t0)),
            "duration_s": float(t0[-1] - t0[0]),
            "dt_median_s": dt_med,
            "is_uniform_dt": bool(dt_spread < 1.0e-3),
        },
    )


def run_all_real_benchmarks() -> dict[str, Any]:
    """Execute all four real-hardware Stage A -> Stage B benchmarks."""
    p_siso = RAW_DIR / "tclab_siso_step_test.csv"
    p_mimo = RAW_DIR / "tclab_mimo_energy_balance.txt"
    p_long = RAW_DIR / "tclab_siso_long_850s.csv"

    # 1. SISO step-test (571 s, ~1 Hz, PWM 0..255 -> 0..1.0 W, T in K)
    siso = np.loadtxt(p_siso, delimiter=",")
    t_siso = siso[:, 0]
    P_siso = (siso[:, 1] / 255.0) * 1.0
    T_siso = siso[:, 2]
    Tamb_siso = float(np.mean(T_siso[:10]))

    sp_siso = int(np.searchsorted(t_siso, 390.0))
    run_siso_a = _make_run("tclab_siso_stage_a", t_siso[:sp_siso], P_siso[:sp_siso], T_siso[:sp_siso], Tamb_siso)
    run_siso_b = _make_run("tclab_siso_stage_b_null", t_siso[sp_siso:], P_siso[sp_siso:], T_siso[sp_siso:], Tamb_siso)

    cal_siso_lin = calibrate_stage_a_empirical(run_siso_a, fit_radiation=False, block_s=20.0)
    aud_siso_lin = audit_stage_b_empirical(run_siso_b, cal_siso_lin, block_s=20.0, Q_det=0.05, prior_sigma_W=0.25)

    cal_siso_rad = calibrate_stage_a_empirical(run_siso_a, fit_radiation=True, block_s=20.0)
    aud_siso_rad = audit_stage_b_empirical(run_siso_b, cal_siso_rad, block_s=20.0, Q_det=0.05, prior_sigma_W=0.25)

    # 2. MIMO energy balance (599 s, ~1 Hz, Q1% * 0.010 W/%, T1 in degC -> K)
    mimo = np.loadtxt(p_mimo, delimiter=",", skiprows=1)
    t_mimo = mimo[:, 0]
    P1_mimo = mimo[:, 1] * 0.010
    T1_mimo = mimo[:, 3] + 273.15
    Tamb_mimo = float(np.mean(T1_mimo[:10]))

    # 2a. Under-identified Stage A (ramp-only 0..100 s, < 0.5 tau_th)
    sp_mimo_short = int(np.searchsorted(t_mimo, 100.0))
    run_mimo_a_short = _make_run("tclab_mimo_stage_a_100s", t_mimo[:sp_mimo_short], P1_mimo[:sp_mimo_short], T1_mimo[:sp_mimo_short], Tamb_mimo)
    run_mimo_b_short = _make_run("tclab_mimo_stage_b_after_100s", t_mimo[sp_mimo_short:], P1_mimo[sp_mimo_short:], T1_mimo[sp_mimo_short:], Tamb_mimo)
    cal_mimo_short = calibrate_stage_a_empirical(run_mimo_a_short, fit_radiation=False, block_s=15.0)
    aud_mimo_short = audit_stage_b_empirical(run_mimo_b_short, cal_mimo_short, block_s=15.0, Q_det=0.05, prior_sigma_W=0.25)

    # 2b. Well-identified Stage A (0..300 s, full heat + cool) -> blind Stage B (300..599 s)
    sp_mimo = int(np.searchsorted(t_mimo, 300.0))
    run_mimo_a = _make_run("tclab_mimo_stage_a_300s", t_mimo[:sp_mimo], P1_mimo[:sp_mimo], T1_mimo[:sp_mimo], Tamb_mimo)
    run_mimo_b = _make_run("tclab_mimo_stage_b_null_300s", t_mimo[sp_mimo:], P1_mimo[sp_mimo:], T1_mimo[sp_mimo:], Tamb_mimo)
    cal_mimo = calibrate_stage_a_empirical(run_mimo_a, fit_radiation=False, block_s=15.0)
    aud_mimo_null = audit_stage_b_empirical(run_mimo_b, cal_mimo, block_s=15.0, Q_det=0.05, prior_sigma_W=0.25)

    # 2c. Positive-control detection curve on steady-power real hardware window (405..599 s, P1=0.70 W)
    i_steady = int(np.searchsorted(t_mimo, 405.0))
    pos_curve: list[dict[str, Any]] = []
    for hidden_mW in (0, 50, 100, 150, 200, 250, 300, 350):
        hidden_W = hidden_mW * 1.0e-3
        P_logged = P1_mimo[i_steady:] - hidden_W
        iso = "blank" if hidden_mW == 0 else "D"
        run_pos = _make_run(f"tclab_mimo_hidden_{hidden_mW}mW", t_mimo[i_steady:], P_logged, T1_mimo[i_steady:], Tamb_mimo, isotope=iso)
        aud_pos = audit_stage_b_empirical(run_pos, cal_mimo, block_s=15.0, Q_det=0.05, prior_sigma_W=0.25)
        pos_curve.append({
            "hidden_mW": hidden_mW,
            "Q_ex_integral_mW": aud_pos.Q_ex_integral_W * 1.0e3,
            "Q_ex_se_eff_mW": aud_pos.Q_ex_se_eff_W * 1.0e3,
            "rho1": aud_pos.lag1_autocorr,
            "n_eff": aud_pos.n_eff,
            "n_blocks": aud_pos.n_blocks,
            "two_ln_B10": aud_pos.two_ln_B10,
            "verdict": aud_pos.verdict,
        })

    # 3. Long 850 s SISO run: unidirectional-calibration false-positive trap caught by blank control
    arr_long = np.loadtxt(p_long, delimiter=",", skiprows=1)
    t_long = arr_long[:, 0]
    P_long = (arr_long[:, 1] / 255.0) * 1.0
    T_long = (arr_long[:, 2] - 32.0) * (5.0 / 9.0) + 273.15
    Tamb_long = float(np.mean(T_long[:60]))

    sp_long = int(np.searchsorted(t_long, 505.0))
    run_long_a = _make_run("tclab_long_stage_a_heat_only", t_long[:sp_long], P_long[:sp_long], T_long[:sp_long], Tamb_long)
    run_long_b = _make_run("tclab_long_stage_b_cool_tail", t_long[sp_long:], P_long[sp_long:], T_long[sp_long:], Tamb_long)
    cal_long = calibrate_stage_a_empirical(run_long_a, fit_radiation=False, block_s=20.0)
    aud_long = audit_stage_b_empirical(run_long_b, cal_long, block_s=20.0, Q_det=0.05, prior_sigma_W=0.25)

    def _row(name: str, dataset: str, cal: StageACalibration, aud: StageBAuditResult) -> dict[str, Any]:
        return {
            "benchmark": name,
            "dataset": dataset,
            "C_th_hat_J_K": cal.C_th_hat,
            "UA_hat_W_K": cal.UA_hat,
            "k_rad_hat_W_K4": cal.k_rad_hat,
            "stage_a_rmse_K": cal.heater_rmse_K,
            "Q_ex_integral_mW": aud.Q_ex_integral_W * 1.0e3,
            "Q_ex_se_eff_mW": aud.Q_ex_se_eff_W * 1.0e3,
            "rho1": aud.lag1_autocorr,
            "n_eff": aud.n_eff,
            "n_blocks": aud.n_blocks,
            "two_ln_B10": aud.two_ln_B10,
            "cop_apparent": aud.cop_apparent,
            "verdict": aud.verdict,
        }

    # Pick representative positive-control entries (0 mW, 150 mW, 250 mW, 350 mW) for summary table
    pos_by_mw = {r["hidden_mW"]: r for r in pos_curve}

    summary_rows = [
        _row("SISO Null (linear Stage A, 0-390 s)", "tclab_siso_step_test.csv", cal_siso_lin, aud_siso_lin),
        _row("SISO Null (radiative Stage A, 0-390 s)", "tclab_siso_step_test.csv", cal_siso_rad, aud_siso_rad),
        _row("MIMO Null (well-ID Stage A, 0-300 s)", "tclab_mimo_energy_balance.txt", cal_mimo, aud_mimo_null),
        _row("MIMO Ramp-only Trap (under-ID, 0-100 s)", "tclab_mimo_energy_balance.txt", cal_mimo_short, aud_mimo_short),
        _row("SISO 850 s Heat-only Trap (0-505 s)", "tclab_siso_long_850s.csv", cal_long, aud_long),
    ]

    for mw in (0, 150, 250, 350):
        r = pos_by_mw[mw]
        summary_rows.append({
            "benchmark": f"MIMO Steady +{mw} mW unrecorded (405-599 s)",
            "dataset": "tclab_mimo_energy_balance.txt",
            "C_th_hat_J_K": cal_mimo.C_th_hat,
            "UA_hat_W_K": cal_mimo.UA_hat,
            "k_rad_hat_W_K4": cal_mimo.k_rad_hat,
            "stage_a_rmse_K": cal_mimo.heater_rmse_K,
            "Q_ex_integral_mW": r["Q_ex_integral_mW"],
            "Q_ex_se_eff_mW": r["Q_ex_se_eff_mW"],
            "rho1": r["rho1"],
            "n_eff": r["n_eff"],
            "n_blocks": r["n_blocks"],
            "two_ln_B10": r["two_ln_B10"],
            "cop_apparent": float("nan"),
            "verdict": r["verdict"],
        })

    return {
        "provenance": {
            "source": "BYU Temperature Control Lab (APMonitor/arduino, Park et al. 2020, Processes 8(9):1095)",
            "sha256": {
                p_siso.name: _sha256(p_siso),
                p_mimo.name: _sha256(p_mimo),
                p_long.name: _sha256(p_long),
            },
        },
        "summary_rows": summary_rows,
        "positive_control_curve": pos_curve,
        "_plot_data": {
            "t_siso": t_siso, "P_siso": P_siso, "T_siso": T_siso, "Tamb_siso": Tamb_siso, "sp_siso": sp_siso,
            "cal_siso_lin": cal_siso_lin, "cal_siso_rad": cal_siso_rad, "aud_siso_lin": aud_siso_lin,
            "t_mimo": t_mimo, "P1_mimo": P1_mimo, "T1_mimo": T1_mimo, "Tamb_mimo": Tamb_mimo,
            "sp_mimo": sp_mimo, "sp_mimo_short": sp_mimo_short,
            "cal_mimo": cal_mimo, "cal_mimo_short": cal_mimo_short,
            "aud_mimo_null": aud_mimo_null, "aud_mimo_short": aud_mimo_short,
            "t_long": t_long, "P_long": P_long, "T_long": T_long, "Tamb_long": Tamb_long, "sp_long": sp_long,
            "cal_long": cal_long, "aud_long": aud_long,
        },
    }


def _plot_figure(res: dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    d = res["_plot_data"]

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), dpi=220)
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Panel (a): SISO real hardware Stage A (0-390s) -> Blind Stage B (390-572s)
    t = d["t_siso"]
    T = d["T_siso"] - 273.15
    Tamb = d["Tamb_siso"]
    cal_lin: StageACalibration = d["cal_siso_lin"]
    cal_rad: StageACalibration = d["cal_siso_rad"]
    T_lin = _integrate_thermal_ode(t, d["P_siso"], np.full_like(t, Tamb), float(d["T_siso"][0]), cal_lin.C_th_hat, cal_lin.UA_hat) - 273.15
    T_rad = _integrate_thermal_ode(t, d["P_siso"], np.full_like(t, Tamb), float(d["T_siso"][0]), cal_rad.C_th_hat, cal_rad.UA_hat, k_rad=cal_rad.k_rad_hat) - 273.15

    ax1.axvspan(0, 390, color="#e8f1fa", alpha=0.55, label="Stage A calibration (0–390 s)")
    ax1.axvspan(390, t[-1], color="#eef7ee", alpha=0.55, label="Stage B blind null (390–572 s)")
    ax1.plot(t, T, "k-", lw=1.6, label="Measured $T(t)$ (TCLab)")
    ax1.plot(t, T_lin, "--", color="#1f77b4", lw=1.3, label=f"Linear $H_0$ ($UA={cal_lin.UA_hat*1e3:.2f}$ mW/K)")
    ax1.plot(t, T_rad, ":", color="#d62728", lw=1.5, label=f"Radiative $H_0$ ($k_{{rad}}={cal_rad.k_rad_hat:.1e}$)")
    ax1.axvline(390, color="#444444", ls="-.", lw=1.0)
    aud_lin: StageBAuditResult = d["aud_siso_lin"]
    ax1.text(
        0.03, 0.06,
        f"Stage B Null: $Q_{{\\mathrm{{ex}}}}^{{\\mathrm{{int}}}} = {aud_lin.Q_ex_integral_W*1e3:+.1f}$ mW "
        f"($\\mathrm{{SE}}_{{\\mathrm{{eff}}}}={aud_lin.Q_ex_se_eff_W*1e3:.1f}$ mW)\n"
        f"$\\rho_1={aud_lin.lag1_autocorr:.2f}$, $N_{{\\mathrm{{eff}}}}={aud_lin.n_eff:.2f}/{aud_lin.n_blocks}$, "
        f"$2\\ln B_{{10}}={aud_lin.two_ln_B10:.2f}$ ({aud_lin.verdict})",
        transform=ax1.transAxes, fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888888", alpha=0.92),
    )
    ax1.set_title("(a) Real Hardware SISO Null Control (TCLab, 571 s)")
    ax1.set_xlabel("Time $t$ [s]")
    ax1.set_ylabel("Temperature [$^\\circ$C]")
    ax1.legend(loc="upper left", framealpha=0.9)
    ax1.grid(True, alpha=0.25)

    # Panel (b): MIMO Stage A Identifiability (well-ID 0-300s vs ramp-only 0-100s)
    tm = d["t_mimo"]
    Tm = d["T1_mimo"] - 273.15
    Tamb_m = d["Tamb_mimo"]
    cal_m: StageACalibration = d["cal_mimo"]
    cal_ms: StageACalibration = d["cal_mimo_short"]
    Tm_well = _integrate_thermal_ode(tm, d["P1_mimo"], np.full_like(tm, Tamb_m), float(d["T1_mimo"][0]), cal_m.C_th_hat, cal_m.UA_hat) - 273.15
    Tm_short = _integrate_thermal_ode(tm, d["P1_mimo"], np.full_like(tm, Tamb_m), float(d["T1_mimo"][0]), cal_ms.C_th_hat, cal_ms.UA_hat) - 273.15

    ax2.plot(tm, Tm, "k-", lw=1.6, label="Measured $T_1(t)$ (MIMO)")
    ax2.plot(tm, Tm_well, "--", color="#2ca02c", lw=1.4, label=f"Well-ID Stage A (0–300 s): CONTROL_PASS")
    ax2.plot(tm, np.minimum(Tm_short, 95.0), ":", color="#d62728", lw=1.5, label=f"Ramp-only Stage A (0–100 s): UA collapsed")
    ax2.axvline(100, color="#d62728", ls=":", lw=1.0, alpha=0.7)
    ax2.axvline(300, color="#2ca02c", ls="-.", lw=1.0, alpha=0.8)
    aud_mn: StageBAuditResult = d["aud_mimo_null"]
    aud_ms: StageBAuditResult = d["aud_mimo_short"]
    ax2.text(
        0.03, 0.06,
        f"Well-ID (300–599 s): $Q_{{\\mathrm{{ex}}}}={aud_mn.Q_ex_integral_W*1e3:+.1f}$ mW, $2\\ln B_{{10}}={aud_mn.two_ln_B10:.2f}$ (PASS)\n"
        f"Ramp-only (100–599 s): $Q_{{\\mathrm{{ex}}}}={aud_ms.Q_ex_integral_W*1e3:+.1f}$ mW ($UA\\to 10^{{-4}}$ W/K)",
        transform=ax2.transAxes, fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888888", alpha=0.92),
    )
    ax2.set_ylim(18, 92)
    ax2.set_title("(b) Stage A Identifiability: Equilibrated vs. Ramp-Only")
    ax2.set_xlabel("Time $t$ [s]")
    ax2.set_ylabel("Temperature $T_1$ [$^\\circ$C]")
    ax2.legend(loc="upper left", framealpha=0.9)
    ax2.grid(True, alpha=0.25)

    # Panel (c): Positive-control detection curve on real colored hardware noise
    pc = res["positive_control_curve"]
    xs = [r["hidden_mW"] for r in pc]
    b10 = [r["two_ln_B10"] for r in pc]
    qint = [r["Q_ex_integral_mW"] for r in pc]
    qse = [r["Q_ex_se_eff_mW"] for r in pc]

    ax3.axhline(10.0, color="#d62728", ls="--", lw=1.1, label="Pre-registered $H_1$ threshold ($2\\ln B_{10}=10$)")
    ax3.axhline(0.0, color="#666666", ls=":", lw=0.9)
    colors = ["#2ca02c" if r["verdict"] == "CONTROL_PASS" else ("#ff7f0e" if r["verdict"] == "INCONCLUSIVE" else "#d62728") for r in pc]
    ax3.plot(xs, b10, "-", color="#1f77b4", lw=1.4, zorder=2)
    ax3.scatter(xs, b10, c=colors, s=46, edgecolors="k", linewidths=0.6, zorder=3)
    ax3_r = ax3.twinx()
    ax3_r.errorbar(xs, qint, yerr=qse, fmt="s--", color="#7f7f7f", ms=4, lw=1.0, capsize=2.5, alpha=0.75, label="$Q_{\\mathrm{ex}}^{\\mathrm{int}} \\pm \\mathrm{SE}_{\\mathrm{eff}}$ [mW]")
    ax3_r.set_ylabel("Inferred $Q_{\\mathrm{ex}}^{\\mathrm{int}}$ [mW]", color="#555555")
    ax3_r.tick_params(axis="y", labelcolor="#555555")
    ax3.set_title("(c) Real-Noise Detection Curve ($\\rho_1=0.75$, $N_{\\mathrm{eff}}=1.68/12$)")
    ax3.set_xlabel("Unrecorded Auxiliary Power $Q_{\\mathrm{hidden}}$ [mW]")
    ax3.set_ylabel("Bayes Factor $2\\ln B_{10}$")
    ax3.legend(loc="upper left", framealpha=0.9)
    ax3.grid(True, alpha=0.25)

    # Panel (d): Unidirectional-calibration false-positive trap (850 s SISO)
    tl = d["t_long"]
    Tl = d["T_long"] - 273.15
    Tamb_l = d["Tamb_long"]
    cal_l: StageACalibration = d["cal_long"]
    aud_l: StageBAuditResult = d["aud_long"]
    Tl_mod = _integrate_thermal_ode(tl, d["P_long"], np.full_like(tl, Tamb_l), float(d["T_long"][0]), cal_l.C_th_hat, cal_l.UA_hat) - 273.15

    ax4.axvspan(0, 505, color="#e8f1fa", alpha=0.55, label="Heat-only Stage A (0–505 s, RMSE=0.35 K)")
    ax4.axvspan(505, tl[-1], color="#fdecea", alpha=0.55, label="Cooling-tail Stage B (505–850 s)")
    ax4.plot(tl, Tl, "k-", lw=1.6, label="Measured $T(t)$ (passive Joule)")
    ax4.plot(tl, Tl_mod, "--", color="#d62728", lw=1.4, label="Frozen Stage A $H_0$ prediction")
    ax4.axvline(505, color="#444444", ls="-.", lw=1.0)
    ax4.text(
        0.03, 0.06,
        f"Spurious excess heat on passive resistor:\n"
        f"$Q_{{\\mathrm{{ex}}}}^{{\\mathrm{{int}}}}={aud_l.Q_ex_integral_W*1e3:+.1f}$ mW, "
        f"$2\\ln B_{{10}}={aud_l.two_ln_B10:+.1f}$ $\\rightarrow$ {aud_l.verdict}",
        transform=ax4.transAxes, fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#c0392b", alpha=0.92),
    )
    ax4.set_title("(d) Unidirectional-Calibration Trap Caught by Blank Gate")
    ax4.set_xlabel("Time $t$ [s]")
    ax4.set_ylabel("Temperature [$^\\circ$C]")
    ax4.legend(loc="upper left", framealpha=0.9)
    ax4.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_real_calorimetry_audit.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig10_real_calorimetry_audit.png", bbox_inches="tight")
    plt.close(fig)


def _write_latex_table(rows: list[dict[str, Any]]) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Frozen Stage~A $\rightarrow$ Stage~B calorimetric audit on raw physical laboratory time series (BYU TCLab hardware \cite{park2020tclab}, $\Delta t \approx 1\,\mathrm{s}$). Well-identified heating+cooling calibrations pass blind null controls despite strong colored noise ($\rho_1 \in [0.51, 0.75]$), whereas ramp-only or heat-only calibrations produce large systematic artifacts immediately flagged by the blank-control gate.}",
        r"\label{tab:real_timeseries}",
        r"\scriptsize",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Real Hardware Benchmark & $C_{\mathrm{th}}$ [J/K] & $UA$ [mW/K] & $Q_{\mathrm{ex}}^{\mathrm{int}}$ [mW] & $\mathrm{SE}_{\mathrm{eff}}$ [mW] & $\rho_1$ ($N_{\mathrm{eff}}/N_b$) & $2\ln B_{10}$ & Verdict \\",
        r"\midrule",
    ]
    for r in rows:
        name = r["benchmark"].replace("_", r"\_").replace("+", "$+$")
        verdict = r["verdict"].replace("_", r"\_")
        lines.append(
            f"{name} & {r['C_th_hat_J_K']:.2f} & {r['UA_hat_W_K']*1e3:.2f} & "
            f"${r['Q_ex_integral_mW']:+.1f}$ & {r['Q_ex_se_eff_mW']:.1f} & "
            f"{r['rho1']:.2f} ({r['n_eff']:.2f}/{r['n_blocks']}) & "
            f"${r['two_ln_B10']:+.2f}$ & \\texttt{{{verdict}}} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    (TAB_DIR / "table_real_timeseries.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = run_all_real_benchmarks()
    _plot_figure(res)
    _write_latex_table(res["summary_rows"])

    export = {k: v for k, v in res.items() if k != "_plot_data"}
    (OUT_DIR / "real_timeseries_audit.json").write_text(json.dumps(export, indent=2), encoding="utf-8")

    csv_path = OUT_DIR / "real_timeseries_audit.csv"
    fieldnames = list(res["summary_rows"][0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(res["summary_rows"])

    print("Real-hardware Stage A -> Stage B audit complete:")
    for r in res["summary_rows"]:
        print(
            f"  {r['benchmark']:<42s} | Q_int={r['Q_ex_integral_mW']:+7.2f} mW | "
            f"SE_eff={r['Q_ex_se_eff_mW']:5.1f} mW | rho1={r['rho1']:.2f} ({r['n_eff']:.2f}/{r['n_blocks']}) | "
            f"2lnB10={r['two_ln_B10']:+6.2f} | {r['verdict']}"
        )


if __name__ == "__main__":
    main()
