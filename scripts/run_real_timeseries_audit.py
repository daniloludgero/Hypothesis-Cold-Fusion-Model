"""Calibration transfer on electrical heater records (TCLab, Park et al. 2020).

All input power is electrical and recorded, so any residual is calibration error.
Two analyses use the unmodified files in `data/empirical/raw/`:
  1. the Stage A -> Stage B auditor, with a one-state thermal model;
  2. a comparison of thermal models with sensor lag, radiation and coupling to the
     second heater, each fitted to three calibration windows per record.

Outputs:
  - results/empirical/real_timeseries_audit.json
  - results/empirical/real_timeseries_audit.csv
  - results/empirical/heater_transfer.csv
  - paper/tables/table_heater_transfer.tex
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
    _halfnormal_bayes_factor,
    audit_stage_b_empirical,
    calibrate_stage_a_empirical,
)

from pdd_model.heater_transfer import MODELS, HeaterRecord, TransferResult, fit_and_transfer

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


SPLITS_S = {"SISO": (200.0, 300.0, 390.0), "MIMO": (200.0, 300.0, 400.0), "Long SISO": (505.0, 605.0, 705.0)}


def load_heater_records() -> dict[str, HeaterRecord]:
    """Heater records in SI units; full-scale power is taken as 1 W, as in the source repository."""
    a = np.loadtxt(RAW_DIR / "tclab_siso_step_test.csv", delimiter=",")
    m = np.loadtxt(RAW_DIR / "tclab_mimo_energy_balance.txt", delimiter=",", skiprows=1)
    b = np.loadtxt(RAW_DIR / "tclab_siso_long_850s.csv", delimiter=",", skiprows=1)
    T_m, T_b = m[:, 3] + 273.15, (b[:, 2] - 32.0) * 5.0 / 9.0 + 273.15
    return {
        "SISO": HeaterRecord("SISO", a[:, 0], a[:, 1] / 255.0, a[:, 2], float(np.mean(a[:10, 2]))),
        "MIMO": HeaterRecord("MIMO", m[:, 0], 0.010 * m[:, 1], T_m, float(np.mean(T_m[:10])), m[:, 4] + 273.15),
        "Long SISO": HeaterRecord("Long SISO", b[:, 0], b[:, 1] / 255.0, T_b, float(np.mean(T_b[:60]))),
    }


def run_transfer_comparison() -> list[TransferResult]:
    """Every thermal model on every calibration window."""
    return [
        fit_and_transfer(rec, model, split)
        for name, rec in load_heater_records().items()
        for split in SPLITS_S[name]
        for model in MODELS
        if "coupled" not in model or rec.T_neighbour_K is not None
    ]


def _write_transfer_table(results: list[TransferResult]) -> None:
    by = {(r.record, r.split_s, r.model): r for r in results}
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Calibration bias (mW) in held-out heater data: the constant power that each thermal model needs after the end of its calibration window. All input power is recorded, so the correct value is zero. Parentheses give the training error (K). Two-state models add a sensor that lags the heater.}",
        r"\label{tab:heater_transfer}", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrcccccc}", r"\toprule",
        r"& & \multicolumn{2}{c}{One state} & \multicolumn{4}{c}{Two states} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-8}",
        r"Record & Window (s) & linear & radiation & linear & radiation & heater 2 & both \\", r"\midrule",
    ]
    for name, splits in SPLITS_S.items():
        for i, split in enumerate(splits):
            cells = []
            for model in MODELS:
                r = by.get((name, split, model))
                cells.append("--" if r is None else f"${1e3 * r.bias_W:+.0f}$ ({r.train_rmse_K:.2f})")
            lines.append(f"{name if i == 0 else ''} & 0--{split:.0f} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "table_heater_transfer.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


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

    # 2c. Withheld power on 405..599 s. Heater 1 is constant there, but heater 2 drops from
    #     80% to 10% at 501 s, so this is not a steady thermal state.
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
            "two_ln_B10_known_variance": _halfnormal_bayes_factor(
                aud_pos.traces["q_blocks_W"], aud_pos.sigma_block_W, aud_pos.n_eff, 0.25, known_variance=True)[0],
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
        _row("SISO, linear loss (fit 0-390 s)", "tclab_siso_step_test.csv", cal_siso_lin, aud_siso_lin),
        _row("SISO, radiative loss (fit 0-390 s)", "tclab_siso_step_test.csv", cal_siso_rad, aud_siso_rad),
        _row("MIMO (fit 0-300 s)", "tclab_mimo_energy_balance.txt", cal_mimo, aud_mimo_null),
        _row("MIMO, heating ramp only (fit 0-100 s)", "tclab_mimo_energy_balance.txt", cal_mimo_short, aud_mimo_short),
        _row("Long SISO, heating only (fit 0-505 s)", "tclab_siso_long_850s.csv", cal_long, aud_long),
    ]

    for mw in (0, 150, 250, 350):
        r = pos_by_mw[mw]
        summary_rows.append({
            "benchmark": f"MIMO 405-599 s, {mw} mW withheld",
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
            "source": "BYU Temperature Control Lab (APMonitor/arduino, Park et al. 2020, Comput. Chem. Eng. 135:106736)",
            "sha256": {
                p_siso.name: _sha256(p_siso),
                p_mimo.name: _sha256(p_mimo),
                p_long.name: _sha256(p_long),
            },
        },
        "summary_rows": summary_rows,
        "positive_control_curve": pos_curve,
    }


def _plot_figure(res: dict[str, Any], transfer: list[TransferResult]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 7.5})
    recs = load_heater_records()
    by = {(r.record, r.split_s, r.model): r for r in transfer}
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), dpi=220, constrained_layout=True)

    for ax, name, split, title in (
        (axes[0, 0], "SISO", 300.0, "(a) SISO, calibrated on 0\u2013300 s"),
        (axes[0, 1], "Long SISO", 605.0, "(b) Long SISO, calibrated on 0\u2013605 s"),
    ):
        rec = recs[name]
        ax.axvspan(0, split, color="#e8f1fa", lw=0)
        ax.plot(rec.t_s, rec.T_K - 273.15, color="black", lw=1.8, label="Measured")
        for model, color, ls, label in (("one_state", "#0072B2", "--", "One state"),
                                        ("two_state", "#D55E00", "-", "Two states (sensor lag)")):
            r = by[(name, split, model)]
            ax.plot(rec.t_s, r.prediction_K - 273.15, ls, color=color, lw=1.3,
                    label=f"{label}: bias {1e3 * r.bias_W:+.0f} mW")
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(r"Temperature ($^\circ$C)")
        ax.set_ylim(top=ax.get_ylim()[1] + 0.28 * np.ptp(ax.get_ylim()))
        ax.legend(loc="upper left", framealpha=0.95)
        ax.grid(alpha=0.25)

    ax = axes[1, 0]
    styles = {"one_state": ("#0072B2", "o", "One state"), "one_state_rad": ("#56B4E9", "s", "One state, radiation"),
              "two_state": ("#D55E00", "D", "Two states"), "two_state_rad": ("#E69F00", "^", "Two states, radiation"),
              "two_state_coupled": ("#009E73", "v", "Two states, heater 2"),
              "two_state_rad_coupled": ("#CC79A7", "P", "Two states, both")}
    windows = [(name, sp) for name, sps in SPLITS_S.items() for sp in sps]
    for j, (model, (color, marker, label)) in enumerate(styles.items()):
        pts = [(i + 0.11 * (j - 2.5), 1e3 * by[w + (model,)].bias_W) for i, w in enumerate(windows) if w + (model,) in by]
        ax.plot(*zip(*pts), marker, color=color, ms=5.5, mec="black", mew=0.4, label=label)
    ax.axhline(0.0, color="black", lw=0.9)
    for x in (2.5, 5.5):
        ax.axvline(x, color="#999999", lw=0.8)
    ax.set_xticks(range(len(windows)), [f"{sp:.0f}" for _, sp in windows])
    for x, name in zip((1, 4, 7), SPLITS_S):
        ax.text(x, 0.96, name, transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.set_ylim(-620, 300)
    ax.set_xlabel("End of calibration window (s)")
    ax.set_ylabel("Held-out bias (mW)")
    ax.set_title("(c) Bias by record, window and thermal model")
    ax.legend(loc="lower right", ncol=2, framealpha=0.95, fontsize=7)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    pc = res["positive_control_curve"]
    x = [r["hidden_mW"] for r in pc]
    ax.plot(x, [r["two_ln_B10"] for r in pc], "-o", color="#0072B2", label="Noise variance estimated from the blocks")
    ax.plot(x, [r["two_ln_B10_known_variance"] for r in pc], "--s", color="#999999", label="Noise variance treated as known")
    ax.axhline(6.0, color="#D55E00", ls=":", label=r"Decision threshold, $2\ln B_{10}=6$")
    ax.set_xlabel("Heater 1 power withheld from the analysis (mW)")
    ax.set_ylabel(r"$2\ln B_{10}$")
    ax.set_title(rf"(d) Evidence for withheld power, MIMO 405–599 s ($N_{{\mathrm{{eff}}}}={pc[0]['n_eff']:.2f}$)")
    ax.legend(loc="upper left", framealpha=0.95)
    ax.grid(alpha=0.25)

    fig.savefig(FIG_DIR / "fig10_real_calorimetry_audit.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig10_real_calorimetry_audit.png", bbox_inches="tight")
    plt.close(fig)


def _write_latex_table(rows: list[dict[str, Any]]) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{TCLab heater records \citep{park2020tclab}. One-state model; each row gives the calibration window. The last four rows reuse one interval with different amounts of heater~1 power withheld. The verdict concerns residual power alone.}",
        r"\label{tab:real_timeseries}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}\resizebox{\linewidth}{!}{\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Record and calibration window & $C_{\mathrm{th}}$ [J/K] & $UA$ [mW/K] & $Q_{\mathrm{ex}}^{\mathrm{int}}$ [mW] & $\mathrm{SE}_{\mathrm{eff}}$ [mW] & $\rho_1$ ($N_{\mathrm{eff}}/N_b$) & $2\ln B_{10}$ & Verdict \\",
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
        r"\end{tabular}}",
        r"\end{table*}",
    ]
    (TAB_DIR / "table_real_timeseries.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = run_all_real_benchmarks()
    transfer = run_transfer_comparison()
    _plot_figure(res, transfer)
    _write_transfer_table(transfer)
    _write_latex_table(res["summary_rows"])

    with open(OUT_DIR / "heater_transfer.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["record", "calibration_end_s", "model", "train_rmse_K", "heldout_bias_mW", "heldout_rmse_K", "parameters"])
        for r in transfer:
            w.writerow([r.record, r.split_s, r.model, f"{r.train_rmse_K:.4f}", f"{1e3 * r.bias_W:.2f}",
                        f"{r.heldout_rmse_K:.4f}", json.dumps({k: float(f"{v:.5g}") for k, v in r.params.items()})])

    (OUT_DIR / "real_timeseries_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    csv_path = OUT_DIR / "real_timeseries_audit.csv"
    fieldnames = list(res["summary_rows"][0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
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
