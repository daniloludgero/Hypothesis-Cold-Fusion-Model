"""Master reproducible pipeline: code -> results -> figures -> LaTeX tables & metrics.

Usage:
    python3 scripts/run_pipeline.py [--seed 2026] [--fast]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

# Ensure local src/ is importable even if not editable-installed
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pdd_model.benchmarks import run_literature_benchmarks
from pdd_model.calibration import BOUNDARY_DUTY, MEASURED
from pdd_model.transport import DiffusivityParams
from pdd_model.constants import (
    DELTA_H_ABS_D,
    DELTA_H_ABS_H,
    E_REV_D2O,
    E_REV_H2O,
    E_TH_D2O,
    E_TH_H2O,
    Q_DET_W,
    SIGMA_Q_W,
    T_SAFE_MAX_C,
)
from pdd_model.falsification import run_blind_falsification_suite
from pdd_model.model import ModelParams, PulseProtocol, simulate_single
from pdd_model.optimization import run_operational_window_and_optimization
from pdd_model.plotting import (
    plot_fig1_thermodynamics_benchmarks,
    plot_fig2_coupled_dynamics_control,
    plot_fig3_blind_falsification,
    plot_fig4_sobol_sensitivity_paradox,
    plot_fig5_cooling_and_operational_window,
    plot_fig6_correlation_matrix,
)
from pdd_model.sensitivity import run_sensitivity_suite
from pdd_model.thermodynamics import THERMO_PARAMS


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def _fmt(v: float, digits: int = 3) -> str:
    if not np.isfinite(v):
        return "--"
    if abs(v) != 0.0 and (abs(v) < 1e-3 or abs(v) >= 1e4):
        mant, exp = f"{v:.2e}".split("e")
        return f"${mant}\\times 10^{{{int(exp)}}}$"
    return f"{v:.{digits}f}"


def _write_table_parameters(p: ModelParams, u: PulseProtocol, out_path: Path) -> None:
    rows = [
        (r"$A_{\mathrm{Pd}}$", f"{p.A_pd:.4e}", r"$\mathrm{m^2}$", "Cathode active area (1 mm radius, 3 cm length)"),
        (r"$D_{\mathrm{D}}(298\,\mathrm{K}),\,D_{\mathrm{H}}(298\,\mathrm{K})$", "$%s,\\,%s$" % tuple(f"{DiffusivityParams().diffusivity(298.15, iso) / 1e-11:.2f}\\times 10^{{-11}}" for iso in "DH"), r"$\mathrm{m^2\,s^{-1}}$", r"Bulk diffusivities$^{\dagger}$"),
        (r"$n_r$", f"{p.n_shells}", "--", "Radial shells, graded towards the surface"),
        (r"$n_{\mathrm{Pd}}$", f"{p.n_pd:.4f}", r"$\mathrm{mol}$", "Moles of Pd in reference cathode"),
        (r"$C_{\mathrm{th}}$", f"{p.C_th:.1f}", r"$\mathrm{J\,K^{-1}}$", "Effective calorimeter thermal capacitance"),
        (r"$UA$", f"{p.UA:.2f}", r"$\mathrm{W\,K^{-1}}$", "Overall heat-transfer conductance"),
        (r"$T_{\mathrm{bath}}$", f"{p.T_bath:.2f}", r"$\mathrm{K}$", r"Thermostat bath temperature ($25.0\,^\circ$C)"),
        (r"$R_{\mathrm{sol},0}$", f"{p.R_sol_0:.1f}", r"$\Omega$", "Solution resistance at 298.15 K"),
        (r"$\eta_{\mathrm{rec}}$", f"{p.eta_rec:.2f}", "--", "Internal gas recombination fraction"),
        (r"$k_{\mathrm{abs},0}$", _fmt(p.k_abs_0), r"$\mathrm{s^{-1}}$", "Base absorption rate constant at 298.15 K"),
        (r"$k_{\mathrm{des},0}$", _fmt(p.k_des_0), r"$\mathrm{s^{-1}}$", "Base desorption rate constant at 298.15 K"),
        (r"$E_{a,\mathrm{abs}},\,E_{a,\mathrm{des}}$", "22.0, 32.0", r"$\mathrm{kJ\,mol^{-1}}$", "Absorption / desorption activation energies"),
        (r"$k_{\mathrm{pass,ox}}$", _fmt(p.k_pass_ox), r"$\mathrm{s^{-1}}$", "Surface oxidation passivation rate"),
        (r"$k_{\mathrm{depass}}$", _fmt(p.k_depass), r"$\mathrm{s^{-1}}$", "Cathodic reduction / depassivation rate"),
        (r"$\lambda_{\mathrm{off}}$", f"{p.lambda_off:.1f}", "--", "Off-phase oxidation enhancement factor"),
        (r"$k_{\mathrm{def,phase}}$", f"{p.k_def_phase:.2f}", "--", r"Defect generation per $|\dot{c}|$ misfit strain"),
        (r"$k_{\mathrm{def,load}},\,k_{\mathrm{anneal},0}$", r"$9.5\times 10^{-5},\,1.1\times 10^{-4}$", r"$\mathrm{s^{-1}}$", "Slow defect growth / annealing rates"),
        (r"$j_{\mathrm{on}},\,j_{\mathrm{low}}$", f"{u.j_on:.0f}, {u.j_low:.0f}", r"$\mathrm{A\,m^{-2}}$", "Nominal pulsed current densities"),
        (r"$\tau,\,d$", f"{u.period_s:.0f} s, {u.duty:.2f}", "--", "Nominal pulse period and duty cycle"),
        (r"$Q_0$", f"{p.Q0:.2f}", r"$\mathrm{W}$", r"$\mathcal{H}_1$ anomalous power scale (0 in $\mathcal{H}_0$)"),
        (r"$c_{\mathrm{crit}},\,\Delta c$", f"{p.c_crit:.2f}, {p.delta_c:.3f}", r"$\mathrm{D/Pd}$", r"$\mathcal{H}_1$ loading threshold center and width"),
        (r"$J_{\mathrm{crit}},\,\Delta J$", r"$6.0\times 10^{-5},\,2.0\times 10^{-5}$", r"$\mathrm{s^{-1}}$", r"$\mathcal{H}_1$ flux threshold center and width"),
        (r"$D_f^*$", f"{p.Df_star:.2f}", "--", "Optimal normalized defect density"),
        (r"$Q_{\mathrm{det}}$", f"{Q_DET_W:.2f}", r"$\mathrm{W}$", r"Operational detection threshold ($3\sigma_Q$)"),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Nominal SI parameter set for the unified Pd--D / Pd--H dynamical model.}",
        r"\label{tab:si_params}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llll}",
        r"\toprule",
        r"Symbol & Value & Unit & Physical meaning \\",
        r"\midrule",
    ]
    for sym, val, unit, desc in rows:
        lines.append(f"{sym} & {val} & {unit} & {desc} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", (r"\par\smallskip\footnotesize $^{\dagger}$ Fitted to the data of V\"olkl et al.\ (1971)." if MEASURED else r"\par\smallskip\footnotesize $^{\dagger}$ Not checked against measurements."), r"\end{table}"]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_table_benchmarks(bench: dict, out_path: Path) -> None:
    df_all: pd.DataFrame = bench["all"]
    # Keep concise key rows: all phase boundaries + resistivity + 4 key PCT temperatures
    keep_phase = df_all[df_all["category"] == "phase_boundary"]
    keep_rr = df_all[df_all["category"] == "resistivity"]
    keep_pct = df_all[(df_all["category"] == "plateau_pressure") & (df_all["condition"].isin(["298.15 K", "323.15 K", "353.15 K", "393.15 K"]))]
    sub = pd.concat([keep_phase, keep_pct, keep_rr], ignore_index=True)

    obs_map = {
        "c_alpha_298K": r"$c_\alpha$",
        "c_beta_298K": r"$c_\beta$",
        "T_c": r"$T_c$",
        "dH_plat_X2": r"$\Delta H_{\mathrm{plat}}$",
        "p_plat": r"$p_{\mathrm{plat}}$",
        "RR_max": r"$(R/R_0)_{\max}$",
        "RR_c1": r"$(R/R_0)_{c=1}$",
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Comparison of the calibrated Redlich--Kister--Lacher thermodynamic model and $R/R_0$ observable against published Pd--D and Pd--H benchmarks. The resistance landmarks were checked against their source. $^{\dagger}$~The other literature values have not been checked against the original publications.}",
        r"\label{tab:benchmarks}",
        r"\small",
        r"\begin{tabular}{lllrrc}",
        r"\toprule",
        r"Isotope & Observable & Condition & Literature$^{\dagger}$ & Model & Rel.\ error (\%) \\",
        r"\midrule",
    ]
    for _, r in sub.iterrows():
        obs = obs_map.get(r["observable"], _tex_escape(r["observable"]))
        cond = _tex_escape(r["condition"])
        lines.append(
            f"Pd--{r['isotope']} & {obs} & {cond} & {r['exp_value']:.3f} & {r['pred_value']:.3f} & {r['rel_err_pct']:+.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_table_falsification(falsif: dict, out_path: Path) -> None:
    df_s: pd.DataFrame = falsif["df_summary"]
    label_map = {
        "H0_clean": r"$\mathcal{H}_0$ clean ($\mathrm{D_2O}$, $P_{\mathrm{sorp}}$ included)",
        "H0_artifact_no_sorp": r"$\mathcal{H}_0$ naive ($\mathrm{D_2O}$, $P_{\mathrm{sorp}}$ omitted)",
        "H2O_control": r"$\mathrm{H_2O}$ isotope control",
        "H1_weak": r"$\mathcal{H}_1$ weak ($\mathrm{D_2O}$, $Q_0=0.45$ W)",
        "H1_strong": r"$\mathcal{H}_1$ strong ($\mathrm{D_2O}$, $Q_0=1.20$ W)",
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Synthetic recovery across \MetricFalsifNrep{} runs per scenario. In light water the isotope factor cancels the specified amplitude, so the reported difference from the input is not an estimation error for an observable signal.}",
        r"\label{tab:falsification}",
        r"\small",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Scenario & Input $Q_0$ (W) & Det.\ rate & Median $2\ln B_{10}$ & Mean $\hat{Q}_0$ (W) & RMSE $\hat{Q}_0$ (W) \\",
        r"\midrule",
    ]
    for _, r in df_s.iterrows():
        nm = label_map.get(r["scenario"], _tex_escape(r["scenario"]))
        lines.append(
            f"{nm} & {r['q0_true_W']:.2f} & {100.0 * r['detection_rate']:.1f}\\% & "
            f"{r['median_2lnB10']:.2f} & {r['q0_hat_mean_W']:.3f} & {r['q0_hat_rmse_W']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_table_sobol(sens: dict, out_path: Path) -> None:
    df_s: pd.DataFrame = sens["df_sobol"]
    df_rk: pd.DataFrame = sens["df_rank"].set_index("parameter")
    sub_qm = df_s[df_s["output"] == "Q_ex_mean_E"].set_index("parameter")
    sub_tm = df_s[df_s["output"] == "T_max_C_E"].set_index("parameter")
    sub_sd = df_s[df_s["output"] == "Q_ex_mean_SD"].set_index("parameter")

    p_map = {
        "k_abs_0": r"$k_{\mathrm{abs},0}$",
        "k_des_0": r"$k_{\mathrm{des},0}$",
        "k_pass_ox": r"$k_{\mathrm{pass,ox}}$",
        "k_def_phase": r"$k_{\mathrm{def,phase}}$",
        "UA": r"$UA$",
        "j_on": r"$j_{\mathrm{on}}$",
        "c_crit": r"$c_{\mathrm{crit}}$",
        "sigma_t": r"$\sigma_t$",
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Comparison of rank correlation on mean excess power versus Saltelli--Sobol total-order indices ($S_T$) for mean excess power $\mathbb{E}[\bar{Q}_{\mathrm{ex}}]$, peak temperature $\mathbb{E}[T_{\max}]$, and trajectory dispersion $\mathrm{SD}[\bar{Q}_{\mathrm{ex}}]$.}",
        r"\label{tab:sobol}",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Parameter & Spearman $\rho(\bar{Q}_{\mathrm{ex}})$ & $S_T(\mathbb{E}[\bar{Q}_{\mathrm{ex}}])$ & $S_T(\mathbb{E}[T_{\max}])$ & $S_T(\mathrm{SD}[\bar{Q}_{\mathrm{ex}}])$ \\",
        r"\midrule",
    ]
    for nm in df_rk.index:
        lines.append(
            f"{p_map.get(nm, nm)} & {df_rk.loc[nm, 'spearman_Q_ex_mean']:+.3f} & "
            f"{sub_qm.loc[nm, 'ST']:.3f} & {sub_tm.loc[nm, 'ST']:.3f} & {sub_sd.loc[nm, 'ST']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_table_optimization(opt: dict, out_path: Path) -> None:
    df_st: pd.DataFrame = opt["df_stages"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Constrained three-stage optimization landscape evaluated under both deterministic conditions ($\sigma_t=0$) and Monte Carlo robustness audits ($N_{\mathrm{MC}}$ runs, $\sigma_t=12$ s, $\pm 8\%$ parametric uncertainty).}",
        r"\label{tab:optimization}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Stage & $j_{\mathrm{on}}$ & $d$ & $\tau$ (s) & $UA$ & Det.\ $\bar{Q}_{\mathrm{ex}}$ (W) & MC $\bar{Q}_{\mathrm{ex}}$ (W) & MC $T_{\max,95}$ ($^\circ$C) & MC $P_{\mathrm{cross}}$ \\",
        r"\midrule",
    ]
    for _, r in df_st.iterrows():
        lines.append(
            f"{_tex_escape(r['stage'])} & {r['j_on_A_m2']:.0f} & {r['duty']:.2f} & {r['period_s']:.0f} & "
            f"{r['UA_W_per_K']:.2f} & {r['det_Q_ex_mean_W']:.3f} & {r['mc_Q_ex_mean_E']:.3f} & "
            f"{r['mc_T_max_C_P95']:.1f} & {100.0 * r['mc_P_cross']:.1f}\\% \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_table_preregistered(out_path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Proposed tests for prospective registration. Interpret departures only after verifying the calibration, loading history, and sensitivity to the predicted effect.}",
        r"\label{tab:prereg}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{p{2.3cm}p{2.8cm}p{3.5cm}p{3.7cm}p{3.2cm}}",
        r"\toprule",
        r"Test & Manipulation & Observable signature & Prediction & Departure to investigate \\",
        r"\midrule",
        r"T1. Isotope & Match heavy- and light-water cells & Residual power & Additional source only in heavy water & Comparable residuals after controls \\",
        r"T2. Loading & Vary $j_{\mathrm{on}}$ at matched rate and surface state & Loading and residual power & Smooth increase near $c=0.85$ & Onset inconsistent with the predicted range \\",
        r"T3. Passivation & Vary active area at matched loading and rate & Surface coverage and residual power & Less power at lower active fraction & No response to verified loss of active area \\",
        r"T4. Timing & Vary jitter from 0 to 30~s near the boundary & Dispersion and crossing frequency & Dispersion increases; crossing frequency moves away from 0 or 1 & No increase in dispersion \\",
        r"T5. Cooling & Vary $UA$ at fixed drive & Peak temperature and residual power & Stronger cooling reduces peak temperature & Peak temperature increases reproducibly \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_generated_metrics(
    bench: dict,
    sim_d1: dict,
    sim_d0: dict,
    sim_h1: dict,
    falsif: dict,
    sens: dict,
    opt: dict,
    out_path: Path,
) -> None:
    bm = bench["metrics"]
    fm = falsif["metrics"]
    fc = fm["calibration"]
    sm = sens["summary"]
    st = {r["stage"]: r for r in opt["summary"]["stages"]}
    rob = st["Robust optimum"]
    det = st["Deterministic optimum"]
    bnd = st["Sub-threshold boundary"]

    macros = {
        "MetricPctMaxErr": f"{bm['pct_max_abs_rel_err_pct']:.2f}",
        "MetricPctMeanErr": f"{bm['pct_mean_abs_rel_err_pct']:.2f}",
        "MetricPhaseMaxErr": f"{bm['phase_max_abs_rel_err_pct']:.2f}",
        "MetricRRMaxErr": f"{bm['rr_max_abs_rel_err_pct']:.2f}",
        "MetricIsoRatio": f"{bm['isotope_ratio_p_D_over_H_298K']:.2f}",
        "MetricPplatD": f"{bm['p_plat_D_298K_bar']:.3f}",
        "MetricPplatH": f"{bm['p_plat_H_298K_bar']:.3f}",
        "MetricBaseCmaxD": f"{sim_d1['c_max']:.3f}",
        "MetricBaseCmaxH": f"{sim_h1['c_max']:.3f}",
        "MetricBaseTmaxD": f"{sim_d1['T_max_C']:.1f}",
        "MetricBaseTmaxDzero": f"{sim_d0['T_max_C']:.1f}",
        "MetricBaseQmax": f"{sim_d1['Q_ex_max']:.3f}",
        "MetricBaseQmean": f"{sim_d1['Q_ex_mean']:.3f}",
        "MetricBaseTcrit": f"{sim_d1['t_crit']:.0f}" if np.isfinite(sim_d1["t_crit"]) else "N/A",
        "MetricBaseEnergyErr": f"{sim_d0['energy_rel_err']:.2e}",
        "MetricBaseDfEnd": f"{sim_d1['Df_final']:.3f}",
        "MetricBaseTpEnd": f"{sim_d1['theta_pass_final']:.3f}",
        "MetricCalCthErr": f"{fc['C_th_rel_err_pct']:+.2f}",
        "MetricCalUAErr": f"{fc['UA_rel_err_pct']:+.2f}",
        "MetricCalKabsErr": f"{fc['k_abs_0_rel_err_pct']:+.2f}",
        "MetricCalKdesErr": f"{fc['k_des_0_rel_err_pct']:+.2f}",
        "MetricFalsifNrep": f"{fm['n_replicates']}",
        "MetricFPRclean": f"{100.0 * fm['fpr_H0_clean']:.1f}",
        "MetricFPRnaive": f"{100.0 * fm['fpr_H0_artifact_no_sorp']:.1f}",
        "MetricFPRhtwo": f"{100.0 * fm['fpr_H2O_control']:.1f}",
        "MetricTPRweak": f"{100.0 * fm['tpr_H1_weak']:.1f}",
        "MetricTPRstrong": f"{100.0 * fm['tpr_H1_strong']:.1f}",
        "MetricBFclean": f"{fm['median_2lnB10_H0_clean']:.2f}",
        "MetricBFweak": f"{fm['median_2lnB10_H1_weak']:.2f}",
        "MetricBFstrong": f"{fm['median_2lnB10_H1_strong']:.2f}",
        "MetricBFhtwo": f"{fm['median_2lnB10_H2O_control']:.2f}",
        "MetricBFartifact": f"{fm['median_2lnB10_H0_artifact']:.2f}",
        "MetricQzeroRMSEweak": f"{fm['q0_rmse_H1_weak_W']:.3f}",
        "MetricQzeroRMSE": f"{fm['q0_rmse_H1_strong_W']:.3f}",
        "MetricROCStrong": f"{fm['roc_auc_strong']:.3f}",
        "MetricROCAll": f"{fm['roc_auc_all']:.3f}",
        "MetricSorpWith": f"{fm['sorption_early_max_with_W']:.3f}",
        "MetricSorpWithout": f"{fm['sorption_early_max_without_W']:.3f}",
        "MetricNmc": f"{sm['n_mc']}",
        "MetricNsobol": f"{sm['n_sobol']}",
        "MetricMinner": f"{sm['m_inner_sobol']}",
        "MetricSigmaTSpearman": f"{sm['sigma_t_spearman_Q_ex_mean']:+.3f}",
        "MetricSigmaTSTmean": f"{sm['sigma_t_ST_Q_ex_mean_E']:.3f}",
        "MetricSigmaTSTsd": f"{sm['sigma_t_ST_Q_ex_mean_SD']:.3f}",
        "MetricSigmaTSDrank": f"{sm['sigma_t_top_ST_SD_rank']}",
        "MetricUASTTmax": f"{sm['UA_ST_T_max_C']:.3f}",
        "MetricSigmaTSTsdLow": f"{sm['sigma_t_ST_SD_low']:.2f}",
        "MetricSigmaTSTsdHigh": f"{sm['sigma_t_ST_SD_high']:.2f}",
        "MetricCcritSTQmean": f"{sm['c_crit_ST_Q_ex_mean_E']:.3f}",
        "MetricPassSTQmean": f"{sm['k_pass_ox_ST_Q_ex_mean_E']:.3f}",
        "MetricJonSTTmax": f"{sm['j_on_ST_T_max_C']:.3f}",
        "MetricJitterDutyBelow": f"{BOUNDARY_DUTY[0]:.2f}",
        "MetricJitterDutyAbove": f"{BOUNDARY_DUTY[1]:.2f}",
        "MetricJitterMeanZero": f"{1000.0 * sm['jitter_nb_mean_at_0']:.1f}",
        "MetricJitterMeanThirty": f"{1000.0 * sm['jitter_nb_mean_at_30']:.1f}",
        "MetricJitterPeakZero": f"{1000.0 * sm['jitter_nb_peak_at_0']:.0f}",
        "MetricJitterPmax": f"{100.0 * sm['jitter_nb_pcross_max']:.1f}",
        "MetricJitterSigmaPmax": f"{sm['jitter_nb_sigma_at_pcross_max']:.0f}",
        "MetricJitterAboveZero": f"{100.0 * sm['jitter_above_pcross_at_0']:.1f}",
        "MetricJitterAboveThirty": f"{100.0 * sm['jitter_above_pcross_at_30']:.1f}",
        "MetricJonSTQmean": f"{sm['j_on_ST_Q_ex_mean_E']:.3f}",
        "MetricJitterSDzero": f"{1000.0 * sm['jitter_nb_sd_at_0']:.2f}",
        "MetricJitterSDthirty": f"{1000.0 * sm['jitter_nb_sd_at_30']:.2f}",
        "MetricJitterPzero": f"{100.0 * sm['jitter_nb_pcross_at_0']:.1f}",
        "MetricJitterPthirty": f"{100.0 * sm['jitter_nb_pcross_at_30']:.1f}",
        "MetricCoolTminUA": f"{sm['cooling_T_max_at_min_UA']:.1f}",
        "MetricCoolTmaxUA": f"{sm['cooling_T_max_at_max_UA']:.1f}",
        "MetricAuditMC": f"{opt['summary']['n_audit_mc']}",
        "MetricBndPcross": f"{100.0 * bnd['mc_P_cross']:.1f}",
        "MetricBndQmean": f"{bnd['mc_Q_ex_mean_E']:.3f}",
        "MetricDetPcross": f"{100.0 * det['mc_P_cross']:.1f}",
        "MetricDetQmean": f"{det['mc_Q_ex_mean_E']:.3f}",
        "MetricDetTpf": f"{det['mc_T_max_C_P95']:.1f}",
        "MetricRobPcross": f"{100.0 * rob['mc_P_cross']:.1f}",
        "MetricRobQmean": f"{rob['mc_Q_ex_mean_E']:.3f}",
        "MetricRobTpf": f"{rob['mc_T_max_C_P95']:.1f}",
        "MetricRobPsafe": f"{100.0 * rob['mc_P_safe']:.1f}",
    }
    # Preserve/refresh archival and empirical audit macros if generated
    arch_path = out_path.parent.parent / "results" / "empirical" / "archival_empirical_summary.json"
    if arch_path.exists():
        with open(arch_path, "r", encoding="utf-8") as fh:
            arch = json.load(fh)
        macros.update({
            "MetricArchMiskellyD": f"{arch['miskelly_D2O_max_abs_Q_ex_matched_mW']:.2f}",
            "MetricArchMiskellyH": f"{arch['miskelly_H2O_max_abs_Q_ex_matched_mW']:.2f}",
            "MetricArchMiskellyDrift": f"{arch['miskelly_D2O_max_abs_drift_artifact_mW']:.2f}",
            "MetricArchFphTotal": f"{arch['fph_1989_total_points']}",
            "MetricArchFphExplain": f"{arch['fph_1989_explainable_by_recombination']}",
            "MetricArchFphExceed": f"{arch['fph_1989_exceeding_full_recombination']}",
            "MetricArchBerlRuns": f"{arch['berlinguette_2019_n_runs']}",
            "MetricArchBerlLOD": f"{arch['berlinguette_2019_cop_3sigma_lod']:.4f}",
        })
    demo_path = out_path.parent.parent / "results" / "empirical" / "audit_template_d2o_null.json"
    if demo_path.exists():
        with open(demo_path, "r", encoding="utf-8") as fh:
            demo = json.load(fh)["stage_b"]
        macros.update({
            "MetricEmpDemoQ": f"{demo['Q_ex_integral_W']:.3f}",
            "MetricEmpDemoBF": f"{demo['two_ln_B10']:.2f}",
            "MetricEmpDemoNeff": f"{demo['n_eff']:.1f}",
        })
    rad_path = out_path.parent.parent / "results" / "radial" / "radial_summary.json"
    if rad_path.exists():
        with open(rad_path, "r", encoding="utf-8") as fh:
            rad = json.load(fh)
        r1 = rad["nominal_H1"]
        r0 = rad["nominal_H0"]
        macros.update({
            "MetricRadTauD": f"{int(round(r1['tau_D_298K_s'])):,}".replace(",", r"\,"),
            "MetricRadTauDh": f"{r1['tau_D_298K_s'] / 3600.0:.2f}",
            "MetricRadGradMax": f"{r1['grad_c_max']:.3f}",
            "MetricRadQshell": f"{r1['Q_shell_mean_post_W']:.3f}",
            "MetricRadQbulk": f"{r1['Q_bulk_mean_post_W']:.3f}",
            "MetricLumpQ": f"{rad['lumped_Q_mean_post_W']:.3f}",
            "MetricLumpTcrit": f"{rad['lumped_t_crit_s']:.0f}",
            "MetricLumpRatio": f"{rad['lumped_Q_mean_post_W'] / r1['Q_shell_mean_post_W']:.1f}",
            "MetricLumpKabsErr": f"{rad['lumped_fit']['k_abs_0_rel_err_pct']:+.0f}",
            "MetricLumpKdesErr": f"{rad['lumped_fit']['k_des_0_rel_err_pct']:+.0f}",
            "MetricLumpRRrmse": f"{rad['lumped_fit']['h2o_rr_rmse']:.3f}",
            "MetricRadRRrmse": f"{rad['radial_fit']['h2o_rr_rmse']:.3f}",
            "MetricLumpQhatWeak": f"{rad['lumped_fit']['q0_hat_weak']:.2f}",
            "MetricLumpQhatStrong": f"{rad['lumped_fit']['q0_hat_strong']:.2f}",
            "MetricRadQhalfD": f"{rad['Q_mean_D_half_W']:.3f}",
            "MetricRadQdoubleD": f"{rad['Q_mean_D_double_W']:.3f}",
            "MetricRadRefine": f"{rad['Q_mean_refinement_spread_pct']:.1f}",
            "MetricRadEnergyErr": f"{r0['energy_rel_err']:.2e}",
            "MetricRadFastErr": f"{rad['fast_diff_limit_max_err_c']:.2e}",
        })
    id_path = out_path.parent.parent / "results" / "identifiability" / "identifiability_summary.json"
    if id_path.exists():
        with open(id_path, "r", encoding="utf-8") as fh:
            ids = json.load(fh)
        macros.update({
            "MetricIdCondPulsed": f"{ids['pulsed_cond_FIM']:.1f}",
            "MetricIdCondDC": f"{ids['steady_DC_cond_FIM']:.1f}",
            "MetricIdRseAbs": f"{ids['pulsed_rse_pct']['k_abs_0']:.2f}",
            "MetricIdRseDes": f"{ids['pulsed_rse_pct']['k_des_0']:.2f}",
            "MetricIdRsePass": f"{ids['pulsed_rse_pct']['k_pass_ox']:.2f}",
            "MetricIdRsePassDC": f"{ids['steady_DC_rse_pct']['k_pass_ox']:.2f}",
            "MetricIdVifPass": f"{ids['pulsed_vif']['k_pass_ox']:.2f}",
            "MetricIdCorrAbsDes": f"{ids['pulsed_corr_matrix'][0][1]:+.2f}",
            "MetricIdPlAbs": f"{ids['profile_likelihood_ci95_rel_pct_half']['k_abs_0']:.2f}",
            "MetricIdPlDes": f"{ids['profile_likelihood_ci95_rel_pct_half']['k_des_0']:.2f}",
            "MetricIdPlPass": f"{ids['profile_likelihood_ci95_rel_pct_half']['k_pass_ox']:.2f}",
        })
    lines = ["% Auto-generated by scripts/run_pipeline.py — DO NOT EDIT MANUALLY."]
    for k, v in macros.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full reproducible Pd-D modeling pipeline.")
    parser.add_argument("--seed", type=int, default=2026, help="Master random seed.")
    parser.add_argument("--fast", action="store_true", help="Use reduced MC/Sobol sizes for quick checks.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    results_dir = ROOT / "results"
    fig_dir = ROOT / "paper" / "figures"
    tab_dir = ROOT / "paper" / "tables"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    bp = ModelParams()
    bu = PulseProtocol()

    print("[1/6] Running published Pd-D / Pd-H literature benchmarks...")
    bench = run_literature_benchmarks(output_dir=results_dir)

    print("[2/6] Running nominal base-case and control trajectories...")
    sim_d1 = simulate_single(bp, bu, isotope="D", hypothesis="H1", seed=args.seed)
    sim_d0 = simulate_single(bp, bu, isotope="D", hypothesis="H0", seed=args.seed)
    sim_h1 = simulate_single(bp, bu, isotope="H", hypothesis="H1", seed=args.seed)
    pd.DataFrame({
        "t_s": sim_d1["t"],
        "j_A_m2": sim_d1["j"],
        "c_D_H1": sim_d1["c"],
        "c_D_H0": sim_d0["c"],
        "c_H_ctrl": sim_h1["c"],
        "T_C_D_H1": sim_d1["T_C"],
        "T_C_D_H0": sim_d0["T_C"],
        "T_C_H_ctrl": sim_h1["T_C"],
        "Df_D_H1": sim_d1["Df"],
        "theta_pass_D_H1": sim_d1["theta_pass"],
        "Q_anom_D_H1_W": sim_d1["Q_anom"],
        "P_sorp_D_H0_W": sim_d0["P_sorp"],
        "R_R0_D_H1": sim_d1["R_R0"],
    }).to_csv(results_dir / "base_case_timeseries.csv", index=False)

    print("[3-5/6] Running falsification, sensitivity and optimization suites in parallel...")
    fast = args.fast
    with ProcessPoolExecutor(max_workers=min(3, os.cpu_count() or 1)) as pool:
        f_falsif = pool.submit(run_blind_falsification_suite, bp, bu, n_replicates=12 if fast else 25,
                               seed=args.seed, output_dir=results_dir)
        f_sens = pool.submit(run_sensitivity_suite, bp, bu, n_mc=128 if fast else 512, n_sobol=32 if fast else 128,
                             m_inner_sobol=4 if fast else 8, n_jitter_mc=60 if fast else 200,
                             seed=args.seed, output_dir=results_dir)
        f_opt = pool.submit(run_operational_window_and_optimization, bp, bu, n_duty=9 if fast else 15,
                            n_period=9 if fast else 13, m_grid_mc=6 if fast else 12, n_audit_mc=80 if fast else 300,
                            seed=args.seed, output_dir=results_dir)
        falsif, sens, opt = f_falsif.result(), f_sens.result(), f_opt.result()

    print("[6/6] Rendering vector PDF figures and generating LaTeX tables & metrics...")
    plot_fig1_thermodynamics_benchmarks(bench, fig_dir)
    plot_fig2_coupled_dynamics_control(sim_d1, sim_d0, sim_h1, falsif["artifact_comparison"], fig_dir)
    plot_fig3_blind_falsification(falsif, fig_dir)
    plot_fig4_sobol_sensitivity_paradox(sens, fig_dir)
    plot_fig5_cooling_and_operational_window(sens, opt, fig_dir)
    plot_fig6_correlation_matrix(sens, fig_dir)

    _write_table_parameters(bp, bu, tab_dir / "table_parameters.tex")
    _write_table_benchmarks(bench, tab_dir / "table_benchmarks.tex")
    _write_table_falsification(falsif, tab_dir / "table_falsification.tex")
    _write_table_sobol(sens, tab_dir / "table_sobol.tex")
    _write_table_optimization(opt, tab_dir / "table_optimization.tex")
    _write_table_preregistered(tab_dir / "table_preregistered.tex")
    _write_generated_metrics(bench, sim_d1, sim_d0, sim_h1, falsif, sens, opt, ROOT / "paper" / "generated_metrics.tex")

    elapsed = time.perf_counter() - t0
    with open(results_dir / "pipeline_metadata.json", "w", encoding="utf-8") as fh:
        json.dump({"seed": args.seed, "fast": args.fast, "runtime_s": elapsed}, fh, indent=2)
    print(f"Pipeline completed successfully in {elapsed:.1f} s.")


if __name__ == "__main__":
    main()
