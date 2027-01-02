"""Publication-grade vector PDF (and 300-DPI PNG preview) figure generators.

All figures use colorblind-safe Okabe-Ito / Viridis / RdBu_r palettes, clean
matplotlib serif/sans typography, and direct numerical outputs from the pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .constants import Q_DET_W, T_SAFE_MAX_C
from .thermodynamics import (
    chemical_potential,
    equilibrium_pressure_bar,
    maxwell_coexistence,
    resistance_ratio,
)

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
YELLOW = "#E69F00"
SKY = "#56B4E9"
DARK = "#222222"
GRAY = "#666666"


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.titlesize": 12.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", format="pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def plot_fig1_thermodynamics_benchmarks(bench: dict[str, Any], out_dir: Path) -> None:
    """Fig 1: Pd-D/Pd-H Van 't Hoff plateau pressures, 298 K isotherms, and R/R0 calibration."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8))

    # (a) 298.15 K PCT isotherms (Maxwell construction)
    ax = axes[0]
    c_grid = np.linspace(0.005, 0.96, 400)
    for iso, color, label in [("D", BLUE, "Pd--D (298.15 K)"), ("H", ORANGE, "Pd--H (298.15 K)")]:
        p_raw = equilibrium_pressure_bar(c_grid, 298.15, isotope=iso, use_maxwell=False)
        p_eff = equilibrium_pressure_bar(c_grid, 298.15, isotope=iso, use_maxwell=True)
        ax.semilogy(c_grid, p_raw, color=color, ls=":", lw=1.1, alpha=0.55)
        ax.semilogy(c_grid, p_eff, color=color, lw=2.0, label=label)
        coex = maxwell_coexistence(298.15, isotope=iso)
        ax.plot([coex["c_alpha"], coex["c_beta"]], [coex["p_plat_bar"]] * 2, "o", color=color, ms=4.5)
    ax.set_xlabel("Loading ratio $c$ (D/Pd or H/Pd)")
    ax.set_ylabel("Equilibrium pressure $p_{X_2}$ (bar)")
    ax.set_title("(a) 298 K Isotherms & Maxwell Tie-Line")
    ax.set_ylim(1e-3, 1e3)
    ax.legend(frameon=True, loc="upper left")

    # (b) Van 't Hoff plateau pressure vs literature benchmarks
    ax = axes[1]
    df_pct = bench["pct"]
    t_dense = np.linspace(295.0, 400.0, 80)
    for iso, color, marker, label in [("D", BLUE, "o", "Pd--D"), ("H", ORANGE, "s", "Pd--H")]:
        sub = df_pct[df_pct["isotope"] == iso]
        p_mod = [maxwell_coexistence(float(t), isotope=iso)["p_plat_bar"] for t in t_dense]
        ax.semilogy(1000.0 / t_dense, p_mod, color=color, lw=1.9, label=f"{label} model")
        ax.semilogy(1000.0 / sub["T_K"], sub["p_exp_bar"], marker, color=color, ms=5.5,
                    mfc="white", mew=1.5, label=f"{label} literature")
    ax.set_xlabel(r"$1000 / T$ ($\mathrm{K}^{-1}$)")
    ax.set_ylabel(r"Plateau pressure $p_{\mathrm{plat}}$ (bar)")
    ax.set_title("(b) Van 't Hoff Benchmark (298--393 K)")
    ax.legend(frameon=True, loc="upper right", fontsize=7.6)

    # (c) Electrical resistance ratio R/R0(c) at 298.15 K
    ax = axes[2]
    c_rr = np.linspace(0.0, 1.0, 300)
    df_rr = bench["resistivity"]
    for iso, color, marker, label in [("D", BLUE, "o", "Pd--D"), ("H", ORANGE, "s", "Pd--H")]:
        rr = resistance_ratio(c_rr, 298.15, isotope=iso)
        ax.plot(c_rr, rr, color=color, lw=2.0, label=f"{label} curve")
        sub = df_rr[df_rr["isotope"] == iso]
        ax.plot(sub["c_ref"], sub["exp_value"], marker, color=color, ms=6.0,
                mfc="white", mew=1.6, label=f"{label} landmarks")
    ax.axvline(0.85, color=GRAY, ls="--", lw=1.0, label="$c_{\\mathrm{crit}} = 0.85$")
    ax.set_xlabel("Loading ratio $c$ (D/Pd or H/Pd)")
    ax.set_ylabel("Resistance ratio $R/R_0$ (298.15 K)")
    ax.set_title("(c) Resistivity Calibration Observable")
    ax.set_ylim(0.95, 2.15)
    ax.legend(frameon=True, loc="lower right", fontsize=7.5)

    fig.tight_layout(w_pad=1.8)
    _save_fig(fig, out_dir, "fig1_thermodynamics_benchmarks")


def plot_fig2_coupled_dynamics_control(
    sim_d1: dict[str, Any],
    sim_d0: dict[str, Any],
    sim_h1: dict[str, Any],
    artifact: dict[str, Any],
    out_dir: Path,
) -> None:
    """Fig 2: 4-panel coupled dynamics comparing D2O (H1), D2O (H0), H2O control, and sorption artifact."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2))
    t_min = sim_d1["t"] / 60.0

    # (a) Loading c(t)
    ax = axes[0, 0]
    ax.plot(t_min, sim_d1["c"], color=BLUE, lw=1.8, label=r"$\mathrm{D_2O}$ ($\mathcal{H}_1$)")
    ax.plot(t_min, sim_d0["c"], color=SKY, lw=1.4, ls="--", label=r"$\mathrm{D_2O}$ ($\mathcal{H}_0$)")
    ax.plot(t_min, sim_h1["c"], color=GREEN, lw=1.4, ls=":", label=r"$\mathrm{H_2O}$ control")
    ax.axhline(0.85, color=ORANGE, ls="--", lw=1.0, label=r"$c_{\mathrm{crit}}=0.85$")
    ax.set_ylabel("Loading ratio $c$ (X/Pd)")
    ax.set_title("(a) Interstitial Loading Evolution")
    ax.legend(frameon=True, loc="lower right")

    # (b) Temperature T(t)
    ax = axes[0, 1]
    ax.plot(t_min, sim_d1["T_C"], color=BLUE, lw=1.8, label=r"$\mathrm{D_2O}$ ($\mathcal{H}_1$)")
    ax.plot(t_min, sim_d0["T_C"], color=SKY, lw=1.4, ls="--", label=r"$\mathrm{D_2O}$ ($\mathcal{H}_0$)")
    ax.plot(t_min, sim_h1["T_C"], color=GREEN, lw=1.4, ls=":", label=r"$\mathrm{H_2O}$ control")
    ax.axhline(T_SAFE_MAX_C, color="#990000", ls=":", lw=1.1, label=r"Safety limit ($85\,^\circ$C)")
    ax.set_ylabel(r"Calorimeter temperature ($^\circ$C)")
    ax.set_title("(b) First-Principles Calorimetric Temperature")
    ax.legend(frameon=True, loc="lower right")

    # (c) Defects Df(t) & Passivation theta_pass(t)
    ax = axes[1, 0]
    ax.plot(t_min, sim_d1["Df"], color=PURPLE, lw=1.8, label=r"Defect density $D_f$")
    ax.plot(t_min, sim_d1["theta_pass"], color=YELLOW, lw=1.8, label=r"Passivation $\theta_{\mathrm{pass}}$")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Normalized state fraction")
    ax.set_title("(c) Microstructural Defects & Surface Passivation")
    ax.legend(frameon=True, loc="center right")

    # (d) Observable excess power Q_ex(t) vs sorption artifact
    ax = axes[1, 1]
    ax.plot(t_min, sim_d1["Q_anom"], color=BLUE, lw=1.8, label=r"True $Q_{\mathrm{anom}}$ ($\mathrm{D_2O}$, $\mathcal{H}_1$)")
    ax.plot(t_min, artifact["Q_ex_without_sorp"], color=ORANGE, lw=1.2, alpha=0.85,
            label=r"$\mathcal{H}_0$ naive (no $P_{\mathrm{sorp}}$)")
    ax.plot(t_min, artifact["Q_ex_with_sorp"], color=GREEN, lw=1.2, alpha=0.85,
            label=r"$\mathcal{H}_0$ corrected (with $P_{\mathrm{sorp}}$)")
    ax.axhline(Q_DET_W, color=DARK, ls="--", lw=1.0, label=r"$Q_{\mathrm{det}}=0.15$ W ($3\sigma_Q$)")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Power (W)")
    ax.set_title("(d) Excess Power vs. Sorption-Enthalpy Artifact")
    ax.set_ylim(-0.25, 1.35)
    ax.legend(frameon=True, loc="upper right", fontsize=7.6)

    fig.tight_layout(h_pad=1.6, w_pad=1.8)
    _save_fig(fig, out_dir, "fig2_coupled_dynamics_control")


def plot_fig3_blind_falsification(falsif: dict[str, Any], out_dir: Path) -> None:
    """Fig 3: Control calibration residuals, blind Bayes factor separation, and parameter recovery."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.0))

    # (a) Stage A Joule heater control calibration fit
    ax = axes[0]
    ht = falsif["calibration"]["heater_trace"]
    t_h = ht["t"] / 60.0
    ax.plot(t_h, ht["T_meas_C"], ".", color=SKY, ms=2.0, alpha=0.5, label="Noisy $T$ data")
    ax.plot(t_h, ht["T_true_C"], color=DARK, lw=1.6, label="Recovered RC fit")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel(r"Temperature ($^\circ$C)")
    ax.set_title("(a) Blank Heater Calibration (Stage A)")
    ax.legend(frameon=True, loc="upper right")

    # (b) Stage B 2 ln B10 distribution across blind scenarios
    ax = axes[1]
    df_runs = falsif["df_runs"]
    order = ["H0_clean", "H0_artifact_no_sorp", "H2O_control", "H1_weak", "H1_strong"]
    short_labels = [
        r"$\mathcal{H}_0$" + "\nclean",
        r"$\mathcal{H}_0$" + "\nno sorp",
        r"$\mathrm{H_2O}$" + "\ncontrol",
        r"$\mathcal{H}_1$" + "\nweak",
        r"$\mathcal{H}_1$" + "\nstrong",
    ]
    palette = [GREEN, YELLOW, SKY, ORANGE, BLUE]
    sns.boxplot(
        data=df_runs, x="scenario", y="two_ln_B10", order=order,
        palette=palette, hue="scenario", legend=False, width=0.58, ax=ax,
        fliersize=2.5,
    )
    ax.set_yscale("symlog", linthresh=10.0)
    ax.set_ylim(-30.0, 3.0 * float(df_runs["two_ln_B10"].max()))
    ax.axhline(6.0, color="#990000", ls="--", lw=1.2, label=r"Strong evidence ($2\ln B_{10}=6$)")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(short_labels, fontsize=7.6)
    ax.set_xlabel("")
    ax.set_ylabel(r"$2 \ln B_{10}$ (marginal likelihood ratio)")
    ax.set_title(r"(b) Blind $\mathcal{H}_0$ vs. $\mathcal{H}_1$ Evidence")
    ax.legend(frameon=True, loc="upper left", fontsize=7.5)

    # (c) Recovered Q0_hat vs true Q0 across scenarios
    ax = axes[2]
    rng = np.random.default_rng(7)
    for scen, color, label in [
        ("H0_clean", GREEN, r"$\mathcal{H}_0$ clean"),
        ("H1_weak", ORANGE, r"$\mathcal{H}_1$ weak (0.45 W)"),
        ("H1_strong", BLUE, r"$\mathcal{H}_1$ strong (1.20 W)"),
    ]:
        sub = df_runs[df_runs["scenario"] == scen]
        xj = sub["q0_true_W"].to_numpy() + rng.normal(0.0, 0.025, size=len(sub))
        ax.scatter(xj, sub["q0_hat_W"], s=24, alpha=0.72, color=color, edgecolors="white", lw=0.4, label=label)
    ax.plot([0, 1.4], [0, 1.4], "k--", lw=1.0, label="Ideal 1:1")
    ax.axhline(Q_DET_W, color=GRAY, ls=":", lw=1.0, label=r"$Q_{\mathrm{det}}=0.15$ W")
    ax.set_xlabel(r"True $Q_0$ (W)")
    ax.set_ylabel(r"Inferred $\hat{Q}_0$ (W)")
    ax.set_title("(c) Blind Parameter Recovery")
    ax.set_xlim(-0.12, 1.42)
    ax.set_ylim(-0.05, 1.65)
    ax.legend(frameon=True, loc="upper left", fontsize=7.5)

    fig.tight_layout(w_pad=1.6)
    _save_fig(fig, out_dir, "fig3_blind_falsification")


def plot_fig4_sobol_sensitivity_paradox(sens: dict[str, Any], out_dir: Path) -> None:
    """Fig 4: Rank correlation vs Saltelli-Sobol ST (mean vs SD/fragility) + sigma_t sweep."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))

    # (a) Spearman correlation with mean Q_ex vs SD[Q_ex] total Sobol ST
    df_rk = sens["df_rank"].copy()
    df_s = sens["df_sobol"]
    sub_qm = df_s[df_s["output"] == "Q_ex_mean_E"].set_index("parameter")
    sub_sd = df_s[df_s["output"] == "Q_ex_mean_SD"].set_index("parameter")

    labels_map = {
        "k_abs_0": r"$k_{\mathrm{abs},0}$",
        "k_des_0": r"$k_{\mathrm{des},0}$",
        "k_pass_ox": r"$k_{\mathrm{pass,ox}}$",
        "k_def_phase": r"$k_{\mathrm{def,phase}}$",
        "UA": r"$UA$",
        "j_on": r"$j_{\mathrm{on}}$",
        "c_crit": r"$c_{\mathrm{crit}}$",
        "sigma_t": r"$\sigma_t$",
    }
    order = df_rk.reindex(df_rk["spearman_Q_ex_mean"].abs().sort_values(ascending=True).index)["parameter"].tolist()
    y = np.arange(len(order))

    ax = axes[0]
    vals_p = [df_rk.set_index("parameter").loc[p, "pearson_Q_ex_mean"] for p in order]
    vals_s = [df_rk.set_index("parameter").loc[p, "spearman_Q_ex_mean"] for p in order]
    h = 0.36
    ax.barh(y - h / 2, vals_p, height=h, color=BLUE, label="Pearson")
    ax.barh(y + h / 2, vals_s, height=h, color=ORANGE, label="Spearman")
    ax.axvline(0.0, color=DARK, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([labels_map[p] for p in order])
    ax.set_xlabel(r"Correlation with $\bar{Q}_{\mathrm{ex}}$")
    ax.set_title("(a) Mean-Output Correlation Ranking")
    ax.legend(frameon=True, loc="lower right", fontsize=7.6)

    # (b) Sobol Total Index ST: E[Q_ex] vs SD[Q_ex] (resolving sigma_t paradox)
    ax = axes[1]
    order_sd = sub_sd["ST"].sort_values(ascending=True).index.tolist()
    ys = np.arange(len(order_sd))
    st_qm = [max(0.0, float(sub_qm.loc[p, "ST"])) for p in order_sd]
    st_sd = [max(0.0, float(sub_sd.loc[p, "ST"])) for p in order_sd]
    ax.barh(ys - h / 2, st_qm, height=h, color=BLUE, label=r"$S_T$ on $\mathbb{E}[\bar{Q}_{\mathrm{ex}}]$")
    ax.barh(ys + h / 2, st_sd, height=h, color=PURPLE, label=r"$S_T$ on $\mathrm{SD}[\bar{Q}_{\mathrm{ex}}]$")
    ax.set_yticks(ys)
    ax.set_yticklabels([labels_map[p] for p in order_sd])
    ax.set_xlabel(r"Saltelli–Sobol total index $S_T$")
    ax.set_title(r"(b) Resolving the $\sigma_t$ Paradox")
    ax.legend(frameon=True, loc="lower right", fontsize=7.4)

    # (c) Controlled timing-jitter sweep on both sides of the crossing boundary
    ax = axes[2]
    df_j = sens["df_jitter"]
    ax2 = ax.twinx()
    for reg, color, ls, lbl in [
        ("near_boundary", ORANGE, "-", "just below boundary"),
        ("above_boundary", PURPLE, "-", "just above"),
        ("robust", GREEN, "--", "far above"),
    ]:
        sub = df_j[df_j["regime"] == reg]
        ax.plot(sub["sigma_t_s"], sub["P_cross"], "o", ls=ls, color=color, lw=1.8, ms=4.5, label=f"$P_{{\\mathrm{{cross}}}}$ ({lbl})")
        ax2.plot(sub["sigma_t_s"], sub["Q_ex_mean_SD"] * 1000.0, "s", ls=":", color=color, lw=1.3, ms=3.8, alpha=0.85, label=f"SD ({lbl})")
    ax.set_xlabel(r"Pulse-edge timing jitter $\sigma_t$ (s)")
    ax.set_ylabel(r"Crossing probability $P_{\mathrm{cross}}$")
    ax2.set_ylabel(r"$\mathrm{SD}[\bar{Q}_{\mathrm{ex}}]$ (mW)", color=GRAY)
    ax2.spines["top"].set_visible(False)
    ax.set_ylim(-0.05, 1.08)
    ax.set_title(r"(c) Stress Test vs. Timing Jitter $\sigma_t$")
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6.9)

    fig.tight_layout(w_pad=1.7)
    _save_fig(fig, out_dir, "fig4_sobol_sensitivity_paradox")


def plot_fig5_cooling_and_operational_window(
    sens: dict[str, Any],
    opt: dict[str, Any],
    out_dir: Path,
) -> None:
    """Fig 5: Controlled UA cooling sweep + 2D (duty, period) operational window with optimization stages."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # (a) Controlled ceteris-paribus cooling sweep vs MC scatter
    ax = axes[0]
    df_mc = sens["df_mc"]
    df_c = sens["df_cooling"]
    ax.scatter(df_mc["UA"], df_mc["T_max_C"], s=14, alpha=0.35, color=SKY, label="MC cloud (all params vary)")
    ax.plot(df_c["UA_W_per_K"], df_c["T_max_C_E"], "o-", color=BLUE, lw=2.0, ms=4.0, label="Ceteris-paribus $UA$ sweep")
    ax.axhline(T_SAFE_MAX_C, color="#990000", ls=":", lw=1.2, label=r"Boiling margin ($85\,^\circ$C)")
    ax.set_xlabel(r"Thermal conductance $UA$ ($\mathrm{W\,K^{-1}}$)")
    ax.set_ylabel(r"Peak temperature $T_{\max}$ ($^\circ$C)")
    ax.set_title("(a) Controlled Cooling Response vs. MC Scatter")
    ax.legend(frameon=True, loc="upper right", fontsize=7.8)

    # (b) 2D (duty, period) operational window heatmap of P_cross
    ax = axes[1]
    d_vals = opt["duty_vals"]
    p_vals = opt["period_vals"]
    pc_mat = opt["P_cross_mat"]
    tm_mat = opt["T_max_mat"]

    D, P = np.meshgrid(d_vals, p_vals)
    im = ax.pcolormesh(D, P, pc_mat, shading="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"Crossing probability $P_{\mathrm{cross}}$")

    # Overlay thermal safety contour if it crosses the grid
    if np.min(tm_mat) < T_SAFE_MAX_C < np.max(tm_mat):
        cs = ax.contour(D, P, tm_mat, levels=[T_SAFE_MAX_C], colors=["#FF4444"], linewidths=1.8, linestyles="--")
        ax.clabel(cs, fmt=r"$85\,^\circ$C", fontsize=8)

    # Overlay the 3 optimization stages
    markers = [("v", ORANGE, "Sub-threshold"), ("s", "#FFFFFF", "Det. opt."), ("*", YELLOW, "Robust opt.")]
    for row, (mk, col, lbl) in zip(opt["df_stages"].to_dict(orient="records"), markers):
        ax.scatter(row["duty"], row["period_s"], marker=mk, s=110 if mk == "*" else 70,
                   color=col, edgecolors=DARK, lw=1.0, zorder=5, label=lbl)

    ax.set_xlabel(r"Pulse duty cycle $d$")
    ax.set_ylabel(r"Pulse period $\tau$ (s)")
    ax.set_title(r"(b) Operational Window $(d, \tau)$ ($\sigma_t=10$ s)")
    ax.legend(frameon=True, loc="upper right", fontsize=7.6)

    fig.tight_layout(w_pad=2.0)
    _save_fig(fig, out_dir, "fig5_cooling_and_operational_window")


def plot_fig6_correlation_matrix(sens: dict[str, Any], out_dir: Path) -> None:
    """Fig 6: Clean parameter-to-observable Spearman correlation heatmap."""
    _apply_style()
    corr = sens["spearman_mat"].copy()
    row_labels = {
        "k_abs_0": r"$k_{\mathrm{abs},0}$",
        "k_des_0": r"$k_{\mathrm{des},0}$",
        "k_pass_ox": r"$k_{\mathrm{pass,ox}}$",
        "k_def_phase": r"$k_{\mathrm{def,phase}}$",
        "UA": r"$UA$",
        "j_on": r"$j_{\mathrm{on}}$",
        "c_crit": r"$c_{\mathrm{crit}}$",
        "sigma_t": r"$\sigma_t$",
    }
    col_labels = {
        "Q_ex_mean": r"$\bar{Q}_{\mathrm{ex}}$",
        "Q_ex_max": r"$Q_{\mathrm{ex},\max}$",
        "T_max_C": r"$T_{\max}$",
        "c_max": r"$c_{\max}$",
        "Df_final": r"$D_{f,\mathrm{end}}$",
        "theta_pass_final": r"$\theta_{\mathrm{pass,end}}$",
        "crossed": r"$\mathbf{1}_{\mathrm{cross}}$",
    }
    corr.index = [row_labels.get(i, i) for i in corr.index]
    corr.columns = [col_labels.get(c, c) for c in corr.columns]

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0.0, vmin=-1.0, vmax=1.0,
        linewidths=0.6, linecolor="white", cbar_kws={"label": "Spearman rank correlation"},
        ax=ax,
    )
    ax.set_title("Parameter-to-Observable Correlation Structure (Unified SI Model)")
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig6_correlation_matrix")
