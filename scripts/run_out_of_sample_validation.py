#!/usr/bin/env python3
"""Run partial out-of-calibration validation against independent open-access Pd-D / Pd-H data.

Outputs:
  - results/validation/out_of_sample_validation.json
  - results/validation/out_of_sample_point_checks.csv
  - results/validation/out_of_sample_sharpe2025_hysteresis.csv
  - paper/figures/fig12_out_of_sample_validation.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pdd_model.out_of_sample import run_out_of_sample_validation
from pdd_model.thermodynamics import (
    critical_point,
    equilibrium_pressure_bar,
    maxwell_coexistence,
    plateau_pressure_bar,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "validation"
FIG_DIR = ROOT / "paper" / "figures"


def _make_figure(res: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_n = res["neutron_360k"]
    df_sh = res["sharpe2025"]
    summary = res["summary"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=200)
    plt.rcParams.update({"font.size": 9})

    # Panel A: 360 K Pd-D isotherm vs Finger et al. (2022) in-situ neutron diffraction
    ax = axes[0]
    c_grid = np.linspace(0.002, 0.85, 500)
    p_maxwell = equilibrium_pressure_bar(c_grid, 360.0, isotope="D", use_maxwell=True)
    coex = maxwell_coexistence(360.0, isotope="D")
    ax.semilogy(c_grid, p_maxwell, color="#1f77b4", lw=2.0, label="Model Maxwell (360 K)")
    ax.errorbar(
        df_n["exp_value"],
        df_n["p_bar"],
        xerr=df_n["exp_sigma"],
        fmt="o",
        color="#d62728",
        ms=5.5,
        capsize=3,
        zorder=5,
        label="Finger et al. (2022) ILL D20",
    )
    ax.scatter(
        [coex["c_alpha"], coex["c_beta"]],
        [coex["p_plat_bar"], coex["p_plat_bar"]],
        marker="s",
        s=32,
        color="#1f77b4",
        zorder=4,
        label=f"Model $c_\\alpha, c_\\beta$ ({coex['c_alpha']:.3f}, {coex['c_beta']:.3f})",
    )
    ax.annotate(
        "High-$p$ $\\beta$ bias:\n+0.117 D/Pd (+18.7%)",
        xy=(0.626, 20.0),
        xytext=(0.30, 35.0),
        fontsize=7.5,
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fff5f5", "ec": "#d62728", "lw": 0.7},
    )
    ax.set_xlabel("Deuterium loading $c = \\mathrm{D/Pd}$")
    ax.set_ylabel("Equilibrium $p(\\mathrm{D_2})$ [bar]")
    ax.set_title("(a) Pd–D at 360 K vs. Neutron Diffraction", fontsize=9.5, fontweight="bold")
    ax.set_xlim(0.0, 0.85)
    ax.set_ylim(0.2, 80.0)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True)

    # Panel B: Sharpe (2025) absorption/desorption hysteresis bands vs model plateau
    ax = axes[1]
    for iso, col, lbl in (("D", "#d62728", "Pd–D"), ("H", "#1f77b4", "Pd–H")):
        sub = df_sh[df_sh["isotope"] == iso].sort_values("T_C")
        inv_T = 1000.0 / sub["T_K"].to_numpy()
        ax.fill_between(
            inv_T,
            sub["p_des_bar"],
            sub["p_abs_bar"],
            color=col,
            alpha=0.18,
            label=f"Sharpe (2025) {lbl} [des, abs]",
        )
        ax.semilogy(inv_T, sub["p_model_bar"], "-o", color=col, ms=4.0, lw=1.6, label=f"Model {lbl} Maxwell")
    ax.set_xlabel("$1000 / T$ [$\\mathrm{K}^{-1}$]")
    ax.set_ylabel("Plateau pressure [bar]")
    ax.set_title("(b) Van 't Hoff vs. Sharpe (2025) Hysteresis", fontsize=9.5, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True)

    # Panel C: Out-of-calibration relative error summary (exposing both agreements and biases)
    ax = axes[2]
    labels = [
        "Pd–D $c_\\beta$ (360 K)",
        "Pd–H $c_\\beta$ (293 K)",
        "Diff. $E_D$ (H)",
        "Diff. $E_D$ (D)",
        "Pd–D $c_\\alpha$ (360 K)",
        "Pd–D $\\beta$ (20 bar)",
        "Pd–H supercrit.\n(613 K, 7 bar)",
        "Pd–H $p_c$\n(568 K)",
    ]
    df_pts = res["point_checks"].set_index("id")
    vals = [
        float(df_pts.loc["finger2022_beta_coex_0.25MPa", "rel_err_pct"]),
        float(df_pts.loc["pmc6160979_beta_293K", "rel_err_pct"]),
        float(df_pts.loc["exp_Ea_H_in_Pd", "rel_err_pct"]),
        float(df_pts.loc["exp_Ea_D_in_Pd", "rel_err_pct"]),
        float(df_pts.loc["finger2022_alpha_coex_0.25MPa", "rel_err_pct"]),
        float(df_pts.loc["finger2022_beta_2.0MPa", "rel_err_pct"]),
        float(df_pts.loc["pmc6160979_supercritical_613K_7bar", "rel_err_pct"]),
        float(df_pts.loc["gillespie1936_pc_pdh", "rel_err_pct"]),
    ]
    colors = ["#2ca02c" if abs(v) <= 15.0 else "#d62728" for v in vals]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, vals, color=colors, alpha=0.85, height=0.62)
    ax.axvline(0.0, color="black", lw=0.9)
    ax.axvspan(-15.0, 15.0, color="#2ca02c", alpha=0.07)
    for i, v in enumerate(vals):
        offset = 1.8 if v >= 0 else -1.8
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, i, f"{v:+.1f}%", va="center", ha=ha, fontsize=7.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.set_xlabel("Model relative error vs. independent data [%]")
    ax.set_title("(c) Out-of-Calibration Error Audit", fontsize=9.5, fontweight="bold")
    ax.set_xlim(-25.0, 88.0)
    ax.grid(True, axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig12_out_of_sample_validation.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig12_out_of_sample_validation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


TAB_DIR = ROOT / "paper" / "tables"


def _write_latex_table(res: dict) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df_pts = res["point_checks"].set_index("id")
    s_f22 = res["summary"]["finger2022_360K"]
    s_sh = res["summary"]["sharpe2025_hysteresis"]

    def _row(label: str, iso: str, cond: str, exp_s: str, mod_s: str, err_s: str, note: str) -> str:
        return f"    {label} & {iso} & {cond} & {exp_s} & {mod_s} & {err_s} & {note} \\\\"

    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\caption{Partial out-of-calibration validation of equilibrium thermodynamics (\\texttt{thermodynamics.py}) and bulk diffusivity (\\texttt{radial\\_diffusion.py}) against curated literature values. Source transcription and independence require verification; Sharpe isotope labels are tentative. Normalized residuals use composition uncertainty only. These checks do not test pulsed electrochemical kinetics, gas recombination ($\\eta_{\\mathrm{rec}}$), or anomalous heat ($\\mathcal{H}_1$).}",
        "  \\label{tab:out_of_sample}",
        "  \\footnotesize",
        "  \\resizebox{\\textwidth}{!}{%",
        "  \\begin{tabular}{@{}lcccccc@{}}",
        "    \\toprule",
        "    Observable (source) & Iso. & Condition & Exp. & Model & Rel.\\ err. & Status \\\\",
        "    \\midrule",
        _row(
            "$x_{\\alpha,\\mathrm{coex}}$ (Finger 2022)",
            "D",
            "360~K, coex.",
            "$0.033 \\pm 0.004$",
            f"${float(df_pts.loc['finger2022_alpha_coex_0.25MPa', 'model_value']):.4f}$",
            f"${float(df_pts.loc['finger2022_alpha_coex_0.25MPa', 'rel_err_pct']):+.1f}\\%$",
            "$|z_c|<3$",
        ),
        _row(
            "$x_{\\beta,\\mathrm{coex}}$ (Finger 2022)",
            "D",
            "360~K, coex.",
            "$0.560 \\pm 0.005$",
            f"${float(df_pts.loc['finger2022_beta_coex_0.25MPa', 'model_value']):.4f}$",
            f"${float(df_pts.loc['finger2022_beta_coex_0.25MPa', 'rel_err_pct']):+.1f}\\%$",
            "$|z_c|<3$",
        ),
        _row(
            "$x_{\\alpha}$ (Finger 2022)",
            "D",
            "360~K, 0.85~bar",
            "$0.024 \\pm 0.002$",
            f"${float(df_pts.loc['finger2022_alpha_0.085MPa', 'model_value']):.4f}$",
            f"${float(df_pts.loc['finger2022_alpha_0.085MPa', 'rel_err_pct']):+.1f}\\%$",
            "Discrepancy",
        ),
        _row(
            "$x_{\\beta}$ high-$p$ (Finger 2022)",
            "D",
            "360~K, 20~bar",
            "$0.626 \\pm 0.006$",
            f"${float(df_pts.loc['finger2022_beta_2.0MPa', 'model_value']):.4f}$",
            f"${float(df_pts.loc['finger2022_beta_2.0MPa', 'rel_err_pct']):+.1f}\\%$",
            "Discrepancy",
        ),
        _row(
            "Coex.\\ $p$ abs.\\ vs.\\ eq.",
            "D",
            "360~K",
            f"${s_f22['exp_absorption_coex_p_bar']:.2f}$~bar",
            f"${s_f22['model_p_plat_bar']:.3f}$~bar",
            f"${s_f22['absorption_over_maxwell_ratio']:.2f}\\times$",
            "Abs. vs. eq.",
        ),
        _row(
            "Hysteresis band (Sharpe 2025)",
            "D / H",
            "20--120\\,$^\\circ$C",
            "6 temps",
            f"{int(round(6*s_sh['D_fraction_in_hysteresis_band']))}/6 ; {int(round(6*s_sh['H_fraction_in_hysteresis_band']))}/6",
            f"${s_sh['D_mean_abs_err_vs_geomid_pct']:.1f}\\%$ ; ${s_sh['H_mean_abs_err_vs_geomid_pct']:.1f}\\%$",
            "D in ; H above",
        ),
        _row(
            "Critical $p_c$ (Gillespie 1936)",
            "H",
            "critical points",
            "$20.06$~bar",
            f"${float(df_pts.loc['gillespie1936_pc_pdh', 'model_value']):.2f}$~bar",
            f"${float(df_pts.loc['gillespie1936_pc_pdh', 'rel_err_pct']):+.1f}\\%$",
            "Discrepancy",
        ),
        _row(
            "$c_{\\alpha}$ (PMC6160979)",
            "H", "293.15~K", "$0.008$",
            f"${float(df_pts.loc['pmc6160979_alpha_293K', 'model_value']):.4f}$",
            f"${float(df_pts.loc['pmc6160979_alpha_293K', 'rel_err_pct']):+.1f}\\%$",
            "Discrepancy",
        ),
        _row(
            "Supercrit.\\ $c$ (PMC6160979)",
            "H",
            "613~K, 7~bar",
            "$\\approx 0.020$",
            f"${float(df_pts.loc['pmc6160979_supercritical_613K_7bar', 'model_value']):.4f}$",
            f"${float(df_pts.loc['pmc6160979_supercritical_613K_7bar', 'rel_err_pct']):+.1f}\\%$",
            "Discrepancy",
        ),
        _row(
            "Diff.\\ barrier $E_D$ (Kimizuka 2018)",
            "H / D",
            "298.15~K",
            "$0.230$ / $0.206$~eV",
            f"${float(df_pts.loc['exp_Ea_H_in_Pd', 'model_value']):.4f}$ / ${float(df_pts.loc['exp_Ea_D_in_Pd', 'model_value']):.4f}$~eV",
            f"${float(df_pts.loc['exp_Ea_H_in_Pd', 'rel_err_pct']):+.1f}\\%$ / ${float(df_pts.loc['exp_Ea_D_in_Pd', 'rel_err_pct']):+.1f}\\%$",
            "Within 5\\%",
        ),
        "    \\bottomrule",
        "  \\end{tabular}}",
        "\\end{table}",
        "",
    ]
    (TAB_DIR / "table_out_of_sample.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    res = run_out_of_sample_validation(output_dir=OUT_DIR)
    _make_figure(res)
    _write_latex_table(res)
    print(json.dumps(res["summary"], indent=2))
    print("\nPoint checks:")
    print(
        res["point_checks"][
            ["id", "isotope", "T_K", "observable", "exp_value", "model_value", "rel_err_pct", "status"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
