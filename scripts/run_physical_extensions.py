"""Run v1.5 physical extensions:
  (A) 1D cylindrical radial parallel-conductance R/R0 coupling & naive inversion bias
  (B) 5-parameter practical identifiability with free nuisance parameters (eta_rec, dUA_dmL)

Outputs:
  - results/extensions/physical_extensions_summary.json
  - results/extensions/radial_rr_shunting.csv
  - results/extensions/identifiability_5param_ablation.csv
  - paper/tables/table_physical_extensions.tex
  - paper/figures/fig11_physical_extensions.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pdd_model.identifiability import (
    CHI2_95_1DOF,
    EXTENDED_PARAM_NAMES,
    compute_extended_identifiability_analysis,
)
from pdd_model.radial_diffusion import simulate_radial_1d

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "extensions"
FIG_DIR = REPO_ROOT / "paper" / "figures"
TAB_DIR = REPO_ROOT / "paper" / "tables"


def run_extensions() -> dict[str, Any]:
    # --- Extension A: 1D Radial parallel-conductance R/R0 across radii ---
    radii_mm = (0.25, 0.50, 1.00, 1.50, 2.00)
    radial_runs: dict[float, dict[str, Any]] = {}
    radial_rows: list[dict[str, Any]] = []
    for r_mm in radii_mm:
        res = simulate_radial_1d(R_pd=r_mm * 1.0e-3, n_r=28, isotope="D", hypothesis="H1", seed=2026)
        radial_runs[r_mm] = res
        s = res["summary"]
        radial_rows.append({
            "R_pd_mm": r_mm,
            "tau_D_298K_s": s["tau_D_298K_s"],
            "grad_c_max": s["grad_c_max"],
            "RR_peak_bulk": s["RR_peak_bulk"],
            "RR_peak_parallel": s["RR_peak_parallel"],
            "max_abs_RR_diff": s["max_abs_RR_diff"],
            "max_abs_c_inversion_bias": s["max_abs_c_inversion_bias"],
            "final_c_inversion_bias": s["final_c_inversion_bias"],
            "rmse_c_inversion_bias": s["rmse_c_inversion_bias"],
        })
    df_radial = pd.DataFrame(radial_rows)

    # --- Extension B: 5-parameter practical identifiability (eta_rec & dUA/dmL free) ---
    ext_id = compute_extended_identifiability_analysis(isotope="H", stride_s=20.0, n_grid=11, seed=2026)

    f3 = ext_id["fim_3p_baseline"]
    f5p = ext_id["fim_5p_pulsed"]
    f5dc = ext_id["fim_5p_dc"]
    f5t = ext_id["fim_5p_t_only"]

    id_rows = [
        {
            "design": "3-param Pulsed V+T+R/R0 (fixed nuisances)",
            "cond_FIM": f3["condition_number"],
            "rse_k_abs_0_pct": f3["rse_pct"]["k_abs_0"],
            "rse_k_des_0_pct": f3["rse_pct"]["k_des_0"],
            "rse_k_pass_ox_pct": f3["rse_pct"]["k_pass_ox"],
            "se_eta_rec": float("nan"),
            "se_dUA_dmL_mW_K_mL": float("nan"),
            "vif_eta_rec": float("nan"),
            "vif_dUA_dmL": float("nan"),
        },
        {
            "design": "5-param Pulsed V+T+R/R0 (eta_rec, dUA/dmL free)",
            "cond_FIM": f5p["condition_number"],
            "rse_k_abs_0_pct": f5p["phys_se"]["k_abs_0_rse_pct"],
            "rse_k_des_0_pct": f5p["phys_se"]["k_des_0_rse_pct"],
            "rse_k_pass_ox_pct": f5p["phys_se"]["k_pass_ox_rse_pct"],
            "se_eta_rec": f5p["phys_se"]["eta_rec_se"],
            "se_dUA_dmL_mW_K_mL": f5p["phys_se"]["dUA_dmL_se_mW_K_mL"],
            "vif_eta_rec": f5p["vif"]["eta_rec"],
            "vif_dUA_dmL": f5p["vif"]["dUA_dmL"],
        },
        {
            "design": "5-param Steady-DC V+T+R/R0 (eta_rec, dUA/dmL free)",
            "cond_FIM": f5dc["condition_number"],
            "rse_k_abs_0_pct": f5dc["phys_se"]["k_abs_0_rse_pct"],
            "rse_k_des_0_pct": f5dc["phys_se"]["k_des_0_rse_pct"],
            "rse_k_pass_ox_pct": f5dc["phys_se"]["k_pass_ox_rse_pct"],
            "se_eta_rec": f5dc["phys_se"]["eta_rec_se"],
            "se_dUA_dmL_mW_K_mL": f5dc["phys_se"]["dUA_dmL_se_mW_K_mL"],
            "vif_eta_rec": f5dc["vif"]["eta_rec"],
            "vif_dUA_dmL": f5dc["vif"]["dUA_dmL"],
        },
        {
            "design": "5-param Pulsed T-only (eta_rec, dUA/dmL free)",
            "cond_FIM": f5t["condition_number"],
            "rse_k_abs_0_pct": f5t["phys_se"]["k_abs_0_rse_pct"],
            "rse_k_des_0_pct": f5t["phys_se"]["k_des_0_rse_pct"],
            "rse_k_pass_ox_pct": f5t["phys_se"]["k_pass_ox_rse_pct"],
            "se_eta_rec": f5t["phys_se"]["eta_rec_se"],
            "se_dUA_dmL_mW_K_mL": f5t["phys_se"]["dUA_dmL_se_mW_K_mL"],
            "vif_eta_rec": f5t["vif"]["eta_rec"],
            "vif_dUA_dmL": f5t["vif"]["dUA_dmL"],
        },
    ]
    df_id = pd.DataFrame(id_rows)

    return {
        "df_radial": df_radial,
        "radial_runs": radial_runs,
        "df_id": df_id,
        "ext_id": ext_id,
    }


def _plot_figure(out: dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    radial_runs = out["radial_runs"]
    ext_id = out["ext_id"]
    f5p = ext_id["fim_5p_pulsed"]
    profs = ext_id["profiles_nuisance"]

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), dpi=220)
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Panel (a): R/R0_bulk vs R/R0_parallel for R_pd = 1.0 mm
    r1 = radial_runs[1.00]
    t_h = r1["t"] / 3600.0
    ax1.plot(t_h, r1["R_R0_bulk"], "--", color="#1f77b4", lw=1.5, label=f"Naive bulk $(R/R_0)(\\bar{{c}})$ (peak {r1['summary']['RR_peak_bulk']:.3f})")
    ax1.plot(t_h, r1["R_R0_parallel"], "-", color="#d62728", lw=1.8, label=f"Parallel shells $(R/R_0)_\\parallel$ (peak {r1['summary']['RR_peak_parallel']:.3f})")
    ax1.fill_between(t_h, r1["R_R0_parallel"], r1["R_R0_bulk"], color="#d62728", alpha=0.14, label=f"Shunting gap (max {r1['summary']['max_abs_RR_diff']:.3f})")
    ax1.set_title("(a) 1D Radial Parallel-Conductance $R/R_0$ ($R_{\\mathrm{Pd}}=1.0$ mm)")
    ax1.set_xlabel("Time $t$ [h]")
    ax1.set_ylabel("Resistance Ratio $R/R_0$")
    ax1.legend(loc="lower right", framealpha=0.92)
    ax1.grid(True, alpha=0.25)

    # Panel (b): Naive inversion bias across radii
    palette = {0.25: "#2ca02c", 0.50: "#1f77b4", 1.00: "#ff7f0e", 2.00: "#d62728"}
    for r_mm in (0.25, 0.50, 1.00, 2.00):
        rr = radial_runs[r_mm]
        ax2.plot(
            rr["t"] / 3600.0,
            rr["c_inversion_bias"],
            lw=1.5,
            color=palette[r_mm],
            label=f"$R={r_mm:.2f}$ mm (max {rr['summary']['max_abs_c_inversion_bias']:.3f})",
        )
    ax2.axhline(0.0, color="#444444", ls=":", lw=1.0)
    ax2.set_title("(b) Naive Uniform-Wire Inversion Bias $\\hat{c}_{\\mathrm{naive}} - \\bar{c}$")
    ax2.set_xlabel("Time $t$ [h]")
    ax2.set_ylabel("Loading Bias $\\Delta c$ [D/Pd]")
    ax2.legend(loc="upper right", framealpha=0.92)
    ax2.grid(True, alpha=0.25)

    # Panel (c): 5-parameter posterior correlation matrix (pulsed V+T+R/R0)
    corr = f5p["CORR"]
    labels = [r"$k_{\mathrm{abs},0}$", r"$k_{\mathrm{des},0}$", r"$k_{\mathrm{pass,ox}}$", r"$\eta_{\mathrm{rec}}$", r"$dUA/dmL$"]
    im = ax3.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax3.set_xticks(range(5))
    ax3.set_yticks(range(5))
    ax3.set_xticklabels(labels, rotation=22, ha="right")
    ax3.set_yticklabels(labels)
    for i in range(5):
        for j in range(5):
            val = corr[i, j]
            ax3.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(val) > 0.55 else "black")
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04, label="Posterior correlation $\\rho$")
    ax3.set_title(f"(c) 5-Param Posterior Correlations (Pulsed $V+T+R/R_0$)")

    # Panel (d): Nonlinear profile likelihoods for eta_rec and dUA/dmL (normalized by FIM SE)
    for pname, color, lab in (
        ("eta_rec", "#1f77b4", f"$\\eta_{{\\mathrm{{rec}}}}$ (SE={profs['eta_rec']['fim_sd']:.4f}, {profs['eta_rec']['status'].split('_')[1]})"),
        ("dUA_dmL", "#d62728", f"$dUA/dmL$ (SE={profs['dUA_dmL']['fim_sd']:.4f} mW/K/mL, {profs['dUA_dmL']['status'].split('_')[1]})"),
    ):
        pr = profs[pname]
        z = (np.asarray(pr["grid"]) - pr["mle"]) / max(pr["fim_sd"], 1.0e-12)
        ax4.plot(z, pr["delta_chi2"], "o-", color=color, lw=1.6, ms=4, label=lab)
    z_ref = np.linspace(-3.2, 3.2, 200)
    ax4.plot(z_ref, z_ref**2, "k--", lw=1.1, alpha=0.7, label="Quadratic FIM limit ($z^2$)")
    ax4.axhline(CHI2_95_1DOF, color="#666666", ls=":", lw=1.2, label="95% CI threshold ($\\Delta\\chi^2=3.84$)")
    ax4.set_xlim(-3.4, 3.4)
    ax4.set_ylim(-0.3, 12.0)
    ax4.set_title("(d) Nonlinear Profile Likelihoods of Free Nuisance Parameters")
    ax4.set_xlabel("Normalized Deviation $(\\theta - \\hat{\\theta}_{\\mathrm{MLE}}) / \\mathrm{SE}_{\\mathrm{FIM}}$")
    ax4.set_ylabel("$\\Delta\\chi^2(\\theta)$")
    ax4.legend(loc="upper center", framealpha=0.92, fontsize=7.0)
    ax4.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_physical_extensions.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig11_physical_extensions.png", bbox_inches="tight")
    plt.close(fig)


def _write_latex_table(df_radial: pd.DataFrame, df_id: pd.DataFrame) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Physical extensions (v1.5): (Top) 1D radial parallel-conductance $R/R_0$ peak flattening and naive uniform-wire loading inversion bias across cathode radii $R_{\mathrm{Pd}}$; (Bottom) 5-parameter extended practical identifiability jointly estimating $[k_{\mathrm{abs},0}, k_{\mathrm{des},0}, k_{\mathrm{pass,ox}}, \eta_{\mathrm{rec}}, dUA/dmL]$ under conventional $\mathcal{H}_0$ $\mathrm{H_2O}$ control dynamics ($dUA/dmL = 2.0\;\mathrm{mW\,K^{-1}\,mL^{-1}}$, $\dot{V}_{\mathrm{evap}}=1.8\;\mathrm{mL\,h^{-1}}$).}",
        r"\label{tab:physical_extensions}",
        r"\scriptsize",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textbf{Part A: 1D Radial Parallel-Conductance $R/R_0$ Shunting Bias ($n_r=28$, 2~h pulsed $\mathrm{D_2O}$)}} \\",
        r"\midrule",
        r"$R_{\mathrm{Pd}}$ [mm] & $\tau_D(298\,\mathrm{K})$ [s] & $\max|\Delta c|$ & $(R/R_0)_{\mathrm{bulk}}^{\max}$ & $(R/R_0)_{\parallel}^{\max}$ & $\max|\Delta(R/R_0)|$ & $\max|\hat{c}_{\mathrm{naive}}-\bar{c}|$ & $\mathrm{RMSE}(\Delta c)$ \\",
        r"\midrule",
    ]
    for _, r in df_radial.iterrows():
        lines.append(
            f"{r['R_pd_mm']:.2f} & {r['tau_D_298K_s']:.0f} & {r['grad_c_max']:.3f} & "
            f"{r['RR_peak_bulk']:.4f} & {r['RR_peak_parallel']:.4f} & {r['max_abs_RR_diff']:.4f} & "
            f"{r['max_abs_c_inversion_bias']:.4f} & {r['rmse_c_inversion_bias']:.4f} \\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{8}{l}{\textbf{Part B: 5-Parameter Extended Practical Identifiability (Free $\eta_{\mathrm{rec}}$ and $dUA/dmL$)}} \\",
        r"\midrule",
        r"Experimental Design & $\kappa(\mathrm{FIM})$ & RSE $k_{\mathrm{abs},0}$ [\%] & RSE $k_{\mathrm{des},0}$ [\%] & RSE $k_{\mathrm{pass,ox}}$ [\%] & SE $\eta_{\mathrm{rec}}$ & SE $\frac{dUA}{dmL}$ [$\frac{\mathrm{mW}}{\mathrm{K\,mL}}$] & VIF ($\eta_{\mathrm{rec}}, \frac{dUA}{dmL}$) \\",
        r"\midrule",
    ]
    for _, r in df_id.iterrows():
        des = str(r["design"]).replace("_", r"\_").replace("eta_rec", r"$\eta_{\mathrm{rec}}$")
        se_eta = "---" if pd.isna(r["se_eta_rec"]) else f"{r['se_eta_rec']:.4f}"
        se_dua = "---" if pd.isna(r["se_dUA_dmL_mW_K_mL"]) else f"{r['se_dUA_dmL_mW_K_mL']:.2f}"
        vifs = "---" if pd.isna(r["vif_eta_rec"]) else f"{r['vif_eta_rec']:.1f}, {r['vif_dUA_dmL']:.1f}"
        cond_s = f"{r['cond_FIM']:.2e}" if r["cond_FIM"] >= 1e4 else f"{r['cond_FIM']:.1f}"
        lines.append(
            f"{des} & {cond_s} & {r['rse_k_abs_0_pct']:.2f} & {r['rse_k_des_0_pct']:.2f} & "
            f"{r['rse_k_pass_ox_pct']:.2f} & {se_eta} & {se_dua} & {vifs} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    (TAB_DIR / "table_physical_extensions.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = run_extensions()
    df_radial = out["df_radial"]
    df_id = out["df_id"]
    ext_id = out["ext_id"]

    df_radial.to_csv(OUT_DIR / "radial_rr_shunting.csv", index=False)
    df_id.to_csv(OUT_DIR / "identifiability_5param_ablation.csv", index=False)

    summary = {
        "radial_rr_shunting": df_radial.to_dict(orient="records"),
        "identifiability_5param": df_id.to_dict(orient="records"),
        "corr_5param_pulsed": ext_id["fim_5p_pulsed"]["CORR"].tolist(),
        "vif_5param_pulsed": ext_id["fim_5p_pulsed"]["vif"],
        "profiles_nuisance": ext_id["profiles_nuisance"],
    }
    (OUT_DIR / "physical_extensions_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot_figure(out)
    _write_latex_table(df_radial, df_id)

    print("=== Extension A: 1D Radial Parallel R/R0 Shunting ===")
    print(df_radial.to_string(index=False))
    print("\n=== Extension B: 5-Param Identifiability (eta_rec, dUA/dmL free) ===")
    print(df_id.to_string(index=False))
    print("\nProfile Likelihood statuses:", {k: v["status"] for k, v in ext_id["profiles_nuisance"].items()})
    print("5-param pulsed correlation(eta_rec, dUA_dmL):", f"{ext_id['fim_5p_pulsed']['CORR'][3, 4]:+.4f}")


if __name__ == "__main__":
    main()
