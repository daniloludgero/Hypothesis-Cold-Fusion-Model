"""Run practical identifiability study (FIM channel ablation + Profile Likelihoods).

Usage:
    python3 scripts/run_identifiability.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis_tables import write_identifiability_table

from pdd_model.identifiability import (
    CHI2_95_1DOF,
    PARAM_LABELS,
    PARAM_NAMES,
    run_identifiability_suite,
)


def _plot_fig9_identifiability(res: dict, out_stem: Path) -> None:
    """Save 2x3 publication-quality figure for Profile Likelihoods and FIM diagnostics."""
    pl = res["profile_likelihoods"]
    df_ab = res["df_ablation"]
    fim_full = res["fim_details"]["V_T_RR_pulsed"]

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), constrained_layout=True)

    # Top row (a-c): Profile likelihoods vs quadratic FIM approximation
    panel_tags = ["(a)", "(b)", "(c)"]
    for idx, nm in enumerate(PARAM_NAMES):
        ax = axes[0, idx]
        pr = pl["profiles"][nm]
        grid = np.asarray(pr["grid_log10"], dtype=float)
        d_chi2 = np.asarray(pr["delta_chi2"], dtype=float)
        th_mle = pr["theta_mle_log10"]
        th_true = pr["theta_true_log10"]
        sd_fim = fim_full["sd_log10"][nm]

        # Quadratic FIM approximation: Delta chi^2 ~ ((theta - theta_mle) / sd_fim)^2
        g_fine = np.linspace(grid[0], grid[-1], 200)
        q_fim = ((g_fine - th_mle) / max(sd_fim, 1.0e-12)) ** 2

        ax.plot(grid - th_mle, d_chi2, color="#0072B2", lw=2.0, marker="o", ms=3.5, label="Profile likelihood")
        ax.plot(g_fine - th_mle, q_fim, color="#D55E00", lw=1.3, ls="--", label="Quadratic FIM")
        ax.axhline(CHI2_95_1DOF, color="#009E73", lw=1.1, ls=":", label=r"95% CI ($\Delta\chi^2=3.84$)")
        ax.axvline(th_true - th_mle, color="black", lw=0.9, ls="-.", label="True value")

        y_top = max(12.0, min(40.0, float(np.nanmax(d_chi2)) * 1.15))
        ax.set_ylim(-0.3, y_top)
        ax.set_xlabel(rf"$\Delta \log_{{10}}$ {PARAM_LABELS[nm]}")
        ax.set_ylabel(r"$\Delta \chi^2_{\mathrm{PL}}$")
        ci_pct = pr["ci95_pl_rel_pct_half"]
        ci_str = f"±{ci_pct:.2f}%" if np.isfinite(ci_pct) else "unbounded"
        ax.set_title(f"{panel_tags[idx]} {PARAM_LABELS[nm]} (95% PL: {ci_str})")
        if idx == 0:
            ax.legend(frameon=False, fontsize=7.8, loc="upper center")
        ax.grid(alpha=0.25)

    # (d) Cramér-Rao RSE (%) across channel subsets & pulsed vs DC (log scale)
    ax = axes[1, 0]
    designs = df_ab["design"].tolist()
    short_labels = ["T only", "V only", "R/R0 only", "T+R/R0", "V+T+R/R0\n(DC)", "V+T+R/R0\n(Pulsed)"]
    x = np.arange(len(designs))
    w = 0.25
    colors = ["#0072B2", "#E69F00", "#CC79A7"]
    for k, (col, nm) in enumerate([
        ("rse_k_abs_0_pct", "k_abs_0"),
        ("rse_k_des_0_pct", "k_des_0"),
        ("rse_k_pass_ox_pct", "k_pass_ox"),
    ]):
        vals = np.clip(df_ab[col].to_numpy(dtype=float), 1.0e-3, 1.0e4)
        ax.bar(x + (k - 1) * w, vals, width=w, color=colors[k], label=PARAM_LABELS[nm])
    ax.set_yscale("log")
    ax.axhline(10.0, color="black", lw=0.8, ls=":", label="10% RSE guide")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.8)
    ax.set_ylabel("Cramér-Rao RSE (%) [log]")
    ax.set_title("(d) Sensor ablation & pulsed vs. DC")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # (e) Per-channel fractional Fisher information share (V+T+R/R0 pulsed)
    ax = axes[1, 1]
    shares = fim_full["channel_info_share"]
    ch_list = ["V", "T_K", "R_R0"]
    ch_labels = [r"$V(t)$", r"$T(t)$", r"$R/R_0(t)$"]
    ch_cols = ["#E69F00", "#D55E00", "#0072B2"]
    xp = np.arange(len(PARAM_NAMES))
    bottom = np.zeros(len(PARAM_NAMES))
    for ch, ch_lab, ch_c in zip(ch_list, ch_labels, ch_cols):
        vals = np.array([100.0 * shares[ch][nm] for nm in PARAM_NAMES])
        ax.bar(xp, vals, bottom=bottom, width=0.52, color=ch_c, label=ch_lab)
        bottom += vals
    ax.set_xticks(xp)
    ax.set_xticklabels([PARAM_LABELS[nm] for nm in PARAM_NAMES], fontsize=9.0)
    ax.set_ylabel("Diagonal FIM share (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(e) Information source by sensor")
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # (f) Posterior parameter correlation matrix (V+T+R/R0 pulsed)
    ax = axes[1, 2]
    corr = np.asarray(fim_full["CORR"], dtype=float)
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Posterior corr.")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    tick_labs = [PARAM_LABELS[nm] for nm in PARAM_NAMES]
    ax.set_xticklabels(tick_labs, fontsize=9.0)
    ax.set_yticklabels(tick_labs, fontsize=9.0)
    for r in range(3):
        for c in range(3):
            txt_c = "white" if abs(corr[r, c]) > 0.55 else "black"
            ax.text(c, r, f"{corr[r, c]:+.2f}", ha="center", va="center", color=txt_c, fontsize=9.5, fontweight="bold")
    ax.set_title(f"(f) Collinearity ($\\kappa(\\mathrm{{FIM}})={fim_full['condition_number']:.1f}$)")

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    out_dir = ROOT / "results" / "identifiability"
    fig_dir = ROOT / "paper" / "figures"

    print("[Identifiability] Running FIM ablation (6 designs) + Profile Likelihoods (V, T, R/R0)...")
    res = run_identifiability_suite(isotope="H", stride_s=20.0, n_grid=13, seed=2026, output_dir=out_dir)

    write_identifiability_table(res["df_ablation"])
    fig_stem = fig_dir / "fig9_practical_identifiability"
    _plot_fig9_identifiability(res, fig_stem)
    elapsed = time.perf_counter() - t0

    s = res["summary"]
    print(f"Done in {elapsed:.1f} s!")
    print(f"  - Pulsed V+T+R/R0 cond(FIM) = {s['pulsed_cond_FIM']:.2f} vs Steady DC cond(FIM) = {s['steady_DC_cond_FIM']:.2f} "
          f"(ratio DC/Pulsed = {s['pulsed_vs_DC_cond_ratio']:.2f}x)")
    print("  - Pulsed V+T+R/R0 Cramér-Rao RSE (%) & VIF:")
    for nm in PARAM_NAMES:
        print(f"      {nm:10s}: RSE = {s['pulsed_rse_pct'][nm]:6.3f}%, VIF = {s['pulsed_vif'][nm]:5.2f}, "
              f"PL 95% CI = ±{s['profile_likelihood_ci95_rel_pct_half'][nm]:.3f}% [{s['profile_likelihood_status'][nm]}]")
    print(f"  - Saved figure: {fig_stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
