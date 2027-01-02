"""Run 1D cylindrical radial diffusion study, lumped-limit convergence, and radius sweep.

Usage:
    python3 scripts/run_radial.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis_tables import write_radial_table

from pdd_model.model import ModelParams, PulseProtocol, simulate_single
from pdd_model.radial_diffusion import DiffusivityParams, simulate_radial_1d


def _plot_fig8_radial(
    rad_nom: dict,
    lumped_nom: dict,
    df_radius: pd.DataFrame,
    out_stem: Path,
) -> None:
    """Save 4-panel publication-quality figure for 1D radial diffusion in cylindrical Pd."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), constrained_layout=True)

    # (a) Space-time heatmap c(r/R, t)
    ax = axes[0, 0]
    t_min = rad_nom["t_snaps"] / 60.0
    r_n = rad_nom["r_norm"]
    im = ax.pcolormesh(t_min, r_n, rad_nom["c_snaps"].T, shading="auto", cmap="viridis", vmin=0.0, vmax=0.95)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"Local loading $c(r,t)$ (D/Pd)")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel(r"Normalized radius $r / R_{\mathrm{Pd}}$")
    ax.set_title(r"(a) Radial concentration field $c(r,t)$ ($R_{\mathrm{Pd}}=1.0$ mm)")

    # (b) Surface, bulk-average, core vs. lumped ODE
    ax = axes[0, 1]
    t_all_min = rad_nom["t"] / 60.0
    ax.plot(t_all_min, rad_nom["c_surf"], color="#D55E00", lw=1.7, label=r"Surface $c(R_{\mathrm{Pd}}, t)$")
    ax.plot(t_all_min, rad_nom["c_bar"], color="#0072B2", lw=1.7, label=r"Volume avg $\bar{c}(t)$ (1D FVM)")
    ax.plot(t_all_min, rad_nom["c_core"], color="#009E73", lw=1.5, ls="--", label=r"Core $c(0, t)$")
    ax.plot(t_all_min, lumped_nom["c"], color="black", lw=1.1, ls=":", label=r"Lumped v1.0 ($D \to \infty$)")
    ax.axhline(0.85, color="#CC79A7", lw=1.0, ls="-.", label=r"$c_{\mathrm{crit}} = 0.85$")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Loading (D/Pd)")
    ax.set_title("(b) Surface-to-core lag vs. lumped model")
    ax.legend(frameon=False, fontsize=8.0, loc="lower right")
    ax.grid(alpha=0.25)

    # (c) Radial snapshots at selected times
    ax = axes[1, 0]
    target_mins = [2, 10, 30, 60, 120]
    colors = ["#56B4E9", "#009E73", "#E69F00", "#0072B2", "#D55E00"]
    for tm, col in zip(target_mins, colors):
        idx = int(np.argmin(np.abs(t_min - tm)))
        ax.plot(r_n, rad_nom["c_snaps"][idx], color=col, lw=1.7, marker="o", ms=2.8, label=f"t = {t_min[idx]:.0f} min")
    ax.axhline(0.85, color="#CC79A7", lw=1.0, ls="-.")
    ax.set_xlabel(r"Normalized radius $r / R_{\mathrm{Pd}}$")
    ax.set_ylabel("Local loading $c(r)$ (D/Pd)")
    ax.set_title("(c) Radial loading profiles across the Pd rod")
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.grid(alpha=0.25)

    # (d) Local shell-integrated vs bulk-evaluated H1 power + radius effect
    ax = axes[1, 1]
    ax.plot(t_all_min, rad_nom["Q_anom_shell"], color="#D55E00", lw=1.5, label=r"Shell-integrated $Q_{\mathrm{anom,shell}}$")
    ax.plot(t_all_min, rad_nom["Q_anom_bulk"], color="#0072B2", lw=1.3, ls="--", label=r"Bulk-evaluated $Q_{\mathrm{anom,bulk}}(\bar{c})$")
    ax.axhline(0.15, color="black", lw=0.9, ls=":", label=r"$Q_{\mathrm{det}} = 0.15$ W")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel(r"Anomalous power channel (W)")
    ax.set_title("(d) Subsurface skin-window vs. bulk threshold")
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax.grid(alpha=0.25)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = ROOT / "results" / "radial"
    fig_dir = ROOT / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    p = ModelParams()
    u = PulseProtocol()
    print("[Radial 1/3] Running nominal 1D radial Pd-D (H1 & H0) and lumped v1.0 baseline...")
    rad_d1 = simulate_radial_1d(p, u, n_r=28, isotope="D", hypothesis="H1", seed=2026)
    rad_d0 = simulate_radial_1d(p, u, n_r=28, isotope="D", hypothesis="H0", seed=2026)
    lumped_d1 = simulate_single(p, u, isotope="D", hypothesis="H1", seed=2026)

    print("[Radial 2/3] Running diffusivity / lumped-limit convergence sweep...")
    conv_rows = []
    for scale in [0.25, 1.0, 5.0, 25.0, 1.0e3, 1.0e6]:
        r = simulate_radial_1d(p, u, diff_params=DiffusivityParams(scale=scale), n_r=24, isotope="D", hypothesis="H0", seed=2026)
        l0 = simulate_single(p, u, isotope="D", hypothesis="H0", seed=2026)
        diff_c_max = float(np.max(np.abs(r["c_bar"] - l0["c"])))
        conv_rows.append({
            "diff_scale": scale,
            "tau_D_298K_s": r["summary"]["tau_D_298K_s"],
            "c_surf_final": r["summary"]["c_surf_final"],
            "c_bar_final": r["summary"]["c_bar_final"],
            "c_core_final": r["summary"]["c_core_final"],
            "grad_c_max": r["summary"]["grad_c_max"],
            "max_abs_diff_vs_lumped_c": diff_c_max,
            "mass_balance_abs_err": r["summary"]["mass_balance_abs_err"],
            "energy_rel_err": r["summary"]["energy_rel_err"],
        })
    df_conv = pd.DataFrame(conv_rows)
    df_conv.to_csv(out_dir / "radial_lumped_convergence.csv", index=False)

    print("[Radial 3/3] Running cathode-radius sweep (0.25 mm -> 2.0 mm)...")
    rad_rows = []
    for r_mm in [0.25, 0.50, 1.00, 2.00]:
        r = simulate_radial_1d(p, u, R_pd=r_mm * 1.0e-3, n_r=24, isotope="D", hypothesis="H1", seed=2026)
        s = r["summary"]
        rad_rows.append({
            "R_pd_mm": r_mm,
            "tau_D_298K_s": s["tau_D_298K_s"],
            "c_surf_max": s["c_surf_max"],
            "c_bar_max": s["c_bar_max"],
            "c_core_max": s["c_core_max"],
            "grad_c_max": s["grad_c_max"],
            "Q_shell_mean_post_W": s["Q_shell_mean_post_W"],
            "Q_bulk_mean_post_W": s["Q_bulk_mean_post_W"],
            "T_max_C": s["T_max_C"],
        })
    df_radius = pd.DataFrame(rad_rows)
    df_radius.to_csv(out_dir / "radial_radius_sweep.csv", index=False)
    write_radial_table(df_radius)

    summary = {
        "nominal_H1": rad_d1["summary"],
        "nominal_H0": rad_d0["summary"],
        "lumped_c_max": float(lumped_d1["c_max"]),
        "fast_diff_limit_max_err_c": float(df_conv.iloc[-1]["max_abs_diff_vs_lumped_c"]),
    }
    with open(out_dir / "radial_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    fig_stem = fig_dir / "fig8_radial_diffusion"
    _plot_fig8_radial(rad_d1, lumped_d1, df_radius, fig_stem)

    s1 = rad_d1["summary"]
    print(f"Done! Nominal 1D radial (R=1.0 mm, n_r=28):")
    print(f"  - tau_D(298 K) = {s1['tau_D_298K_s']:.0f} s ({s1['tau_D_298K_s']/3600:.2f} h)")
    print(f"  - c_surf_final = {s1['c_surf_final']:.3f}, c_bar_final = {s1['c_bar_final']:.3f}, c_core_final = {s1['c_core_final']:.3f}")
    print(f"  - max radial gradient |c_s - c_0| = {s1['grad_c_max']:.3f}")
    print(f"  - Q_shell_mean_post = {s1['Q_shell_mean_post_W']:.3f} W vs Q_bulk_mean_post = {s1['Q_bulk_mean_post_W']:.3f} W")
    print(f"  - Mass balance abs err = {s1['mass_balance_abs_err']:.2e}, H0 energy rel err = {rad_d0['summary']['energy_rel_err']:.2e}")
    print(f"  - Fast-diffusion limit (scale=1e6) max |c_bar - c_lumped| = {summary['fast_diff_limit_max_err_c']:.2e}")
    print(f"  - Saved figure: {fig_stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
