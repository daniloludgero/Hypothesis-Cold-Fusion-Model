"""Radial transport: numerical convergence, cathode radius, and adequacy of the lumped model.

Usage:
    python3 scripts/run_radial.py
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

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

from scripts.analysis_tables import write_adequacy_table, write_radial_table

from pdd_model.falsification import calibrate_layer1_from_controls, evaluate_stage_b_case
from pdd_model.model import ModelParams, PulseProtocol, simulate_single, with_cathode_radius
from pdd_model.radial_diffusion import simulate_radial_1d


def _plot_fig8_radial(
    rad_nom: dict,
    lumped_nom: dict,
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
    ax.plot(t_all_min, rad_nom["c_bar"], color="#0072B2", lw=1.7, label=r"Volume mean $\bar{c}(t)$")
    ax.plot(t_all_min, rad_nom["c_core"], color="#009E73", lw=1.5, ls="--", label=r"Core $c(0, t)$")
    ax.plot(t_all_min, lumped_nom["c"], color="black", lw=1.1, ls=":", label=r"Lumped model ($D \to \infty$)")
    ax.axhline(0.85, color="#CC79A7", lw=1.0, ls="-.", label=r"$c_{\mathrm{crit}} = 0.85$")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Loading (D/Pd)")
    ax.set_title("(b) Surface, mean and core loading")
    ax.set_ylim(0.0, 1.45)
    ax.legend(framealpha=0.95, fontsize=8.0, loc="upper left", ncol=2)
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
    ax.set_title("(c) Radial loading profiles")
    ax.set_ylim(0.0, 1.3)
    ax.legend(framealpha=0.95, fontsize=8.2, loc="upper left", ncol=2)
    ax.grid(alpha=0.25)

    # (d) Local shell-integrated vs bulk-evaluated H1 power + radius effect
    ax = axes[1, 1]
    ax.plot(t_all_min, rad_nom["Q_anom_shell"], color="#D55E00", lw=1.5, label="Radial model, source evaluated in each shell")
    ax.plot(t_all_min, rad_nom["Q_anom_bulk"], color="#0072B2", lw=1.3, ls="--", label="Radial model, source evaluated at mean loading")
    ax.plot(t_all_min, lumped_nom["Q_anom"], color="black", lw=1.1, ls=":", label="Lumped model")
    ax.axhline(0.15, color="#CC79A7", lw=0.9, ls="-.", label=r"$Q_{\mathrm{det}} = 0.15$ W")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Source power (W)")
    ax.set_title("(d) Source power under $\\mathcal{H}_1$")
    ax.set_ylim(0.0, 1.5)
    ax.legend(framealpha=0.95, fontsize=8.2, loc="upper left")
    ax.grid(alpha=0.25)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _adequacy_case(job: tuple) -> dict:
    """Stage B detections on a radial plant for one fitted model and source amplitude."""
    label, p_cal, plant, q0, n_rep = job
    res = evaluate_stage_b_case(p_cal, replace(plant, Q0=q0), plant, PulseProtocol(), hypothesis="H1" if q0 else "H0",
                                rules=("paired",), n_replicates=n_rep)["paired"]
    return {
        "inference": label, "q0_true_W": q0, "n_replicates": n_rep,
        "detection_rate": float(np.mean([d["detected_H1"] for d in res])),
        "q0_hat_mean_W": float(np.mean([d["q0_hat_W"] for d in res])),
        "median_2lnB10": float(np.median([d["two_ln_B10"] for d in res])),
        "median_loglik_H1": float(np.median([d["ll1"] for d in res])),
    }


def _calibrate(n_shells: int) -> dict:
    base = ModelParams()
    plant = replace(base, C_th=base.C_th * 1.05, UA=base.UA * 0.96, k_abs_0=base.k_abs_0 * 1.06, k_des_0=base.k_des_0 * 0.94)
    return {"plant": plant, **calibrate_layer1_from_controls(plant, PulseProtocol(), fit_shells=n_shells)}


def lumped_adequacy(pool: ProcessPoolExecutor, n_rep: int = 25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyse a radial cell with a lumped and with a radial model, both calibrated on its controls."""
    fits = dict(zip(("Lumped", "Radial"), pool.map(_calibrate, (1, ModelParams().n_shells))))
    cal_rows, jobs = [], []
    for label, fit in fits.items():
        cal_rows.append({"inference": label, **{k: fit[k] for k in (
            "k_abs_0_rel_err_pct", "k_des_0_rel_err_pct", "h2o_rr_rmse", "h2o_T_rmse_K")}})
        p_cal = replace(fit["calibrated_params"], n_shells=1) if label == "Lumped" else fit["calibrated_params"]
        jobs += [(label, p_cal, fit["plant"], q0, n_rep) for q0 in (0.0, 0.45, 1.20)]
    return pd.DataFrame(cal_rows), pd.DataFrame(list(pool.map(_adequacy_case, jobs)))


def _convergence_run(job: tuple[int, float, float]) -> dict:
    n_shells, dt, d_scale = job
    p = ModelParams(n_shells=n_shells, dt=dt, D_scale=d_scale)
    r = simulate_single(p, PulseProtocol())
    return {"n_shells": n_shells, "dt_s": dt, "D_scale": d_scale, "Q_mean_2nd_hour_W": r["Q_ex_mean"],
            "t_crit_s": r["t_crit"], "c_mean_max": r["c_max"], "c_surf_max": float(r["c_surf"].max()),
            "T_max_C": r["T_max_C"], "energy_rel_err": r["energy_rel_err"],
            "max_gradient": float(np.max(np.abs(r["c_surf"] - r["c_core"])))}


def _radius_run(r_mm: float) -> dict:
    s = simulate_radial_1d(R_pd=r_mm * 1.0e-3)["summary"]
    lumped = simulate_single(replace(with_cathode_radius(ModelParams(), r_mm * 1.0e-3), n_shells=1), PulseProtocol())
    return {"R_pd_mm": r_mm, **{k: s[k] for k in ("tau_D_298K_s", "c_surf_max", "c_bar_max", "c_core_max", "grad_c_max",
            "Q_shell_mean_post_W", "Q_bulk_mean_post_W")}, "Q_lumped_mean_post_W": lumped["Q_ex_mean"], "T_max_C": s["T_max_C"]}


def main() -> None:
    out_dir = ROOT / "results" / "radial"
    fig_dir = ROOT / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    p = ModelParams()
    u = PulseProtocol()
    rad_d1 = simulate_radial_1d(p, u, hypothesis="H1")
    rad_d0 = simulate_radial_1d(p, u, hypothesis="H0")
    lumped_d1 = simulate_single(replace(p, n_shells=1), u)

    n = p.n_shells
    conv_jobs = [(1, 2.0, 1.0), (12, 2.0, 1.0), (24, 2.0, 1.0), (n, 2.0, 1.0), (48, 2.0, 1.0),
                 (n, 4.0, 1.0), (n, 1.0, 1.0), (n, 0.5, 1.0), (n, 2.0, 0.5), (n, 2.0, 2.0), (n, 2.0, 1.0e6)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        conv = pool.map(_convergence_run, conv_jobs)
        radius = pool.map(_radius_run, (0.25, 0.50, 1.00, 2.00))
        df_cal, df_det = lumped_adequacy(pool)
        df_conv, df_radius = pd.DataFrame(list(conv)), pd.DataFrame(list(radius))

    df_conv.to_csv(out_dir / "radial_convergence.csv", index=False)
    df_radius.to_csv(out_dir / "radial_radius_sweep.csv", index=False)
    df_cal.to_csv(out_dir / "lumped_adequacy_calibration.csv", index=False)
    df_det.to_csv(out_dir / "lumped_adequacy_detection.csv", index=False)
    write_radial_table(df_radius)
    write_adequacy_table(df_cal, df_det)

    fast = simulate_single(replace(p, D_scale=1.0e6), u)
    cal = df_cal.set_index("inference")
    det = df_det.set_index(["inference", "q0_true_W"])
    half, double = (float(df_conv.loc[df_conv.D_scale == x, "Q_mean_2nd_hour_W"].iloc[0]) for x in (0.5, 2.0))
    fine = df_conv[(df_conv.D_scale == 1.0) & (df_conv.n_shells >= 24) & (df_conv.dt_s <= 2.0)]["Q_mean_2nd_hour_W"]
    summary = {
        "nominal_H1": rad_d1["summary"],
        "nominal_H0": rad_d0["summary"],
        "lumped_Q_mean_post_W": lumped_d1["Q_ex_mean"],
        "lumped_t_crit_s": lumped_d1["t_crit"],
        "lumped_T_max_C": lumped_d1["T_max_C"],
        "fast_diff_limit_max_err_c": float(np.max(np.abs(fast["c"] - lumped_d1["c"]))),
        "Q_mean_D_half_W": half,
        "Q_mean_D_double_W": double,
        "Q_mean_refinement_spread_pct": float(100.0 * (fine.max() - fine.min()) / fine.mean()),
        "lumped_fit": {**cal.loc["Lumped"].to_dict(), "q0_hat_weak": det.loc[("Lumped", 0.45), "q0_hat_mean_W"],
                       "q0_hat_strong": det.loc[("Lumped", 1.20), "q0_hat_mean_W"]},
        "radial_fit": cal.loc["Radial"].to_dict(),
    }
    with open(out_dir / "radial_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    _plot_fig8_radial(rad_d1, lumped_d1, fig_dir / "fig8_radial_diffusion")
    for df in (df_conv, df_radius, df_cal, df_det):
        print(df.to_string(index=False), "\n")


if __name__ == "__main__":
    main()
