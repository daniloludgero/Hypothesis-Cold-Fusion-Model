"""CLI for empirical Stage A -> Stage B calorimetry validation and archival literature audits.

Examples
--------
1. Run curated archival literature audit + generate templates & demo audit:
       python3 scripts/run_empirical.py --archival --export-templates

2. Audit your own laboratory CSV/Excel logs:
       python3 scripts/run_empirical.py \\
           --heater data/empirical/template_stage_a_heater.csv \\
           --h2o data/empirical/template_stage_a_h2o_control.csv \\
           --test data/empirical/template_stage_b_d2o_null.csv \\
           --meta data/empirical/template_metadata.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pdd_model.empirical import (
    EmpiricalMetadata,
    StageACalibration,
    StageBAuditResult,
    audit_stage_b_empirical,
    calibrate_stage_a_empirical,
    export_empirical_templates,
    load_empirical_run,
    run_archival_literature_audit,
)


def _plot_empirical_audit(
    audit: StageBAuditResult,
    cal: StageACalibration,
    out_stem: Path,
) -> None:
    """Save 4-panel diagnostic figure (PDF + 300-DPI PNG) for a Stage B empirical audit."""
    tr = audit.traces
    t_min = (tr["t_s"] - tr["t_s"][0]) / 60.0

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), constrained_layout=True)

    # Panel (a): Measured vs smoothed cell temperature and bath temperature
    ax = axes[0, 0]
    ax.plot(t_min, tr["T_cell_C"], color="#0072B2", alpha=0.45, lw=1.0, label=r"$T_{\mathrm{cell}}$ (raw)")
    ax.plot(t_min, tr["T_smooth_C"], color="#0072B2", lw=1.6, label=r"$T_{\mathrm{cell}}$ (SavGol)")
    ax.plot(t_min, tr["T_bath_C"], color="#009E73", ls="--", lw=1.2, label=r"$T_{\mathrm{bath}}$")
    ax.set_xlabel("Elapsed time (min)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"(a) Thermal trace — {audit.run_id} ({audit.isotope})")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel (b): Power channels (conventional input vs heat loss)
    ax = axes[0, 1]
    ax.plot(t_min, tr["P_conv_W"], color="#E69F00", lw=1.3, label=r"$P_{\mathrm{conv}}$")
    ax.plot(t_min, tr["P_loss_W"], color="#D55E00", lw=1.3, label=r"$P_{\mathrm{loss}}$ (Stage A frozen)")
    if np.any(np.abs(tr["P_sorp_W"]) > 1.0e-6):
        ax.plot(t_min, tr["P_sorp_W"], color="#56B4E9", lw=1.1, label=r"$P_{\mathrm{sorp}}$ (from $R/R_0$)")
    ax.set_xlabel("Elapsed time (min)")
    ax.set_ylabel("Power (W)")
    ax.set_title(f"(b) Calorimetric channels (C_th={cal.C_th_hat:.1f} J/K, UA={cal.UA_hat:.3f} W/K)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel (c): Instantaneous excess power (with vs without sorption enthalpy)
    ax = axes[1, 0]
    if np.any(np.abs(tr["P_sorp_W"]) > 1.0e-6):
        ax.plot(t_min, tr["Q_ex_no_sorp_W"], color="#CC79A7", alpha=0.6, lw=1.0, label=r"Naive (no $P_{\mathrm{sorp}}$)")
    ax.plot(t_min, tr["Q_ex_W"], color="#0072B2", lw=1.3, label=r"Corrected $\hat{Q}_{\mathrm{ex}}(t)$")
    ax.axhline(0.0, color="black", lw=0.8, ls=":")
    ax.axhline(audit.Q_det_W, color="#D55E00", lw=1.1, ls="--", label=rf"$Q_{{\mathrm{{det}}}}={audit.Q_det_W:.3f}$ W")
    ax.set_xlabel("Elapsed time (min)")
    ax.set_ylabel("Excess power (W)")
    ax.set_title(f"(c) Excess power (integral = {audit.Q_ex_integral_W:+.3f} W)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel (d): Block-averaged residual distribution + Bayes factor summary
    ax = axes[1, 1]
    q_blk = tr["q_blocks_W"]
    ax.hist(q_blk, bins=min(25, max(8, len(q_blk) // 3)), color="#0072B2", alpha=0.72, edgecolor="white")
    ax.axvline(0.0, color="black", lw=1.0, ls=":")
    ax.axvline(audit.Q_ex_mean_W, color="#D55E00", lw=1.6, label=f"Mean = {audit.Q_ex_mean_W:+.3f} W")
    ax.axvline(audit.Q_det_W, color="#009E73", lw=1.2, ls="--", label=f"Q_det = {audit.Q_det_W:.3f} W")
    summary_txt = (
        f"Verdict: {audit.verdict}\n"
        f"2 ln B10 = {audit.two_ln_B10:+.2f}\n"
        f"rho_1 = {audit.lag1_autocorr:+.2f}, N_eff = {audit.n_eff:.1f}/{audit.n_blocks}\n"
        f"Full-recomb Q_ex = {audit.Q_ex_full_recomb_W:+.3f} W"
    )
    ax.text(
        0.97, 0.96, summary_txt, transform=ax.transAxes, va="top", ha="right",
        fontsize=8.2, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="#CCCCCC"),
    )
    ax.set_xlabel("Block-averaged excess power (W)")
    ax.set_ylabel("Block count")
    ax.set_title("(d) Stage B block residuals & Bayesian verdict")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Empirical calorimetry Stage A -> Stage B validation CLI.")
    parser.add_argument("--archival", action="store_true", help="Run curated archival literature audit (Miskelly 1989, FPH 1989, Berlinguette 2019).")
    parser.add_argument("--export-templates", action="store_true", help="Export ready-to-use laboratory CSV/JSON templates into data/empirical/.")
    parser.add_argument("--heater", type=str, default=None, help="Stage A blank Joule heater CSV/TSV/XLSX file.")
    parser.add_argument("--h2o", type=str, default=None, help="Optional Stage A H2O control CSV/TSV/XLSX file.")
    parser.add_argument("--test", type=str, default=None, help="Stage B blind test run CSV/TSV/XLSX file.")
    parser.add_argument("--meta", type=str, default=None, help="Optional JSON metadata file for the test run.")
    parser.add_argument("--isotope", type=str, default="D", help="Test run isotope if --meta is omitted (D, H, or blank).")
    parser.add_argument("--eta-rec", type=float, default=None, help="Override internal recombination fraction eta_rec (0=open cell, 1=closed).")
    parser.add_argument("--block-s", type=float, default=60.0, help="Block-averaging width in seconds (default: 60 s).")
    parser.add_argument("--fit-radiation", action="store_true", help="Include radiative T^4 - T_bath^4 loss term in Stage A fit.")
    parser.add_argument("--fit-volume-drift", action="store_true", help="Include linear dUA/dmL drift in Stage A fit if volume column is present.")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "empirical"), help="Output directory for audit reports and figures.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.export_templates:
        tpl = export_empirical_templates(ROOT / "data" / "empirical")
        print("[Empirical] Exported laboratory templates:")
        for k, v in tpl.items():
            print(f"  - {k}: {v}")

    if args.archival:
        arch = run_archival_literature_audit(output_dir=out_dir)
        s = arch["summary"]
        print("[Empirical] Archival literature audit complete:")
        print(f"  - Miskelly (1989) matched D2O max |Q_ex|: {s['miskelly_D2O_max_abs_Q_ex_matched_mW']:.2f} mW "
              f"(H2O: {s['miskelly_H2O_max_abs_Q_ex_matched_mW']:.2f} mW; all within 2%: {s['miskelly_all_matched_within_2pct']})")
        print(f"  - Miskelly (1989) uncalibrated cross-epoch UA drift artifact (D2O): "
              f"{s['miskelly_D2O_max_abs_drift_artifact_mW']:.2f} mW")
        print(f"  - FPH (1989) Table 1 recombination bound: "
              f"{s['fph_1989_explainable_by_recombination']}/{s['fph_1989_total_points']} explainable by recombination alone; "
              f"{s['fph_1989_exceeding_full_recombination']}/{s['fph_1989_total_points']} exceed P_meas > P_app")
        print(f"  - Berlinguette (2019): {s['berlinguette_2019_n_excess_detected']}/{s['berlinguette_2019_n_runs']} "
              f"excess detections above 3-sigma COP LOD = {s['berlinguette_2019_cop_3sigma_lod']:.4f}")

    if args.heater and args.test:
        heater_meta = EmpiricalMetadata(run_id=Path(args.heater).stem, isotope="blank")
        heater_run = load_empirical_run(args.heater, metadata=heater_meta)
        h2o_run = None
        if args.h2o:
            h2o_meta = EmpiricalMetadata(run_id=Path(args.h2o).stem, isotope="H")
            if args.meta:
                with open(args.meta, "r", encoding="utf-8") as fh:
                    d = json.load(fh)
                d["run_id"] = Path(args.h2o).stem
                d["isotope"] = "H"
                h2o_meta = EmpiricalMetadata(**d)
            h2o_run = load_empirical_run(args.h2o, metadata=h2o_meta)

        test_meta: EmpiricalMetadata | str
        if args.meta:
            test_meta = args.meta
        else:
            test_meta = EmpiricalMetadata(run_id=Path(args.test).stem, isotope=args.isotope)
        test_run = load_empirical_run(args.test, metadata=test_meta)

        cal = calibrate_stage_a_empirical(
            heater_run,
            h2o_run=h2o_run,
            fit_radiation=args.fit_radiation,
            fit_volume_drift=args.fit_volume_drift,
            block_s=args.block_s,
        )
        audit = audit_stage_b_empirical(
            test_run,
            cal,
            block_s=args.block_s,
            eta_rec=args.eta_rec,
        )

        report = {
            "stage_a": asdict(cal),
            "stage_b": audit.to_summary_dict(),
            "qc_heater": heater_run.qc,
            "qc_test": test_run.qc,
        }
        rep_path = out_dir / f"audit_{test_run.meta.run_id}.json"
        with open(rep_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        fig_stem = out_dir / f"audit_{test_run.meta.run_id}"
        _plot_empirical_audit(audit, cal, fig_stem)

        print(f"[Empirical] Stage A -> Stage B audit complete for '{test_run.meta.run_id}':")
        print(f"  - Stage A: C_th = {cal.C_th_hat:.2f} +- {cal.C_th_se:.2f} J/K, "
              f"UA = {cal.UA_hat:.4f} +- {cal.UA_se:.4f} W/K (heater RMSE = {cal.heater_rmse_K:.4f} K)")
        if h2o_run is not None:
            print(f"  - H2O control: integral Q_ex = {cal.h2o_integral_Q_W:+.4f} W, block SD = {cal.h2o_block_sd_W:.4f} W")
        print(f"  - Stage B ({audit.isotope}): integral Q_ex = {audit.Q_ex_integral_W:+.4f} W, "
              f"block mean = {audit.Q_ex_mean_W:+.4f} +- {audit.Q_ex_se_eff_W:.4f} W (N_eff={audit.n_eff:.1f}/{audit.n_blocks})")
        print(f"  - Bayes factor 2 ln B10 = {audit.two_ln_B10:+.2f} | Verdict: {audit.verdict}")
        print(f"  - Report saved to: {rep_path} and {fig_stem.with_suffix('.pdf')}")
    elif not args.archival and not args.export_templates:
        parser.print_help()


if __name__ == "__main__":
    main()
