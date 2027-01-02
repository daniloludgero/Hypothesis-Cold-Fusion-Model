"""Moving alpha/beta phase boundary: predictions, refinement, and analysis with the wrong transport law.

Usage:
    python3 scripts/run_moving_front.py
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pdd_model.falsification import _source_templates, calibrate_layer1_from_controls, evaluate_stage_b_case
from pdd_model.model import ModelParams, PulseProtocol, simulate_single

NAMES = {
    "fickian": "Fickian",
    "front": "Moving boundary",
    "front_thermo": "Moving boundary, thermodynamic factor",
}
N = ModelParams().n_shells
AMPLITUDES = (0.0, 0.45, 1.20)


def _prediction(job: tuple[str, int, float, float]) -> dict:
    transport, n_shells, dt, d_scale = job
    r = simulate_single(ModelParams(transport=transport, n_shells=n_shells, dt=dt, D_scale=d_scale), PulseProtocol())
    return {"transport": transport, "n_shells": n_shells, "dt_s": dt, "D_scale": d_scale,
            "Q_mean_2nd_hour_W": r["Q_ex_mean"], "t_crit_s": r["t_crit"], "c_mean_max": r["c_max"],
            "c_core_final": float(r["c_core"][-1]), "T_max_C": r["T_max_C"], "energy_rel_err": r["energy_rel_err"]}


def _analysis(job: tuple[str, str]) -> list[dict]:
    """Calibrate `fit` on the controls of a `truth` cell and run the paired Stage B rule."""
    truth, fit = job
    base = ModelParams(transport=truth)
    plant = replace(base, C_th=base.C_th * 1.05, UA=base.UA * 0.96,
                    k_abs_0=base.k_abs_0 * 1.06, k_des_0=base.k_des_0 * 0.94)
    cal = calibrate_layer1_from_controls(plant, PulseProtocol(), fit_transport=fit)
    p_cal = cal["calibrated_params"]
    templates = {True: _source_templates(p_cal, PulseProtocol(), True)}
    rows = []
    for q0 in AMPLITUDES:
        res = evaluate_stage_b_case(p_cal, replace(plant, Q0=q0), plant, PulseProtocol(),
                                    hypothesis="H1" if q0 else "H0", rules=("paired",),
                                    templates=templates)["paired"]
        rows.append({
            "truth": truth, "analysis": fit, "q0_true_W": q0, "n_replicates": len(res),
            "k_abs_0_rel_err_pct": cal["k_abs_0_rel_err_pct"], "k_des_0_rel_err_pct": cal["k_des_0_rel_err_pct"],
            "h2o_rr_rmse": cal["h2o_rr_rmse"],
            "detection_rate": float(np.mean([d["detected_H1"] for d in res])),
            "q0_hat_mean_W": float(np.mean([d["q0_hat_W"] for d in res])),
            "median_2lnB10": float(np.median([d["two_ln_B10"] for d in res])),
        })
    return rows


def _write_tables(pred: pd.DataFrame, det: pd.DataFrame) -> None:
    def power(transport: str, d_scale: float) -> pd.Series:
        m = (pred.transport == transport) & (pred.D_scale == d_scale) & (pred.n_shells == N) & (pred.dt_s == 2.0)
        return pred[m].iloc[0]

    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Nominal predictions under three transport laws. Mean source power is over the second hour. "
             r"The range spans a doubling of the grid to 64 shells and a halving of the step.}",
             r"\label{tab:front_predictions}", r"\small",
             r"\setlength{\tabcolsep}{4pt}\resizebox{\linewidth}{!}{\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{Mean source power (W)} & Crossing & Peak mean & Refinement \\",
             r"\cmidrule(lr){2-4}",
             r"Transport & $D/2$ & $D$ & $2D$ & at $D$ (s) & loading & range (W) \\", r"\midrule"]
    for key, name in NAMES.items():
        nom = power(key, 1.0)
        fine = pred[(pred.transport == key) & (pred.D_scale == 1.0)]["Q_mean_2nd_hour_W"]
        tc = "none" if not np.isfinite(nom.t_crit_s) else f"{nom.t_crit_s:.0f}"
        lines.append(
            f"{name} & {power(key, 0.5).Q_mean_2nd_hour_W:.3f} & {nom.Q_mean_2nd_hour_W:.3f} & "
            f"{power(key, 2.0).Q_mean_2nd_hour_W:.3f} & {tc} & {nom.c_mean_max:.3f} & "
            f"{fine.min():.3f}--{fine.max():.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (ROOT / "paper/tables/table_front_predictions.tex").write_text("\n".join(lines) + "\n")

    short = {"fickian": "Fickian", "front": "Boundary", "front_thermo": "Boundary + factor"}
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Cells with a moving phase boundary, analysed with their own transport law and with the "
             r"Fickian one. Each model is calibrated on that cell's controls (resistance noise 0.004). "
             r"Entries give the mean fitted amplitude $\hat{Q}_0$ (W) and the detection rate over 25 runs.}",
             r"\label{tab:front_detection}", r"\small",
             r"\setlength{\tabcolsep}{4pt}\resizebox{\linewidth}{!}{\begin{tabular}{llccccc}", r"\toprule",
             r" & & \multicolumn{2}{c}{Control fit} & \multicolumn{3}{c}{True $Q_0$ (W)} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
             r"Cell & Analysis & $k_{\mathrm{abs},0}$ error & $R/R_0$ RMSE & 0.00 & 0.45 & 1.20 \\", r"\midrule"]
    for (truth, fit), group in det.groupby(["truth", "analysis"], sort=False):
        g = group.set_index("q0_true_W")
        cells = " & ".join(f"{g.loc[q].q0_hat_mean_W:.2f} ({100 * g.loc[q].detection_rate:.0f}\\%)" for q in AMPLITUDES)
        first = g.iloc[0]
        lines.append(f"{short[truth]} & {short[fit]} & ${first.k_abs_0_rel_err_pct:+.0f}$\\% & "
                     f"{first.h2o_rr_rmse:.3f} & {cells} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (ROOT / "paper/tables/table_front_detection.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    out = ROOT / "results" / "radial"
    jobs = [(t, n, dt, d) for t in NAMES
            for n, dt, d in ((N, 2.0, 1.0), (N, 2.0, 0.5), (N, 2.0, 2.0), (24, 2.0, 1.0), (64, 2.0, 1.0), (N, 1.0, 1.0))]
    pairs = [(t, f) for t in ("front", "front_thermo") for f in (t, "fickian")]
    with ProcessPoolExecutor(max_workers=4) as pool:
        analyses = pool.map(_analysis, pairs)
        pred = pd.DataFrame(list(pool.map(_prediction, jobs)))
        det = pd.DataFrame([row for rows in analyses for row in rows])
    pred.to_csv(out / "moving_front_predictions.csv", index=False)
    det.to_csv(out / "moving_front_detection.csv", index=False)
    _write_tables(pred, det)
    print(pred.to_string(index=False))
    print(det.to_string(index=False))


if __name__ == "__main__":
    main()
