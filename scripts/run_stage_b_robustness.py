"""False-positive and detection curves for the Stage B decision rules.

Each case repeats the synthetic Stage B test with one conventional error that
Stage A did not capture, either shared by the test and its paired H2O control
("shared") or present in the test run only ("between").

Outputs:
  - results/extensions/stage_b_robustness.csv
  - paper/tables/table_stage_b_robustness.tex
  - paper/figures/fig13_stage_b_robustness.{pdf,png}
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pdd_model.falsification import (
    STAGE_B_RULES,
    calibrate_layer1_from_controls,
    evaluate_stage_b_case,
)
from pdd_model.model import ModelParams, PulseProtocol

SEED = 2026
N_REP = 25
RULE_LABELS = {
    "model_voltage": "Model voltage, fixed nuisances",
    "fixed": "Measured $I,V$, fixed nuisances",
    "marginal": "Nuisances integrated out",
    "paired": "Integrated, paired H$_2$O control",
}


def _perturb(p: ModelParams, kind: str, size: float) -> ModelParams:
    if kind == "eta_rec":
        return replace(p, eta_rec=p.eta_rec + size)
    if kind == "UA":
        return replace(p, UA=p.UA * (1.0 - size))
    if kind == "C_th":
        return replace(p, C_th=p.C_th * (1.0 + size))
    if kind == "R_sol":
        return replace(p, R_sol_0=p.R_sol_0 * (1.0 + size))
    if kind == "evaporation":
        return replace(p, dUA_dmL=2.0e-3, evap_rate_mL_s=size)
    return p


def _cases() -> list[tuple[str, str, float, float]]:
    """(error kind, mode, error size, source amplitude Q0)."""
    cases = [("none", "shared", 0.0, 0.0)]
    for mode in ("shared", "between"):
        cases += [("eta_rec", mode, d, 0.0) for d in (0.01, 0.03, 0.08, 0.13, 0.18)]
        cases += [("UA", mode, d, 0.0) for d in (0.005, 0.01, 0.02, 0.03, 0.05)]
        cases += [("evaporation", mode, 5.0e-4, 0.0)]
    cases += [("C_th", "shared", 0.02, 0.0), ("R_sol", "shared", 0.05, 0.0)]
    for q0 in (0.10, 0.20, 0.30, 0.45):
        cases += [("none", "shared", 0.0, q0), ("eta_rec", "shared", 0.13, q0), ("UA", "shared", 0.03, q0)]
    # Errors that hide heat instead of creating it.
    cases += [("UA", "shared", -0.03, 0.20), ("UA", "between", -0.01, 0.20), ("eta_rec", "between", -0.03, 0.20)]
    # Large errors, well outside the calibration prior.
    cases += [(kind, mode, size, 0.0) for kind, size in (("eta_rec", 0.28), ("UA", 0.10)) for mode in ("shared", "between")]
    cases += [("eta_rec", "shared", 0.28, 0.20), ("UA", "shared", 0.10, 0.20)]
    return cases


def _run_case(args: tuple) -> list[dict]:
    p_cal, true_params, (kind, mode, size, q0) = args
    plant = _perturb(true_params, kind, size)
    control = plant if mode == "shared" else true_params
    res = evaluate_stage_b_case(
        p_cal, replace(plant, Q0=q0), control, PulseProtocol(), isotope="D",
        hypothesis="H1" if q0 > 0 else "H0", n_replicates=N_REP, seed=SEED + 9000,
    )
    return [
        {
            "error": kind, "mode": mode, "size": size, "q0_true_W": q0, "rule": rule,
            "n_replicates": N_REP,
            "detection_rate": float(np.mean([d["detected_H1"] for d in res[rule]])),
            "median_2lnB10": float(np.median([d["two_ln_B10"] for d in res[rule]])),
            "q0_hat_mean_W": float(np.mean([d["q0_hat_W"] for d in res[rule]])),
        }
        for rule in STAGE_B_RULES
    ]


def _table(df: pd.DataFrame, path: Path) -> None:
    rows = [
        ("None", "none", "shared", 0.0),
        (r"$\eta_{\mathrm{rec}}+0.03$, both runs", "eta_rec", "shared", 0.03),
        (r"$\eta_{\mathrm{rec}}+0.13$, both runs", "eta_rec", "shared", 0.13),
        (r"$\eta_{\mathrm{rec}}+0.03$, test only", "eta_rec", "between", 0.03),
        (r"$\eta_{\mathrm{rec}}+0.13$, test only", "eta_rec", "between", 0.13),
        (r"$UA$ $-1\%$, both runs", "UA", "shared", 0.01),
        (r"$UA$ $-3\%$, both runs", "UA", "shared", 0.03),
        (r"$UA$ $-1\%$, test only", "UA", "between", 0.01),
        (r"$UA$ $-3\%$, test only", "UA", "between", 0.03),
        (r"$C_{\mathrm{th}}$ $+2\%$, both runs", "C_th", "shared", 0.02),
        (r"$R_{\mathrm{sol}}$ $+5\%$, both runs", "R_sol", "shared", 0.05),
        (r"Evaporation, both runs", "evaporation", "shared", 5.0e-4),
        (r"Evaporation, test only", "evaporation", "between", 5.0e-4),
    ]
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{False-positive rate (\%) on source-free heavy-water runs when one conventional error is not captured by Stage~A ("
        + str(N_REP) + r" runs per cell). Evaporation is 1.8~mL\,h$^{-1}$ with a conductance slope of 2~mW\,K$^{-1}$\,mL$^{-1}$.}",
        r"\label{tab:stage_b_robustness}", r"\small",
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Error & Model $V$ & Measured $V$ & Integrated & Paired \\", r"\midrule",
    ]
    for label, kind, mode, size in rows:
        sub = df[(df.error == kind) & (df["mode"] == mode) & np.isclose(df["size"], size) & (df.q0_true_W == 0)]
        vals = sub.set_index("rule").loc[list(STAGE_B_RULES), "detection_rate"]
        lines.append(label + " & " + " & ".join(f"{100 * v:.0f}" for v in vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _figure(df: pd.DataFrame, stem: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), constrained_layout=True)
    # Several curves coincide, so later ones are drawn smaller and hollow markers stay visible.
    sizes = dict(zip(STAGE_B_RULES, [11, 6, 11, 5]))
    styles = dict(zip(STAGE_B_RULES, [("#999999", "x"), ("#D55E00", "o"), ("#0072B2", "s"), ("#009E73", "D")]))
    panels = [
        (axes[0], "eta_rec", r"(a) Recombination error $\Delta\eta_{\mathrm{rec}}$", 1.0),
        (axes[1], "UA", r"(b) Conductance error in $UA$ (%)", 100.0),
    ]
    for ax, kind, title, scale in panels:
        for rule, (color, marker) in styles.items():
            for mode, ls in (("shared", "-"), ("between", "--")):
                if mode == "between" and rule != "paired":
                    continue
                sub = df[(df.rule == rule) & (df.error.isin([kind, "none"])) & (df.q0_true_W == 0)
                         & ((df["mode"] == mode) | (df.error == "none"))].sort_values("size")
                label = RULE_LABELS[rule] + (", test only" if mode == "between" else "")
                ax.plot(scale * sub["size"], 100 * sub["detection_rate"], ls, color=color, marker=marker,
                        ms=sizes[rule], mfc="none" if sizes[rule] > 8 else color, label=label)
        ax.set_title(title)
        ax.set_xlabel("Error size")
        ax.set_ylabel("False-positive rate (%)")
        ax.set_ylim(-4, 104)
        ax.grid(alpha=0.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
               frameon=False, fontsize=8)
    ax = axes[2]
    for kind, size, color, label in (("none", 0.0, "#000000", "no error"),
                                     ("eta_rec", 0.13, "#CC79A7", r"$\eta_{\mathrm{rec}}+0.13$"),
                                     ("UA", 0.03, "#E69F00", r"$UA$ $-3\%$")):
        sub = df[(df.rule == "paired") & (df.error == kind) & (df["mode"] == "shared")
                 & np.isclose(df["size"], size)].sort_values("q0_true_W")
        ms = {"none": 11, "eta_rec": 7, "UA": 3}[kind]
        ax.plot(sub.q0_true_W, 100 * sub.detection_rate, "-o", color=color, ms=ms, label=label)
    ax.set_title("(c) Detection rate, paired rule (curves coincide)")
    ax.set_xlabel(r"Source amplitude $Q_0$ (W)")
    ax.set_ylabel("Detection rate (%)")
    ax.set_ylim(-4, 104)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    base, pulse = ModelParams(), PulseProtocol()
    # Same perturbed plant as run_blind_falsification_suite.
    true_params = replace(base, C_th=base.C_th * 1.05, UA=base.UA * 0.96,
                          k_abs_0=base.k_abs_0 * 1.06, k_des_0=base.k_des_0 * 0.94)
    p_cal = calibrate_layer1_from_controls(true_params, pulse, seed=SEED)["calibrated_params"]
    jobs = [(p_cal, true_params, case) for case in _cases()]
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        df = pd.DataFrame([row for rows in pool.map(_run_case, jobs) for row in rows])
    (ROOT / "results/extensions").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results/extensions/stage_b_robustness.csv", index=False)
    _table(df, ROOT / "paper/tables/table_stage_b_robustness.tex")
    _figure(df, ROOT / "paper/figures/fig13_stage_b_robustness")
    wide = df.pivot_table(index=["q0_true_W", "error", "mode", "size"], columns="rule", values="detection_rate")
    print(wide[list(STAGE_B_RULES)].to_string())


if __name__ == "__main__":
    main()
