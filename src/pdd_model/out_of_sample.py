"""Partial out-of-calibration validation against independent open-access Pd-D / Pd-H data.

Curated points evaluated here are loaded from
``data/validation/independent_pdd_benchmarks.json`` and require source verification. Independence of diffusion barriers is unconfirmed.  This module audits:
  1. In-situ neutron diffraction PdD_x compositions at 360(2) K
     (Finger, Hansen & Kohlmann 2022, PMC8805162, ILL D20).
  2. Pure-isotope absorption/desorption hysteresis bounds at 20-120 C
     (Sharpe 2025, PMC11831661, Table 1, with documented %H2 label audit).
  3. Critical pressure p_c(Pd-H), 20 C phase boundaries, and supercritical
     solubility at 340 C, 7 bar (Gillespie & Galstaun 1936 / PMC6160979).
  4. Interstitial diffusion activation barriers and inverse isotope effect
     (DiffusivityParams vs. Kimizuka et al. 2018, Phys. Rev. B 97, 014102).

Epistemic scope: these checks compare equilibrium thermodynamics and bulk diffusivity with curated literature values.  They do NOT validate pulsed
electrochemical kinetics, gas recombination (eta_rec), or anomalous heat (H1).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .constants import R_GAS, T_REF_K
from .radial_diffusion import DiffusivityParams
from .thermodynamics import (
    critical_point,
    equilibrium_pressure_bar,
    maxwell_coexistence,
    plateau_pressure_bar,
    van_t_hoff_enthalpy_kJ_per_mol_X2,
)

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "validation"
    / "independent_pdd_benchmarks.json"
)
J_PER_MOL_PER_EV = 96485.33212  # F * 1 eV / e


def load_independent_dataset(path: str | Path | None = None) -> dict[str, Any]:
    """Load curated independent out-of-calibration benchmark JSON."""
    p = Path(path) if path is not None else DEFAULT_DATASET_PATH
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _invert_single_phase_c(p_bar: float, T_K: float, isotope: str, branch: str) -> float:
    """Solve p_eq(c, T) = p_bar on the single-phase alpha, beta, or supercritical branch."""
    t_c, _ = critical_point(isotope)
    if T_K >= t_c or branch == "supercritical":
        lo, hi = 1.0e-6, 0.999
    else:
        coex = maxwell_coexistence(T_K, isotope)
        if branch == "alpha":
            lo, hi = 1.0e-6, min(0.999, coex["c_alpha"] * 1.5)
        elif branch == "beta":
            lo, hi = max(1.0e-4, coex["c_beta"] * 0.9), 0.9995
        else:
            raise ValueError(f"Unsupported branch '{branch}'.")

    def f(c: float) -> float:
        return float(equilibrium_pressure_bar(c, T_K, isotope=isotope, use_maxwell=False)) - p_bar

    return float(brentq(f, lo, hi, xtol=1.0e-10))


def run_out_of_sample_validation(
    dataset_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute all partial out-of-calibration checks against independent open-access data."""
    data = load_independent_dataset(dataset_path)
    ds = data["datasets"]

    # 1. Finger, Hansen & Kohlmann (2022) PMC8805162: in-situ neutron diffraction PdDx at 360 K
    f22 = ds["finger2022_neutron_pdd_360k"]
    T_f22 = float(f22["T_K"])
    coex_360 = maxwell_coexistence(T_f22, isotope="D")
    neutron_rows: list[dict[str, Any]] = []
    for pt in f22["points"]:
        phase = pt["phase"]
        p_bar = float(pt["p_D2_bar"])
        x_exp = float(pt["x_exp"])
        x_sig = float(pt["x_sigma"])
        if phase == "alpha":
            x_mod = _invert_single_phase_c(p_bar, T_f22, "D", branch="alpha")
        elif phase == "alpha_coex":
            x_mod = float(coex_360["c_alpha"])
        elif phase == "beta_coex":
            x_mod = float(coex_360["c_beta"])
        elif phase == "beta":
            x_mod = _invert_single_phase_c(p_bar, T_f22, "D", branch="beta")
        else:
            raise ValueError(f"Unexpected phase {phase}")

        err = x_mod - x_exp
        rel_err_pct = 100.0 * err / x_exp
        z_score = err / x_sig
        neutron_rows.append({
            "dataset": "finger2022_neutron_pdd_360k",
            "id": pt["id"],
            "isotope": "D",
            "T_K": T_f22,
            "p_bar": p_bar,
            "observable": f"x_{phase}",
            "exp_value": x_exp,
            "exp_sigma": x_sig,
            "model_value": x_mod,
            "abs_err": err,
            "rel_err_pct": rel_err_pct,
            "z_score": z_score,
            "unit": "D/Pd",
            "status": "WITHIN_3_REPORTED_COMPOSITION_SIGMA" if abs(z_score) <= 3.0 else "OUTSIDE_3_REPORTED_COMPOSITION_SIGMA",
        })
    df_neutron = pd.DataFrame(neutron_rows)

    # Also record the 360 K absorption coexistence pressure vs Maxwell equilibrium pressure
    p_coex_exp_360 = float(next(pt["p_D2_bar"] for pt in f22["points"] if pt["phase"] == "alpha_coex"))
    p_coex_mod_360 = float(coex_360["p_plat_bar"])
    p_coex_ratio_360 = p_coex_exp_360 / p_coex_mod_360

    # 2. Sharpe (2025) PMC11831661 Table 1: absorption & desorption hysteresis bounds (20-120 C)
    sh = ds["sharpe2025_hysteresis_vant_hoff"]
    p_ref = float(sh["p_ref_bar"])
    sharpe_rows: list[dict[str, Any]] = []
    for iso in ("D", "H"):
        iso_cfg = sh["pure_isotopes"][iso]
        A_abs = float(iso_cfg["A_abs_J_mol"])
        B_abs = float(iso_cfg["B_abs_J_mol_K"])
        A_des = float(iso_cfg["A_des_J_mol"])
        B_des = float(iso_cfg["B_des_J_mol_K"])
        for T_C in sh["T_C_grid"]:
            T_K = float(T_C) + 273.15
            p_abs = p_ref * math.exp(A_abs / (R_GAS * T_K) + B_abs / R_GAS)
            p_des = p_ref * math.exp(A_des / (R_GAS * T_K) + B_des / R_GAS)
            p_geo = math.sqrt(p_abs * p_des)
            p_mod = float(plateau_pressure_bar(T_K, isotope=iso))
            in_band = bool(p_des <= p_mod <= p_abs)
            rel_err_geo_pct = 100.0 * (p_mod - p_geo) / p_geo
            sharpe_rows.append({
                "dataset": "sharpe2025_hysteresis_vant_hoff",
                "id": f"sharpe2025_{iso}_{int(T_C)}C",
                "isotope": iso,
                "T_K": T_K,
                "T_C": float(T_C),
                "p_des_bar": p_des,
                "p_geo_mid_bar": p_geo,
                "p_abs_bar": p_abs,
                "p_model_bar": p_mod,
                "in_hysteresis_band": in_band,
                "rel_err_vs_geomid_pct": rel_err_geo_pct,
                "hysteresis_ratio_abs_over_des": p_abs / p_des,
            })
    df_sharpe = pd.DataFrame(sharpe_rows)

    # 3. Critical pressure & supercritical extrapolation (Gillespie & Galstaun 1936 / PMC6160979)
    crit_ds = ds["critical_and_supercritical_pdh"]
    tc_h, cc_h = critical_point("H")
    pc_h = float(equilibrium_pressure_bar(cc_h, tc_h, isotope="H", use_maxwell=False))
    coex_293_h = maxwell_coexistence(293.15, isotope="H")
    c_sup_613 = _invert_single_phase_c(7.0, 613.15, "H", branch="supercritical")

    crit_rows: list[dict[str, Any]] = []
    for pt in crit_ds["points"]:
        obs = pt["observable"]
        exp_val = float(pt["exp_value"])
        if obs == "p_c_bar":
            mod_val = pc_h
        elif obs == "c_alpha":
            mod_val = float(coex_293_h["c_alpha"])
        elif obs == "c_beta":
            mod_val = float(coex_293_h["c_beta"])
        elif obs == "c_supercritical":
            mod_val = c_sup_613
        else:
            raise ValueError(f"Unsupported observable {obs}")
        err = mod_val - exp_val
        rel_err_pct = 100.0 * err / exp_val
        crit_rows.append({
            "dataset": "critical_and_supercritical_pdh",
            "id": pt["id"],
            "isotope": "H",
            "T_K": float(pt["T_K"]),
            "p_bar": float(pt.get("p_bar", exp_val if obs == "p_c_bar" else np.nan)),
            "observable": obs,
            "exp_value": exp_val,
            "exp_sigma": np.nan,
            "model_value": mod_val,
            "abs_err": err,
            "rel_err_pct": rel_err_pct,
            "z_score": np.nan,
            "unit": pt["unit"],
            "status": "WITHIN_10PCT" if abs(rel_err_pct) <= 10.0 else "DISCREPANCY_EXPOSED",
        })
    df_crit = pd.DataFrame(crit_rows)

    # 4. Diffusivity barriers & inverse isotope effect (Kimizuka et al. 2018)
    diff_params = DiffusivityParams()
    diff_ds = ds["kimizuka2018_diffusivity_barriers"]
    diff_rows: list[dict[str, Any]] = []
    for pt in diff_ds["points"]:
        iso = pt["isotope"]
        e_mod_j = diff_params.E_D_H if iso == "H" else diff_params.E_D_D
        e_mod_ev = e_mod_j / J_PER_MOL_PER_EV
        e_exp_ev = float(pt["exp_value_eV"])
        rel_err_pct = 100.0 * (e_mod_ev - e_exp_ev) / e_exp_ev
        diff_rows.append({
            "dataset": "kimizuka2018_diffusivity_barriers",
            "id": pt["id"],
            "isotope": iso,
            "T_K": T_REF_K,
            "p_bar": np.nan,
            "observable": "E_D_eV",
            "exp_value": e_exp_ev,
            "exp_sigma": np.nan,
            "model_value": e_mod_ev,
            "abs_err": e_mod_ev - e_exp_ev,
            "rel_err_pct": rel_err_pct,
            "z_score": np.nan,
            "unit": "eV",
            "status": "WITHIN_5PCT" if abs(rel_err_pct) <= 5.0 else "DISCREPANCY_EXPOSED",
        })
    df_diff = pd.DataFrame(diff_rows)

    D_H_298 = diff_params.diffusivity(T_REF_K, "H")
    D_D_298 = diff_params.diffusivity(T_REF_K, "D")
    # Crossover temperature where D_D(T) == D_H(T):
    # D0_D * exp(-E_D_D / (R*T)) = D0_H * exp(-E_D_H / (R*T))
    # => T_cross = (E_D_H - E_D_D) / (R * ln(D0_H / D0_D))
    T_cross_K = (diff_params.E_D_H - diff_params.E_D_D) / (
        R_GAS * math.log(diff_params.D0_H / diff_params.D0_D)
    )

    df_point_checks = pd.concat([df_neutron, df_crit, df_diff], ignore_index=True)

    neutron_by_id = df_neutron.set_index("id")
    crit_by_id = df_crit.set_index("id")
    pc_exp = float(crit_by_id.loc["gillespie1936_pc_pdh", "exp_value"])
    c_sup_exp = float(crit_by_id.loc["pmc6160979_supercritical_613K_7bar", "exp_value"])

    summary = {
        "epistemic_scope": data["epistemic_scope"],
        "finger2022_360K": {
            "T_K": T_f22,
            "model_p_plat_bar": p_coex_mod_360,
            "exp_absorption_coex_p_bar": p_coex_exp_360,
            "absorption_over_maxwell_ratio": p_coex_ratio_360,
            "c_alpha_exp": float(neutron_by_id.loc["finger2022_alpha_coex_0.25MPa", "exp_value"]),
            "c_alpha_model": float(coex_360["c_alpha"]),
            "c_beta_exp": float(neutron_by_id.loc["finger2022_beta_coex_0.25MPa", "exp_value"]),
            "c_beta_model": float(coex_360["c_beta"]),
            "high_p_20bar_beta_exp": float(neutron_by_id.loc["finger2022_beta_2.0MPa", "exp_value"]),
            "high_p_20bar_beta_model": float(
                df_neutron.loc[df_neutron["id"] == "finger2022_beta_2.0MPa", "model_value"].iloc[0]
            ),
            "high_p_20bar_beta_rel_err_pct": float(
                df_neutron.loc[df_neutron["id"] == "finger2022_beta_2.0MPa", "rel_err_pct"].iloc[0]
            ),
        },
        "sharpe2025_hysteresis": {
            "D_fraction_in_hysteresis_band": float(
                df_sharpe.loc[df_sharpe["isotope"] == "D", "in_hysteresis_band"].mean()
            ),
            "H_fraction_in_hysteresis_band": float(
                df_sharpe.loc[df_sharpe["isotope"] == "H", "in_hysteresis_band"].mean()
            ),
            "D_mean_abs_err_vs_geomid_pct": float(
                df_sharpe.loc[df_sharpe["isotope"] == "D", "rel_err_vs_geomid_pct"].abs().mean()
            ),
            "H_mean_abs_err_vs_geomid_pct": float(
                df_sharpe.loc[df_sharpe["isotope"] == "H", "rel_err_vs_geomid_pct"].abs().mean()
            ),
            "model_dH_D_kJ_mol": van_t_hoff_enthalpy_kJ_per_mol_X2("D"),
            "model_dH_H_kJ_mol": van_t_hoff_enthalpy_kJ_per_mol_X2("H"),
            "table_label_audit_note": sh["table_label_audit_note"],
        },
        "critical_and_supercritical_pdh": {
            "p_c_exp_bar": pc_exp,
            "p_c_model_bar": pc_h,
            "p_c_model_critical_temperature_K": tc_h,
            "p_c_experimental_critical_temperature_K": float(crit_by_id.loc["gillespie1936_pc_pdh", "T_K"]),
            "p_c_rel_err_pct": 100.0 * (pc_h - pc_exp) / pc_exp,
            "supercritical_613K_7bar_exp": c_sup_exp,
            "supercritical_613K_7bar_model": c_sup_613,
            "supercritical_rel_err_pct": 100.0 * (c_sup_613 - c_sup_exp) / c_sup_exp,
        },
        "diffusivity_isotope_effect": {
            "D_H_298K_m2_s": D_H_298,
            "D_D_298K_m2_s": D_D_298,
            "inverse_isotope_ratio_DD_over_DH_298K": D_D_298 / D_H_298,
            "inverse_isotope_effect_predicted": bool(D_D_298 > D_H_298),
            "crossover_temperature_K": T_cross_K,
        },
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        df_point_checks.to_csv(out / "out_of_sample_point_checks.csv", index=False)
        df_sharpe.to_csv(out / "out_of_sample_sharpe2025_hysteresis.csv", index=False)
        with open(out / "out_of_sample_validation.json", "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "summary": summary,
                    "point_checks": df_point_checks.to_dict(orient="records"),
                    "sharpe2025_hysteresis": df_sharpe.to_dict(orient="records"),
                },
                fh,
                indent=2,
            )

    return {
        "summary": summary,
        "point_checks": df_point_checks,
        "sharpe2025": df_sharpe,
        "neutron_360k": df_neutron,
        "critical_supercritical": df_crit,
        "diffusivity": df_diff,
    }
