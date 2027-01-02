"""Tests for Redlich-Kister-Lacher thermodynamics, Maxwell coexistence, and R/R0 observable."""

from __future__ import annotations

import numpy as np
import pytest

from pdd_model.benchmarks import run_literature_benchmarks
from pdd_model.thermodynamics import (
    chemical_potential,
    critical_point,
    effective_chemical_potential,
    invert_resistance_ratio,
    maxwell_coexistence,
    plateau_pressure_bar,
    resistance_ratio,
    van_t_hoff_enthalpy_kJ_per_mol_X2,
)


def test_maxwell_coexistence_equal_area_and_boundaries():
    for iso in ("D", "H"):
        coex = maxwell_coexistence(298.15, isotope=iso)
        assert abs(coex["area_residual"]) < 1.0e-6
        assert 0.014 <= coex["c_alpha"] <= 0.024
        assert 0.58 <= coex["c_beta"] <= 0.63
        # Chemical potential equality at alpha and beta phase boundaries
        mu_a = float(chemical_potential(coex["c_alpha"], 298.15, isotope=iso))
        mu_b = float(chemical_potential(coex["c_beta"], 298.15, isotope=iso))
        assert abs(mu_a - coex["mu_plat"]) < 1.0e-3
        assert abs(mu_b - coex["mu_plat"]) < 1.0e-3


def test_critical_points_and_isotope_ratio():
    tc_d, _ = critical_point("D")
    tc_h, _ = critical_point("H")
    assert 540.0 <= tc_d <= 560.0
    assert 555.0 <= tc_h <= 575.0
    assert tc_h > tc_d

    p_d = plateau_pressure_bar(298.15, "D")
    p_h = plateau_pressure_bar(298.15, "H")
    assert 0.068 <= p_d <= 0.085
    assert 0.017 <= p_h <= 0.024
    assert 3.3 <= (p_d / p_h) <= 4.2


def test_van_t_hoff_enthalpies():
    dh_d = van_t_hoff_enthalpy_kJ_per_mol_X2("D")
    dh_h = van_t_hoff_enthalpy_kJ_per_mol_X2("H")
    assert pytest.approx(-35.4, abs=0.5) == dh_d
    assert pytest.approx(-39.0, abs=0.5) == dh_h


def test_effective_chemical_potential_monotone_in_gap():
    c_grid = np.linspace(0.005, 0.995, 500)
    for iso in ("D", "H"):
        mu_eff = effective_chemical_potential(c_grid, np.full_like(c_grid, 298.15), isotope=iso)
        diffs = np.diff(mu_eff)
        # Non-decreasing everywhere (flat plateau inside miscibility gap)
        assert np.all(diffs >= -1.0e-8)


def test_resistance_ratio_landmarks_and_inversion():
    # Pd-D landmarks
    assert pytest.approx(1.00, rel=0.02) == resistance_ratio(0.0, 298.15, "D")
    assert pytest.approx(1.96, rel=0.02) == resistance_ratio(0.76, 298.15, "D")
    assert pytest.approx(1.24, rel=0.02) == resistance_ratio(1.00, 298.15, "D")
    # Pd-H landmarks
    assert pytest.approx(1.809, rel=0.02) == resistance_ratio(0.76, 298.15, "H")
    assert pytest.approx(1.05, rel=0.02) == resistance_ratio(1.00, 298.15, "H")
    # High-branch inversion round-trip
    for c_true in (0.78, 0.85, 0.90, 0.96):
        rr = float(resistance_ratio(c_true, 315.0, "D"))
        c_inv = invert_resistance_ratio(rr, 315.0, "D", branch="high")
        assert abs(c_inv - c_true) < 1.0e-4


def test_literature_benchmarks_accuracy():
    res = run_literature_benchmarks(output_dir=None)
    m = res["metrics"]
    assert m["pct_max_abs_rel_err_pct"] < 5.0
    assert m["phase_max_abs_rel_err_pct"] < 5.0
    assert m["rr_max_abs_rel_err_pct"] < 2.0
