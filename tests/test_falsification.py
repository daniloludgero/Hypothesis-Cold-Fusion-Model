"""Tests for control-only calibration and blind H0 vs H1 hypothesis discrimination."""

from __future__ import annotations

from pdd_model.falsification import run_blind_falsification_suite


def test_control_calibration_and_blind_falsification():
    res = run_blind_falsification_suite(n_replicates=12, seed=2026, output_dir=None)
    m = res["metrics"]
    cal = m["calibration"]

    # Layer-1 calorimeter recovery within 5%
    assert abs(cal["C_th_rel_err_pct"]) < 5.0
    assert abs(cal["UA_rel_err_pct"]) < 5.0

    # Statistical discrimination benchmarks
    assert m["fpr_H0_clean"] <= 0.10
    assert m["fpr_H2O_control"] <= 0.10
    assert m["tpr_H1_strong"] >= 0.90
    assert m["median_2lnB10_H1_strong"] > 10.0
    assert m["roc_auc_strong"] >= 0.90
