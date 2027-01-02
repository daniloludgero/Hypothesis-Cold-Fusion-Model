"""Tests for control-only calibration and blind H0 vs H1 hypothesis discrimination."""

from __future__ import annotations

from dataclasses import replace

from pdd_model.falsification import evaluate_stage_b_case, run_blind_falsification_suite
from pdd_model.model import ModelParams, PulseProtocol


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


def test_paired_rule_survives_shared_conductance_error_that_fools_fixed_nuisances():
    base = ModelParams()
    shifted = replace(base, UA=base.UA * 0.97)
    res = evaluate_stage_b_case(
        base, shifted, shifted, PulseProtocol(),
        rules=("fixed", "paired"), n_replicates=4, seed=11,
    )
    assert all(d["detected_H1"] for d in res["fixed"])
    assert not any(d["detected_H1"] for d in res["paired"])


def test_paired_rule_still_detects_a_source():
    base = ModelParams()
    res = evaluate_stage_b_case(
        base, replace(base, Q0=0.45), base, PulseProtocol(), hypothesis="H1",
        rules=("paired",), n_replicates=4, seed=12,
    )
    assert all(d["detected_H1"] for d in res["paired"])
    assert all(abs(d["q0_hat_W"] - 0.45) < 0.1 for d in res["paired"])
