"""Unit tests for empirical calorimetry ingestion, Stage A/B blind audit, and archival benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pdd_model.constants import T_ZERO_C_K
from pdd_model.empirical import (
    EmpiricalMetadata,
    audit_stage_b_empirical,
    calibrate_stage_a_empirical,
    export_empirical_templates,
    load_empirical_run,
    run_archival_literature_audit,
)
from pdd_model.falsification import generate_noisy_observations
from pdd_model.model import ModelParams, PulseProtocol, simulate_single


def test_empirical_csv_ingestion_aliases_and_qc(tmp_path: Path):
    # Deliberately unsorted, with duplicate timestamp, NaN row, time in hours, current in mA
    df = pd.DataFrame({
        "time_h": [0.0, 0.02, 0.01, 0.01, 0.03, 0.05],
        "I_mA": [100.0, 100.0, 100.0, 100.0, np.nan, 100.0],
        "voltage_v": [3.5, 3.5, 3.5, 3.5, 3.5, 3.5],
        "T_cell_C": [25.0, 26.0, 25.5, 25.6, 26.5, 27.0],
        "T_bath_C": [25.0, 25.0, 25.0, 25.0, 25.0, 25.0],
    })
    csv_path = tmp_path / "messy_log.csv"
    df.to_csv(csv_path, index=False)

    run = load_empirical_run(csv_path, metadata=EmpiricalMetadata(run_id="messy", isotope="D", T_cell_offset_K=-0.25))
    assert run.qc["n_dropped_nan"] == 1
    assert run.qc["n_dropped_dup"] == 1
    assert run.qc["n_valid"] == 4
    assert np.all(np.diff(run.t_s) > 0.0)
    assert np.isclose(run.t_s[-1], 0.05 * 3600.0)
    assert np.allclose(run.I_A, 0.1)
    assert np.isclose(run.T_cell_K[0], 25.0 + T_ZERO_C_K - 0.25)
    assert not run.qc["is_uniform_dt"]


def test_empirical_stage_a_and_b_blind_discrimination(tmp_path: Path):
    tpl = export_empirical_templates(tmp_path, seed=2026)

    heater_run = load_empirical_run(tpl["heater"], metadata=EmpiricalMetadata(run_id="heater", isotope="blank"))
    h2o_run = load_empirical_run(
        tpl["h2o"],
        metadata=EmpiricalMetadata(run_id="h2o_ctrl", isotope="H", eta_rec=0.12),
    )
    d2o_null_run = load_empirical_run(
        tpl["d2o"],
        metadata=EmpiricalMetadata(run_id="d2o_null", isotope="D", eta_rec=0.12),
    )

    cal = calibrate_stage_a_empirical(heater_run, h2o_run=h2o_run)
    assert abs(cal.C_th_hat - 150.0) / 150.0 < 0.02
    assert abs(cal.UA_hat - 0.25) / 0.25 < 0.02
    assert abs(cal.h2o_integral_Q_W) < 0.05

    # H2O control must pass and never declare H1
    audit_h2o = audit_stage_b_empirical(h2o_run, cal)
    assert audit_h2o.verdict == "CONTROL_PASS"

    # D2O null run must be consistent with H0
    audit_null = audit_stage_b_empirical(d2o_null_run, cal)
    assert audit_null.loading_rate_source == "resistance_estimate"
    from dataclasses import replace
    no_resistance = audit_stage_b_empirical(replace(d2o_null_run, R_R0=None), cal)
    assert no_resistance.to_summary_dict()["loading_rate_source"] == "assumed_zero"
    assert audit_null.verdict == "CONSISTENT_WITH_H0"
    assert audit_null.two_ln_B10 < 0.0
    assert abs(audit_null.Q_ex_integral_W) < 0.05

    # D2O strong H1 run (Q0 = 2.0 W so it exceeds even full recombination bound)
    p = ModelParams(Q0=2.0)
    u = PulseProtocol(sigma_t=4.0)
    sim_pos = simulate_single(p, u, isotope="D", hypothesis="H1", seed=2035)
    obs_pos = generate_noisy_observations(sim_pos, seed=2036)
    pos_csv = tmp_path / "d2o_h1.csv"
    pd.DataFrame({
        "t_s": obs_pos["t"],
        "I_A": obs_pos["I_meas"],
        "V_V": obs_pos["V_meas"],
        "P_heater_W": np.zeros_like(obs_pos["t"]),
        "T_cell_C": obs_pos["T_meas_C"],
        "T_bath_C": np.full_like(obs_pos["t"], p.T_bath - T_ZERO_C_K),
        "R_R0": obs_pos["RR_meas"],
    }).to_csv(pos_csv, index=False)

    d2o_pos_run = load_empirical_run(
        pos_csv,
        metadata=EmpiricalMetadata(run_id="d2o_h1", isotope="D", eta_rec=p.eta_rec),
    )
    audit_pos = audit_stage_b_empirical(d2o_pos_run, cal)
    assert audit_pos.verdict in ("H1_SUPPORTED", "H1_SUPPORTED_CHECK_RECOMBINATION")
    assert audit_pos.two_ln_B10 > 6.0
    # The recovered mean power must match the prescribed one, not merely be positive.
    assert abs(audit_pos.Q_ex_integral_W - float(np.mean(sim_pos["Q_anom"]))) < 0.03


def test_archival_literature_audit_benchmarks(tmp_path: Path):
    res = run_archival_literature_audit(output_dir=tmp_path)
    s = res["summary"]
    # Miskelly 1989: epoch-matched power balance is within 2% for both H2O and D2O
    assert s["miskelly_all_matched_within_2pct"] is True
    assert s["miskelly_D2O_max_abs_Q_ex_matched_mW"] < 10.0
    # Uncalibrated cross-epoch UA drift produces a large >40 mW artifact
    assert s["miskelly_D2O_max_abs_drift_artifact_mW"] > 40.0
    # FPH 1989 Table 1: 7 of 9 points have P_meas <= P_app; only 2 exceed full recombination
    assert s["fph_1989_total_points"] == 9
    assert s["fph_1989_explainable_by_recombination"] == 7
    assert s["fph_1989_exceeding_full_recombination"] == 2
    assert (tmp_path / "archival_miskelly1989_audit.csv").exists()
    assert (tmp_path / "archival_fph1989_recombination_audit.csv").exists()


def test_real_hardware_tclab_stage_a_and_b_audit():
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_real_timeseries_audit.py"
    spec = importlib.util.spec_from_file_location("run_real_timeseries_audit", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    res = mod.run_all_real_benchmarks()
    by_name = {r["benchmark"]: r for r in res["summary_rows"]}

    # Well-identified SISO & MIMO blind null controls must pass despite colored noise
    assert by_name["SISO, linear loss (fit 0-390 s)"]["verdict"] == "CONTROL_PASS"
    assert by_name["SISO, radiative loss (fit 0-390 s)"]["verdict"] == "CONTROL_PASS"
    assert by_name["MIMO (fit 0-300 s)"]["verdict"] == "CONTROL_PASS"

    # Calibration-envelope traps must be flagged by the blank-control gate
    assert by_name["MIMO, heating ramp only (fit 0-100 s)"]["verdict"] == "CONTROL_BIAS_DETECTED"
    assert by_name["Long SISO, heating only (fit 0-505 s)"]["verdict"] == "CONTROL_BIAS_DETECTED"
    assert by_name["Long SISO, heating only (fit 0-505 s)"]["Q_ex_integral_mW"] > 100.0

    # With the noise variance estimated from 1.7 effective blocks, withheld power is
    # recovered as an estimate but does not reach strong evidence.
    null, large = by_name["MIMO 405-599 s, 0 mW withheld"], by_name["MIMO 405-599 s, 250 mW withheld"]
    assert null["verdict"] == "CONTROL_PASS"
    assert abs(large["Q_ex_integral_mW"] - null["Q_ex_integral_mW"] - 250.0) < 1.0e-6
    assert large["n_eff"] < 2.0
    assert null["two_ln_B10"] < large["two_ln_B10"] < 6.0

    # Sensor lag explains most of the training error on the short record, but no thermal
    # model removes the bias on the long one.
    transfer = mod.run_transfer_comparison()
    rmse = {(r.split_s, r.model): r.train_rmse_K for r in transfer if r.record == "SISO"}
    assert rmse[(300.0, "two_state")] < 0.35 * rmse[(300.0, "one_state")]
    assert min(r.bias_W for r in transfer if r.record == "Long SISO") > 0.05


def test_bayes_factor_penalizes_small_effective_samples():
    import numpy as np
    from pdd_model.empirical import _halfnormal_bayes_factor

    q = np.array([0.18, 0.22, 0.20, 0.19, 0.21, 0.20])
    many = _halfnormal_bayes_factor(np.tile(q, 50), 0.1, 300.0)[0]
    many_known = _halfnormal_bayes_factor(np.tile(q, 50), 0.1, 300.0, known_variance=True)[0]
    few = _halfnormal_bayes_factor(q, 0.1, 2.0)[0]
    few_known = _halfnormal_bayes_factor(q, 0.1, 2.0, known_variance=True)[0]
    assert few < few_known
    assert many > 50.0 and many_known > many


def test_empirical_power_accounts_for_hydrogen_retained_in_metal():
    from types import SimpleNamespace
    from pdd_model.constants import FARADAY, get_isotope_props
    from pdd_model.empirical import _conventional_power_W
    n = 0.01
    sample = SimpleNamespace(
        meta=SimpleNamespace(isotope="D", eta_rec=1.0, n_pd=n),
        I_A=np.array([1.0, 1.0, 1.0]), V_V=np.full(3, 2.0),
        P_heater_W=np.zeros(3),
    )
    rate = np.array([1.0, 0.0, -1.0]) / (FARADAY * n)
    result = _conventional_power_W(sample, loading_rate=rate)
    # Complete uptake leaves no gas to recombine, equilibrium and desorption
    # permit all electrolysis oxygen to recombine in this zero-storage model.
    eth = get_isotope_props("D")["E_th"]
    assert np.allclose(result, [2.0 - eth, 2.0, 2.0])
    assert np.allclose(_conventional_power_W(sample), np.full(3, 2.0))


def test_fph1989_reconstruction_reproduces_published_table2():
    """Excess heat as % of Joule heat, of cell input, and of input at 0.5 V (Table 2, last column per the errata)."""
    from pdd_model.empirical import FPH_1989_TABLE1

    published = [(23, 12, 60), (19, 11, 79), (5, 5, 81), (62, 27, 143), (46, 29, 247),
                 (14, 11, 189), (111, 53, 308), (66, 45, 438), (59, 48, 839)]
    for row, expected in zip(FPH_1989_TABLE1, published, strict=True):
        current_A = row["I_mA"] / 1000.0
        joule_W = current_A * (row["E_V"] - 1.54)
        computed = [100.0 * row["P_ex_K1_W"] / p for p in (joule_W, row["P_app_W"], 0.5 * current_A)]
        for value, target in zip(computed, expected):
            assert abs(value - target) <= max(1.6, 0.015 * target)
