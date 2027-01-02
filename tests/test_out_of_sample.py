"""Tests for partial out-of-calibration validation against independent open-access data."""

from __future__ import annotations

import hashlib
from pathlib import Path

from pdd_model.out_of_sample import run_out_of_sample_validation


def test_out_of_sample_validation_reproducible(tmp_path: Path):
    res = run_out_of_sample_validation(output_dir=tmp_path)
    summary = res["summary"]

    # Output artifacts written
    assert (tmp_path / "out_of_sample_validation.json").exists()
    assert (tmp_path / "out_of_sample_point_checks.csv").exists()
    assert (tmp_path / "out_of_sample_sharpe2025_hysteresis.csv").exists()

    # Finger et al. (2022) in-situ neutron diffraction at 360 K:
    # c_alpha and c_beta coexistence boundaries consistent within 3 sigma
    df_n = res["neutron_360k"].set_index("id")
    assert abs(float(df_n.loc["finger2022_alpha_coex_0.25MPa", "z_score"])) < 3.0
    assert abs(float(df_n.loc["finger2022_beta_coex_0.25MPa", "z_score"])) < 3.0
    # High-pressure beta discrepancy is honestly exposed (model overestimates x at 20 bar)
    assert float(df_n.loc["finger2022_beta_2.0MPa", "rel_err_pct"]) > 10.0
    assert df_n.loc["finger2022_beta_2.0MPa", "status"] == "OUTSIDE_3_REPORTED_COMPOSITION_SIGMA"

    # Sharpe (2025) Pd-D hysteresis band coverage
    assert summary["sharpe2025_hysteresis"]["D_fraction_in_hysteresis_band"] == 1.0

    # Critical pressure p_c(Pd-H) overestimation is exposed rather than hidden
    assert summary["critical_and_supercritical_pdh"]["p_c_rel_err_pct"] > 50.0

    # Inverse isotope effect in FCC Pd diffusivity at 298.15 K
    diff_info = summary["diffusivity_isotope_effect"]
    assert diff_info["inverse_isotope_effect_predicted"] is True
    assert 1.05 < diff_info["inverse_isotope_ratio_DD_over_DH_298K"] < 1.25


def test_raw_tclab_provenance_hashes_complete():
    root = Path(__file__).resolve().parents[1]
    prov = (root / "data" / "empirical" / "raw" / "PROVENANCE.md").read_text(encoding="utf-8")
    for fname in (
        "tclab_siso_step_test.csv",
        "tclab_mimo_energy_balance.txt",
        "tclab_siso_long_850s.csv",
    ):
        digest = hashlib.sha256((root / "data" / "empirical" / "raw" / fname).read_bytes()).hexdigest()
        assert digest in prov, f"Missing SHA-256 digest for {fname} in PROVENANCE.md"


def test_summary_uses_changed_input_values(tmp_path: Path):
    import json
    from pdd_model.out_of_sample import load_independent_dataset

    data = load_independent_dataset()
    datasets = data["datasets"]
    neutron = datasets["finger2022_neutron_pdd_360k"]["points"]
    neutron[1]["x_exp"] = 0.04
    neutron[1]["p_D2_bar"] = 2.7
    critical = datasets["critical_and_supercritical_pdh"]["points"]
    critical[0]["exp_value"] = 22.0
    critical[3]["exp_value"] = 0.025
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    summary = run_out_of_sample_validation(dataset_path=path)["summary"]
    assert summary["finger2022_360K"]["c_alpha_exp"] == 0.04
    assert summary["finger2022_360K"]["exp_absorption_coex_p_bar"] == 2.7
    assert summary["critical_and_supercritical_pdh"]["p_c_exp_bar"] == 22.0
    assert summary["critical_and_supercritical_pdh"]["supercritical_613K_7bar_exp"] == 0.025
    assert summary["critical_and_supercritical_pdh"]["p_c_rel_err_pct"] == (100.0 * (summary["critical_and_supercritical_pdh"]["p_c_model_bar"] - 22.0) / 22.0)
