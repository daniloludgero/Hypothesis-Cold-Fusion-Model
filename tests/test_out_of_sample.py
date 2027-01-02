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
    assert df_n.loc["finger2022_beta_2.0MPa", "status"] == "DISCREPANCY_EXPOSED"

    # Sharpe (2025) Pd-D hysteresis band coverage
    assert summary["sharpe2025_hysteresis"]["D_fraction_in_hysteresis_band"] == 1.0

    # Critical pressure p_c(Pd-H) overestimation is exposed rather than hidden
    assert summary["critical_and_supercritical_pdh"]["p_c_rel_err_pct"] > 50.0

    # Inverse isotope effect in FCC Pd diffusivity at 298.15 K
    diff_info = summary["diffusivity_isotope_effect"]
    assert diff_info["inverse_isotope_effect_verified"] is True
    # Volkl et al. (1971) data give D_D / D_H of about 1.26 at 298 K
    assert 1.15 < diff_info["inverse_isotope_ratio_DD_over_DH_298K"] < 1.35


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


def test_diffusivity_against_digitised_volkl1971_data():
    """D(T) reproduces the data it was fitted to, Volkl et al. (1971), within 20% above 250 K."""
    import numpy as np
    import pandas as pd

    from pdd_model.transport import DiffusivityParams

    path = Path(__file__).resolve().parents[1] / "data" / "validation" / "volkl1971_pd_diffusivity_digitised.csv"
    data = pd.read_csv(path)
    data = data[data["T_K"] >= 250.0]
    for isotope, group in data.groupby("isotope"):
        ratio = DiffusivityParams().diffusivity(group["T_K"].to_numpy(), isotope) / group["D_m2_s"].to_numpy()
        assert np.all(np.abs(ratio - 1.0) < 0.20), (isotope, ratio)
