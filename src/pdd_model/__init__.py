"""Physically grounded, SI-unit dynamical model for pulsed Pd-D systems."""

from .constants import (
    DELTA_H_ABS_D,
    DELTA_H_ABS_H,
    E_REV_D2O,
    E_REV_H2O,
    E_TH_D2O,
    E_TH_H2O,
    FARADAY,
    Q_DET_W,
    R_GAS,
    SIGMA_Q_W,
    T_REF_K,
    T_SAFE_MAX_C,
    T_SAFE_MAX_K,
)
from .empirical import (
    EmpiricalMetadata,
    EmpiricalRun,
    StageACalibration,
    StageBAuditResult,
    audit_stage_b_empirical,
    calibrate_stage_a_empirical,
    export_empirical_templates,
    load_empirical_run,
    run_archival_literature_audit,
)
from .identifiability import (
    compute_fim_analysis,
    compute_profile_likelihoods,
    run_identifiability_suite,
)
from .model import ModelParams, PulseProtocol, simulate_batch, simulate_single
from .radial_diffusion import (
    DiffusivityParams,
    build_cylindrical_grid,
    simulate_radial_1d,
)
from .thermodynamics import (
    chemical_potential,
    critical_point,
    effective_chemical_potential,
    free_energy_molar,
    invert_resistance_ratio,
    maxwell_coexistence,
    plateau_pressure_bar,
    resistance_ratio,
)

__version__ = "1.3.0"

__all__ = [
    "R_GAS",
    "FARADAY",
    "T_REF_K",
    "E_TH_D2O",
    "E_TH_H2O",
    "E_REV_D2O",
    "E_REV_H2O",
    "DELTA_H_ABS_D",
    "DELTA_H_ABS_H",
    "T_SAFE_MAX_K",
    "T_SAFE_MAX_C",
    "SIGMA_Q_W",
    "Q_DET_W",
    "ModelParams",
    "PulseProtocol",
    "simulate_single",
    "simulate_batch",
    "DiffusivityParams",
    "build_cylindrical_grid",
    "simulate_radial_1d",
    "compute_fim_analysis",
    "compute_profile_likelihoods",
    "run_identifiability_suite",
    "free_energy_molar",
    "chemical_potential",
    "effective_chemical_potential",
    "maxwell_coexistence",
    "critical_point",
    "plateau_pressure_bar",
    "resistance_ratio",
    "invert_resistance_ratio",
    "EmpiricalMetadata",
    "EmpiricalRun",
    "StageACalibration",
    "StageBAuditResult",
    "load_empirical_run",
    "calibrate_stage_a_empirical",
    "audit_stage_b_empirical",
    "run_archival_literature_audit",
    "export_empirical_templates",
]
