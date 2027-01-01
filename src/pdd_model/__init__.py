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
from .model import ModelParams, PulseProtocol, simulate_batch, simulate_single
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

__version__ = "1.0.0"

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
    "free_energy_molar",
    "chemical_potential",
    "effective_chemical_potential",
    "maxwell_coexistence",
    "critical_point",
    "plateau_pressure_bar",
    "resistance_ratio",
    "invert_resistance_ratio",
]
