"""SI physical constants and default benchtop Pd-D apparatus parameters.

References:
- CODATA 2018/2022 fundamental constants (R_GAS, FARADAY).
- NIST standard enthalpies of formation at 298.15 K:
    D2O(l): -294.60 kJ/mol -> E_th = 294600 / (2 * 96485.33212) = 1.52666 V
    H2O(l): -285.83 kJ/mol -> E_th = 285830 / (2 * 96485.33212) = 1.48121 V
    Reversible potentials:
    D2O(l): -243.44 kJ/mol -> E_rev = 1.2615 V
    H2O(l): -237.13 kJ/mol -> E_rev = 1.2288 V
- Hydride formation enthalpies (exothermic on absorption, per mol atomic X):
    Flanagan & Oates (1991), Annu. Rev. Mater. Sci. 21:269-304.
    Lasser & Klatt (1983), Phys. Rev. B 28:748-758.
"""

from __future__ import annotations

import math

# Fundamental constants (SI)
R_GAS: float = 8.314462618        # J mol^-1 K^-1
FARADAY: float = 96485.33212      # C mol^-1
P_STD_PA: float = 1.0e5           # Pa (1 bar standard state)
T_REF_K: float = 298.15           # K (25 C)
T_ZERO_C_K: float = 273.15        # K (0 C)

# Palladium bulk properties (FCC, 298 K)
RHO_PD: float = 12023.0           # kg m^-3
M_PD: float = 0.10642             # kg mol^-1

# Default benchtop cathode geometry: cylindrical Pd wire/rod
DEFAULT_CATHODE_RADIUS_M: float = 1.0e-3   # 1.0 mm radius (2.0 mm diameter)
DEFAULT_CATHODE_LENGTH_M: float = 0.03     # 3.0 cm length
DEFAULT_A_PD: float = 2.0 * math.pi * DEFAULT_CATHODE_RADIUS_M * DEFAULT_CATHODE_LENGTH_M
DEFAULT_V_PD: float = math.pi * (DEFAULT_CATHODE_RADIUS_M ** 2) * DEFAULT_CATHODE_LENGTH_M
DEFAULT_N_PD: float = RHO_PD * DEFAULT_V_PD / M_PD

# Electrolysis voltages at 298.15 K (V)
E_TH_D2O: float = 1.527
E_TH_H2O: float = 1.481
E_REV_D2O: float = 1.262
E_REV_H2O: float = 1.229

# Absorption enthalpies per mole of atomic isotope (negative = exothermic on absorption)
DELTA_H_ABS_D: float = -17700.0   # J mol^-1 D (-35.4 kJ / mol D2)
DELTA_H_ABS_H: float = -19500.0   # J mol^-1 H (-39.0 kJ / mol H2)

# Default isoperibol calorimeter specifications (SI)
DEFAULT_C_TH: float = 150.0       # J K^-1 effective thermal capacitance
DEFAULT_UA: float = 0.25          # W K^-1 overall heat-transfer conductance (tau_th = 600 s)
DEFAULT_T_BATH_K: float = 298.15  # K (25 C thermostat bath)
T_SAFE_MAX_K: float = 358.15      # K (85 C, margin below D2O boiling at 101.4 C)
T_SAFE_MAX_C: float = T_SAFE_MAX_K - T_ZERO_C_K

# Calorimeter noise floor & operational detection threshold
SIGMA_Q_W: float = 0.05           # W (50 mW baseline calorimetric uncertainty)
Q_DET_W: float = 3.0 * SIGMA_Q_W  # W (150 mW, 3-sigma detection threshold)

# Isotope property lookup
ISOTOPE_PROPS = {
    "D": {
        "E_th": E_TH_D2O,
        "E_rev": E_REV_D2O,
        "delta_H_abs": DELTA_H_ABS_D,
        "delta_D": 1.0,
    },
    "H": {
        "E_th": E_TH_H2O,
        "E_rev": E_REV_H2O,
        "delta_H_abs": DELTA_H_ABS_H,
        "delta_D": 0.0,
    },
}


def get_isotope_props(isotope: str) -> dict[str, float]:
    """Return physical constants dictionary for isotope 'D' or 'H'."""
    key = isotope.upper()
    if key not in ISOTOPE_PROPS:
        raise ValueError(f"Unsupported isotope '{isotope}'. Expected 'D' or 'H'.")
    return ISOTOPE_PROPS[key]
