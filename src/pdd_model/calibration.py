"""Calibration of the inputs that were checked against published data.

"measured" (default, used in the paper):
- diffusivities from an Arrhenius fit to the H and D data of Volkl et al. (1971), digitised from
  Kimizuka et al. (2019, Fig. 5b) (data/validation/volkl1971_pd_diffusivity_digitised.csv);
- R/R0 anchors at loadings of 0.70 and above from the SRI curve of McKubre & Tanzella (2006, Fig. 5)
  (data/validation/mckubre2006_resistance_digitised.csv). Anchors below 0.70 are project values.

"original": the inputs used before that check. Set PDD_CALIBRATION=original to reproduce
variants/original/.
"""

from __future__ import annotations

import os

CALIBRATIONS = ("measured", "original")
CALIBRATION = os.environ.get("PDD_CALIBRATION", "measured")
if CALIBRATION not in CALIBRATIONS:
    raise ValueError(f"PDD_CALIBRATION must be one of {CALIBRATIONS}, got {CALIBRATION!r}")
MEASURED = CALIBRATION == "measured"

# Duty cycles just below and just above the crossing boundary at j_on = 3500 A/m^2, period 240 s.
BOUNDARY_DUTY: tuple[float, float] = (0.41, 0.43) if MEASURED else (0.44, 0.46)
