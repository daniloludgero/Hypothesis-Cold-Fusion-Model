"""Choice of calibration for the two inputs that were checked against published data.

Set the environment variable PDD_CALIBRATION=measured to use the alternative set.
The default reproduces the results reported in the paper.

"measured" replaces:
- diffusivities by an Arrhenius fit to the H and D data of Volkl et al. (1971), digitised from
  Kimizuka et al. (2019, Fig. 5b) (data/validation/volkl1971_pd_diffusivity_digitised.csv);
- R/R0 anchors at loadings of 0.70 and above by the SRI curve of McKubre & Tanzella (2006, Fig. 5)
  (data/validation/mckubre2006_resistance_digitised.csv). Anchors below 0.70 are unchanged.
"""

from __future__ import annotations

import os

CALIBRATIONS = ("default", "measured")
CALIBRATION = os.environ.get("PDD_CALIBRATION", "default")
if CALIBRATION not in CALIBRATIONS:
    raise ValueError(f"PDD_CALIBRATION must be one of {CALIBRATIONS}, got {CALIBRATION!r}")
MEASURED = CALIBRATION == "measured"
