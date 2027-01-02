"""Instantaneous gas balance for an open cell without stored gas inventory.

Loading is measured in atoms per Pd site.  One electron reduces one isotope
atom and two reduced atoms form a hydrogen molecule.  Oxygen production is
assumed to be the only anodic reaction.  Desorbed isotope joins the available
hydrogen gas.  The recombination fraction applies to the instantaneous
stoichiometrically available gas pairs, with no stored gas or external oxygen.
"""

import numpy as np

from .constants import FARADAY


def recombination_current(current_A, loading_rate, n_pd, fraction):
    """Return the current-equivalent rate of recombination (amperes)."""
    current = np.maximum(np.asarray(current_A, dtype=float), 0.0)
    available_hydrogen = np.maximum(current - FARADAY * n_pd * loading_rate, 0.0)
    return np.asarray(fraction) * np.minimum(current, available_hydrogen)
