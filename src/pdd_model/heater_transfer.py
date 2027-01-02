"""Does a heater calibration transfer to data it has not seen?

Fits a family of thermal models to the first part of a heater record and measures
the constant power each model needs to explain the rest. All the input power is
known, so that power is calibration bias.

States: heater temperature H and, in the two-state models, a sensor S that follows
it with time constant tau.
    C dH/dt = P(t) + q - UA (H - Ta) - k_rad (H^4 - Ta^4) + k_12 (T2(t) - H)
    dS/dt   = (H - S) / tau
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

# Model name -> free parameters, in the order of _PARAMS.
MODELS: dict[str, tuple[str, ...]] = {
    "one_state": ("C", "UA"),
    "one_state_rad": ("C", "UA", "k_rad"),
    "two_state": ("C", "UA", "tau"),
    "two_state_rad": ("C", "UA", "k_rad", "tau"),
    "two_state_coupled": ("C", "UA", "tau", "k_12"),
    "two_state_rad_coupled": ("C", "UA", "k_rad", "tau", "k_12"),
}
_PARAMS = ("C", "UA", "k_rad", "tau", "k_12")
_START = np.array([4.0, 0.012, 0.5, 15.0, 0.002])
_LOWER = np.array([0.1, 1.0e-5, 0.0, 1.0, 0.0])
_UPPER = np.array([100.0, 0.2, 50.0, 200.0, 0.1])
K_RAD_UNIT = 1.0e-9  # W K^-4, scale of the fitted radiative coefficient


@dataclass(frozen=True)
class HeaterRecord:
    name: str
    t_s: np.ndarray
    P_W: np.ndarray
    T_K: np.ndarray
    T_ambient_K: float
    T_neighbour_K: np.ndarray | None = None


@dataclass(frozen=True)
class TransferResult:
    record: str
    model: str
    split_s: float
    params: dict[str, float]
    train_rmse_K: float
    bias_W: float
    heldout_rmse_K: float
    prediction_K: np.ndarray


def simulate_heater(rec: HeaterRecord, x: np.ndarray, two_state: bool, start: int = 0,
                    q_W: float = 0.0, H0: float | None = None, S0: float | None = None) -> np.ndarray:
    """Integrate the thermal model from sample `start`; input power is held between samples."""
    C, UA, k_rad, tau, k_12 = (float(v) for v in x)
    k_rad *= K_RAD_UNIT
    t, P = rec.t_s[start:].tolist(), rec.P_W[start:].tolist()
    Ta = rec.T_ambient_K
    T2 = rec.T_neighbour_K[start:].tolist() if rec.T_neighbour_K is not None else None
    S = float(rec.T_K[start]) if S0 is None else S0
    H = S if H0 is None else H0
    out = [S if two_state else H]
    Ta4 = Ta**4
    for i in range(len(t) - 1):
        n_sub = max(1, int(np.ceil((t[i + 1] - t[i]) / 0.5)))
        h = (t[i + 1] - t[i]) / n_sub
        for _ in range(n_sub):
            flow = P[i] + q_W - UA * (H - Ta)
            if k_rad:
                flow -= k_rad * (H**4 - Ta4)
            if k_12 and T2 is not None:
                flow += k_12 * (T2[i] - H)
            S += h * (H - S) / tau
            H += h * flow / C
        out.append(S if two_state else H)
    return np.asarray(out)


def fit_and_transfer(rec: HeaterRecord, model: str, split_s: float) -> TransferResult:
    """Fit `model` before `split_s`, freeze it, and fit only a constant power afterwards.

    In the two-state models the heater temperature at the split is not observed, so it
    is fitted together with the constant power.
    """
    free = MODELS[model]
    mask = np.array([p in free for p in _PARAMS])
    two_state = "tau" in free
    k = int(np.searchsorted(rec.t_s, split_s))
    train = HeaterRecord(rec.name, rec.t_s[:k], rec.P_W[:k], rec.T_K[:k], rec.T_ambient_K,
                         None if rec.T_neighbour_K is None else rec.T_neighbour_K[:k])

    def full(z: np.ndarray) -> np.ndarray:
        x = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
        x[mask] = z
        return x

    fits = [
        least_squares(lambda z: simulate_heater(train, full(z), two_state) - train.T_K, (_START * s)[mask],
                      bounds=(_LOWER[mask], _UPPER[mask]), x_scale="jac")
        for s in (1.0, 0.4)
    ]
    fit = min(fits, key=lambda f: f.cost)
    x = full(fit.x)
    S0 = float(np.mean(rec.T_K[max(0, k - 2):k + 3]))

    def heldout(z: np.ndarray) -> np.ndarray:
        H0 = z[1] if two_state else S0
        return simulate_heater(rec, x, two_state, start=k, q_W=z[0], H0=H0, S0=S0) - rec.T_K[k:]

    held = least_squares(heldout, [0.0, S0] if two_state else [0.0], x_scale=[0.05, 2.0] if two_state else 1.0)
    return TransferResult(
        record=rec.name, model=model, split_s=float(split_s),
        params={p: float(x[i]) for i, p in enumerate(_PARAMS) if mask[i]},
        train_rmse_K=float(np.sqrt(np.mean(fit.fun**2))),
        bias_W=float(held.x[0]),
        heldout_rmse_K=float(np.sqrt(np.mean(held.fun**2))),
        prediction_K=simulate_heater(rec, x, two_state),
    )
