"""Tests for transport with a moving alpha/beta phase boundary."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from pdd_model.model import ModelParams, PulseProtocol, simulate_single
from pdd_model.transport import build_cylindrical_grid, diffusion_modes, front_step, phi1

N = 32
W = build_cylindrical_grid(1.0, N, 0.005)["w_vol"]


def _run(c0: float, rate: float, steps: int, dt: float, rate_D: float = 4.0e-5, thermo: bool = False):
    c = np.full((1, N), c0)
    for _ in range(steps):
        c = front_step(c, np.array([rate]), np.array([298.15]), np.array([rate_D]), dt, "D", thermo)
    return c[0]


def test_front_step_conserves_inventory():
    c = _run(0.02, 2.0e-4, 300, 4.0, thermo=True)
    assert np.isclose(c @ W, 0.02 + 2.0e-4 * 1200.0, atol=1.0e-12)


def test_front_is_sharp_and_leaves_the_core_unfilled():
    c = _run(0.02, 2.0e-4, 300, 4.0)
    assert c[-1] > 0.6 and c[0] < 0.03
    # Hardly any volume sits inside the miscibility gap: at most the cell holding the front.
    assert int(((c > 0.05) & (c < 0.55)).sum()) <= 1


def test_front_step_matches_fickian_diffusion_in_a_single_phase():
    rate, rate_D, dt = 2.0e-5, 4.0e-5, 0.5
    front = _run(0.70, rate, 1200, dt, rate_D)
    lam, to_shell, to_modal, w = diffusion_modes(N)
    z = dt * rate_D * lam
    modal = np.full(N, 0.70) @ to_modal.T
    for _ in range(1200):
        modal = modal * np.exp(z) + dt * rate * phi1(z) * to_modal[:, -1] / w[-1]
    assert np.max(np.abs(front - modal @ to_shell.T)) < 2.0e-4


def test_moving_front_model_conserves_energy_and_changes_the_source():
    p = ModelParams(t_end=3600.0, dt=4.0)
    u = PulseProtocol(sigma_t=0.0)
    fick = simulate_single(p, u)
    front = simulate_single(replace(p, transport="front"), u)
    assert front["energy_rel_err"] < 1.0e-5
    assert front["c"][-1] < fick["c"][-1]
    assert front["c_core"][-1] < 0.05 < fick["c_core"][-1]
