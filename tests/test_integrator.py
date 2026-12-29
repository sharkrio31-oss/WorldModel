"""Tests for RK4 numerical integration."""

from __future__ import annotations

import numpy as np
import pytest

from backend.simulator.integrator import rk4_step, wrap_angle


def test_rk4_exponential_decay_accuracy() -> None:
    lam = 1.5
    y0 = np.array([2.0], dtype=np.float64)
    dt = 0.05
    steps = 40

    y = y0.copy()
    for _ in range(steps):
        y = rk4_step(lambda s, u: -lam * s, y, action=0.0, dt=dt)

    exact = y0[0] * np.exp(-lam * dt * steps)
    assert abs(y[0] - exact) < 1e-7


def test_rk4_fourth_order_convergence() -> None:
    # Halving dt should reduce global error by ~ 2^4 = 16x.
    def deriv(s: np.ndarray, u: float) -> np.ndarray:
        return np.array([s[1], -np.sin(s[0]) + 0.1 * u])

    y0 = np.array([1.2, 0.3], dtype=np.float64)
    total_time = 2.0
    ref_steps = 4000
    ref = y0.copy()
    for _ in range(ref_steps):
        ref = rk4_step(deriv, ref, action=0.5, dt=total_time / ref_steps)

    errors = []
    for n_steps in (20, 40):
        y = y0.copy()
        dt = total_time / n_steps
        for _ in range(n_steps):
            y = rk4_step(deriv, y, action=0.5, dt=dt)
        errors.append(np.linalg.norm(y - ref))

    ratio = errors[0] / errors[1]
    assert 14.0 < ratio < 18.0


def test_rk4_substeps_improve_harmonic_oscillator_energy() -> None:
    def harmonic(s: np.ndarray, u: float) -> np.ndarray:
        return np.array([s[1], -4.0 * s[0]])

    y0 = np.array([1.0, 0.0], dtype=np.float64)
    e0 = 0.5 * (y0[1] ** 2 + 4.0 * y0[0] ** 2)

    y_coarse = rk4_step(harmonic, y0, 0.0, dt=0.5, substeps=1)
    y_fine = rk4_step(harmonic, y0, 0.0, dt=0.5, substeps=10)

    e_coarse = abs(0.5 * (y_coarse[1] ** 2 + 4.0 * y_coarse[0] ** 2) - e0)
    e_fine = abs(0.5 * (y_fine[1] ** 2 + 4.0 * y_fine[0] ** 2) - e0)
    assert e_fine < e_coarse


def test_rk4_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        rk4_step(lambda s, u: s, np.array([1.0]), 0.0, dt=0.0)
    with pytest.raises(ValueError):
        rk4_step(lambda s, u: s, np.array([1.0]), 0.0, dt=0.02, substeps=0)


def test_wrap_angle() -> None:
    assert np.isclose(wrap_angle(0.0), 0.0)
    assert np.isclose(wrap_angle(2.0 * np.pi + 0.5), 0.5)
    assert np.isclose(wrap_angle(-3.0 * np.pi / 2.0), np.pi / 2.0)
