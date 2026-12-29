"""Numerical integration utilities for continuous-time dynamical systems."""

from __future__ import annotations

from typing import Callable

import numpy as np

DerivativeFn = Callable[[np.ndarray, float], np.ndarray]


def rk4_step(
    derivative_fn: DerivativeFn,
    state: np.ndarray,
    action: float,
    dt: float,
    substeps: int = 1,
) -> np.ndarray:
    """Advance a dynamical system by ``dt`` using fourth-order Runge-Kutta (RK4).

    Parameters
    ----------
    derivative_fn:
        Callable mapping ``(state, action)`` to the time derivative ``d(state)/dt``.
    state:
        Current state vector as a 1-D NumPy array.
    action:
        Scalar control input held constant over the interval ``dt`` (zero-order hold).
    dt:
        Total integration time step in seconds. Must be positive.
    substeps:
        Number of internal RK4 substeps to subdivide ``dt`` into for extra accuracy.

    Returns
    -------
    np.ndarray
        Updated state vector after time ``dt``.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    if substeps < 1:
        raise ValueError(f"substeps must be >= 1, got {substeps}")

    h = dt / substeps
    y = np.asarray(state, dtype=np.float64).copy()
    u = float(action)

    for _ in range(substeps):
        k1 = np.asarray(derivative_fn(y, u), dtype=np.float64)
        k2 = np.asarray(derivative_fn(y + 0.5 * h * k1, u), dtype=np.float64)
        k3 = np.asarray(derivative_fn(y + 0.5 * h * k2, u), dtype=np.float64)
        k4 = np.asarray(derivative_fn(y + h * k3, u), dtype=np.float64)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return y


def wrap_angle(theta: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in radians into the principal interval ``[-pi, pi)``."""
    return (theta + np.pi) % (2.0 * np.pi) - np.pi
