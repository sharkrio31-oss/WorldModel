"""Noise-robust smoothing and weak-form acceleration estimation utilities.

All filters are implemented in pure NumPy so no extra dependencies are needed.
"""

from __future__ import annotations

import math

import numpy as np


def savitzky_golay_coeffs(
    window_length: int = 11,
    poly_order: int = 3,
    deriv: int = 0,
    dt: float = 1.0,
) -> np.ndarray:
    """Compute Savitzky-Golay FIR filter coefficients via Vandermonde pseudoinverse."""
    if window_length < 3 or window_length % 2 == 0:
        raise ValueError(f"window_length must be an odd integer >= 3, got {window_length}")
    if poly_order < 0 or poly_order >= window_length:
        raise ValueError(f"poly_order must satisfy 0 <= poly_order < window_length, got {poly_order}")
    if deriv < 0 or deriv > poly_order:
        raise ValueError(f"deriv must satisfy 0 <= deriv <= poly_order, got {deriv}")
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")

    half = window_length // 2
    positions = np.arange(-half, half + 1, dtype=np.float64)
    # Vandermonde matrix V[i, j] = positions[i] ** j
    vander = np.vander(positions, N=poly_order + 1, increasing=True)
    pinv = np.linalg.pinv(vander)
    scale = math.factorial(deriv) / (dt ** deriv)
    return pinv[deriv] * scale


def savitzky_golay_filter(
    signal: np.ndarray,
    window_length: int = 11,
    poly_order: int = 3,
    deriv: int = 0,
    dt: float = 1.0,
) -> np.ndarray:
    """Apply a Savitzky-Golay smoothing or differentiation filter to a 1-D signal.

    Uses local polynomial fitting at trajectory boundaries to avoid edge artifacts.
    """
    y = np.asarray(signal, dtype=np.float64).reshape(-1)
    n = y.size
    if n < window_length:
        # Shrink window gracefully to the largest valid odd integer <= n.
        w = n if n % 2 == 1 else n - 1
        if w < poly_order + 2:
            raise ValueError(f"Signal length {n} is too short for poly_order={poly_order}")
        window_length = w

    half = window_length // 2
    coeffs = savitzky_golay_coeffs(window_length=window_length, poly_order=poly_order, deriv=deriv, dt=dt)
    out = np.empty(n, dtype=np.float64)

    # Interior via centered convolution (reverse coeffs for dot-product alignment).
    out[half : n - half] = np.convolve(y, coeffs[::-1], mode="valid")

    # Fit exact polynomial at left and right boundary windows.
    x_win = np.arange(window_length, dtype=np.float64) * dt
    left_poly = np.polyfit(x_win, y[:window_length], deg=poly_order)
    right_poly = np.polyfit(x_win, y[n - window_length :], deg=poly_order)
    if deriv > 0:
        left_poly = np.polyder(left_poly, m=deriv)
        right_poly = np.polyder(right_poly, m=deriv)
    out[:half] = np.polyval(left_poly, x_win[:half])
    out[n - half :] = np.polyval(right_poly, x_win[window_length - half :])
    return out


def weak_form_weights(
    window_length: int = 15,
    dt: float = 0.02,
    power: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Build normalized compactly-supported test function ``phi`` and ``phi'``.

    Uses ``phi(s) = (1 - s^2)^power`` on ``s in [-1, 1]`` with composite Simpson
    quadrature weights. Because ``phi(-1) = phi(1) = 0``, integration by parts
    gives ``integral(omega' * phi dt) = -integral(omega * phi' dt)`` with zero
    boundary terms and zero numerical differentiation of noisy observations.
    Normalization enforces ``sum(w_phi) = 1`` and ``-sum(w_phi_dot * tau) = 1``
    so constant accelerations are recovered with zero discrete scale bias.
    """
    if window_length < 5 or window_length % 2 == 0:
        raise ValueError(f"window_length must be an odd integer >= 5, got {window_length}")
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")

    half = window_length // 2
    half_t = half * dt
    tau = np.arange(-half, half + 1, dtype=np.float64) * dt
    s = tau / half_t

    phi = (1.0 - s ** 2) ** power
    phi_dot = (-2.0 * power / half_t) * s * ((1.0 - s ** 2) ** (power - 1))

    # Composite Simpson quadrature weights (window_length is always odd).
    quad = np.ones(window_length, dtype=np.float64)
    quad[1:-1:2] = 4.0
    quad[2:-2:2] = 2.0
    quad *= dt / 3.0

    phi_area = float(np.sum(phi * quad))
    w_phi = (phi * quad) / phi_area

    raw_phi_dot = phi_dot * quad
    # Enforce exact unit response for omega(tau) = tau -> omega'(tau) = 1.
    slope_norm = -float(np.dot(raw_phi_dot, tau))
    w_phi_dot = raw_phi_dot / slope_norm
    return w_phi, w_phi_dot


def build_weak_form_linear_system(
    theta: np.ndarray,
    omega: np.ndarray,
    actions: np.ndarray,
    dt: float,
    window_length: int = 15,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble weak-form regression ``X_wf @ [k, c, a] = y_wf`` for one trajectory.

    Parameters
    ----------
    theta, omega:
        Observed trajectory arrays of shape ``(T + 1,)``.
    actions:
        Applied torque array of shape ``(T,)`` (zero-order hold on ``[t, t+1]``).
    dt:
        Sampling interval in seconds.
    window_length:
        Odd window size for the compactly-supported test function.
    stride:
        Step stride between overlapping test windows.
    """
    th = np.asarray(theta, dtype=np.float64).reshape(-1)
    om = np.asarray(omega, dtype=np.float64).reshape(-1)
    act = np.asarray(actions, dtype=np.float64).reshape(-1)

    n = th.size
    if n < window_length:
        w = n if n % 2 == 1 else n - 1
        window_length = max(5, w)

    # Use midpoint values on [t, t+1] for RHS terms so ZOH actions u[t] have zero
    # half-step phase lag relative to the integrated derivative on [t_0, t_end].
    w_phi, w_phi_dot = weak_form_weights(window_length=window_length, dt=dt, power=2)
    # Corresponding midpoint quadrature weights on the (window_length - 1) intervals.
    w_phi_mid = 0.5 * (w_phi[:-1] + w_phi[1:])
    w_phi_mid = w_phi_mid / float(np.sum(w_phi_mid))

    sin_th_mid = 0.5 * (np.sin(th[:-1]) + np.sin(th[1:]))
    om_mid = 0.5 * (om[:-1] + om[1:])

    rows_x: list[list[float]] = []
    rows_y: list[float] = []

    for start in range(0, n - window_length + 1, max(1, stride)):
        end = start + window_length
        # Integrate by parts: int(omega' * phi) = -int(omega * phi')
        y_val = -float(np.dot(w_phi_dot, om[start:end]))
        x0 = -float(np.dot(w_phi_mid, sin_th_mid[start : end - 1]))
        x1 = -float(np.dot(w_phi_mid, om_mid[start : end - 1]))
        x2 = float(np.dot(w_phi_mid, act[start : end - 1]))
        rows_x.append([x0, x1, x2])
        rows_y.append(y_val)

    return np.asarray(rows_x, dtype=np.float64), np.asarray(rows_y, dtype=np.float64)
