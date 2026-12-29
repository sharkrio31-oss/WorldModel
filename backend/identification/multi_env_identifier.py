"""Hidden physical parameter identification for Pendulum, Spring-Mass, and Cart-Pole.

All identifiers operate strictly on observed ``GeneralTrajectory`` states and
actions — never receiving ground-truth parameters.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from backend.environments.base import GeneralTrajectory


def identify_spring_mass_params(
    trajectories: Sequence[GeneralTrajectory],
) -> dict[str, Any]:
    """Identify ``(m, c, k)`` for ``m x'' + c x' + k x = F`` via least squares.

    Rewrites the ODE as ``x'' = (-k/m) x + (-c/m) v + (1/m) F`` and solves
    for ``[k/m, c/m, 1/m]``, recovering ``m, c, k`` directly from observations.
    """
    if not trajectories:
        raise ValueError("trajectories must be non-empty.")
    x_parts, y_parts = [], []
    for tr in trajectories:
        if tr.env_id != "spring_mass":
            raise ValueError(f"Expected spring_mass trajectory, got '{tr.env_id}'.")
        s_mid = 0.5 * (tr.states[:-1] + tr.states[1:])
        acc = (tr.states[1:, 1] - tr.states[:-1, 1]) / tr.dt
        design = np.column_stack([-s_mid[:, 0], -s_mid[:, 1], tr.actions[:, 0]])
        x_parts.append(design)
        y_parts.append(acc)

    x_mat = np.concatenate(x_parts, axis=0)
    y_vec = np.concatenate(y_parts, axis=0)
    coeff, _, _, _ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
    alpha_k, alpha_c, alpha_f = float(coeff[0]), float(coeff[1]), float(coeff[2])

    m_hat = 1.0 / max(alpha_f, 1e-8)
    k_hat = alpha_k * m_hat
    c_hat = alpha_c * m_hat
    pred = x_mat @ coeff
    rmse = float(np.sqrt(np.mean((pred - y_vec) ** 2)))
    return {
        "env_id": "spring_mass",
        "estimated_params": {"m": m_hat, "c": c_hat, "k": k_hat},
        "acceleration_rmse": rmse,
        "num_samples": int(len(y_vec)),
    }


def identify_pendulum_params(
    trajectories: Sequence[GeneralTrajectory],
) -> dict[str, Any]:
    """Baseline linear-damping ID for ``omega' = -k sin(theta) - c omega + a u``."""
    if not trajectories:
        raise ValueError("trajectories must be non-empty.")
    x_parts, y_parts = [], []
    for tr in trajectories:
        if tr.env_id != "pendulum":
            raise ValueError(f"Expected pendulum trajectory, got '{tr.env_id}'.")
        s_mid = 0.5 * (tr.states[:-1] + tr.states[1:])
        acc = (tr.states[1:, 1] - tr.states[:-1, 1]) / tr.dt
        design = np.column_stack([-np.sin(s_mid[:, 0]), -s_mid[:, 1], tr.actions[:, 0]])
        x_parts.append(design)
        y_parts.append(acc)

    x_mat = np.concatenate(x_parts, axis=0)
    y_vec = np.concatenate(y_parts, axis=0)
    coeff, _, _, _ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
    pred = x_mat @ coeff
    rmse = float(np.sqrt(np.mean((pred - y_vec) ** 2)))
    return {
        "env_id": "pendulum",
        "estimated_params": {"k": float(coeff[0]), "c": float(coeff[1]), "a": float(coeff[2])},
        "acceleration_rmse": rmse,
        "num_samples": int(len(y_vec)),
        "note": "Quadratic drag term -q*omega*|omega| intentionally omitted in baseline.",
    }


def identify_cart_pole_params(
    trajectories: Sequence[GeneralTrajectory],
) -> dict[str, Any]:
    """Estimate linearized coupled cart-pole coefficients via least squares.

    For small-to-moderate angles, solves:
        theta_dd ≈ g_eff * sin(theta) - f_eff_th * cos(theta) * F - d_th * theta_dot
        x_dd     ≈ f_eff_x * F - g_coup * sin(theta) * cos(theta) - d_x * x_dot
    and derives an effective pole half-length estimate ``l_eff = 9.81 / g_eff``
    (assuming standard gravity only for reporting; full coupled nonlinear
    dynamics are learned by the neural world model).
    """
    if not trajectories:
        raise ValueError("trajectories must be non-empty.")
    x_th_parts, y_th_parts = [], []
    x_x_parts, y_x_parts = [], []
    for tr in trajectories:
        if tr.env_id != "cart_pole":
            raise ValueError(f"Expected cart_pole trajectory, got '{tr.env_id}'.")
        s_mid = 0.5 * (tr.states[:-1] + tr.states[1:])
        x_dd = (tr.states[1:, 1] - tr.states[:-1, 1]) / tr.dt
        th_dd = (tr.states[1:, 3] - tr.states[:-1, 3]) / tr.dt
        sin_t = np.sin(s_mid[:, 2])
        cos_t = np.cos(s_mid[:, 2])
        f_col = tr.actions[:, 0]

        x_th_parts.append(np.column_stack([sin_t, -cos_t * f_col, -s_mid[:, 3]]))
        y_th_parts.append(th_dd)
        x_x_parts.append(np.column_stack([f_col, -sin_t * cos_t, -s_mid[:, 1]]))
        y_x_parts.append(x_dd)

    x_th = np.concatenate(x_th_parts, axis=0)
    y_th = np.concatenate(y_th_parts, axis=0)
    c_th, _, _, _ = np.linalg.lstsq(x_th, y_th, rcond=None)

    x_x = np.concatenate(x_x_parts, axis=0)
    y_x = np.concatenate(y_x_parts, axis=0)
    c_x, _, _, _ = np.linalg.lstsq(x_x, y_x, rcond=None)

    rmse_th = float(np.sqrt(np.mean((x_th @ c_th - y_th) ** 2)))
    rmse_x = float(np.sqrt(np.mean((x_x @ c_x - y_x) ** 2)))
    g_eff = float(c_th[0])
    # Rough uniform-rod estimate: theta_dd ~ (g / ((4/3)*l)) sin(theta) => l ~ (3/4)*(g/g_eff)
    l_eff = (0.75 * 9.81 / max(g_eff, 0.5)) if g_eff > 0.5 else float("nan")
    m_total_est = 1.0 / max(float(c_x[0]), 1e-6)
    return {
        "env_id": "cart_pole",
        "estimated_params": {
            "g_eff": g_eff,
            "l_half_eff": l_eff,
            "m_total_eff": m_total_est,
            "damping_x_eff": float(c_x[2]),
            "damping_th_eff": float(c_th[2]),
        },
        "theta_acc_rmse": rmse_th,
        "x_acc_rmse": rmse_x,
        "num_samples": int(len(y_th)),
        "note": "Linearized coupled regression approximates effective parameters; neural world model learns full nonlinear coupling.",
    }
