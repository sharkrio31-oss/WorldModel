"""Least-squares system identification for the baseline pendulum model.

The baseline mathematical model intentionally omits nonlinear quadratic drag:
    omega' = -k * sin(theta) - c * omega + a * u

Given collected observable trajectories (theta, omega, u), this module estimates
(k, c, a) via ordinary least squares using numerical angular acceleration
estimates. It never receives or accesses hidden simulator parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Sequence

import numpy as np

from backend.simulator.integrator import rk4_step
from backend.simulator.pendulum import Trajectory

from .smoothing import build_weak_form_linear_system, savitzky_golay_filter

DiffMethod = Literal["forward", "central", "savitzky_golay", "weak_form"]


@dataclass(frozen=True)
class AccelerationDataset:
    """Flattened state, action, and numerical acceleration samples."""

    theta: np.ndarray
    omega: np.ndarray
    actions: np.ndarray
    omega_dot: np.ndarray
    num_trajectories: int

    @property
    def features(self) -> np.ndarray:
        """Feature matrix ``[theta, omega, u]`` with shape ``(N, 3)``."""
        return np.column_stack([self.theta, self.omega, self.actions])


@dataclass(frozen=True)
class IdentifiedParameters:
    """Estimated parameters and fit diagnostics for the baseline model."""

    k: float
    c: float
    a: float
    r2_score: float
    residual_rmse: float
    residual_mae: float
    design_condition_number: float
    num_samples: int
    diff_method: str
    use_midpoint: bool

    def to_dict(self) -> dict[str, float | int | str | bool]:
        """Serialize parameters and diagnostics to a JSON-friendly dictionary."""
        return asdict(self)


def extract_acceleration_dataset(
    trajectories: Sequence[Trajectory],
    diff_method: DiffMethod = "forward",
    use_midpoint: bool = True,
    savgol_window: int = 11,
    savgol_poly_order: int = 3,
) -> AccelerationDataset:
    """Extract ``(theta, omega, u, omega_dot)`` arrays from trajectories.

    Parameters
    ----------
    trajectories:
        Sequence of observable ``Trajectory`` objects. Never accesses any
        ground-truth state arrays.
    diff_method:
        - ``"forward"``: ``(omega[t+1] - omega[t]) / dt``, aligned with ZOH ``u[t]``.
        - ``"central"``: ``(omega[t+1] - omega[t-1]) / (2 * dt)`` on interior points.
        - ``"savitzky_golay"``: polynomial-smoothed states and derivative ``d(omega)/dt``.
        - ``"weak_form"``: uses Savitzky-Golay smoothed states/derivatives for
          pointwise residual targets (while ``SystemIdentifier.fit`` uses true
          differentiation-free integration by parts).
    use_midpoint:
        Whether to use midpoint states when ``diff_method == "forward"``.
    savgol_window:
        Odd window length for Savitzky-Golay filtering.
    savgol_poly_order:
        Polynomial order for Savitzky-Golay filtering.
    """
    if not trajectories:
        raise ValueError("trajectories must be non-empty.")

    theta_list: list[np.ndarray] = []
    omega_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []
    acc_list: list[np.ndarray] = []

    for traj in trajectories:
        dt = traj.dt
        if diff_method == "forward":
            acc = (traj.omega[1:] - traj.omega[:-1]) / dt
            if use_midpoint:
                th = 0.5 * (traj.theta[:-1] + traj.theta[1:])
                om = 0.5 * (traj.omega[:-1] + traj.omega[1:])
            else:
                th = traj.theta[:-1]
                om = traj.omega[:-1]
            act = traj.actions
        elif diff_method == "central":
            if traj.num_steps < 2:
                raise ValueError("Central difference requires trajectories with >= 2 steps.")
            acc = (traj.omega[2:] - traj.omega[:-2]) / (2.0 * dt)
            th = traj.theta[1:-1]
            om = traj.omega[1:-1]
            act = traj.actions[1:]
        elif diff_method in ("savitzky_golay", "weak_form"):
            th_smooth = savitzky_golay_filter(
                traj.theta, window_length=savgol_window, poly_order=savgol_poly_order, deriv=0, dt=dt
            )
            om_smooth = savitzky_golay_filter(
                traj.omega, window_length=savgol_window, poly_order=savgol_poly_order, deriv=0, dt=dt
            )
            acc_smooth = savitzky_golay_filter(
                traj.omega, window_length=savgol_window, poly_order=savgol_poly_order, deriv=1, dt=dt
            )
            # Trim half a window from each end if long enough to avoid boundary noise amplification.
            trim = min(savgol_window // 2, max(0, (traj.num_steps - 6) // 4))
            if trim > 0 and (traj.num_steps - 2 * trim) >= 5:
                th = th_smooth[trim : -1 - trim]
                om = om_smooth[trim : -1 - trim]
                acc = acc_smooth[trim : -1 - trim]
                act = traj.actions[trim : traj.num_steps - trim]
            else:
                th = th_smooth[:-1]
                om = om_smooth[:-1]
                acc = acc_smooth[:-1]
                act = traj.actions
        else:
            raise ValueError(f"Unsupported diff_method: {diff_method!r}")

        theta_list.append(th)
        omega_list.append(om)
        action_list.append(act)
        acc_list.append(acc)

    return AccelerationDataset(
        theta=np.concatenate(theta_list).astype(np.float64),
        omega=np.concatenate(omega_list).astype(np.float64),
        actions=np.concatenate(action_list).astype(np.float64),
        omega_dot=np.concatenate(acc_list).astype(np.float64),
        num_trajectories=len(trajectories),
    )


class SystemIdentifier:
    """Ordinary least-squares identifier for ``omega' = -k sin(theta) - c omega + a u``."""

    def __init__(
        self,
        diff_method: DiffMethod = "forward",
        use_midpoint: bool = True,
        savgol_window: int = 11,
        savgol_poly_order: int = 3,
        weak_form_window: int = 15,
        weak_form_stride: int = 2,
    ) -> None:
        self.diff_method: DiffMethod = diff_method
        self.use_midpoint = bool(use_midpoint)
        self.savgol_window = int(savgol_window)
        self.savgol_poly_order = int(savgol_poly_order)
        self.weak_form_window = int(weak_form_window)
        self.weak_form_stride = int(weak_form_stride)
        self.params: IdentifiedParameters | None = None

    def _require_fitted(self) -> IdentifiedParameters:
        if self.params is None:
            raise RuntimeError("SystemIdentifier must be fitted before prediction.")
        return self.params

    @staticmethod
    def build_design_matrix(
        theta: np.ndarray,
        omega: np.ndarray,
        actions: np.ndarray,
    ) -> np.ndarray:
        """Build linear regression matrix ``[-sin(theta), -omega, u]``."""
        return np.column_stack([-np.sin(theta), -omega, actions])

    def fit(self, trajectories: Sequence[Trajectory]) -> IdentifiedParameters:
        """Estimate baseline parameters ``(k, c, a)`` from training trajectories."""
        if not trajectories:
            raise ValueError("trajectories must be non-empty.")

        if self.diff_method == "weak_form":
            design_parts: list[np.ndarray] = []
            target_parts: list[np.ndarray] = []
            for traj in trajectories:
                xw, yw = build_weak_form_linear_system(
                    theta=traj.theta,
                    omega=traj.omega,
                    actions=traj.actions,
                    dt=traj.dt,
                    window_length=self.weak_form_window,
                    stride=self.weak_form_stride,
                )
                design_parts.append(xw)
                target_parts.append(yw)
            design = np.concatenate(design_parts, axis=0)
            target = np.concatenate(target_parts, axis=0)
        else:
            dataset = extract_acceleration_dataset(
                trajectories=trajectories,
                diff_method=self.diff_method,
                use_midpoint=self.use_midpoint,
                savgol_window=self.savgol_window,
                savgol_poly_order=self.savgol_poly_order,
            )
            design = self.build_design_matrix(dataset.theta, dataset.omega, dataset.actions)
            target = dataset.omega_dot

        coeff, _, _, singular_values = np.linalg.lstsq(design, target, rcond=None)
        k_hat, c_hat, a_hat = (float(coeff[0]), float(coeff[1]), float(coeff[2]))

        pred = design @ coeff
        residuals = target - pred
        ss_res = float(np.sum(residuals ** 2))
        ss_tot = float(np.sum((target - np.mean(target)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        mae = float(np.mean(np.abs(residuals)))

        cond = (
            float(singular_values[0] / singular_values[-1])
            if singular_values[-1] > 0.0
            else float("inf")
        )

        self.params = IdentifiedParameters(
            k=k_hat,
            c=c_hat,
            a=a_hat,
            r2_score=r2,
            residual_rmse=rmse,
            residual_mae=mae,
            design_condition_number=cond,
            num_samples=len(target),
            diff_method=self.diff_method,
            use_midpoint=self.use_midpoint,
        )
        return self.params

    def predict_acceleration(
        self,
        theta: np.ndarray | float,
        omega: np.ndarray | float,
        action: np.ndarray | float,
    ) -> np.ndarray | float:
        """Predict angular acceleration under the linear-damping baseline model."""
        p = self._require_fitted()
        return -p.k * np.sin(theta) - p.c * omega + p.a * action

    def derivative(self, state: np.ndarray, action: float) -> np.ndarray:
        """Compute baseline state derivative ``[theta', omega']`` for RK4."""
        theta = float(state[0])
        omega = float(state[1])
        omega_dot = float(self.predict_acceleration(theta, omega, float(action)))
        return np.array([omega, omega_dot], dtype=np.float64)

    def predict_next_state(
        self,
        state: np.ndarray,
        action: float,
        dt: float,
        substeps: int = 1,
    ) -> np.ndarray:
        """Predict one step ahead using RK4 integration of baseline dynamics."""
        return rk4_step(
            derivative_fn=self.derivative,
            state=state,
            action=action,
            dt=dt,
            substeps=substeps,
        )

    def rollout(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        dt: float,
        horizon: int | None = None,
        substeps: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate future ``(theta, omega)`` under baseline dynamics."""
        actions_arr = np.asarray(actions, dtype=np.float64).reshape(-1)
        steps = len(actions_arr) if horizon is None else min(int(horizon), len(actions_arr))

        theta = np.empty(steps + 1, dtype=np.float64)
        omega = np.empty(steps + 1, dtype=np.float64)
        state = np.asarray(initial_state, dtype=np.float64).copy()
        theta[0] = state[0]
        omega[0] = state[1]

        for t in range(steps):
            state = self.predict_next_state(state, float(actions_arr[t]), dt, substeps=substeps)
            theta[t + 1] = state[0]
            omega[t + 1] = state[1]

        return theta, omega
