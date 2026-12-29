"""Hybrid world model combining system identification and neural residuals.

Hybrid acceleration prediction:
    omega'_hybrid(theta, omega, u) =
        omega'_baseline(theta, omega, u) + residual_nn(theta, omega, u)

Multi-step forecasts integrate the learned hybrid ODE forward using RK4 and
propagate ensemble members independently to quantify epistemic uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from backend.identification.system_identifier import IdentifiedParameters, SystemIdentifier
from backend.simulator.integrator import rk4_step

from .residual_network import ResidualEnsemble


@dataclass(frozen=True)
class HybridRolloutResult:
    """Multi-step state rollout predictions with ensemble uncertainty."""

    theta: np.ndarray  # shape (H + 1,)
    omega: np.ndarray  # shape (H + 1,)
    theta_std: np.ndarray  # shape (H + 1,)
    omega_std: np.ndarray  # shape (H + 1,)
    member_theta: np.ndarray  # shape (M, H + 1)
    member_omega: np.ndarray  # shape (M, H + 1)


class HybridWorldModel:
    """Learned hybrid dynamics model for a damped pendulum.

    Combines a least-squares linear-damping baseline with a PyTorch residual
    MLP ensemble. Never receives or accesses ground-truth simulator parameters.
    """

    def __init__(
        self,
        identifier: SystemIdentifier,
        residual_ensemble: ResidualEnsemble,
    ) -> None:
        if identifier.params is None:
            raise ValueError("identifier must be fitted before creating HybridWorldModel.")
        self.identifier = identifier
        self.residual_ensemble = residual_ensemble
        # Use a CPU mirror for tight sequential RK4 loops to avoid per-step GPU launch overhead.
        self._rollout_ensemble = (
            residual_ensemble
            if residual_ensemble.device.type == "cpu"
            else residual_ensemble.to_cpu_copy()
        )

    @property
    def baseline_params(self) -> IdentifiedParameters:
        """Estimated baseline parameters ``(k, c, a)``."""
        assert self.identifier.params is not None
        return self.identifier.params

    def predict_acceleration(
        self,
        theta: np.ndarray,
        omega: np.ndarray,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict hybrid angular acceleration ``(mean, std)`` for arrays of states."""
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        om = np.asarray(omega, dtype=np.float64).reshape(-1)
        act = np.asarray(actions, dtype=np.float64).reshape(-1)
        features = np.column_stack([th, om, act])

        base_acc = np.asarray(
            self.identifier.predict_acceleration(th, om, act),
            dtype=np.float64,
        )
        res_mean, res_std = self.residual_ensemble.predict(features)
        return base_acc + res_mean, res_std

    def predict_residual(
        self,
        theta: np.ndarray,
        omega: np.ndarray,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict neural residual acceleration ``(mean, std)`` only."""
        features = np.column_stack(
            [
                np.asarray(theta, dtype=np.float64).reshape(-1),
                np.asarray(omega, dtype=np.float64).reshape(-1),
                np.asarray(actions, dtype=np.float64).reshape(-1),
            ]
        )
        return self.residual_ensemble.predict(features)

    def _mean_derivative(self, state: np.ndarray, action: float) -> np.ndarray:
        theta = float(state[0])
        omega = float(state[1])
        base_acc = float(self.identifier.predict_acceleration(theta, omega, action))
        res_acc = self._rollout_ensemble.predict_mean_scalar(theta, omega, action)
        return np.array([omega, base_acc + res_acc], dtype=np.float64)

    def _member_derivative(self, member_idx: int, state: np.ndarray, action: float) -> np.ndarray:
        theta = float(state[0])
        omega = float(state[1])
        base_acc = float(self.identifier.predict_acceleration(theta, omega, action))
        res_acc = self._rollout_ensemble.predict_member_scalar(member_idx, theta, omega, action)
        return np.array([omega, base_acc + res_acc], dtype=np.float64)

    def predict_next_state(
        self,
        state: np.ndarray,
        action: float,
        dt: float,
        substeps: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict one step ahead returning ``(mean_next_state, std_next_state)``."""
        y0 = np.asarray(state, dtype=np.float64)
        u = float(action)
        m = self._rollout_ensemble.size

        if m == 1:
            nxt = rk4_step(self._mean_derivative, y0, u, dt, substeps=substeps)
            return nxt, np.zeros(2, dtype=np.float64)

        member_next = np.empty((m, 2), dtype=np.float64)
        for idx in range(m):
            deriv = lambda s, a, i=idx: self._member_derivative(i, s, a)  # noqa: E731
            member_next[idx] = rk4_step(deriv, y0, u, dt, substeps=substeps)

        return np.mean(member_next, axis=0), np.std(member_next, axis=0, ddof=0)

    def rollout(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        dt: float,
        horizon: int | None = None,
        substeps: int = 1,
    ) -> HybridRolloutResult:
        """Roll forward multi-step state predictions with ensemble uncertainty."""
        actions_arr = np.asarray(actions, dtype=np.float64).reshape(-1)
        steps = len(actions_arr) if horizon is None else min(int(horizon), len(actions_arr))
        m = self._rollout_ensemble.size

        member_theta = np.empty((m, steps + 1), dtype=np.float64)
        member_omega = np.empty((m, steps + 1), dtype=np.float64)
        y0 = np.asarray(initial_state, dtype=np.float64)

        for idx in range(m):
            state = y0.copy()
            member_theta[idx, 0] = state[0]
            member_omega[idx, 0] = state[1]
            deriv = lambda s, a, i=idx: self._member_derivative(i, s, a)  # noqa: E731
            for t in range(steps):
                state = rk4_step(deriv, state, float(actions_arr[t]), dt, substeps=substeps)
                member_theta[idx, t + 1] = state[0]
                member_omega[idx, t + 1] = state[1]

        theta_mean = np.mean(member_theta, axis=0)
        omega_mean = np.mean(member_omega, axis=0)
        if m > 1:
            theta_std = np.std(member_theta, axis=0, ddof=0)
            omega_std = np.std(member_omega, axis=0, ddof=0)
        else:
            theta_std = np.zeros(steps + 1, dtype=np.float64)
            omega_std = np.zeros(steps + 1, dtype=np.float64)

        return HybridRolloutResult(
            theta=theta_mean,
            omega=omega_mean,
            theta_std=theta_std,
            omega_std=omega_std,
            member_theta=member_theta,
            member_omega=member_omega,
        )

    def save(self, path: str | Path) -> None:
        """Persist baseline parameters and neural residual ensemble checkpoint."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "baseline_params": self.baseline_params.to_dict(),
            "residual_ensemble": self.residual_ensemble.state_payload(),
        }
        torch.save(payload, target)

    @property
    def feature_mode(self) -> str:
        """Angular feature representation used by the residual ensemble."""
        return self.residual_ensemble.feature_mode

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device | None = None,
    ) -> "HybridWorldModel":
        """Load a saved ``HybridWorldModel`` checkpoint (Milestone 1 or 2)."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        bp = payload["baseline_params"]
        identifier = SystemIdentifier(
            diff_method=str(bp["diff_method"]),  # type: ignore[arg-type]
            use_midpoint=bool(bp["use_midpoint"]),
        )
        identifier.params = IdentifiedParameters(**bp)
        ensemble = ResidualEnsemble.from_payload(payload["residual_ensemble"], device=device)
        return cls(identifier=identifier, residual_ensemble=ensemble)
