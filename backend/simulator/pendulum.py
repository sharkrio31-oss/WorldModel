"""Damped nonlinear pendulum environment with hidden physical parameters.

The true equations of motion are:
    theta' = omega
    omega' = -k * sin(theta) - c * omega + a * u - q * omega * |omega|

The physical parameters (k, c, a, q) are stored strictly inside a private
closure so the learning system can only interact with the environment through
observations (theta, omega) and applied torque actions u.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .integrator import rk4_step

# Default hidden physical parameters used internally when none are specified.
_DEFAULT_HIDDEN_K = 9.81  # g / L (s^-2)
_DEFAULT_HIDDEN_C = 0.25  # linear viscous damping (s^-1)
_DEFAULT_HIDDEN_A = 1.50  # actuator torque gain (rad * s^-2 / torque)
_DEFAULT_HIDDEN_Q = 0.60  # nonlinear quadratic drag (rad^-1)


@dataclass(frozen=True)
class PendulumObservation:
    """Single observable snapshot exposed by the environment."""

    theta: float
    omega: float
    time: float

    def as_array(self) -> np.ndarray:
        """Return state observation as ``[theta, omega]``."""
        return np.array([self.theta, self.omega], dtype=np.float64)


@dataclass(frozen=True)
class Trajectory:
    """Recorded episode containing only observable signals and applied actions.

    Contains no ground-truth physical parameters.
    """

    trajectory_id: str
    action_type: str
    times: np.ndarray  # shape (T + 1,)
    theta: np.ndarray  # shape (T + 1,)
    omega: np.ndarray  # shape (T + 1,)
    actions: np.ndarray  # shape (T,)
    dt: float

    def __post_init__(self) -> None:
        if len(self.times) != len(self.theta) or len(self.theta) != len(self.omega):
            raise ValueError("times, theta, and omega must have the same length.")
        if len(self.actions) != len(self.theta) - 1:
            raise ValueError(
                f"Expected len(actions) == len(theta) - 1, got {len(self.actions)} vs {len(self.theta)}"
            )

    @property
    def num_steps(self) -> int:
        """Number of control steps T in the trajectory."""
        return len(self.actions)

    @property
    def initial_state(self) -> np.ndarray:
        """Initial observed state ``[theta_0, omega_0]``."""
        return np.array([self.theta[0], self.omega[0]], dtype=np.float64)

    @property
    def states(self) -> np.ndarray:
        """Array of observed states with shape ``(T + 1, 2)``."""
        return np.column_stack([self.theta, self.omega])


def _make_hidden_dynamics(
    k: float,
    c: float,
    a: float,
    q: float,
) -> Callable[[np.ndarray, float], np.ndarray]:
    """Create a derivative closure that encapsulates hidden physical parameters."""
    if k <= 0.0:
        raise ValueError(f"k must be positive, got {k}")
    if c < 0.0:
        raise ValueError(f"c must be non-negative, got {c}")
    if a <= 0.0:
        raise ValueError(f"a must be positive, got {a}")
    if q < 0.0:
        raise ValueError(f"q must be non-negative, got {q}")

    def _derivative(state: np.ndarray, action: float) -> np.ndarray:
        theta = float(state[0])
        omega = float(state[1])
        u = float(action)
        theta_dot = omega
        omega_dot = -k * np.sin(theta) - c * omega + a * u - q * omega * abs(omega)
        return np.array([theta_dot, omega_dot], dtype=np.float64)

    return _derivative


class DampedPendulumEnv:
    """Simulated damped pendulum environment with quadratic aerodynamic drag.

    Only exposes noisy or noiseless ``(theta, omega)`` observations and accepts
    scalar torque inputs ``u``. Hidden parameters are encapsulated inside a
    private closure and never exposed through public attributes or return values.
    """

    def __init__(
        self,
        dt: float = 0.02,
        substeps: int = 4,
        observation_noise_std: float = 0.0,
        seed: Optional[int] = None,
        _hidden_params: Optional[dict[str, float]] = None,
    ) -> None:
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        if substeps < 1:
            raise ValueError(f"substeps must be >= 1, got {substeps}")
        if observation_noise_std < 0.0:
            raise ValueError(
                f"observation_noise_std must be non-negative, got {observation_noise_std}"
            )

        self.dt = float(dt)
        self.substeps = int(substeps)
        self.observation_noise_std = float(observation_noise_std)
        self._rng = np.random.default_rng(seed)

        if _hidden_params is None:
            k, c, a, q = (
                _DEFAULT_HIDDEN_K,
                _DEFAULT_HIDDEN_C,
                _DEFAULT_HIDDEN_A,
                _DEFAULT_HIDDEN_Q,
            )
        else:
            k = float(_hidden_params["k"])
            c = float(_hidden_params["c"])
            a = float(_hidden_params["a"])
            q = float(_hidden_params["q"])

        # Encapsulated inside a closure — no attribute stores k, c, a, or q.
        self.__dynamics_fn = _make_hidden_dynamics(k=k, c=c, a=a, q=q)
        self._state = np.zeros(2, dtype=np.float64)
        self._time = 0.0

    def __repr__(self) -> str:
        return (
            f"DampedPendulumEnv(dt={self.dt}, substeps={self.substeps}, "
            f"observation_noise_std={self.observation_noise_std})"
        )

    def _observe(self) -> PendulumObservation:
        if self.observation_noise_std > 0.0:
            noise = self._rng.normal(0.0, self.observation_noise_std, size=2)
            obs_state = self._state + noise
        else:
            obs_state = self._state.copy()
        return PendulumObservation(
            theta=float(obs_state[0]),
            omega=float(obs_state[1]),
            time=float(self._time),
        )

    def reset(
        self,
        initial_state: Optional[np.ndarray | tuple[float, float]] = None,
        seed: Optional[int] = None,
    ) -> PendulumObservation:
        """Reset the simulator to a specified or random initial state."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if initial_state is None:
            theta0 = float(self._rng.uniform(-np.pi, np.pi))
            omega0 = float(self._rng.uniform(-2.0, 2.0))
            self._state = np.array([theta0, omega0], dtype=np.float64)
        else:
            arr = np.asarray(initial_state, dtype=np.float64)
            if arr.shape != (2,):
                raise ValueError(f"initial_state must have shape (2,), got {arr.shape}")
            self._state = arr.copy()

        self._time = 0.0
        return self._observe()

    def step(self, action: float) -> PendulumObservation:
        """Apply scalar torque ``action`` for one step ``dt`` and return observation."""
        self._state = rk4_step(
            derivative_fn=self.__dynamics_fn,
            state=self._state,
            action=float(action),
            dt=self.dt,
            substeps=self.substeps,
        )
        self._time += self.dt
        return self._observe()

    def rollout(
        self,
        initial_state: np.ndarray | tuple[float, float],
        actions: np.ndarray,
        trajectory_id: str = "traj",
        action_type: str = "custom",
    ) -> Trajectory:
        """Simulate a full trajectory from ``initial_state`` under ``actions``."""
        obs_traj, _ = self.rollout_with_ground_truth(
            initial_state=initial_state,
            actions=actions,
            trajectory_id=trajectory_id,
            action_type=action_type,
        )
        return obs_traj

    def rollout_with_ground_truth(
        self,
        initial_state: np.ndarray | tuple[float, float],
        actions: np.ndarray,
        trajectory_id: str = "traj",
        action_type: str = "custom",
    ) -> tuple[Trajectory, Trajectory]:
        """Simulate a trajectory returning ``(observed_trajectory, clean_ground_truth)``.

        Actual simulator states are kept strictly separate from noisy sensor
        observations so learning modules never see ground-truth states.
        """
        actions_arr = np.asarray(actions, dtype=np.float64).reshape(-1)
        num_steps = len(actions_arr)

        times = np.empty(num_steps + 1, dtype=np.float64)
        obs_theta = np.empty(num_steps + 1, dtype=np.float64)
        obs_omega = np.empty(num_steps + 1, dtype=np.float64)
        true_theta = np.empty(num_steps + 1, dtype=np.float64)
        true_omega = np.empty(num_steps + 1, dtype=np.float64)

        obs = self.reset(initial_state=initial_state)
        times[0] = obs.time
        obs_theta[0] = obs.theta
        obs_omega[0] = obs.omega
        true_theta[0] = float(self._state[0])
        true_omega[0] = float(self._state[1])

        for t in range(num_steps):
            obs = self.step(float(actions_arr[t]))
            times[t + 1] = obs.time
            obs_theta[t + 1] = obs.theta
            obs_omega[t + 1] = obs.omega
            true_theta[t + 1] = float(self._state[0])
            true_omega[t + 1] = float(self._state[1])

        obs_traj = Trajectory(
            trajectory_id=trajectory_id,
            action_type=action_type,
            times=times,
            theta=obs_theta,
            omega=obs_omega,
            actions=actions_arr.copy(),
            dt=self.dt,
        )
        gt_traj = Trajectory(
            trajectory_id=f"{trajectory_id}_gt",
            action_type=action_type,
            times=times.copy(),
            theta=true_theta,
            omega=true_omega,
            actions=actions_arr.copy(),
            dt=self.dt,
        )
        return obs_traj, gt_traj
