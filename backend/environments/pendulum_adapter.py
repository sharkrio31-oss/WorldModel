"""Adapter wrapping the existing Milestone 1 DampedPendulumEnv untouched."""

from __future__ import annotations

from typing import Optional

import numpy as np

from backend.simulator.pendulum import DampedPendulumEnv

from .base import BasePhysicsEnvironment, EnvironmentSpec

PENDULUM_SPEC = EnvironmentSpec(
    env_id="pendulum",
    name="Damped Nonlinear Pendulum",
    description="Single pendulum with gravity, viscous damping, torque drive, and quadratic aerodynamic drag.",
    state_dim=2,
    action_dim=1,
    state_names=("theta", "omega"),
    state_units=("rad", "rad/s"),
    action_names=("torque",),
    action_units=("N·m",),
    action_bounds=((-6.0, 6.0),),
    position_indices=(0,),
    velocity_indices=(1,),
    angle_indices=(0,),
    default_dt=0.02,
    default_initial_state=(1.35, 0.4),
)


class PendulumEnvironment(BasePhysicsEnvironment):
    """Generalized interface wrapper around the preserved ``DampedPendulumEnv``."""

    def __init__(
        self,
        dt: float = 0.02,
        substeps: int = 4,
        observation_noise_std: float = 0.0,
        seed: Optional[int] = None,
        _hidden_params: Optional[dict[str, float]] = None,
    ) -> None:
        self._env = DampedPendulumEnv(
            dt=dt,
            substeps=substeps,
            observation_noise_std=observation_noise_std,
            seed=seed,
            _hidden_params=_hidden_params,
        )
        self._rng = np.random.default_rng(seed)

    def __repr__(self) -> str:
        return f"PendulumEnvironment(dt={self.dt})"

    @property
    def spec(self) -> EnvironmentSpec:
        return PENDULUM_SPEC

    @property
    def dt(self) -> float:
        return self._env.dt

    def reset(
        self,
        initial_state: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if initial_state is None:
            obs = self._env.reset(seed=seed)
        else:
            arr = np.asarray(initial_state, dtype=np.float64).reshape(-1)
            obs = self._env.reset(initial_state=(float(arr[0]), float(arr[1])), seed=seed)
        return np.array([obs.theta, obs.omega], dtype=np.float64)

    def step(self, action: np.ndarray | float) -> np.ndarray:
        u = float(self.clip_action(action)[0])
        obs = self._env.step(u)
        return np.array([obs.theta, obs.omega], dtype=np.float64)

    def _get_clean_state_for_eval(self) -> np.ndarray:
        return self._env._state.copy()
