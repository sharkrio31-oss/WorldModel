"""One-dimensional spring-mass-damper simulator with RK4 integration.

Governing ODE:
    m * x'' + c * x' + k * x = F
    state  = [x, v]
    action = [F]

Hidden physical parameters (m, c, k) are encapsulated inside a private closure
and never exposed via public attributes or observations.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from backend.simulator.integrator import rk4_step

from .base import BasePhysicsEnvironment, EnvironmentSpec

_DEFAULT_MASS = 1.50  # kg
_DEFAULT_STIFFNESS = 12.0  # N/m
_DEFAULT_DAMPING = 0.80  # N*s/m (underdamped: zeta = c / (2*sqrt(m*k)) ~ 0.094)

SPRING_MASS_SPEC = EnvironmentSpec(
    env_id="spring_mass",
    name="Spring-Mass-Damper",
    description="1-D mechanical oscillator obeying m·x'' + c·x' + k·x = F (under/critical/overdamped).",
    state_dim=2,
    action_dim=1,
    state_names=("position", "velocity"),
    state_units=("m", "m/s"),
    action_names=("force",),
    action_units=("N",),
    action_bounds=((-12.0, 12.0),),
    position_indices=(0,),
    velocity_indices=(1,),
    angle_indices=(),
    default_dt=0.02,
    default_initial_state=(1.2, 0.0),
)


def _make_smd_dynamics(m: float, c: float, k: float) -> Callable[[np.ndarray, float], np.ndarray]:
    if m <= 0.0:
        raise ValueError(f"mass m must be positive, got {m}")
    if k <= 0.0:
        raise ValueError(f"stiffness k must be positive, got {k}")
    if c < 0.0:
        raise ValueError(f"damping c must be non-negative, got {c}")

    inv_m = 1.0 / m

    def _deriv(state: np.ndarray, force: float) -> np.ndarray:
        x = float(state[0])
        v = float(state[1])
        a = (float(force) - c * v - k * x) * inv_m
        return np.array([v, a], dtype=np.float64)

    return _deriv


def spring_mass_analytical_free_response(
    t: np.ndarray,
    x0: float,
    v0: float,
    m: float,
    c: float,
    k: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form solution for ``F = 0`` (under-, critical-, or overdamped)."""
    t_arr = np.asarray(t, dtype=np.float64)
    wn = float(np.sqrt(k / m))
    zeta = float(c / (2.0 * np.sqrt(m * k)))

    if zeta < 1.0 - 1e-10:
        wd = wn * np.sqrt(1.0 - zeta ** 2)
        env = np.exp(-zeta * wn * t_arr)
        a_coef = x0
        b_coef = (v0 + zeta * wn * x0) / wd
        x = env * (a_coef * np.cos(wd * t_arr) + b_coef * np.sin(wd * t_arr))
        v = env * (
            (-zeta * wn * a_coef + wd * b_coef) * np.cos(wd * t_arr)
            + (-zeta * wn * b_coef - wd * a_coef) * np.sin(wd * t_arr)
        )
        return x, v
    if abs(zeta - 1.0) <= 1e-10:
        env = np.exp(-wn * t_arr)
        c1 = x0
        c2 = v0 + wn * x0
        x = (c1 + c2 * t_arr) * env
        v = (c2 - wn * (c1 + c2 * t_arr)) * env
        return x, v
    sq = np.sqrt(zeta ** 2 - 1.0)
    r1 = -wn * (zeta - sq)
    r2 = -wn * (zeta + sq)
    c1 = (v0 - r2 * x0) / (r1 - r2)
    c2 = x0 - c1
    x = c1 * np.exp(r1 * t_arr) + c2 * np.exp(r2 * t_arr)
    v = c1 * r1 * np.exp(r1 * t_arr) + c2 * r2 * np.exp(r2 * t_arr)
    return x, v


class SpringMassDamperEnv(BasePhysicsEnvironment):
    """Simulated 1-D spring-mass-damper with private encapsulated parameters."""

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
            raise ValueError(f"observation_noise_std must be >= 0, got {observation_noise_std}")

        self._dt = float(dt)
        self._substeps = int(substeps)
        self._noise_std = float(observation_noise_std)
        self._rng = np.random.default_rng(seed)

        if _hidden_params is None:
            m, c, k = _DEFAULT_MASS, _DEFAULT_DAMPING, _DEFAULT_STIFFNESS
        else:
            m = float(_hidden_params["m"])
            c = float(_hidden_params["c"])
            k = float(_hidden_params["k"])

        self.__dynamics_fn = _make_smd_dynamics(m=m, c=c, k=k)
        self._state = np.zeros(2, dtype=np.float64)

    def __repr__(self) -> str:
        return f"SpringMassDamperEnv(dt={self._dt}, substeps={self._substeps})"

    @property
    def spec(self) -> EnvironmentSpec:
        return SPRING_MASS_SPEC

    @property
    def dt(self) -> float:
        return self._dt

    def _observe(self) -> np.ndarray:
        if self._noise_std > 0.0:
            return self._state + self._rng.normal(0.0, self._noise_std, size=2)
        return self._state.copy()

    def reset(
        self,
        initial_state: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if initial_state is None:
            self._state = np.array(
                [self._rng.uniform(-1.5, 1.5), self._rng.uniform(-2.0, 2.0)],
                dtype=np.float64,
            )
        else:
            arr = np.asarray(initial_state, dtype=np.float64).reshape(-1)
            if arr.size != 2:
                raise ValueError(f"SpringMassDamperEnv expects 2-D initial state, got {arr.size}")
            self._state = arr.copy()
        return self._observe()

    def step(self, action: np.ndarray | float) -> np.ndarray:
        u = float(self.clip_action(action)[0])
        self._state = rk4_step(
            derivative_fn=self.__dynamics_fn,
            state=self._state,
            action=u,
            dt=self._dt,
            substeps=self._substeps,
        )
        return self._observe()

    def _get_clean_state_for_eval(self) -> np.ndarray:
        return self._state.copy()
