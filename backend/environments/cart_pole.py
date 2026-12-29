"""Coupled nonlinear cart-pole simulator with RK4 integration.

Angle convention (documented upright convention):
- ``x``: horizontal cart position (m), positive to the right
- ``x_dot``: cart velocity (m/s)
- ``theta``: pole angle from straight-up vertical (rad), ``0`` = upright,
  positive clockwise (tip tilted right)
- ``theta_dot``: pole angular velocity (rad/s)
- ``F``: horizontal force applied to cart (N), positive to the right

Uniform-rod Lagrangian dynamics (half-length ``l`` from pivot to center of mass,
moment of inertia about COM ``I_cm = (1/3) * m_p * l^2``):
    temp      = (F + m_p * l * theta_dot^2 * sin(theta) - b_c * x_dot) / (m_c + m_p)
    theta_dd  = (g * sin(theta) - cos(theta) * temp - b_p * theta_dot / (m_p * l))
                / (l * (4/3 - m_p * cos(theta)^2 / (m_c + m_p)))
    x_dd      = temp - (m_p * l * theta_dd * cos(theta)) / (m_c + m_p)

When ``b_c = b_p = 0`` and ``F = 0``, total mechanical energy ``T + V`` is conserved.
Hidden physical parameters are encapsulated inside a private closure.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from backend.simulator.integrator import rk4_step

from .base import BasePhysicsEnvironment, EnvironmentSpec

_DEFAULT_CART_MASS = 1.0  # kg
_DEFAULT_POLE_MASS = 0.25  # kg
_DEFAULT_POLE_HALF_LENGTH = 0.5  # m (full pole length = 1.0 m)
_DEFAULT_GRAVITY = 9.81  # m/s^2
_DEFAULT_CART_DAMPING = 0.10  # N*s/m
_DEFAULT_POLE_DAMPING = 0.02  # N*m*s/rad

CART_POLE_SPEC = EnvironmentSpec(
    env_id="cart_pole",
    name="Cart-Pole System",
    description="Coupled nonlinear cart with inverted uniform-rod pendulum (theta=0 upright, +clockwise).",
    state_dim=4,
    action_dim=1,
    state_names=("x", "x_dot", "theta", "theta_dot"),
    state_units=("m", "m/s", "rad", "rad/s"),
    action_names=("force",),
    action_units=("N",),
    action_bounds=((-15.0, 15.0),),
    position_indices=(0, 2),
    velocity_indices=(1, 3),
    angle_indices=(2,),
    default_dt=0.02,
    default_initial_state=(0.0, 0.0, 0.25, 0.0),
)


def _make_cart_pole_dynamics(
    cart_mass: float,
    pole_mass: float,
    pole_half_length: float,
    gravity: float,
    cart_damping: float,
    pole_damping: float,
) -> Callable[[np.ndarray, float], np.ndarray]:
    if cart_mass <= 0.0 or pole_mass <= 0.0 or pole_half_length <= 0.0 or gravity <= 0.0:
        raise ValueError("cart_mass, pole_mass, pole_half_length, and gravity must be positive.")
    total_mass = cart_mass + pole_mass
    pole_mass_length = pole_mass * pole_half_length

    def _deriv(state: np.ndarray, force: float) -> np.ndarray:
        x_dot = float(state[1])
        theta = float(state[2])
        theta_dot = float(state[3])

        sin_t = float(np.sin(theta))
        cos_t = float(np.cos(theta))
        temp = (float(force) + pole_mass_length * (theta_dot ** 2) * sin_t - cart_damping * x_dot) / total_mass
        denom = pole_half_length * ((4.0 / 3.0) - (pole_mass * (cos_t ** 2)) / total_mass)
        theta_dd = (gravity * sin_t - cos_t * temp - (pole_damping * theta_dot) / pole_mass_length) / denom
        x_dd = temp - (pole_mass_length * theta_dd * cos_t) / total_mass
        return np.array([x_dot, x_dd, theta_dot, theta_dd], dtype=np.float64)

    return _deriv


def cart_pole_mechanical_energy(
    state: np.ndarray,
    cart_mass: float = _DEFAULT_CART_MASS,
    pole_mass: float = _DEFAULT_POLE_MASS,
    pole_half_length: float = _DEFAULT_POLE_HALF_LENGTH,
    gravity: float = _DEFAULT_GRAVITY,
) -> float:
    """Compute exact mechanical energy ``T + V`` for a uniform-rod cart-pole."""
    arr = np.asarray(state, dtype=np.float64).reshape(-1)
    x_dot, theta, theta_dot = float(arr[1]), float(arr[2]), float(arr[3])
    l = pole_half_length
    vx_pole = x_dot + l * theta_dot * np.cos(theta)
    vy_pole = -l * theta_dot * np.sin(theta)
    i_cm = (1.0 / 3.0) * pole_mass * (l ** 2)
    kinetic = 0.5 * cart_mass * (x_dot ** 2) + 0.5 * pole_mass * (vx_pole ** 2 + vy_pole ** 2) + 0.5 * i_cm * (theta_dot ** 2)
    potential = pole_mass * gravity * l * np.cos(theta)
    return float(kinetic + potential)


class CartPoleEnv(BasePhysicsEnvironment):
    """Simulated coupled nonlinear cart-pole with private hidden parameters."""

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
            mc, mp, l = _DEFAULT_CART_MASS, _DEFAULT_POLE_MASS, _DEFAULT_POLE_HALF_LENGTH
            g, bc, bp = _DEFAULT_GRAVITY, _DEFAULT_CART_DAMPING, _DEFAULT_POLE_DAMPING
        else:
            mc = float(_hidden_params.get("cart_mass", _DEFAULT_CART_MASS))
            mp = float(_hidden_params.get("pole_mass", _DEFAULT_POLE_MASS))
            l = float(_hidden_params.get("pole_half_length", _DEFAULT_POLE_HALF_LENGTH))
            g = float(_hidden_params.get("gravity", _DEFAULT_GRAVITY))
            bc = float(_hidden_params.get("cart_damping", _DEFAULT_CART_DAMPING))
            bp = float(_hidden_params.get("pole_damping", _DEFAULT_POLE_DAMPING))

        self.__dynamics_fn = _make_cart_pole_dynamics(
            cart_mass=mc,
            pole_mass=mp,
            pole_half_length=l,
            gravity=g,
            cart_damping=bc,
            pole_damping=bp,
        )
        self._state = np.zeros(4, dtype=np.float64)

    def __repr__(self) -> str:
        return f"CartPoleEnv(dt={self._dt}, substeps={self._substeps})"

    @property
    def spec(self) -> EnvironmentSpec:
        return CART_POLE_SPEC

    @property
    def dt(self) -> float:
        return self._dt

    def _observe(self) -> np.ndarray:
        if self._noise_std > 0.0:
            return self._state + self._rng.normal(0.0, self._noise_std, size=4)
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
                [
                    self._rng.uniform(-0.8, 0.8),
                    self._rng.uniform(-0.6, 0.6),
                    self._rng.uniform(-0.5, 0.5),
                    self._rng.uniform(-0.8, 0.8),
                ],
                dtype=np.float64,
            )
        else:
            arr = np.asarray(initial_state, dtype=np.float64).reshape(-1)
            if arr.size != 4:
                raise ValueError(f"CartPoleEnv expects 4-D initial state, got {arr.size}")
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
