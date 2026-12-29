"""Stretch goal Environment D: 2-D elastic particle collision simulator.

Simulates two circular particles in a bounded 2-D box with exact elastic
pair collisions and specular wall reflections (preserving kinetic energy and
pair momentum during particle-particle impacts).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import BasePhysicsEnvironment, EnvironmentSpec

PARTICLES_SPEC = EnvironmentSpec(
    env_id="particles",
    name="2D Elastic Particle Collisions (Stretch)",
    description="Two circular particles in a 2-D box undergoing elastic collisions conserving momentum & kinetic energy.",
    state_dim=8,
    action_dim=2,
    state_names=("x1", "y1", "vx1", "vy1", "x2", "y2", "vx2", "vy2"),
    state_units=("m", "m", "m/s", "m/s", "m", "m", "m/s", "m/s"),
    action_names=("fx1", "fy1"),
    action_units=("N", "N"),
    action_bounds=((-5.0, 5.0), (-5.0, 5.0)),
    position_indices=(0, 1, 4, 5),
    velocity_indices=(2, 3, 6, 7),
    angle_indices=(),
    default_dt=0.02,
    default_initial_state=(-1.0, 0.0, 1.8, 0.4, 1.0, 0.1, -1.2, -0.3),
)


class ParticleCollisionEnv(BasePhysicsEnvironment):
    """2-particle 2-D elastic collision environment with private masses & radii."""

    def __init__(
        self,
        dt: float = 0.02,
        substeps: int = 8,
        observation_noise_std: float = 0.0,
        seed: Optional[int] = None,
        _hidden_params: Optional[dict[str, float]] = None,
    ) -> None:
        self._dt = float(dt)
        self._substeps = int(substeps)
        self._noise_std = float(observation_noise_std)
        self._rng = np.random.default_rng(seed)

        hp = _hidden_params or {}
        self.__m1 = float(hp.get("m1", 1.0))
        self.__m2 = float(hp.get("m2", 1.8))
        self.__r1 = float(hp.get("r1", 0.25))
        self.__r2 = float(hp.get("r2", 0.25))
        self.__half_box = float(hp.get("half_box", 2.5))
        self._state = np.array(PARTICLES_SPEC.default_initial_state, dtype=np.float64)

    @property
    def spec(self) -> EnvironmentSpec:
        return PARTICLES_SPEC

    @property
    def dt(self) -> float:
        return self._dt

    def reset(self, initial_state: Optional[np.ndarray] = None, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if initial_state is None:
            self._state = np.array(PARTICLES_SPEC.default_initial_state, dtype=np.float64)
        else:
            arr = np.asarray(initial_state, dtype=np.float64).reshape(-1)
            if arr.size != 8:
                raise ValueError(f"ParticleCollisionEnv expects 8-D initial state, got {arr.size}")
            self._state = arr.copy()
        return self._observe()

    def _observe(self) -> np.ndarray:
        if self._noise_std > 0.0:
            return self._state + self._rng.normal(0.0, self._noise_std, size=8)
        return self._state.copy()

    def step(self, action: np.ndarray | float) -> np.ndarray:
        u = self.clip_action(action)
        h = self._dt / self._substeps
        x1, y1, vx1, vy1, x2, y2, vx2, vy2 = (float(v) for v in self._state)
        m1, m2 = self.__m1, self.__m2
        r1, r2 = self.__r1, self.__r2
        b = self.__half_box

        for _ in range(self._substeps):
            vx1 += (float(u[0]) / m1) * h
            vy1 += (float(u[1]) / m1) * h
            x1 += vx1 * h
            y1 += vy1 * h
            x2 += vx2 * h
            y2 += vy2 * h

            # Elastic wall reflections.
            if x1 - r1 < -b:
                x1, vx1 = -b + r1, abs(vx1)
            elif x1 + r1 > b:
                x1, vx1 = b - r1, -abs(vx1)
            if y1 - r1 < -b:
                y1, vy1 = -b + r1, abs(vy1)
            elif y1 + r1 > b:
                y1, vy1 = b - r1, -abs(vy1)

            if x2 - r2 < -b:
                x2, vx2 = -b + r2, abs(vx2)
            elif x2 + r2 > b:
                x2, vx2 = b - r2, -abs(vx2)
            if y2 - r2 < -b:
                y2, vy2 = -b + r2, abs(vy2)
            elif y2 + r2 > b:
                y2, vy2 = b - r2, -abs(vy2)

            # Elastic pair collision.
            dx, dy = x2 - x1, y2 - y1
            dist = float(np.hypot(dx, dy))
            min_dist = r1 + r2
            if 1e-12 < dist < min_dist:
                nx, ny = dx / dist, dy / dist
                rvx, rvy = vx2 - vx1, vy2 - vy1
                vel_along_normal = rvx * nx + rvy * ny
                if vel_along_normal < 0.0:
                    j = -(2.0 * vel_along_normal) / (1.0 / m1 + 1.0 / m2)
                    vx1 -= (j / m1) * nx
                    vy1 -= (j / m1) * ny
                    vx2 += (j / m2) * nx
                    vy2 += (j / m2) * ny
                overlap = min_dist - dist
                total_m = m1 + m2
                x1 -= nx * overlap * (m2 / total_m)
                y1 -= ny * overlap * (m2 / total_m)
                x2 += nx * overlap * (m1 / total_m)
                y2 += ny * overlap * (m1 / total_m)

        self._state = np.array([x1, y1, vx1, vy1, x2, y2, vx2, vy2], dtype=np.float64)
        return self._observe()

    def _get_clean_state_for_eval(self) -> np.ndarray:
        return self._state.copy()
