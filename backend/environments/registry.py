"""Central modular registry for supported WORLDMODEL physical environments."""

from __future__ import annotations

from typing import Optional, Type

from .base import BasePhysicsEnvironment, EnvironmentSpec
from .cart_pole import CART_POLE_SPEC, CartPoleEnv
from .particles import PARTICLES_SPEC, ParticleCollisionEnv
from .pendulum_adapter import PENDULUM_SPEC, PendulumEnvironment
from .spring_mass import SPRING_MASS_SPEC, SpringMassDamperEnv

CORE_ENV_IDS: tuple[str, ...] = ("pendulum", "spring_mass", "cart_pole")


class EnvironmentRegistry:
    """Factory and metadata registry for all physical environments."""

    def __init__(self) -> None:
        self._specs: dict[str, EnvironmentSpec] = {
            "pendulum": PENDULUM_SPEC,
            "spring_mass": SPRING_MASS_SPEC,
            "cart_pole": CART_POLE_SPEC,
            "particles": PARTICLES_SPEC,
        }
        self._classes: dict[str, Type[BasePhysicsEnvironment]] = {
            "pendulum": PendulumEnvironment,
            "spring_mass": SpringMassDamperEnv,
            "cart_pole": CartPoleEnv,
            "particles": ParticleCollisionEnv,
        }

    def list_specs(self, core_only: bool = False) -> list[EnvironmentSpec]:
        ids = CORE_ENV_IDS if core_only else tuple(self._specs.keys())
        return [self._specs[eid] for eid in ids]

    def get_spec(self, env_id: str) -> EnvironmentSpec:
        if env_id not in self._specs:
            raise KeyError(f"Unknown environment '{env_id}'. Supported: {list(self._specs.keys())}")
        return self._specs[env_id]

    def create(
        self,
        env_id: str,
        dt: float = 0.02,
        substeps: int = 4,
        observation_noise_std: float = 0.0,
        seed: Optional[int] = None,
        _hidden_params: Optional[dict[str, float]] = None,
    ) -> BasePhysicsEnvironment:
        if env_id not in self._classes:
            raise KeyError(f"Unknown environment '{env_id}'. Supported: {list(self._classes.keys())}")
        cls = self._classes[env_id]
        return cls(
            dt=dt,
            substeps=substeps,
            observation_noise_std=observation_noise_std,
            seed=seed,
            _hidden_params=_hidden_params,
        )
