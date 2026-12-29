"""Generalized multi-environment physics framework for WORLDMODEL Milestone 5."""

from .base import BasePhysicsEnvironment, EnvironmentSpec, GeneralTrajectory
from .cart_pole import CartPoleEnv, cart_pole_mechanical_energy
from .particles import ParticleCollisionEnv
from .pendulum_adapter import PendulumEnvironment
from .registry import EnvironmentRegistry
from .spring_mass import SpringMassDamperEnv, spring_mass_analytical_free_response

__all__ = [
    "BasePhysicsEnvironment",
    "CartPoleEnv",
    "EnvironmentRegistry",
    "EnvironmentSpec",
    "GeneralTrajectory",
    "ParticleCollisionEnv",
    "PendulumEnvironment",
    "SpringMassDamperEnv",
    "cart_pole_mechanical_energy",
    "spring_mass_analytical_free_response",
]
