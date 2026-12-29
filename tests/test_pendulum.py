"""Tests for pendulum simulator reproducibility and hidden parameter isolation."""

from __future__ import annotations

import inspect

import numpy as np

from backend.identification.system_identifier import SystemIdentifier
from backend.models.hybrid_model import HybridWorldModel
from backend.models.residual_network import train_residual_ensemble
from backend.simulator.pendulum import DampedPendulumEnv, Trajectory


def test_simulator_reproducibility() -> None:
    actions = np.sin(np.linspace(0.0, 6.0, 100)) * 2.5
    env1 = DampedPendulumEnv(dt=0.02, seed=123)
    env2 = DampedPendulumEnv(dt=0.02, seed=123)

    t1 = env1.rollout((0.8, -1.2), actions, trajectory_id="a", action_type="sine")
    t2 = env2.rollout((0.8, -1.2), actions, trajectory_id="a", action_type="sine")

    np.testing.assert_allclose(t1.theta, t2.theta, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(t1.omega, t2.omega, rtol=0.0, atol=0.0)


def test_simulator_random_reset_reproducible() -> None:
    env1 = DampedPendulumEnv(seed=7)
    env2 = DampedPendulumEnv(seed=7)
    o1 = env1.reset()
    o2 = env2.reset()
    assert o1.theta == o2.theta
    assert o1.omega == o2.omega


def test_hidden_parameter_isolation() -> None:
    env = DampedPendulumEnv(dt=0.02, seed=42)
    public_attrs = {name for name in dir(env) if not name.startswith("_")}
    forbidden = {"k", "c", "a", "q", "params", "hidden_params", "parameters"}
    assert public_attrs.isdisjoint(forbidden)

    repr_str = repr(env).lower()
    for term in ("9.81", "0.25", "1.5", "0.6", "params"):
        assert term not in repr_str

    traj = env.rollout((1.0, 0.5), np.zeros(20), trajectory_id="iso")
    traj_fields = set(Trajectory.__dataclass_fields__.keys())
    assert traj_fields.isdisjoint(forbidden)
    assert traj_fields == {
        "trajectory_id",
        "action_type",
        "times",
        "theta",
        "omega",
        "actions",
        "dt",
    }

    # Verify learning API signatures never accept ground-truth parameters.
    for fn in (SystemIdentifier.fit, train_residual_ensemble, HybridWorldModel.__init__):
        sig_params = set(inspect.signature(fn).parameters.keys())
        assert sig_params.isdisjoint({"k", "c", "a", "q", "true_params", "hidden_params"})


def test_free_decay_loses_mechanical_energy() -> None:
    hidden = {"k": 9.81, "c": 0.25, "a": 1.5, "q": 0.6}
    env = DampedPendulumEnv(dt=0.02, _hidden_params=hidden)
    traj = env.rollout((2.2, 2.0), np.zeros(200))

    energy = 0.5 * traj.omega ** 2 + hidden["k"] * (1.0 - np.cos(traj.theta))
    assert energy[-1] < energy[0]
    assert np.all(np.diff(energy) <= 1e-6)
