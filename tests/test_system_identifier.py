"""Tests for mathematical least-squares system identification."""

from __future__ import annotations

import numpy as np
import pytest

from backend.experiments.dataset_generator import DatasetConfig, generate_dataset_split
from backend.identification.system_identifier import SystemIdentifier
from backend.simulator.pendulum import DampedPendulumEnv


def test_exact_recovery_without_quadratic_drag() -> None:
    true_params = {"k": 9.81, "c": 0.35, "a": 1.80, "q": 0.0}
    env = DampedPendulumEnv(dt=0.01, substeps=4, _hidden_params=true_params)
    cfg = DatasetConfig(
        dt=0.01,
        episode_duration_sec=3.0,
        num_train_trajectories=10,
        num_val_trajectories=2,
        num_test_trajectories=2,
        seed=99,
    )
    split = generate_dataset_split(env, cfg)

    identifier = SystemIdentifier(diff_method="forward", use_midpoint=True)
    est = identifier.fit(split.train)

    assert abs(est.k - true_params["k"]) < 0.02
    assert abs(est.c - true_params["c"]) < 0.02
    assert abs(est.a - true_params["a"]) < 0.02
    assert est.r2_score > 0.9999


def test_omitted_drag_biases_effective_damping_upward() -> None:
    true_params = {"k": 9.81, "c": 0.25, "a": 1.50, "q": 0.60}
    env = DampedPendulumEnv(dt=0.02, substeps=4, _hidden_params=true_params)
    cfg = DatasetConfig(
        dt=0.02,
        episode_duration_sec=4.0,
        num_train_trajectories=15,
        num_val_trajectories=3,
        num_test_trajectories=3,
        seed=12,
    )
    split = generate_dataset_split(env, cfg)

    identifier = SystemIdentifier(diff_method="forward", use_midpoint=True)
    est = identifier.fit(split.train)

    # k and a remain close, while c absorbs part of the omitted quadratic drag.
    assert abs(est.k - true_params["k"]) / true_params["k"] < 0.05
    assert abs(est.a - true_params["a"]) / true_params["a"] < 0.05
    assert est.c > true_params["c"] + 0.3
    assert est.residual_rmse > 0.1


def test_central_difference_option() -> None:
    true_params = {"k": 9.81, "c": 0.3, "a": 1.5, "q": 0.0}
    env = DampedPendulumEnv(dt=0.01, _hidden_params=true_params)
    actions = 2.0 * np.sin(np.linspace(0.0, 10.0, 300))
    traj = env.rollout((1.0, 0.5), actions)

    identifier = SystemIdentifier(diff_method="central")
    est = identifier.fit([traj])
    assert abs(est.k - true_params["k"]) < 0.1
    assert abs(est.a - true_params["a"]) < 0.1


def test_predict_before_fit_raises() -> None:
    identifier = SystemIdentifier()
    with pytest.raises(RuntimeError):
        identifier.predict_acceleration(0.1, 0.2, 0.3)
