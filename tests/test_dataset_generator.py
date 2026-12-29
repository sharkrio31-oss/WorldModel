"""Tests for dataset generation and strict trajectory-level splitting."""

from __future__ import annotations

import numpy as np

from backend.experiments.dataset_generator import DatasetConfig, generate_dataset_split
from backend.simulator.pendulum import DampedPendulumEnv


def test_trajectory_split_isolation() -> None:
    env = DampedPendulumEnv(dt=0.02, seed=1)
    cfg = DatasetConfig(
        dt=0.02,
        episode_duration_sec=2.0,
        num_train_trajectories=15,
        num_val_trajectories=5,
        num_test_trajectories=10,
        seed=555,
    )
    split = generate_dataset_split(env, cfg)

    train_ids = {t.trajectory_id for t in split.train}
    val_ids = {t.trajectory_id for t in split.val}
    test_ids = {t.trajectory_id for t in split.test}

    assert len(train_ids) == 15
    assert len(val_ids) == 5
    assert len(test_ids) == 10
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # Confirm test split contains unseen action types absent from training.
    train_types = {t.action_type for t in split.train}
    test_types = {t.action_type for t in split.test}
    unseen_types = test_types - train_types
    assert len(unseen_types) >= 2
    assert {"chirp", "square", "impulse_pulse"}.issubset(unseen_types)

    # Confirm initial states are unique across all trajectories.
    all_init = [tuple(t.initial_state.tolist()) for t in split.train + split.val + split.test]
    assert len(set(all_init)) == len(all_init)


def test_dataset_reproducibility() -> None:
    env = DampedPendulumEnv(dt=0.02, seed=1)
    cfg = DatasetConfig(
        dt=0.02,
        episode_duration_sec=1.5,
        num_train_trajectories=6,
        num_val_trajectories=2,
        num_test_trajectories=3,
        seed=777,
    )
    s1 = generate_dataset_split(env, cfg)
    s2 = generate_dataset_split(env, cfg)

    for a, b in zip(s1.train + s1.val + s1.test, s2.train + s2.val + s2.test):
        assert a.trajectory_id == b.trajectory_id
        np.testing.assert_allclose(a.theta, b.theta, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(a.actions, b.actions, rtol=0.0, atol=0.0)
