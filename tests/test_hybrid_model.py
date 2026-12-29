"""Tests for HybridWorldModel predictions, horizons, uncertainty, and persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from backend.experiments.dataset_generator import DatasetConfig, generate_dataset_split
from backend.identification.system_identifier import SystemIdentifier, extract_acceleration_dataset
from backend.models.hybrid_model import HybridWorldModel
from backend.models.residual_network import ResidualTrainingConfig, train_residual_ensemble
from backend.simulator.pendulum import DampedPendulumEnv


def _build_small_hybrid() -> tuple[SystemIdentifier, HybridWorldModel, list]:
    env = DampedPendulumEnv(dt=0.02, substeps=4, seed=11)
    cfg = DatasetConfig(
        dt=0.02,
        episode_duration_sec=3.0,
        num_train_trajectories=15,
        num_val_trajectories=5,
        num_test_trajectories=5,
        seed=11,
    )
    split = generate_dataset_split(env, cfg)

    identifier = SystemIdentifier(diff_method="forward", use_midpoint=True)
    identifier.fit(split.train)

    tr_ds = extract_acceleration_dataset(split.train)
    va_ds = extract_acceleration_dataset(split.val)
    tr_res = tr_ds.omega_dot - identifier.predict_acceleration(tr_ds.theta, tr_ds.omega, tr_ds.actions)
    va_res = va_ds.omega_dot - identifier.predict_acceleration(va_ds.theta, va_ds.omega, va_ds.actions)

    train_cfg = ResidualTrainingConfig(
        hidden_dims=(32, 32),
        activation="tanh",
        learning_rate=3e-3,
        batch_size=128,
        max_epochs=60,
        patience=15,
        ensemble_size=2,
        seed=21,
        prefer_cuda=False,
    )
    res = train_residual_ensemble(
        tr_ds.features, tr_res, va_ds.features, va_res, train_cfg, device=torch.device("cpu")
    )
    return identifier, HybridWorldModel(identifier, res.ensemble), split.test


def test_hybrid_outperforms_baseline_and_supports_horizon() -> None:
    identifier, hybrid, test_trajs = _build_small_hybrid()

    base_errs = []
    hyb_errs = []
    for traj in test_trajs:
        b_th, b_om = identifier.rollout(traj.initial_state, traj.actions, traj.dt, horizon=80)
        h_res = hybrid.rollout(traj.initial_state, traj.actions, traj.dt, horizon=80)

        assert len(h_res.theta) == 81
        assert len(h_res.omega) == 81
        assert h_res.theta_std.shape == (81,)
        assert np.max(h_res.omega_std[1:]) > 0.0

        base_errs.append(np.sqrt(np.mean((b_om[1:] - traj.omega[1:81]) ** 2)))
        hyb_errs.append(np.sqrt(np.mean((h_res.omega[1:] - traj.omega[1:81]) ** 2)))

    assert float(np.mean(hyb_errs)) < float(np.mean(base_errs))


def test_hybrid_one_step_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    _, hybrid, test_trajs = _build_small_hybrid()
    traj = test_trajs[0]

    nxt, std = hybrid.predict_next_state(traj.initial_state, float(traj.actions[0]), traj.dt)
    assert nxt.shape == (2,)
    assert std.shape == (2,)

    ckpt = tmp_path / "hybrid.pt"
    hybrid.save(ckpt)
    loaded = HybridWorldModel.load(ckpt, device=torch.device("cpu"))

    nxt_loaded, std_loaded = loaded.predict_next_state(
        traj.initial_state, float(traj.actions[0]), traj.dt
    )
    np.testing.assert_allclose(nxt, nxt_loaded, atol=1e-6)
    np.testing.assert_allclose(std, std_loaded, atol=1e-6)
