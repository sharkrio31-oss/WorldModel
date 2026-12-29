"""Automated tests for Milestone 2: active learning, periodic features, noise, and isolation."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from backend.active_learning.loop import (
    ActiveLearningConfig,
    compute_interactions_to_target,
    run_active_learning_trial,
)
from backend.active_learning.strategies import (
    RandomExperimentSelector,
    UncertaintyGuidedSelector,
    compute_action_penalty,
)
from backend.experiments.milestone2_runner import PENDULUM_CONFIGS, _generate_custom_trajectories
from backend.identification.smoothing import savitzky_golay_filter, weak_form_weights
from backend.identification.system_identifier import SystemIdentifier, extract_acceleration_dataset
from backend.models.hybrid_model import HybridWorldModel
from backend.models.residual_network import (
    ResidualTrainingConfig,
    encode_features,
    train_residual_ensemble,
)
from backend.simulator.pendulum import DampedPendulumEnv


def _make_quick_hybrid(feature_mode: str = "periodic", ensemble_size: int = 3) -> tuple[HybridWorldModel, DampedPendulumEnv]:
    env = DampedPendulumEnv(dt=0.02, seed=5)
    train_trajs, _ = _generate_custom_trajectories(
        env=env,
        count=4,
        duration_sec=1.2,
        dt=0.02,
        theta_range=(-1.5, 1.5),
        omega_range=(-2.0, 2.0),
        action_types=("zero", "sine", "step", "random_pwc"),
        max_torque=3.0,
        seed=10,
        prefix="tr",
    )
    val_trajs, _ = _generate_custom_trajectories(
        env=env,
        count=2,
        duration_sec=1.2,
        dt=0.02,
        theta_range=(-1.5, 1.5),
        omega_range=(-2.0, 2.0),
        action_types=("sine", "step"),
        max_torque=3.0,
        seed=20,
        prefix="va",
    )
    identifier = SystemIdentifier(diff_method="forward", use_midpoint=True)
    identifier.fit(train_trajs)
    tr_ds = extract_acceleration_dataset(train_trajs)
    va_ds = extract_acceleration_dataset(val_trajs)
    tr_res = tr_ds.omega_dot - identifier.predict_acceleration(tr_ds.theta, tr_ds.omega, tr_ds.actions)
    va_res = va_ds.omega_dot - identifier.predict_acceleration(va_ds.theta, va_ds.omega, va_ds.actions)
    cfg = ResidualTrainingConfig(
        hidden_dims=(16, 16),
        max_epochs=6,
        patience=6,
        ensemble_size=ensemble_size,
        feature_mode=feature_mode,  # type: ignore[arg-type]
        seed=42,
        prefer_cuda=False,
    )
    res = train_residual_ensemble(tr_ds.features, tr_res, va_ds.features, va_res, cfg, device=torch.device("cpu"))
    return HybridWorldModel(identifier, res.ensemble), env


def test_milestone1_checkpoint_backward_compatibility() -> None:
    ckpt = Path("artifacts/milestone1_pendulum/model_checkpoint.pt")
    if not ckpt.exists():
        pytest.skip("Milestone 1 checkpoint not present.")
    loaded = HybridWorldModel.load(ckpt, device=torch.device("cpu"))
    assert loaded.feature_mode == "raw"
    assert loaded.residual_ensemble.input_dim == 3
    nxt, std = loaded.predict_next_state(np.array([0.5, -0.3]), 1.0, dt=0.02)
    assert nxt.shape == (2,)
    assert std.shape == (2,)
    assert np.all(np.isfinite(nxt))


def test_periodic_representation_2pi_invariance(tmp_path: Path) -> None:
    enc0 = encode_features(np.array([0.7]), np.array([1.2]), np.array([-0.5]), feature_mode="periodic")
    enc_p = encode_features(np.array([0.7 + 2.0 * np.pi]), np.array([1.2]), np.array([-0.5]), feature_mode="periodic")
    enc_m = encode_features(np.array([0.7 - 4.0 * np.pi]), np.array([1.2]), np.array([-0.5]), feature_mode="periodic")
    assert enc0.shape == (1, 4)
    np.testing.assert_allclose(enc0, enc_p, atol=1e-12)
    np.testing.assert_allclose(enc0, enc_m, atol=1e-12)

    model, _ = _make_quick_hybrid(feature_mode="periodic", ensemble_size=2)
    m0, s0 = model.predict_residual(np.array([0.7]), np.array([1.2]), np.array([-0.5]))
    mp, sp = model.predict_residual(np.array([0.7 + 2.0 * np.pi]), np.array([1.2]), np.array([-0.5]))
    mm, sm = model.predict_residual(np.array([0.7 - 4.0 * np.pi]), np.array([1.2]), np.array([-0.5]))
    np.testing.assert_allclose(m0, mp, atol=1e-6)
    np.testing.assert_allclose(m0, mm, atol=1e-6)
    np.testing.assert_allclose(s0, sp, atol=1e-6)
    np.testing.assert_allclose(s0, sm, atol=1e-6)

    # Save/load roundtrip preserves periodic mode.
    ckpt = tmp_path / "periodic.pt"
    model.save(ckpt)
    loaded = HybridWorldModel.load(ckpt, device=torch.device("cpu"))
    assert loaded.feature_mode == "periodic"
    ml, _ = loaded.predict_residual(np.array([0.7]), np.array([1.2]), np.array([-0.5]))
    np.testing.assert_allclose(m0, ml, atol=1e-6)


def test_action_penalty_penalizes_extreme_and_chattering_actions() -> None:
    gentle = np.full(50, 0.5)
    extreme = np.full(50, 5.0)
    chatter = np.array([5.0 if i % 2 == 0 else -5.0 for i in range(50)])

    p_gentle = compute_action_penalty(gentle, max_torque=5.0)
    p_extreme = compute_action_penalty(extreme, max_torque=5.0)
    p_chatter = compute_action_penalty(chatter, max_torque=5.0)
    assert p_gentle < p_extreme < p_chatter


def test_active_and_random_selectors_bounds_and_determinism() -> None:
    model, _ = _make_quick_hybrid(feature_mode="periodic", ensemble_size=3)

    rand_sel = RandomExperimentSelector(num_steps=40, dt=0.02, max_torque=4.0)
    r1 = rand_sel.select(model, np.random.default_rng(77))
    r2 = rand_sel.select(model, np.random.default_rng(77))
    np.testing.assert_allclose(r1.selected.actions, r2.selected.actions, atol=0.0)
    assert np.max(np.abs(r1.selected.actions)) <= 4.0 + 1e-12

    act_sel = UncertaintyGuidedSelector(num_steps=40, dt=0.02, max_torque=4.0, num_candidates=10, horizon_steps=30)
    a1 = act_sel.select(model, np.random.default_rng(88))
    a2 = act_sel.select(model, np.random.default_rng(88))
    np.testing.assert_allclose(a1.selected.actions, a2.selected.actions, atol=0.0)
    assert len(a1.candidates) == 10
    assert np.max(np.abs(a1.selected.actions)) <= 4.0 + 1e-12
    # Selected candidate must have the maximum finite score in pool.
    max_score = max(c.score for c in a1.candidates)
    assert np.isclose(a1.selected.score, max_score)

    # Signatures must never accept test/eval datasets or true parameters.
    for fn in (RandomExperimentSelector.select, UncertaintyGuidedSelector.select):
        sig = set(inspect.signature(fn).parameters.keys())
        assert sig.isdisjoint({"eval_trajectories", "test_trajectories", "true_params", "hidden_params"})


def test_active_learning_loop_fair_and_no_test_leakage() -> None:
    env = DampedPendulumEnv(dt=0.02, seed=1)
    init_tr, _ = _generate_custom_trajectories(env, 2, 0.8, 0.02, (-1.0, 1.0), (-1.0, 1.0), ("zero", "sine"), 2.0, 1, "init")
    val_tr, _ = _generate_custom_trajectories(env, 2, 0.8, 0.02, (-1.0, 1.0), (-1.0, 1.0), ("sine", "step"), 3.0, 2, "val")
    eval_tr, _ = _generate_custom_trajectories(env, 2, 0.8, 0.02, (-1.0, 1.0), (-1.0, 1.0), ("chirp", "square"), 3.0, 3, "eval", is_test=True)

    al_cfg = ActiveLearningConfig(
        dt=0.02,
        episode_duration_sec=0.8,
        num_initial_trajectories=2,
        num_rounds=2,
        max_torque=3.0,
        num_candidates=6,
        candidate_horizon_steps=20,
        feature_mode="periodic",
    )
    tr_cfg = ResidualTrainingConfig(
        hidden_dims=(12, 12),
        max_epochs=4,
        patience=4,
        ensemble_size=2,
        feature_mode="periodic",
        prefer_cuda=False,
    )

    t_rand = run_active_learning_trial("random", init_tr, val_tr, eval_tr, env, al_cfg, tr_cfg, seed=17, device=torch.device("cpu"))
    t_act = run_active_learning_trial("active", init_tr, val_tr, eval_tr, env, al_cfg, tr_cfg, seed=17, device=torch.device("cpu"))

    # Identical round 0 baseline on identical initial dataset & seed.
    assert np.isclose(t_rand.rounds[0].rollout_omega_rmse, t_act.rounds[0].rollout_omega_rmse, atol=1e-6)
    # Identical interaction budgets.
    assert [r.num_train_steps for r in t_rand.rounds] == [r.num_train_steps for r in t_act.rounds]

    # Zero eval trajectory overlap with collected training data.
    eval_ids = {t.trajectory_id for t in eval_tr}
    collected_ids = {t.trajectory_id for t in t_rand.collected_trajectories + t_act.collected_trajectories}
    assert eval_ids.isdisjoint(collected_ids)
    assert t_act.sample_selection is not None

    eff = compute_interactions_to_target(t_act.rounds, target_omega_rmse=1e-9)
    assert eff["trajectories"] is None
    eff_easy = compute_interactions_to_target(t_act.rounds, target_omega_rmse=1e6)
    assert eff_easy["trajectories"] == 2


def test_hidden_parameters_isolated_across_multiple_configs() -> None:
    for name, params in PENDULUM_CONFIGS.items():
        env = DampedPendulumEnv(dt=0.02, _hidden_params=params)
        public_attrs = {a for a in dir(env) if not a.startswith("_")}
        assert public_attrs.isdisjoint({"k", "c", "a", "q", "params", "hidden_params"}), f"Leak in {name}"
        obs_t, gt_t = env.rollout_with_ground_truth((0.5, 0.5), np.zeros(10), trajectory_id=f"iso_{name}")
        assert obs_t.trajectory_id != gt_t.trajectory_id
        assert not hasattr(obs_t, "true_theta")
        assert not hasattr(obs_t, "true_omega")


def test_noisy_observation_separation_and_weak_form_advantage() -> None:
    true_params = {"k": 9.81, "c": 0.30, "a": 1.60, "q": 0.0}
    noisy_env = DampedPendulumEnv(dt=0.02, observation_noise_std=0.03, seed=42, _hidden_params=true_params)
    obs_trajs, gt_trajs = _generate_custom_trajectories(
        env=noisy_env,
        count=10,
        duration_sec=4.0,
        dt=0.02,
        theta_range=(-2.5, 2.5),
        omega_range=(-2.5, 2.5),
        action_types=("sine", "multisine", "step", "random_pwc"),
        max_torque=4.0,
        seed=90,
        prefix="noisy",
    )

    # Confirm noisy observations genuinely differ from separated clean ground truth.
    diff_std = float(np.std(obs_trajs[0].omega - gt_trajs[0].omega))
    assert 0.015 < diff_std < 0.05

    # Savitzky-Golay derivative accuracy on clean sin(t).
    dt = 0.02
    t = np.arange(0.0, 4.0, dt)
    dy_est = savitzky_golay_filter(np.sin(t), window_length=11, poly_order=3, deriv=1, dt=dt)
    assert float(np.sqrt(np.mean((dy_est - np.cos(t)) ** 2))) < 1e-3

    # Weak-form test function vanishes at boundaries.
    w_phi, _ = weak_form_weights(window_length=15, dt=0.02, power=2)
    assert w_phi[0] == 0.0 and w_phi[-1] == 0.0
    assert np.isclose(np.sum(w_phi), 1.0)

    # Weak-form ID should beat raw forward difference significantly under observation noise.
    raw_id = SystemIdentifier(diff_method="forward", use_midpoint=True)
    wf_id = SystemIdentifier(diff_method="weak_form", weak_form_window=15, weak_form_stride=2)
    p_raw = raw_id.fit(obs_trajs)
    p_wf = wf_id.fit(obs_trajs)

    err_raw = abs(p_raw.k - true_params["k"]) + abs(p_raw.a - true_params["a"])
    err_wf = abs(p_wf.k - true_params["k"]) + abs(p_wf.a - true_params["a"])
    assert err_wf < err_raw
    assert abs(p_wf.k - true_params["k"]) / true_params["k"] < 0.05
