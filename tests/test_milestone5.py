"""Automated tests for Milestone 5: multi-environment simulators, shared model, recognition, and isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from backend.continuous_learning.multi_env_store import MultiEnvExperienceStore
from backend.environments import (
    CartPoleEnv,
    EnvironmentRegistry,
    ParticleCollisionEnv,
    SpringMassDamperEnv,
    cart_pole_mechanical_energy,
    spring_mass_analytical_free_response,
)
from backend.identification.env_recognizer import EnvironmentRecognizer
from backend.identification.multi_env_identifier import (
    identify_cart_pole_params,
    identify_pendulum_params,
    identify_spring_mass_params,
)
from backend.models.generalized_world_model import (
    GeneralizedTrainingConfig,
    GeneralizedWorldModel,
    train_generalized_world_model,
)
from run_milestone5_experiments import generate_env_trajectories


def test_spring_mass_analytical_all_damping_regimes() -> None:
    t = np.arange(0, 121, dtype=np.float64) * 0.02
    for params in (
        {"m": 1.5, "c": 0.8, "k": 12.0},   # underdamped
        {"m": 1.0, "c": 4.0, "k": 4.0},    # critically damped
        {"m": 1.0, "c": 8.0, "k": 4.0},    # overdamped
    ):
        env = SpringMassDamperEnv(dt=0.02, substeps=4, _hidden_params=params)
        tr = env.rollout(np.array([1.0, -0.4]), np.zeros((120, 1)))
        x_ex, v_ex = spring_mass_analytical_free_response(t, 1.0, -0.4, **params)
        assert np.max(np.abs(tr.states[:, 0] - x_ex)) < 1e-6
        assert np.max(np.abs(tr.states[:, 1] - v_ex)) < 1e-5


def test_cart_pole_invariants_symmetry_and_energy() -> None:
    params = {
        "cart_mass": 1.0, "pole_mass": 0.25, "pole_half_length": 0.5,
        "gravity": 9.81, "cart_damping": 0.0, "pole_damping": 0.0,
    }
    env = CartPoleEnv(dt=0.01, substeps=8, _hidden_params=params)

    # Upright equilibrium stays stationary at zero force.
    eq_tr = env.rollout(np.zeros(4), np.zeros((50, 1)))
    np.testing.assert_allclose(eq_tr.states, np.zeros_like(eq_tr.states), atol=1e-12)

    # Energy conserved in frictionless free swing.
    tr = env.rollout(np.array([0.0, 0.2, 0.6, -0.3]), np.zeros((200, 1)))
    energies = [cart_pole_mechanical_energy(s, cart_mass=1.0, pole_mass=0.25, pole_half_length=0.5, gravity=9.81) for s in tr.states]
    assert max(abs(e - energies[0]) for e in energies) < 1e-5

    # Exact odd/mirror symmetry under negated state and negated force.
    u = np.sin(np.linspace(0, 4, 80)).reshape(-1, 1) * 3.0
    s0 = np.array([0.2, -0.1, 0.3, -0.2])
    t_pos = env.rollout(s0, u)
    t_neg = env.rollout(-s0, -u)
    np.testing.assert_allclose(t_pos.states, -t_neg.states, atol=1e-10)


def test_particle_collision_momentum_and_energy_conservation() -> None:
    params = {"m1": 1.0, "m2": 1.8, "r1": 0.25, "r2": 0.25, "half_box": 5.0}
    env = ParticleCollisionEnv(dt=0.01, substeps=16, _hidden_params=params)
    # Head-on collision inside big box (no wall bounces).
    tr = env.rollout(np.array([-0.8, 0.0, 2.0, 0.0, 0.8, 0.0, -1.0, 0.0]), np.zeros((100, 2)))
    s0, sf = tr.states[0], tr.states[-1]
    px0 = 1.0 * s0[2] + 1.8 * s0[6]
    pxf = 1.0 * sf[2] + 1.8 * sf[6]
    ke0 = 0.5 * (1.0 * (s0[2]**2 + s0[3]**2) + 1.8 * (s0[6]**2 + s0[7]**2))
    kef = 0.5 * (1.0 * (sf[2]**2 + sf[3]**2) + 1.8 * (sf[6]**2 + sf[7]**2))
    assert np.isclose(px0, pxf, atol=1e-6)
    assert np.isclose(ke0, kef, atol=1e-6)
    # Verify collision actually happened (velocities reversed).
    assert sf[2] < 0.0 and sf[6] > 0.0


def test_multi_env_parameter_isolation_and_action_clipping() -> None:
    reg = EnvironmentRegistry()
    for eid in ("pendulum", "spring_mass", "cart_pole"):
        env = reg.create(eid, dt=0.02, seed=7)
        pub = {a for a in dir(env) if not a.startswith("_")}
        assert pub.isdisjoint({"m", "c", "k", "a", "q", "cart_mass", "pole_mass", "params", "hidden_params"})
        u_clipped = env.clip_action(np.array([999.0]))
        assert u_clipped[0] == env.spec.action_bounds[0][1]


def test_multi_env_parameter_identification() -> None:
    reg = EnvironmentRegistry()
    smd_params = {"m": 2.0, "c": 1.1, "k": 15.0}
    smd_tr = generate_env_trajectories(reg, "spring_mass", 6, 11, smd_params, duration_sec=2.0)
    est = identify_spring_mass_params(smd_tr)["estimated_params"]
    assert abs(est["m"] - 2.0) < 0.05
    assert abs(est["c"] - 1.1) < 0.05
    assert abs(est["k"] - 15.0) < 0.15

    pend_tr = generate_env_trajectories(reg, "pendulum", 6, 12, {"k": 9.81, "c": 0.25, "a": 1.5, "q": 0.6}, duration_sec=2.0)
    assert "k" in identify_pendulum_params(pend_tr)["estimated_params"]

    cp_tr = generate_env_trajectories(reg, "cart_pole", 6, 13, {"cart_mass": 1.0, "pole_mass": 0.25, "pole_half_length": 0.5, "gravity": 9.81}, duration_sec=1.5)
    assert "g_eff" in identify_cart_pole_params(cp_tr)["estimated_params"]


def test_environment_recognizer_and_abstention() -> None:
    reg = EnvironmentRegistry()
    rec = EnvironmentRecognizer(confidence_threshold=0.72, min_steps=8)

    for eid, hp in (
        ("pendulum", {"k": 8.4, "c": 0.4, "a": 1.35, "q": 0.85}),
        ("spring_mass", {"m": 2.2, "c": 1.4, "k": 16.5}),
        ("cart_pole", {"cart_mass": 1.4, "pole_mass": 0.35, "pole_half_length": 0.65, "gravity": 9.81}),
    ):
        tr = generate_env_trajectories(reg, eid, 1, 99, hp, duration_sec=2.0, action_types=("chirp",))[0]
        res = rec.recognize(tr.states[:51], tr.actions[:50], tr.dt)
        assert res["predicted_env"] == eid
        assert res["abstained"] is False

    rng = np.random.default_rng(0)
    assert rec.recognize(rng.normal(size=(5, 2)), rng.normal(size=(4, 1)), 0.02)["predicted_env"] == "unknown"
    assert rec.recognize(rng.normal(size=(41, 2)), rng.normal(size=(40, 1)), 0.02)["predicted_env"] == "unknown"
    assert rec.recognize(rng.normal(size=(41, 6)), rng.normal(size=(40, 2)), 0.02)["predicted_env"] == "unknown"


def test_shared_world_model_adapters_save_load_and_store_isolation(tmp_path: Path) -> None:
    reg = EnvironmentRegistry()
    specs = {eid: reg.get_spec(eid) for eid in ("pendulum", "spring_mass", "cart_pole")}
    tr_by = {
        "pendulum": generate_env_trajectories(reg, "pendulum", 3, 1, {"k": 9.81, "c": 0.25, "a": 1.5, "q": 0.6}, duration_sec=1.0),
        "spring_mass": generate_env_trajectories(reg, "spring_mass", 3, 2, {"m": 1.5, "c": 0.8, "k": 12.0}, duration_sec=1.0),
        "cart_pole": generate_env_trajectories(reg, "cart_pole", 3, 3, {"cart_mass": 1.0, "pole_mass": 0.25, "pole_half_length": 0.5, "gravity": 9.81}, duration_sec=1.0),
    }
    va_by = {
        "pendulum": generate_env_trajectories(reg, "pendulum", 1, 4, {"k": 9.81, "c": 0.25, "a": 1.5, "q": 0.6}, duration_sec=1.0),
        "spring_mass": generate_env_trajectories(reg, "spring_mass", 1, 5, {"m": 1.5, "c": 0.8, "k": 12.0}, duration_sec=1.0),
        "cart_pole": generate_env_trajectories(reg, "cart_pole", 1, 6, {"cart_mass": 1.0, "pole_mass": 0.25, "pole_half_length": 0.5, "gravity": 9.81}, duration_sec=1.0),
    }

    cfg = GeneralizedTrainingConfig(latent_dim=16, cond_dim=8, hidden_dims=(24, 24), max_epochs=3, patience=3, ensemble_size=2, prefer_cuda=False)
    shared, _ = train_generalized_world_model(specs, tr_by, va_by, cfg, model_role="shared", device=torch.device("cpu"))
    ckpt = tmp_path / "shared.pt"
    shared.save(ckpt)
    loaded = GeneralizedWorldModel.load(ckpt, device=torch.device("cpu"))

    for eid in ("pendulum", "spring_mass", "cart_pole"):
        t = va_by[eid][0]
        roll = loaded.rollout(t.initial_state, t.actions, dt=t.dt, env_id=eid, horizon=10)
        assert roll.states.shape == (11, specs[eid].state_dim)
        assert roll.states_std.shape == (11, specs[eid].state_dim)

    with pytest.raises(ValueError, match="does not support"):
        loaded.rollout(np.zeros(8), np.zeros((5, 2)), dt=0.02, env_id="particles")

    # Multi-env SQLite store strictly separates environments & dims.
    store = MultiEnvExperienceStore(db_path=tmp_path / "me.sqlite3")
    store.store_trajectory(tr_by["pendulum"][0])
    store.store_trajectory(tr_by["cart_pole"][0])
    assert len(store.load_trajectories_for_env("pendulum", expected_state_dim=2, expected_action_dim=1)) == 1
    assert len(store.load_trajectories_for_env("cart_pole", expected_state_dim=4, expected_action_dim=1)) == 1
    with pytest.raises(ValueError, match="mismatch"):
        store.load_trajectories_for_env("cart_pole", expected_state_dim=2)
