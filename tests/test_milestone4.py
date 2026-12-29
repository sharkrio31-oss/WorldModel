"""Automated tests for Milestone 4: Continuous Learning & Safe Model Evolution."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.api import server
from backend.continuous_learning.experience_store import ExperienceStore, TransitionRecord
from backend.continuous_learning.replay_buffer import (
    PersistentReplayBuffer,
    balanced_sample_trajectories,
    verify_split_integrity,
)
from backend.continuous_learning.service import ContinuousLearningService
from backend.continuous_learning.shadow_evaluator import evaluate_shadow_candidate
from backend.continuous_learning.trainer import CandidateTrainingConfig, train_candidate_model
from backend.continuous_learning.version_manager import ModelVersionManager
from backend.models.hybrid_model import HybridWorldModel
from backend.simulator.pendulum import DampedPendulumEnv, Trajectory


def _make_traj(tid: str, theta0: float, omega0: float, u_amp: float, act_type: str = "sine", steps: int = 30) -> Trajectory:
    env = DampedPendulumEnv(dt=0.02, substeps=4, seed=1)
    actions = np.sin(np.linspace(0.0, 3.0, steps)) * u_amp
    return env.rollout((theta0, omega0), actions, trajectory_id=tid, action_type=act_type)


def test_experience_store_persistence_dedup_and_export(tmp_path: Path) -> None:
    db = tmp_path / "exp.sqlite3"
    store1 = ExperienceStore(db_path=db, max_transitions=500)
    t1 = _make_traj("sess_a", 0.8, 0.2, 2.0)
    r1 = store1.store_trajectory(t1, model_version="v0_milestone2_periodic")
    assert r1["stored"] is True
    assert r1["sample_count"] == 30

    # Duplicate trajectory content must be rejected even with different ID.
    t1_dup = _make_traj("sess_b", 0.8, 0.2, 2.0)
    r_dup = store1.store_trajectory(t1_dup, model_version="v0_milestone2_periodic")
    assert r_dup["stored"] is False

    # Re-open SQLite DB simulating app restart -> data persists!
    store2 = ExperienceStore(db_path=db, max_transitions=500)
    stats = store2.get_stats()
    assert stats["total_sessions"] == 1
    assert stats["total_transitions"] == 30
    csv_out = store2.export_csv()
    assert "theta_t,omega_t,torque_t,theta_next,omega_next" in csv_out
    assert "sess_a" in csv_out
    assert store2.delete_sessions(["sess_a"]) == 1
    assert store2.get_stats()["total_transitions"] == 0


def test_replay_buffer_integrity_and_leakage_prevention(tmp_path: Path) -> None:
    store = ExperienceStore(db_path=tmp_path / "rb.sqlite3")
    for i in range(6):
        act = ("sine", "step", "multisine")[i % 3]
        store.store_trajectory(_make_traj(f"s_{i}", 0.2 * i - 0.5, 0.3 * i, 1.5 + 0.3 * i, act_type=act), "v0")

    rb = PersistentReplayBuffer(store)
    split = rb.build_training_split(val_fraction=0.33, replay_anchor_count=4, seed=42)
    assert split.integrity_report["valid"] is True
    assert split.integrity_report["disjoint_ids"] is True
    assert split.integrity_report["disjoint_hashes"] is True

    # Intentional ID leak must raise ValueError.
    with pytest.raises(ValueError, match="Data leakage"):
        verify_split_integrity(split.train, [split.train[0]])

    # Balanced sampling covers all action types.
    all_t = store.load_trajectories()
    bal = balanced_sample_trajectories(all_t, max_count=3, seed=7)
    assert {t.action_type for t in bal} == {"sine", "step", "multisine"}


def test_candidate_training_isolation_compatibility_repro_and_cancel(tmp_path: Path) -> None:
    m1_ckpt = Path("artifacts/milestone1_pendulum/model_checkpoint.pt")
    m2_ckpt = Path("artifacts/milestone2/milestone2_periodic_checkpoint.pt")
    if not (m1_ckpt.exists() and m2_ckpt.exists()):
        pytest.skip("Required M1/M2 checkpoints missing.")

    # Raw M1 checkpoint must be rejected for periodic continuous fine-tuning.
    raw_model = HybridWorldModel.load(m1_ckpt, device=torch.device("cpu"))
    tr = [_make_traj("t1", 0.5, 0.2, 1.5), _make_traj("t2", -0.6, 0.3, 2.0)]
    va = [_make_traj("v1", 0.3, -0.4, 1.8)]
    with pytest.raises(ValueError, match="periodic"):
        train_candidate_model(raw_model, tr, va, CandidateTrainingConfig(max_epochs=2, prefer_cuda=False), device=torch.device("cpu"))

    base = HybridWorldModel.load(m2_ckpt, device=torch.device("cpu"))
    before_w = base.residual_ensemble.models[0].network[0].weight.detach().cpu().clone()

    cfg = CandidateTrainingConfig(max_epochs=3, patience=3, batch_size=32, learning_rate=1e-4, seed=123, prefer_cuda=False)
    o1 = train_candidate_model(base, tr, va, cfg, device=torch.device("cpu"))
    o2 = train_candidate_model(base, tr, va, cfg, device=torch.device("cpu"))

    # Approved base model weights MUST remain bit-identical.
    after_w = base.residual_ensemble.models[0].network[0].weight.detach().cpu()
    torch.testing.assert_close(before_w, after_w, rtol=0.0, atol=0.0)

    # Reproducibility across identical seeds.
    p1, _ = o1.candidate_model.predict_residual(np.array([0.5]), np.array([1.0]), np.array([0.5]))
    p2, _ = o2.candidate_model.predict_residual(np.array([0.5]), np.array([1.0]), np.array([0.5]))
    np.testing.assert_allclose(p1, p2, atol=1e-6)

    # Cancelled training exits safely without mutating base model.
    cancel_ev = threading.Event()
    cancel_ev.set()
    oc = train_candidate_model(base, tr, va, cfg, device=torch.device("cpu"), cancel_event=cancel_ev)
    assert oc.cancelled is True


def test_shadow_eval_promotion_gate_reject_and_rollback(tmp_path: Path) -> None:
    m2_ckpt = Path("artifacts/milestone2/milestone2_periodic_checkpoint.pt")
    if not m2_ckpt.exists():
        pytest.skip("M2 periodic checkpoint missing.")

    vm = ModelVersionManager(
        project_root=Path.cwd(),
        db_path=tmp_path / "versions.sqlite3",
        versions_dir=tmp_path / "versions",
    )
    approved = vm.get_approved_version()
    assert approved["version_id"] == "v0_milestone2_periodic"

    # Candidate identical to approved -> 0% improvement -> blocked by 1% gate!
    model = HybridWorldModel.load(m2_ckpt, device=torch.device("cpu"))
    ev = evaluate_shadow_candidate(model, model, min_improvement_pct=1.0, duration_sec=1.0)
    assert ev["verdict"]["eligible_for_promotion"] is False
    assert abs(ev["verdict"]["open_loop_omega_improvement_pct"]) < 1e-6

    cand_ckpt = vm.candidate_checkpoint_path("cand_0001")
    model.save(cand_ckpt)
    vm.register_candidate(
        version_id="cand_0001",
        display_name="Identical Candidate",
        parent_version_id=approved["version_id"],
        checkpoint_path=cand_ckpt,
        feature_mode="periodic",
        status="awaiting_approval",
        config={},
        eval_info=ev,
    )

    with pytest.raises(ValueError, match="Promotion blocked"):
        vm.promote_version("cand_0001", min_improvement_pct=1.0, require_gate=True)

    # Manual override promotes cand_0001, preserves origin as superseded, and rollback restores origin.
    vm.promote_version("cand_0001", require_gate=False, note="Test override")
    assert vm.get_approved_version()["version_id"] == "cand_0001"
    assert vm.get_version("v0_milestone2_periodic")["status"] == "superseded"

    vm.rollback_to("v0_milestone2_periodic")
    assert vm.get_approved_version()["version_id"] == "v0_milestone2_periodic"

    # Reject candidate works cleanly.
    vm.reject_version("cand_0001", reason="Did not improve.")
    assert vm.get_version("cand_0001")["status"] == "rejected"


def test_continuous_learning_api_endpoints_and_live_collection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    iso_store = ExperienceStore(db_path=tmp_path / "api_exp.sqlite3")
    iso_vm = ModelVersionManager(
        project_root=Path.cwd(),
        db_path=tmp_path / "api_ver.sqlite3",
        versions_dir=tmp_path / "api_versions",
    )
    iso_cl = ContinuousLearningService(
        model_registry=server.registry,
        experience_store=iso_store,
        version_manager=iso_vm,
    )
    monkeypatch.setattr(server, "cl_service", iso_cl)
    server.sim_service.set_transition_hook(iso_cl.record_live_transition)

    try:
        with TestClient(server.app) as client:
            st = client.get("/api/continuous-learning/status")
            assert st.status_code == 200
            assert st.json()["collection"]["state"] == "idle"

            # Enable collection -> step live sim -> transitions collected!
            assert client.post("/api/continuous-learning/collection/control", json={"action": "start"}).status_code == 200
            sim = client.post("/api/simulation", json={"initial_theta": 1.0, "initial_omega": 0.2, "dt": 0.02}).json()
            sid = sim["session_id"]
            for _ in range(3):
                client.post(f"/api/simulation/{sid}/control", json={"action": "step"})

            exps = client.get("/api/continuous-learning/experiences").json()
            assert exps["stats"]["total_transitions"] == 3

            # Export CSV works.
            csv_res = client.get("/api/continuous-learning/experiences/export/csv")
            assert csv_res.status_code == 200
            assert "theta_next" in csv_res.text

            # Stop collection & verify ingest endpoint handles snapshot cleanly.
            assert client.post("/api/continuous-learning/collection/control", json={"action": "stop"}).status_code == 200
            ing = client.post(f"/api/continuous-learning/collection/ingest-simulation/{sid}")
            assert ing.status_code == 200
            assert ing.json()["stored"] is True

            # Unknown job / version return 404.
            assert client.get("/api/continuous-learning/jobs/missing").status_code == 404
            assert client.get("/api/continuous-learning/versions/missing").status_code == 404
    finally:
        # Restore real hook on global sim_service.
        server.sim_service.set_transition_hook(server.cl_service.record_live_transition)
