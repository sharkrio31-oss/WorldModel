"""Backend FastAPI tests covering health, models, simulation, forecasts, persistence, and WS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api import server
from backend.api.experiment_store import ExperimentStore


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Isolate SQLite experiment storage per test so production history stays untouched.
    temp_store = ExperimentStore(db_path=tmp_path / "test_experiments.sqlite3")
    monkeypatch.setattr(server, "exp_store", temp_store)
    with TestClient(server.app) as c:
        yield c


def test_health_and_hardware(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["backend_version"] == "3.0.0"

    hw = client.get("/api/hardware")
    assert hw.status_code == 200
    hw_data = hw.json()
    assert "torch_version" in hw_data
    assert "cpu_count" in hw_data


def test_models_registry_loading_and_compatibility_errors(client: TestClient) -> None:
    r = client.get("/api/models")
    assert r.status_code == 200
    models = r.json()["models"]
    ids = {m["model_id"] for m in models}
    assert {"milestone1_raw", "milestone2_periodic", "milestone2_active"}.issubset(ids)

    # Load M1 raw checkpoint (backward compat)
    l1 = client.post("/api/models/load", json={"model_id": "milestone1_raw", "prefer_cuda": False})
    assert l1.status_code == 200
    assert l1.json()["feature_mode"] == "raw"

    # Load M2 periodic checkpoint
    l2 = client.post("/api/models/load", json={"model_id": "milestone2_periodic", "prefer_cuda": False})
    assert l2.status_code == 200
    assert l2.json()["feature_mode"] == "periodic"

    # Invalid model ID -> 404
    bad = client.post("/api/models/load", json={"model_id": "nonexistent_model"})
    assert bad.status_code == 404

    # Out-of-range member index -> 400
    bad_m = client.post("/api/models/load", json={"model_id": "milestone2_periodic", "member_index": 99})
    assert bad_m.status_code == 400


def test_model_inspect_and_hybrid_decomposition(client: TestClient) -> None:
    r = client.get("/api/models/milestone2_periodic/inspect")
    assert r.status_code == 200
    ins = r.json()
    assert ins["feature_names"] == ["sin(θ)", "cos(θ)", "ω", "u"]
    assert ins["ensemble_size"] == 5

    dec = client.post(
        "/api/models/decompose",
        json={"model_id": "milestone2_periodic", "theta": 0.3, "omega": 2.5, "torque": 1.0, "sweep_points": 21},
    )
    assert dec.status_code == 200
    d = dec.json()
    pt = d["point"]
    assert np.isclose(pt["baseline_acc"] + pt["residual_mean"], pt["hybrid_acc"], atol=1e-6)
    assert len(d["sweep"]) == 21
    assert len(pt["member_residuals"]) == 5


def test_simulation_controls_torque_and_forecast_separation(client: TestClient) -> None:
    create = client.post(
        "/api/simulation",
        json={"initial_theta": 1.2, "initial_omega": 0.5, "dt": 0.02, "prediction_horizon_steps": 40, "model_id": "milestone2_periodic"},
    )
    assert create.status_code == 200
    sid = create.json()["session_id"]

    # Reject out-of-range torque (>6)
    bad_t = client.post(f"/api/simulation/{sid}/torque", json={"torque": 50.0})
    assert bad_t.status_code == 422

    # Valid torque update & single step
    t_res = client.post(f"/api/simulation/{sid}/torque", json={"torque": 2.5, "duration_sec": 0.5})
    assert t_res.status_code == 200
    assert t_res.json()["torque"] == 2.5

    step_res = client.post(f"/api/simulation/{sid}/control", json={"action": "step", "dt": 0.02})
    assert step_res.status_code == 200
    assert step_res.json()["step"] == 1
    assert abs(step_res.json()["actual"]["theta"] - 1.2) < 0.05
    assert abs(step_res.json()["error"]["open_loop_theta"]) < 0.01

    # Open-loop vs teacher-forced one-step separation
    fc = client.post(
        f"/api/simulation/{sid}/predict",
        json={"mode": "both", "horizon_steps": 25, "future_torque": 1.0, "action_type": "constant"},
    )
    assert fc.status_code == 200
    f = fc.json()
    assert f["open_loop"]["uses_future_ground_truth"] is False
    assert f["one_step"]["uses_future_ground_truth"] is True
    assert len(f["open_loop"]["points"]) == 26
    assert len(f["one_step"]["points"]) == 25

    # Pause & reset
    p = client.post(f"/api/simulation/{sid}/control", json={"action": "pause"})
    assert p.status_code == 200
    assert p.json()["status"] == "paused"
    rst = client.post(f"/api/simulation/{sid}/control", json={"action": "reset", "initial_theta": 0.8})
    assert rst.status_code == 200
    assert rst.json()["step"] == 0
    assert np.isclose(rst.json()["actual"]["theta"], 0.8)


def test_model_comparison_and_members(client: TestClient) -> None:
    res = client.post(
        "/api/models/compare",
        json={
            "model_ids": ["milestone1_raw", "milestone2_periodic"],
            "include_members_for": "milestone2_periodic",
            "initial_theta": 1.2,
            "initial_omega": 0.4,
            "action_type": "sine",
            "torque_amplitude": 2.5,
            "dt": 0.02,
            "horizon_steps": 40,
            "seed": 42,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["models"]) == 2
    assert len(body["ground_truth"]["omega"]) == 41
    per = next(m for m in body["models"] if m["model_id"] == "milestone2_periodic")
    assert len(per["members"]) == 5


def test_experiment_sqlite_persistence_crud(client: TestClient) -> None:
    c = client.post(
        "/api/experiments",
        json={
            "name": "test_run",
            "description": "verification",
            "model_id": "milestone2_periodic",
            "initial_theta": 1.0,
            "initial_omega": 0.2,
            "action_type": "chirp",
            "torque_amplitude": 3.0,
            "dt": 0.02,
            "horizon_steps": 30,
            "seed": 99,
        },
    )
    assert c.status_code == 200
    exp_id = c.json()["id"]

    lst = client.get("/api/experiments")
    assert lst.status_code == 200
    assert any(e["id"] == exp_id for e in lst.json()["experiments"])

    got = client.get(f"/api/experiments/{exp_id}")
    assert got.status_code == 200
    assert len(got.json()["data"]["gt_omega"]) == 31

    deleted = client.delete(f"/api/experiments/{exp_id}")
    assert deleted.status_code == 200
    assert client.get(f"/api/experiments/{exp_id}").status_code == 404


def test_research_artifacts_endpoints(client: TestClient) -> None:
    s = client.get("/api/research/summary")
    assert s.status_code == 200
    assert s.json()["is_historical"] is True
    assert s.json()["milestone1_available"] is True
    assert s.json()["milestone2_available"] is True

    art = client.get("/api/research/artifacts")
    assert art.status_code == 200
    assert art.json()["milestone1"]["report_md"] is not None
    assert art.json()["milestone2"]["report_md"] is not None


def test_websocket_simulation_stream(client: TestClient) -> None:
    create = client.post("/api/simulation", json={"initial_theta": 1.0, "initial_omega": 0.0, "dt": 0.02})
    sid = create.json()["session_id"]

    with client.websocket_connect(f"/ws/simulation/{sid}") as ws:
        init_msg = ws.receive_json()
        assert init_msg["type"] == "snapshot"
        assert init_msg["payload"]["session_id"] == sid
        ws.send_json({"type": "control", "action": "step"})
        step_msg = ws.receive_json()
        assert step_msg["type"] == "snapshot"
        assert step_msg["payload"]["step"] == 1
        ws.send_json({"type": "torque", "torque": 1.5})


def test_active_learning_not_found_error(client: TestClient) -> None:
    assert client.get("/api/active-learning/al_missing").status_code == 404
    assert client.post("/api/active-learning/al_missing/control", json={"action": "stop"}).status_code == 404
