"""FastAPI server exposing WORLDMODEL simulation, predictions, active learning, and artifacts."""

from __future__ import annotations

import asyncio
import os
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from backend.continuous_learning.service import ContinuousLearningService
from backend.continuous_learning.trainer import CandidateTrainingConfig
from backend.simulator.pendulum import DampedPendulumEnv
from backend.utils.reproducibility import collect_environment_info, select_device

from .active_learning_service import ActiveLearningService
from .artifacts_service import ArtifactsService
from .experiment_store import ExperimentStore
from .model_registry import ModelRegistry
from .multi_env_routes import router as multi_env_router
from .schemas import (
    ALControlRequest,
    CollectionControlRequest,
    CompareModelsRequest,
    CreateExperimentRequest,
    CreateSimulationRequest,
    DecomposeRequest,
    DeleteExperiencesRequest,
    HardwareInfoResponse,
    HealthResponse,
    LoadModelRequest,
    PredictRequest,
    PromoteVersionRequest,
    RejectVersionRequest,
    RollbackVersionRequest,
    SimulationControlRequest,
    StartActiveLearningRequest,
    StartCandidateTrainingRequest,
    TorqueUpdateRequest,
)
from .simulation_service import SimulationService, build_action_profile

# Single shared backend service instances.
registry = ModelRegistry()
sim_service = SimulationService(registry)
al_service = ActiveLearningService()
exp_store = ExperimentStore()
artifacts_service = ArtifactsService()
cl_service = ContinuousLearningService(model_registry=registry)
# Wire real live simulation transitions to optional user-enabled experience collector.
sim_service.set_transition_hook(cl_service.record_live_transition)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Preload default compatible checkpoint so first Laboratory request is instant.
    try:
        registry.get_model(None)
    except Exception:
        pass
    yield


app = FastAPI(
    title="WORLDMODEL — 3D Scientific Laboratory API",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(multi_env_router)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc), "type": exc.__class__.__name__},
    )


@app.get("/api/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    m_info = registry.active_model_info
    sim_id, sim_status = sim_service.active_session_summary
    al_id, al_status = al_service.active_job_summary
    cl_col = cl_service.collection_status()
    _, cl_tr_status = cl_service.active_job_summary
    try:
        approved_vid = cl_service.version_manager.get_approved_version()["version_id"]
    except Exception:
        approved_vid = None
    return HealthResponse(
        status="ok",
        backend_version="3.0.0",
        loaded_model_id=m_info["model_id"],
        loaded_model_name=m_info["name"],
        loaded_model_feature_mode=m_info["feature_mode"],
        loaded_model_device=m_info["device"],
        cuda_available=bool(torch.cuda.is_available()),
        active_simulation_id=sim_id,
        simulation_status=sim_status,
        active_al_job_id=al_id,
        active_al_status=al_status,
        experiments_count=exp_store.count(),
        cl_collection_state=str(cl_col["state"]),
        cl_total_transitions=int(cl_col["total_transitions"]),
        cl_training_status=cl_tr_status,
        cl_approved_version=approved_vid,
    )


@app.get("/api/hardware", response_model=HardwareInfoResponse)
def get_hardware() -> HardwareInfoResponse:
    dev = select_device(True)
    info = collect_environment_info(dev)
    mem_used = None
    if torch.cuda.is_available():
        try:
            mem_used = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
        except Exception:
            mem_used = None
    return HardwareInfoResponse(
        python_version=info["python_version"],
        platform=info["platform"],
        numpy_version=info["numpy_version"],
        torch_version=info["torch_version"],
        cuda_available=info["cuda_available"],
        device_used=info["device_used"],
        gpu_name=info.get("gpu_name"),
        gpu_memory_mb=info.get("gpu_memory_mb"),
        gpu_memory_used_mb=mem_used,
        cpu_count=os.cpu_count() or 1,
    )


@app.get("/api/models")
def list_models():
    return {"models": [m.model_dump() for m in registry.list_models()], "active_model_id": registry.active_model_id}


@app.post("/api/models/load")
def load_model(req: LoadModelRequest):
    try:
        model = registry.load_model(
            model_id=req.model_id,
            member_index=req.member_index,
            prefer_cuda=req.prefer_cuda,
            set_active=True,
        )
        return {
            "status": "loaded",
            "model_id": req.model_id,
            "feature_mode": model.feature_mode,
            "ensemble_size": model.residual_ensemble.size,
            "device": str(model.residual_ensemble.device),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models/{model_id}/inspect")
def inspect_model(model_id: str):
    try:
        return registry.inspect_model(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/models/decompose")
def decompose_acceleration(req: DecomposeRequest):
    try:
        return registry.decompose_acceleration(
            model_id=req.model_id,
            theta=req.theta,
            omega=req.omega,
            torque=req.torque,
            sweep_omega_min=req.sweep_omega_min,
            sweep_omega_max=req.sweep_omega_max,
            sweep_points=req.sweep_points,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/models/compare")
def compare_models(req: CompareModelsRequest):
    try:
        return sim_service.compare_models(
            model_ids=req.model_ids,
            initial_theta=req.initial_theta,
            initial_omega=req.initial_omega,
            action_type=req.action_type,
            torque_amplitude=req.torque_amplitude,
            dt=req.dt,
            horizon_steps=req.horizon_steps,
            seed=req.seed,
            include_members_for=req.include_members_for,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/simulation")
def create_simulation(req: CreateSimulationRequest):
    try:
        session = sim_service.create_session(
            initial_theta=req.initial_theta,
            initial_omega=req.initial_omega,
            torque=req.torque,
            torque_duration_sec=req.torque_duration_sec,
            dt=req.dt,
            speed=req.speed,
            prediction_horizon_steps=req.prediction_horizon_steps,
            model_id=req.model_id,
            seed=req.seed,
        )
        return sim_service.get_snapshot(session.session_id, include_history=True)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/simulation/{session_id}")
def get_simulation(session_id: str):
    try:
        return sim_service.get_snapshot(session_id, include_history=True)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/simulation/{session_id}/control")
def control_simulation(session_id: str, req: SimulationControlRequest):
    try:
        return sim_service.control(
            session_id=session_id,
            action=req.action,
            initial_theta=req.initial_theta,
            initial_omega=req.initial_omega,
            dt=req.dt,
            speed=req.speed,
            prediction_horizon_steps=req.prediction_horizon_steps,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/simulation/{session_id}/torque")
def update_torque(session_id: str, req: TorqueUpdateRequest):
    try:
        return sim_service.set_torque(session_id, torque=req.torque, duration_sec=req.duration_sec)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/simulation/{session_id}/clear-history")
def clear_history(session_id: str):
    try:
        return sim_service.clear_history(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/simulation/{session_id}/predict")
def predict_from_session(session_id: str, req: PredictRequest):
    try:
        return sim_service.generate_forecast(
            session_id=session_id,
            mode=req.mode,
            horizon_steps=req.horizon_steps,
            future_torque=req.future_torque,
            action_type=req.action_type,
            model_id=req.model_id,
            use_member_index=req.use_member_index,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.websocket("/ws/simulation/{session_id}")
async def simulation_ws(websocket: WebSocket, session_id: str):
    await websocket.accept()
    try:
        sim_service.get_session(session_id)
    except KeyError:
        await websocket.send_json({"type": "error", "detail": f"Session '{session_id}' not found."})
        await websocket.close()
        return

    # Send initial full snapshot.
    await websocket.send_json({"type": "snapshot", "payload": sim_service.get_snapshot(session_id, include_history=True)})

    async def _receiver() -> None:
        while True:
            msg = await websocket.receive_json()
            mtype = msg.get("type")
            if mtype == "torque":
                sim_service.set_torque(
                    session_id,
                    torque=float(msg.get("torque", 0.0)),
                    duration_sec=msg.get("duration_sec"),
                )
            elif mtype == "control":
                snap = sim_service.control(
                    session_id,
                    action=msg.get("action", "pause"),
                    initial_theta=msg.get("initial_theta"),
                    initial_omega=msg.get("initial_omega"),
                    dt=msg.get("dt"),
                    speed=msg.get("speed"),
                    prediction_horizon_steps=msg.get("prediction_horizon_steps"),
                )
                await websocket.send_json({"type": "snapshot", "payload": snap})

    recv_task = asyncio.create_task(_receiver())
    try:
        while True:
            session = sim_service.get_session(session_id)
            if session.status == "running":
                tick = sim_service.step_once(session_id)
                await websocket.send_json({"type": "tick", "payload": tick})
                delay = max(0.016, min(0.15, session.dt / max(session.speed, 0.1)))
                await asyncio.sleep(delay)
            else:
                await asyncio.sleep(0.06)
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
    except Exception:
        try:
            await websocket.send_json({"type": "error", "detail": "Simulation stream error."})
        except Exception:
            pass
    finally:
        recv_task.cancel()


@app.post("/api/active-learning/start")
def start_active_learning(req: StartActiveLearningRequest):
    try:
        return al_service.start_job(req)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/active-learning")
def list_active_learning():
    return {"jobs": al_service.list_jobs()}


@app.get("/api/active-learning/{job_id}")
def get_active_learning(job_id: str):
    try:
        return al_service.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/active-learning/{job_id}/control")
def control_active_learning(job_id: str, req: ALControlRequest):
    try:
        return al_service.control_job(job_id, req.action)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/experiments")
def list_experiments():
    return {"experiments": exp_store.list_experiments()}


@app.post("/api/experiments")
def create_and_run_experiment(req: CreateExperimentRequest):
    try:
        mid, model = registry.get_model(req.model_id)
        actions = build_action_profile(
            action_type=req.action_type,
            num_steps=req.horizon_steps,
            dt=req.dt,
            amplitude=req.torque_amplitude,
            seed=req.seed,
        )
        env = DampedPendulumEnv(dt=req.dt, substeps=4, seed=req.seed)
        gt = env.rollout((req.initial_theta, req.initial_omega), actions, trajectory_id=req.name, action_type=req.action_type)

        # Open-loop rollout (never receives future GT states).
        roll = model.rollout(gt.initial_state, actions, dt=req.dt, substeps=1)
        ol_th_rmse = float(np.sqrt(np.mean((roll.theta[1:] - gt.theta[1:]) ** 2)))
        ol_om_rmse = float(np.sqrt(np.mean((roll.omega[1:] - gt.omega[1:]) ** 2)))
        ol_th_mae = float(np.mean(np.abs(roll.theta[1:] - gt.theta[1:])))
        ol_om_mae = float(np.mean(np.abs(roll.omega[1:] - gt.omega[1:])))

        # Teacher-forced one-step evaluation.
        os_om_errs = []
        os_om_preds = [float(gt.omega[0])]
        for i in range(req.horizon_steps):
            s_t = np.array([gt.theta[i], gt.omega[i]], dtype=np.float64)
            nxt, _ = model.predict_next_state(s_t, float(actions[i]), req.dt, substeps=1)
            os_om_errs.append(float(nxt[1] - gt.omega[i + 1]))
            os_om_preds.append(float(nxt[1]))
        os_om_rmse = float(np.sqrt(np.mean(np.asarray(os_om_errs) ** 2)))

        metrics = {
            "open_loop_theta_rmse": ol_th_rmse,
            "open_loop_omega_rmse": ol_om_rmse,
            "open_loop_theta_mae": ol_th_mae,
            "open_loop_omega_mae": ol_om_mae,
            "one_step_omega_rmse": os_om_rmse,
            "mean_omega_std": float(np.mean(roll.omega_std[1:])),
            "feature_mode": model.feature_mode,
        }
        data = {
            "times": [round(float(v), 4) for v in gt.times],
            "torque": [float(v) for v in actions] + [float(actions[-1])],
            "gt_theta": [float(v) for v in gt.theta],
            "gt_omega": [float(v) for v in gt.omega],
            "pred_theta": [float(v) for v in roll.theta],
            "pred_omega": [float(v) for v in roll.omega],
            "pred_omega_std": [float(v) for v in roll.omega_std],
            "one_step_omega": os_om_preds,
        }
        saved = exp_store.save_experiment(
            name=req.name,
            description=req.description,
            model_id=mid,
            seed=req.seed,
            config=req.model_dump(),
            metrics=metrics,
            data=data,
        )
        return {**saved, "data": data}
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/experiments/{exp_id}")
def get_experiment(exp_id: str):
    exp = exp_store.get_experiment(exp_id)
    if exp is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found.")
    return exp


@app.delete("/api/experiments/{exp_id}")
def delete_experiment(exp_id: str):
    deleted = exp_store.delete_experiment(exp_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found.")
    return {"status": "deleted", "id": exp_id}


@app.get("/api/research/summary")
def get_research_summary():
    return artifacts_service.get_summary()


@app.get("/api/research/artifacts")
def get_research_artifacts():
    return artifacts_service.get_all_artifacts()


# ==============================================================================
# Milestone 4: Continuous Learning & Safe Model Evolution APIs
# ==============================================================================


@app.get("/api/continuous-learning/status")
def cl_status():
    col = cl_service.collection_status()
    approved = cl_service.version_manager.get_approved_version()
    versions = cl_service.version_manager.list_versions()
    jobs = cl_service.list_jobs()
    latest_candidate = next((v for v in reversed(versions) if not v["is_immutable_origin"]), None)
    return {
        "collection": col,
        "approved_version": approved,
        "latest_candidate": latest_candidate,
        "active_job": jobs[0] if jobs else None,
        "version_count": len(versions),
    }


@app.post("/api/continuous-learning/collection/control")
def cl_collection_control(req: CollectionControlRequest):
    try:
        return cl_service.set_collection_state(req.action)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/continuous-learning/collection/ingest-simulation/{session_id}")
def cl_ingest_simulation(session_id: str):
    try:
        traj = sim_service.export_session_trajectory(session_id)
        session = sim_service.get_session(session_id)
        result = cl_service.ingest_trajectory(
            trajectory=traj,
            model_version=session.model_id,
            source="live_simulation_snapshot",
            noise_std=0.0,
            metadata={"source_session_id": session_id, "step_index": session.step_index},
        )
        return {**result, "collection": cl_service.collection_status()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/continuous-learning/experiences")
def cl_list_experiences(limit: int = 200):
    return {
        "stats": cl_service.experience_store.get_stats(),
        "sessions": cl_service.experience_store.list_sessions(limit=limit),
    }


@app.get("/api/continuous-learning/experiences/{session_id}")
def cl_get_experience_samples(session_id: str, limit: int = 500):
    rows = cl_service.experience_store.get_session_transitions(session_id=session_id, limit=limit)
    if not rows:
        raise HTTPException(status_code=404, detail=f"No transitions found for session '{session_id}'.")
    return {"session_id": session_id, "transitions": rows}


@app.delete("/api/continuous-learning/experiences")
def cl_delete_experiences(req: DeleteExperiencesRequest):
    deleted = cl_service.experience_store.delete_sessions(req.session_ids)
    return {"deleted_sessions": deleted, "stats": cl_service.experience_store.get_stats()}


@app.get("/api/continuous-learning/experiences/export/csv", response_class=PlainTextResponse)
def cl_export_experiences_csv():
    csv_text = cl_service.experience_store.export_csv()
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="worldmodel_experiences.csv"'},
    )


@app.post("/api/continuous-learning/train")
def cl_start_training(req: StartCandidateTrainingRequest):
    try:
        cfg = CandidateTrainingConfig(
            training_mode=req.training_mode,
            max_epochs=req.max_epochs,
            patience=req.patience,
            batch_size=req.batch_size,
            learning_rate=req.learning_rate,
            weight_decay=req.weight_decay,
            replay_anchor_count=req.replay_anchor_count,
            val_fraction=req.val_fraction,
            seed=req.seed,
            prefer_cuda=req.prefer_cuda,
        )
        return cl_service.start_training(
            config=cfg,
            session_ids=req.session_ids,
            display_name=req.display_name,
            min_improvement_pct=req.min_improvement_pct,
            max_regression_pct=req.max_regression_pct,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/continuous-learning/jobs")
def cl_list_jobs():
    return {"jobs": cl_service.list_jobs()}


@app.get("/api/continuous-learning/jobs/{job_id}")
def cl_get_job(job_id: str):
    try:
        return cl_service.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/continuous-learning/jobs/{job_id}/cancel")
def cl_cancel_job(job_id: str):
    try:
        return cl_service.cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/continuous-learning/versions")
def cl_list_versions():
    return {
        "approved_version_id": cl_service.version_manager.get_approved_version()["version_id"],
        "versions": cl_service.version_manager.list_versions(),
    }


@app.get("/api/continuous-learning/versions/{version_id}")
def cl_get_version(version_id: str):
    ver = cl_service.version_manager.get_version(version_id)
    if ver is None:
        raise HTTPException(status_code=404, detail=f"Model version '{version_id}' not found.")
    return ver


@app.post("/api/continuous-learning/versions/promote")
def cl_promote_version(req: PromoteVersionRequest):
    try:
        ver = cl_service.promote(version_id=req.version_id, require_gate=req.require_gate, note=req.note)
        return {"status": "promoted", "version": ver}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/continuous-learning/versions/reject")
def cl_reject_version(req: RejectVersionRequest):
    try:
        ver = cl_service.reject(version_id=req.version_id, reason=req.reason)
        return {"status": "rejected", "version": ver}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/continuous-learning/versions/rollback")
def cl_rollback_version(req: RollbackVersionRequest):
    try:
        ver = cl_service.rollback(version_id=req.version_id)
        return {"status": "rolled_back", "version": ver}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
