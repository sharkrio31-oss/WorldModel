"""FastAPI router exposing Milestone 5 multi-environment simulation, recognition, and comparison."""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.environments import BasePhysicsEnvironment, EnvironmentRegistry
from backend.experiments.dataset_generator import _generate_action_sequence
from backend.identification.env_recognizer import EnvironmentRecognizer
from backend.models.generalized_world_model import GeneralizedWorldModel
from backend.utils.reproducibility import select_device

router = APIRouter(prefix="/api", tags=["Milestone 5 Multi-Environment"])

env_registry = EnvironmentRegistry()
env_recognizer = EnvironmentRecognizer(confidence_threshold=0.72, min_steps=8)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_M5_DIR = _PROJECT_ROOT / "artifacts" / "milestone5"
_M5_CKPT_DIR = _M5_DIR / "checkpoints"


class CreateMultiSimRequest(BaseModel):
    env_id: Literal["pendulum", "spring_mass", "cart_pole"] = "spring_mass"
    model_id: Optional[str] = None
    initial_state: Optional[list[float]] = None
    dt: float = Field(default=0.02, ge=0.005, le=0.05)
    preset: str = "nominal"
    seed: int = 42


class MultiSimControlRequest(BaseModel):
    action: Literal["reset", "step"]
    initial_state: Optional[list[float]] = None


class MultiSimActionRequest(BaseModel):
    value: float = Field(ge=-15.0, le=15.0)


class MultiSimForecastRequest(BaseModel):
    action_type: Literal["constant", "sine", "chirp", "square", "zero"] = "constant"
    action_amplitude: float = Field(default=0.0, ge=-15.0, le=15.0)
    horizon_steps: int = Field(default=100, ge=10, le=300)
    model_id: Optional[str] = None


class MultiCompareRequest(BaseModel):
    env_id: Literal["pendulum", "spring_mass", "cart_pole"] = "spring_mass"
    action_type: Literal["chirp", "square", "impulse_pulse", "sine", "multisine"] = "chirp"
    horizon_steps: int = Field(default=120, ge=20, le=250)
    preset: str = "nominal"
    seed: int = 42


class RecognizeRequest(BaseModel):
    states: list[list[float]]
    actions: list[list[float]]
    dt: float = Field(default=0.02, gt=0.0)


PRESET_PARAMS: dict[str, dict[str, dict[str, float]]] = {
    "pendulum": {
        "nominal": {"k": 9.81, "c": 0.25, "a": 1.50, "q": 0.60},
        "unseen": {"k": 8.40, "c": 0.40, "a": 1.35, "q": 0.85},
    },
    "spring_mass": {
        "nominal": {"m": 1.50, "c": 0.80, "k": 12.0},
        "underdamped": {"m": 1.20, "c": 0.35, "k": 14.0},
        "critically_damped": {"m": 1.00, "c": 4.00, "k": 4.00},
        "overdamped": {"m": 1.00, "c": 8.00, "k": 4.00},
        "unseen": {"m": 2.20, "c": 1.40, "k": 16.5},
    },
    "cart_pole": {
        "nominal": {"cart_mass": 1.0, "pole_mass": 0.25, "pole_half_length": 0.50, "gravity": 9.81, "cart_damping": 0.10, "pole_damping": 0.02},
        "unseen": {"cart_mass": 1.4, "pole_mass": 0.35, "pole_half_length": 0.65, "gravity": 9.81, "cart_damping": 0.15, "pole_damping": 0.03},
    },
}


class _M5ModelCache:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cache: dict[str, tuple[float, GeneralizedWorldModel]] = {}

    def list_available(self) -> list[dict[str, Any]]:
        if not _M5_CKPT_DIR.exists():
            return []
        entries: list[dict[str, Any]] = []
        for path in sorted(_M5_CKPT_DIR.glob("*.pt")):
            mid = path.stem
            try:
                m = self.load(mid)
                entries.append(
                    {
                        "model_id": mid,
                        "role": m.model_role,
                        "supported_envs": m.env_ids,
                        "ensemble_size": m.ensemble_size,
                        "params_per_member": m.params_per_member,
                        "checkpoint_path": str(path.relative_to(_PROJECT_ROOT)).replace("\\", "/"),
                    }
                )
            except Exception as exc:
                entries.append({"model_id": mid, "error": str(exc), "supported_envs": []})
        return entries

    def load(self, model_id: str) -> GeneralizedWorldModel:
        path = _M5_CKPT_DIR / f"{model_id}.pt"
        if not path.exists():
            raise FileNotFoundError(f"M5 checkpoint '{model_id}' not found.")
        mtime = path.stat().st_mtime
        with self._lock:
            cached = self._cache.get(model_id)
            if cached and cached[0] == mtime:
                return cached[1]
            model = GeneralizedWorldModel.load(path, device=select_device(True))
            self._cache[model_id] = (mtime, model)
            return model

    def default_model_for_env(self, env_id: str) -> tuple[Optional[str], Optional[GeneralizedWorldModel]]:
        for candidate in (f"specialist_{env_id}", "shared_multi_env"):
            if (_M5_CKPT_DIR / f"{candidate}.pt").exists():
                return candidate, self.load(candidate)
        return None, None


@dataclass
class _MultiSimSession:
    session_id: str
    env_id: str
    env: BasePhysicsEnvironment
    preset: str
    dt: float
    step: int = 0
    time: float = 0.0
    action_value: float = 0.0
    model_id: Optional[str] = None
    gt_state: np.ndarray = field(default_factory=lambda: np.zeros(2))
    ai_state: np.ndarray = field(default_factory=lambda: np.zeros(2))
    ai_std: np.ndarray = field(default_factory=lambda: np.zeros(2))
    history: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)


_m5_models = _M5ModelCache()
_sessions_lock = threading.RLock()
_sessions: dict[str, _MultiSimSession] = {}


def _serialize_session(s: _MultiSimSession, include_history: bool = True) -> dict[str, Any]:
    spec = s.env.spec
    err = s.ai_state - s.gt_state
    out: dict[str, Any] = {
        "session_id": s.session_id,
        "env_id": s.env_id,
        "preset": s.preset,
        "spec": spec.to_dict(),
        "model_id": s.model_id,
        "step": s.step,
        "time": round(s.time, 4),
        "dt": s.dt,
        "action": s.action_value,
        "actual": [float(v) for v in s.gt_state],
        "ai_open_loop": [float(v) for v in s.ai_state],
        "ai_std": [float(v) for v in s.ai_std],
        "error": [float(v) for v in err],
    }
    if include_history:
        out["history"] = s.history[-300:]
    return out


def _append_hist(s: _MultiSimSession, applied_u: float) -> None:
    pt: dict[str, Any] = {"step": s.step, "time": round(s.time, 4), "action": applied_u}
    for i, nm in enumerate(s.env.spec.state_names):
        pt[f"gt_{nm}"] = float(s.gt_state[i])
        pt[f"ai_{nm}"] = float(s.ai_state[i])
        pt[f"err_{nm}"] = float(s.ai_state[i] - s.gt_state[i])
        pt[f"std_{nm}"] = float(s.ai_std[i])
    s.history.append(pt)
    if len(s.history) > 400:
        s.history = s.history[-400:]


@router.get("/environments")
def list_environments():
    return {
        "environments": [
            {
                **s.to_dict(),
                "presets": list(PRESET_PARAMS.get(s.env_id, {}).keys()),
            }
            for s in env_registry.list_specs()
        ]
    }


@router.get("/environments/{env_id}")
def get_environment(env_id: str):
    try:
        spec = env_registry.get_spec(env_id)
        return {**spec.to_dict(), "presets": list(PRESET_PARAMS.get(env_id, {}).keys())}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/m5/models")
def list_m5_models():
    return {"models": _m5_models.list_available()}


@router.get("/m5/results")
def get_m5_results():
    metrics_path = _M5_DIR / "milestone5_metrics.json"
    report_path = _M5_DIR / "milestone5_report.md"
    if not metrics_path.exists():
        return {"available": False, "metrics": None, "report_md": None}
    return {
        "available": True,
        "metrics": json.loads(metrics_path.read_text(encoding="utf-8")),
        "report_md": report_path.read_text(encoding="utf-8") if report_path.exists() else None,
    }


@router.post("/multi-sim")
def create_multi_sim(req: CreateMultiSimRequest):
    presets = PRESET_PARAMS.get(req.env_id, {})
    hp = presets.get(req.preset, presets.get("nominal"))
    env = env_registry.create(req.env_id, dt=req.dt, substeps=4, seed=req.seed, _hidden_params=hp)
    init = np.asarray(req.initial_state if req.initial_state is not None else env.spec.default_initial_state, dtype=np.float64)
    if init.size != env.spec.state_dim:
        raise HTTPException(status_code=400, detail=f"Expected {env.spec.state_dim} initial state values for '{req.env_id}'.")

    obs0 = env.reset(initial_state=init, seed=req.seed)
    mid = req.model_id
    if mid:
        try:
            m = _m5_models.load(mid)
            if not m.supports_env(req.env_id):
                raise HTTPException(status_code=400, detail=f"Model '{mid}' does not support env '{req.env_id}'.")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    else:
        mid, _ = _m5_models.default_model_for_env(req.env_id)

    sid = f"msim_{uuid.uuid4().hex[:8]}"
    session = _MultiSimSession(
        session_id=sid,
        env_id=req.env_id,
        env=env,
        preset=req.preset,
        dt=req.dt,
        model_id=mid,
        gt_state=obs0.copy(),
        ai_state=obs0.copy(),
        ai_std=np.zeros(env.spec.state_dim, dtype=np.float64),
    )
    _append_hist(session, 0.0)
    with _sessions_lock:
        _sessions[sid] = session
    return _serialize_session(session)


@router.get("/multi-sim/{sid}")
def get_multi_sim(sid: str):
    with _sessions_lock:
        if sid not in _sessions:
            raise HTTPException(status_code=404, detail=f"Multi-sim session '{sid}' not found.")
        return _serialize_session(_sessions[sid])


@router.post("/multi-sim/{sid}/action")
def set_multi_sim_action(sid: str, req: MultiSimActionRequest):
    with _sessions_lock:
        s = _sessions.get(sid)
    if s is None:
        raise HTTPException(status_code=404, detail=f"Multi-sim session '{sid}' not found.")
    with s.lock:
        lo, hi = s.env.spec.action_bounds[0]
        s.action_value = float(np.clip(req.value, lo, hi))
        return _serialize_session(s, include_history=False)


@router.post("/multi-sim/{sid}/control")
def control_multi_sim(sid: str, req: MultiSimControlRequest):
    with _sessions_lock:
        s = _sessions.get(sid)
    if s is None:
        raise HTTPException(status_code=404, detail=f"Multi-sim session '{sid}' not found.")
    with s.lock:
        if req.action == "reset":
            init = np.asarray(req.initial_state if req.initial_state is not None else s.env.spec.default_initial_state, dtype=np.float64)
            obs0 = s.env.reset(initial_state=init)
            s.gt_state = obs0.copy()
            s.ai_state = obs0.copy()
            s.ai_std = np.zeros(s.env.spec.state_dim, dtype=np.float64)
            s.step = 0
            s.time = 0.0
            s.action_value = 0.0
            s.history.clear()
            _append_hist(s, 0.0)
            return _serialize_session(s, include_history=True)

        # Single physics + open-loop AI step.
        u = float(s.action_value)
        s.gt_state = s.env.step(np.array([u], dtype=np.float64))
        if s.model_id:
            try:
                m = _m5_models.load(s.model_id)
                nxt, std = m.predict_next_state(s.ai_state, np.array([u], dtype=np.float64), s.dt, env_id=s.env_id)
                if np.all(np.isfinite(nxt)):
                    s.ai_state = nxt
                    s.ai_std = std
            except Exception:
                pass
        s.step += 1
        s.time += s.dt
        _append_hist(s, u)
        return _serialize_session(s, include_history=False)


@router.post("/multi-sim/{sid}/predict")
def predict_multi_sim(sid: str, req: MultiSimForecastRequest):
    with _sessions_lock:
        s = _sessions.get(sid)
    if s is None:
        raise HTTPException(status_code=404, detail=f"Multi-sim session '{sid}' not found.")
    with s.lock:
        mid = req.model_id or s.model_id
        if not mid:
            raise HTTPException(status_code=400, detail="No trained M5 model available for this environment.")
        try:
            model = _m5_models.load(mid)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not model.supports_env(s.env_id):
            raise HTTPException(status_code=400, detail=f"Model '{mid}' does not support '{s.env_id}'.")

        lo, hi = s.env.spec.action_bounds[0]
        if req.action_type == "constant":
            u_1d = np.full(req.horizon_steps, float(np.clip(req.action_amplitude, lo, hi)), dtype=np.float64)
        elif req.action_type == "zero":
            u_1d = np.zeros(req.horizon_steps, dtype=np.float64)
        else:
            u_1d = np.clip(
                _generate_action_sequence(req.action_type, req.horizon_steps, s.dt, max(abs(req.action_amplitude), 0.1), np.random.default_rng(42), is_test=True),
                lo, hi,
            )
        u_2d = u_1d.reshape(-1, 1)

        # Independent GT rollout for comparison (never passed to AI!).
        hp = PRESET_PARAMS.get(s.env_id, {}).get(s.preset)
        gt_env = env_registry.create(s.env_id, dt=s.dt, substeps=4, _hidden_params=hp)
        gt_tr = gt_env.rollout(s.gt_state, u_2d, action_type=req.action_type)

        roll = model.rollout(s.gt_state, u_2d, dt=s.dt, env_id=s.env_id, substeps=1)
        # Re-sync shadow AI state to current measured state on explicit forecast.
        s.ai_state = s.gt_state.copy()
        s.ai_std = np.zeros_like(s.gt_state)

        rmse = float(np.sqrt(np.mean((roll.states[1:] - gt_tr.states[1:]) ** 2)))
        points = []
        for i in range(len(gt_tr.times)):
            pt: dict[str, Any] = {
                "time": round(float(s.time + gt_tr.times[i]), 3),
                "action": float(u_1d[i]) if i < len(u_1d) else float(u_1d[-1]),
            }
            for j, nm in enumerate(s.env.spec.state_names):
                pt[f"gt_{nm}"] = float(gt_tr.states[i, j])
                pt[f"pred_{nm}"] = float(roll.states[i, j])
                pt[f"std_{nm}"] = float(roll.states_std[i, j])
            points.append(pt)
        return {
            "env_id": s.env_id,
            "model_id": mid,
            "uses_future_ground_truth": False,
            "overall_rmse": rmse,
            "state_names": list(s.env.spec.state_names),
            "points": points,
        }


@router.post("/m5/compare")
def compare_m5_models(req: MultiCompareRequest):
    hp = PRESET_PARAMS.get(req.env_id, {}).get(req.preset, PRESET_PARAMS[req.env_id]["nominal"])
    env = env_registry.create(req.env_id, dt=req.dt if hasattr(req, "dt") else 0.02, substeps=4, seed=req.seed, _hidden_params=hp)
    spec = env.spec
    lo, hi = spec.action_bounds[0]
    amp = min(8.0, hi * 0.75) if req.env_id == "cart_pole" else hi * 0.75
    u_1d = np.clip(
        _generate_action_sequence(req.action_type, req.horizon_steps, 0.02, amp, np.random.default_rng(req.seed), is_test=True),
        lo, hi,
    )
    gt_tr = env.rollout(np.asarray(spec.default_initial_state, dtype=np.float64), u_1d.reshape(-1, 1), action_type=req.action_type)

    candidates = [f"specialist_{req.env_id}", "shared_multi_env", f"few_shot_{req.env_id}"]
    compared: list[dict[str, Any]] = []
    for mid in candidates:
        if not (_M5_CKPT_DIR / f"{mid}.pt").exists():
            continue
        m = _m5_models.load(mid)
        if not m.supports_env(req.env_id):
            continue
        roll = m.rollout(gt_tr.initial_state, gt_tr.actions, dt=0.02, env_id=req.env_id, substeps=1)
        overall_rmse = float(np.sqrt(np.mean((roll.states[1:] - gt_tr.states[1:]) ** 2)))
        per_state = {
            nm: float(np.sqrt(np.mean((roll.states[1:, j] - gt_tr.states[1:, j]) ** 2)))
            for j, nm in enumerate(spec.state_names)
        }
        compared.append(
            {
                "model_id": mid,
                "role": m.model_role,
                "overall_rmse": overall_rmse,
                "per_state_rmse": per_state,
                "mean_std": float(np.mean(roll.states_std[1:])),
                "states": roll.states.tolist(),
            }
        )

    return {
        "env_id": req.env_id,
        "preset": req.preset,
        "state_names": list(spec.state_names),
        "times": [round(float(v), 3) for v in gt_tr.times],
        "ground_truth": gt_tr.states.tolist(),
        "models": compared,
    }


@router.post("/m5/recognize")
def recognize_environment(req: RecognizeRequest):
    return env_recognizer.recognize(
        states=np.asarray(req.states, dtype=np.float64),
        actions=np.asarray(req.actions, dtype=np.float64),
        dt=req.dt,
    )


@router.post("/m5/recognize-session/{sid}")
def recognize_active_session(sid: str):
    with _sessions_lock:
        s = _sessions.get(sid)
    if s is None:
        raise HTTPException(status_code=404, detail=f"Multi-sim session '{sid}' not found.")
    with s.lock:
        if len(s.history) < 3:
            raise HTTPException(status_code=400, detail="Step the simulation a few times first to gather transitions.")
        names = s.env.spec.state_names
        states = np.asarray([[pt[f"gt_{nm}"] for nm in names] for pt in s.history], dtype=np.float64)
        actions = np.asarray([[pt["action"]] for pt in s.history[1:]], dtype=np.float64)
        # Recognizer NEVER receives s.env_id!
        return env_recognizer.recognize(states=states, actions=actions, dt=s.dt)
