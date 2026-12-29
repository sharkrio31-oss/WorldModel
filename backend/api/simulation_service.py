"""Live simulation session manager driving ground truth and AI predictions strictly in Python."""

from __future__ import annotations

import collections
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from backend.api.model_registry import ModelRegistry
from backend.experiments.dataset_generator import _generate_action_sequence
from backend.simulator.pendulum import DampedPendulumEnv, Trajectory

from .schemas import ActionProfileType, ControlAction, SimulationStatus


def build_action_profile(
    action_type: ActionProfileType,
    num_steps: int,
    dt: float,
    amplitude: float,
    seed: int = 42,
) -> np.ndarray:
    """Generate a deterministic bounded torque sequence for rollouts & comparisons."""
    if action_type == "constant":
        return np.full(num_steps, float(amplitude), dtype=np.float64)
    if action_type == "zero":
        return np.zeros(num_steps, dtype=np.float64)
    rng = np.random.default_rng(seed)
    seq = _generate_action_sequence(
        action_type=action_type,
        num_steps=num_steps,
        dt=dt,
        max_torque=max(abs(amplitude), 0.1),
        rng=rng,
        is_test=True,
    )
    if amplitude == 0.0:
        return np.zeros(num_steps, dtype=np.float64)
    return np.clip(seq, -6.0, 6.0)


@dataclass
class SimulationSession:
    session_id: str
    env: DampedPendulumEnv
    model_id: str
    seed: int
    dt: float
    speed: float
    prediction_horizon_steps: int
    initial_theta: float
    initial_omega: float
    torque: float = 0.0
    torque_remaining_sec: Optional[float] = None
    status: SimulationStatus = "idle"
    step_index: int = 0
    time_sec: float = 0.0
    # Ground-truth current state (source of truth).
    gt_theta: float = 0.0
    gt_omega: float = 0.0
    # Open-loop AI state (strictly propagated from its own previous predictions!).
    ai_ol_theta: float = 0.0
    ai_ol_omega: float = 0.0
    ai_ol_theta_std: float = 0.0
    ai_ol_omega_std: float = 0.0
    # Teacher-forced one-step prediction of the CURRENT state from previous GT state.
    ai_os_theta: float = 0.0
    ai_os_omega: float = 0.0
    ai_os_omega_std: float = 0.0
    # Cumulative ring buffer (bounded to avoid memory leaks).
    history: collections.deque[dict[str, float]] = field(
        default_factory=lambda: collections.deque(maxlen=600)
    )
    latest_forecast: Optional[dict[str, Any]] = None
    lock: threading.RLock = field(default_factory=threading.RLock)


class SimulationService:
    """Thread-safe manager for live simulation sessions backed by ``DampedPendulumEnv``."""

    def __init__(self, model_registry: ModelRegistry) -> None:
        self.model_registry = model_registry
        self._lock = threading.RLock()
        self._sessions: dict[str, SimulationSession] = {}
        self._active_session_id: Optional[str] = None
        self._transition_hook: Optional[Callable[..., Any]] = None

    def set_transition_hook(self, hook: Optional[Callable[..., Any]]) -> None:
        """Attach optional callback invoked on each real simulator step."""
        self._transition_hook = hook

    def export_session_trajectory(self, session_id: str) -> Trajectory:
        """Build a contiguous ``Trajectory`` from recorded live session history."""
        session = self.get_session(session_id)
        with session.lock:
            hist = list(session.history)
            if len(hist) < 2:
                raise ValueError("Current simulation session needs at least 2 states (1 step) to collect.")
            times = np.asarray([p["time"] for p in hist], dtype=np.float64)
            theta = np.asarray([p["gt_theta"] for p in hist], dtype=np.float64)
            omega = np.asarray([p["gt_omega"] for p in hist], dtype=np.float64)
            actions = np.asarray([p["torque"] for p in hist[1:]], dtype=np.float64)
            return Trajectory(
                trajectory_id=f"live_{session.session_id}_s{session.step_index}",
                action_type="interactive",
                times=times,
                theta=theta,
                omega=omega,
                actions=actions,
                dt=session.dt,
            )

    def create_session(
        self,
        initial_theta: float = 1.35,
        initial_omega: float = 0.4,
        torque: float = 0.0,
        torque_duration_sec: Optional[float] = None,
        dt: float = 0.02,
        speed: float = 1.0,
        prediction_horizon_steps: int = 100,
        model_id: Optional[str] = None,
        seed: int = 42,
    ) -> SimulationSession:
        resolved_model_id, _ = self.model_registry.get_model(model_id)
        env = DampedPendulumEnv(dt=dt, substeps=4, seed=seed)
        obs = env.reset(initial_state=(initial_theta, initial_omega), seed=seed)

        session_id = f"sim_{uuid.uuid4().hex[:8]}"
        session = SimulationSession(
            session_id=session_id,
            env=env,
            model_id=resolved_model_id,
            seed=seed,
            dt=dt,
            speed=speed,
            prediction_horizon_steps=prediction_horizon_steps,
            initial_theta=initial_theta,
            initial_omega=initial_omega,
            torque=torque,
            torque_remaining_sec=torque_duration_sec,
            status="idle",
            step_index=0,
            time_sec=obs.time,
            gt_theta=obs.theta,
            gt_omega=obs.omega,
            ai_ol_theta=obs.theta,
            ai_ol_omega=obs.omega,
            ai_os_theta=obs.theta,
            ai_os_omega=obs.omega,
        )
        session.history.append(self._make_history_point(session, applied_torque=0.0))

        with self._lock:
            self._sessions[session_id] = session
            self._active_session_id = session_id
        return session

    def get_session(self, session_id: str) -> SimulationSession:
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Simulation session '{session_id}' not found.")
            return self._sessions[session_id]

    @property
    def active_session_summary(self) -> tuple[Optional[str], SimulationStatus]:
        with self._lock:
            if not self._active_session_id or self._active_session_id not in self._sessions:
                return None, "idle"
            s = self._sessions[self._active_session_id]
            return s.session_id, s.status

    @staticmethod
    def _make_history_point(s: SimulationSession, applied_torque: float) -> dict[str, float]:
        return {
            "step": s.step_index,
            "time": round(s.time_sec, 4),
            "gt_theta": s.gt_theta,
            "gt_omega": s.gt_omega,
            "ai_ol_theta": s.ai_ol_theta,
            "ai_ol_omega": s.ai_ol_omega,
            "ai_ol_theta_std": s.ai_ol_theta_std,
            "ai_ol_omega_std": s.ai_ol_omega_std,
            "ai_os_theta": s.ai_os_theta,
            "ai_os_omega": s.ai_os_omega,
            "ai_os_omega_std": s.ai_os_omega_std,
            "ol_theta_error": s.ai_ol_theta - s.gt_theta,
            "ol_omega_error": s.ai_ol_omega - s.gt_omega,
            "os_theta_error": s.ai_os_theta - s.gt_theta,
            "os_omega_error": s.ai_os_omega - s.gt_omega,
            "torque": applied_torque,
        }

    def step_once(self, session_id: str) -> dict[str, Any]:
        """Advance ground truth, open-loop AI, and teacher-forced 1-step AI by one ``dt``."""
        session = self.get_session(session_id)
        with session.lock:
            # Always use the latest active model if user switched checkpoints in registry.
            active_id = self.model_registry.active_model_id
            if active_id is not None and active_id != session.model_id:
                session.model_id = active_id
            _, model = self.model_registry.get_model(session.model_id)

            # Determine active torque and decrement duration if set.
            if session.torque_remaining_sec is not None:
                if session.torque_remaining_sec <= 0.0:
                    applied_u = 0.0
                    session.torque = 0.0
                    session.torque_remaining_sec = None
                else:
                    applied_u = float(session.torque)
                    session.torque_remaining_sec = max(0.0, session.torque_remaining_sec - session.dt)
                    if session.torque_remaining_sec == 0.0:
                        session.torque = 0.0
                        session.torque_remaining_sec = None
            else:
                applied_u = float(session.torque)

            prev_gt_state = np.array([session.gt_theta, session.gt_omega], dtype=np.float64)
            prev_ol_state = np.array([session.ai_ol_theta, session.ai_ol_omega], dtype=np.float64)

            # 1. Actual ground-truth simulator step.
            obs = session.env.step(applied_u)

            # 2. Teacher-forced ONE-STEP prediction from previous ground-truth state.
            os_next, os_std = model.predict_next_state(prev_gt_state, applied_u, session.dt, substeps=1)

            # 3. OPEN-LOOP AI prediction from its OWN previous predicted state (no GT leakage!).
            ol_next, ol_std = model.predict_next_state(prev_ol_state, applied_u, session.dt, substeps=1)

            # Guard against extreme runaway in open-loop display only by flagging non-finite values.
            if np.all(np.isfinite(ol_next)):
                session.ai_ol_theta = float(ol_next[0])
                session.ai_ol_omega = float(ol_next[1])
                session.ai_ol_theta_std = float(ol_std[0])
                session.ai_ol_omega_std = float(ol_std[1])

            session.ai_os_theta = float(os_next[0])
            session.ai_os_omega = float(os_next[1])
            session.ai_os_omega_std = float(os_std[1])

            session.gt_theta = obs.theta
            session.gt_omega = obs.omega
            session.time_sec = obs.time
            session.step_index += 1

            point = self._make_history_point(session, applied_torque=applied_u)
            session.history.append(point)
            hook = self._transition_hook
            if hook is not None:
                try:
                    hook(
                        sim_session_id=session.session_id,
                        step_index=session.step_index - 1,
                        theta_t=float(prev_gt_state[0]),
                        omega_t=float(prev_gt_state[1]),
                        torque_t=applied_u,
                        theta_next=obs.theta,
                        omega_next=obs.omega,
                        dt=session.dt,
                        model_version=session.model_id,
                        noise_std=0.0,
                    )
                except Exception:
                    pass
            return self.get_snapshot(session_id, include_history=False)

    def control(
        self,
        session_id: str,
        action: ControlAction,
        initial_theta: Optional[float] = None,
        initial_omega: Optional[float] = None,
        dt: Optional[float] = None,
        speed: Optional[float] = None,
        prediction_horizon_steps: Optional[int] = None,
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        with session.lock:
            if dt is not None:
                new_dt = float(dt)
                if abs(new_dt - session.dt) > 1e-12:
                    session.dt = new_dt
                    session.env = DampedPendulumEnv(dt=session.dt, substeps=4, seed=session.seed)
                    # Preserve current physical state when changing dt mid-session.
                    session.env.reset(
                        initial_state=(session.gt_theta, session.gt_omega),
                        seed=session.seed,
                    )
            if speed is not None:
                session.speed = float(speed)
            if prediction_horizon_steps is not None:
                session.prediction_horizon_steps = int(prediction_horizon_steps)

            if action == "start":
                if initial_theta is not None:
                    session.initial_theta = float(initial_theta)
                if initial_omega is not None:
                    session.initial_omega = float(initial_omega)
                session.status = "running"
            elif action == "resume":
                session.status = "running"
            elif action == "pause":
                session.status = "paused"
            elif action == "reset":
                if initial_theta is not None:
                    session.initial_theta = float(initial_theta)
                if initial_omega is not None:
                    session.initial_omega = float(initial_omega)
                obs = session.env.reset(
                    initial_state=(session.initial_theta, session.initial_omega),
                    seed=session.seed,
                )
                session.step_index = 0
                session.time_sec = obs.time
                session.gt_theta = obs.theta
                session.gt_omega = obs.omega
                session.ai_ol_theta = obs.theta
                session.ai_ol_omega = obs.omega
                session.ai_ol_theta_std = 0.0
                session.ai_ol_omega_std = 0.0
                session.ai_os_theta = obs.theta
                session.ai_os_omega = obs.omega
                session.ai_os_omega_std = 0.0
                session.torque = 0.0
                session.torque_remaining_sec = None
                session.status = "paused"
                session.latest_forecast = None
                session.history.clear()
                session.history.append(self._make_history_point(session, applied_torque=session.torque))
            elif action == "step":
                session.status = "paused"
                return self.step_once(session_id)

            return self.get_snapshot(session_id, include_history=(action == "reset"))

    def set_torque(
        self,
        session_id: str,
        torque: float,
        duration_sec: Optional[float] = None,
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        with session.lock:
            session.torque = float(np.clip(torque, -6.0, 6.0))
            session.torque_remaining_sec = float(duration_sec) if (duration_sec is not None and duration_sec > 0.0) else None
            return self.get_snapshot(session_id, include_history=False)

    def clear_history(self, session_id: str) -> dict[str, Any]:
        session = self.get_session(session_id)
        with session.lock:
            session.history.clear()
            session.history.append(self._make_history_point(session, applied_torque=session.torque))
            return self.get_snapshot(session_id, include_history=True)

    def generate_forecast(
        self,
        session_id: str,
        mode: str = "both",
        horizon_steps: Optional[int] = None,
        future_torque: Optional[float] = None,
        action_type: ActionProfileType = "constant",
        model_id: Optional[str] = None,
        use_member_index: Optional[int] = None,
    ) -> dict[str, Any]:
        """Generate a strict open-loop forecast and/or teacher-forced one-step check.

        The forecast starts from the CURRENT measured state ``(gt_theta, gt_omega)``
        and rolls the AI model forward strictly on its own predicted states. The
        matching ground-truth rollout is computed separately on an independent copy
        of the simulator strictly for post-hoc error comparison.
        """
        session = self.get_session(session_id)
        with session.lock:
            mid, model = self.model_registry.get_model(model_id or session.model_id)
            h = int(horizon_steps or session.prediction_horizon_steps)
            u_amp = float(session.torque if future_torque is None else future_torque)
            actions = build_action_profile(
                action_type=action_type,
                num_steps=h,
                dt=session.dt,
                amplitude=u_amp,
                seed=session.seed + session.step_index,
            )
            start_state = np.array([session.gt_theta, session.gt_omega], dtype=np.float64)

            # Re-sync the live shadow open-loop AI pendulum to the current measured state on user forecast.
            session.ai_ol_theta = float(start_state[0])
            session.ai_ol_omega = float(start_state[1])
            session.ai_ol_theta_std = 0.0
            session.ai_ol_omega_std = 0.0

            # Independent ground-truth comparison rollout (never passed to the AI model!).
            gt_env = DampedPendulumEnv(dt=session.dt, substeps=4, seed=session.seed)
            gt_traj = gt_env.rollout(start_state, actions, trajectory_id="forecast_gt", action_type=action_type)

            # Open-loop multi-step AI forecast (uses ONLY start_state and actions).
            open_loop_data = None
            if mode in ("open_loop", "both"):
                roll = model.rollout(start_state, actions, dt=session.dt, substeps=1)
                if use_member_index is not None:
                    if use_member_index >= roll.member_theta.shape[0]:
                        raise ValueError(f"member_index={use_member_index} out of range.")
                    pred_th = roll.member_theta[use_member_index]
                    pred_om = roll.member_omega[use_member_index]
                    pred_th_std = np.zeros_like(pred_th)
                    pred_om_std = np.zeros_like(pred_om)
                else:
                    pred_th = roll.theta
                    pred_om = roll.omega
                    pred_th_std = roll.theta_std
                    pred_om_std = roll.omega_std

                th_rmse = float(np.sqrt(np.mean((pred_th[1:] - gt_traj.theta[1:]) ** 2)))
                om_rmse = float(np.sqrt(np.mean((pred_om[1:] - gt_traj.omega[1:]) ** 2)))
                open_loop_data = {
                    "label": "open_loop_forecast",
                    "uses_future_ground_truth": False,
                    "theta_rmse": th_rmse,
                    "omega_rmse": om_rmse,
                    "points": [
                        {
                            "step": i,
                            "time": round(float(session.time_sec + gt_traj.times[i]), 4),
                            "gt_theta": float(gt_traj.theta[i]),
                            "gt_omega": float(gt_traj.omega[i]),
                            "pred_theta": float(pred_th[i]),
                            "pred_omega": float(pred_om[i]),
                            "pred_theta_std": float(pred_th_std[i]),
                            "pred_omega_std": float(pred_om_std[i]),
                            "theta_error": float(pred_th[i] - gt_traj.theta[i]),
                            "omega_error": float(pred_om[i] - gt_traj.omega[i]),
                            "torque": float(actions[i]) if i < len(actions) else float(actions[-1]),
                        }
                        for i in range(len(gt_traj.times))
                    ],
                }

            # Teacher-forced one-step predictions (each step conditioned on GT state at t).
            one_step_data = None
            if mode in ("one_step", "both"):
                os_pts: list[dict[str, float]] = []
                sq_th = 0.0
                sq_om = 0.0
                for i in range(h):
                    s_t = np.array([gt_traj.theta[i], gt_traj.omega[i]], dtype=np.float64)
                    nxt, std = model.predict_next_state(s_t, float(actions[i]), session.dt, substeps=1)
                    err_th = float(nxt[0] - gt_traj.theta[i + 1])
                    err_om = float(nxt[1] - gt_traj.omega[i + 1])
                    sq_th += err_th ** 2
                    sq_om += err_om ** 2
                    os_pts.append(
                        {
                            "step": i + 1,
                            "time": round(float(session.time_sec + gt_traj.times[i + 1]), 4),
                            "gt_theta": float(gt_traj.theta[i + 1]),
                            "gt_omega": float(gt_traj.omega[i + 1]),
                            "pred_theta": float(nxt[0]),
                            "pred_omega": float(nxt[1]),
                            "pred_omega_std": float(std[1]),
                            "theta_error": err_th,
                            "omega_error": err_om,
                            "torque": float(actions[i]),
                        }
                    )
                one_step_data = {
                    "label": "teacher_forced_one_step",
                    "uses_future_ground_truth": True,
                    "theta_rmse": float(np.sqrt(sq_th / max(h, 1))),
                    "omega_rmse": float(np.sqrt(sq_om / max(h, 1))),
                    "points": os_pts,
                }

            forecast = {
                "model_id": mid,
                "feature_mode": model.feature_mode,
                "member_index": use_member_index,
                "action_type": action_type,
                "horizon_steps": h,
                "dt": session.dt,
                "start_state": {"theta": float(start_state[0]), "omega": float(start_state[1])},
                "open_loop": open_loop_data,
                "one_step": one_step_data,
            }
            session.latest_forecast = forecast
            return forecast

    def get_snapshot(self, session_id: str, include_history: bool = True) -> dict[str, Any]:
        session = self.get_session(session_id)
        with session.lock:
            payload: dict[str, Any] = {
                "session_id": session.session_id,
                "status": session.status,
                "model_id": session.model_id,
                "seed": session.seed,
                "dt": session.dt,
                "speed": session.speed,
                "prediction_horizon_steps": session.prediction_horizon_steps,
                "step": session.step_index,
                "time": round(session.time_sec, 4),
                "torque": session.torque,
                "torque_remaining_sec": session.torque_remaining_sec,
                "initial_theta": session.initial_theta,
                "initial_omega": session.initial_omega,
                "actual": {
                    "theta": session.gt_theta,
                    "omega": session.gt_omega,
                },
                "ai_open_loop": {
                    "theta": session.ai_ol_theta,
                    "omega": session.ai_ol_omega,
                    "theta_std": session.ai_ol_theta_std,
                    "omega_std": session.ai_ol_omega_std,
                },
                "ai_one_step": {
                    "theta": session.ai_os_theta,
                    "omega": session.ai_os_omega,
                    "omega_std": session.ai_os_omega_std,
                },
                "error": {
                    "open_loop_theta": session.ai_ol_theta - session.gt_theta,
                    "open_loop_omega": session.ai_ol_omega - session.gt_omega,
                    "one_step_theta": session.ai_os_theta - session.gt_theta,
                    "one_step_omega": session.ai_os_omega - session.gt_omega,
                },
                "latest_forecast": session.latest_forecast,
            }
            if include_history:
                payload["history"] = list(session.history)
            return payload

    def compare_models(
        self,
        model_ids: list[str],
        initial_theta: float,
        initial_omega: float,
        action_type: ActionProfileType,
        torque_amplitude: float,
        dt: float,
        horizon_steps: int,
        seed: int,
        include_members_for: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run identical trajectory through multiple real checkpoints against ground truth."""
        actions = build_action_profile(
            action_type=action_type,
            num_steps=horizon_steps,
            dt=dt,
            amplitude=torque_amplitude,
            seed=seed,
        )
        gt_env = DampedPendulumEnv(dt=dt, substeps=4, seed=seed)
        gt_traj = gt_env.rollout((initial_theta, initial_omega), actions, trajectory_id="compare_gt", action_type=action_type)

        model_results: list[dict[str, Any]] = []
        for mid in model_ids:
            _, model = self.model_registry.get_model(mid)
            roll = model.rollout(gt_traj.initial_state, actions, dt=dt, substeps=1)
            th_rmse = float(np.sqrt(np.mean((roll.theta[1:] - gt_traj.theta[1:]) ** 2)))
            om_rmse = float(np.sqrt(np.mean((roll.omega[1:] - gt_traj.omega[1:]) ** 2)))
            th_mae = float(np.mean(np.abs(roll.theta[1:] - gt_traj.theta[1:])))
            om_mae = float(np.mean(np.abs(roll.omega[1:] - gt_traj.omega[1:])))

            members_data = None
            if include_members_for == mid:
                members_data = [
                    {
                        "member_index": m_idx,
                        "omega": [float(v) for v in roll.member_omega[m_idx]],
                        "theta": [float(v) for v in roll.member_theta[m_idx]],
                        "omega_rmse": float(np.sqrt(np.mean((roll.member_omega[m_idx, 1:] - gt_traj.omega[1:]) ** 2))),
                    }
                    for m_idx in range(roll.member_omega.shape[0])
                ]

            model_results.append(
                {
                    "model_id": mid,
                    "feature_mode": model.feature_mode,
                    "ensemble_size": model.residual_ensemble.size,
                    "device": str(model.residual_ensemble.device),
                    "theta_rmse": th_rmse,
                    "omega_rmse": om_rmse,
                    "theta_mae": th_mae,
                    "omega_mae": om_mae,
                    "mean_omega_std": float(np.mean(roll.omega_std[1:])),
                    "theta": [float(v) for v in roll.theta],
                    "omega": [float(v) for v in roll.omega],
                    "omega_std": [float(v) for v in roll.omega_std],
                    "members": members_data,
                }
            )

        return {
            "config": {
                "initial_theta": initial_theta,
                "initial_omega": initial_omega,
                "action_type": action_type,
                "torque_amplitude": torque_amplitude,
                "dt": dt,
                "horizon_steps": horizon_steps,
                "seed": seed,
            },
            "times": [round(float(v), 4) for v in gt_traj.times],
            "torque": [float(v) for v in actions] + [float(actions[-1])],
            "ground_truth": {
                "theta": [float(v) for v in gt_traj.theta],
                "omega": [float(v) for v in gt_traj.omega],
            },
            "models": model_results,
        }
