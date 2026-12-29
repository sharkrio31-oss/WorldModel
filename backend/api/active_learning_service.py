"""Background Active Learning service wrapping the real Milestone 2 selectors."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np

from backend.active_learning.loop import ActiveLearningConfig, _evaluate_model_on_set, _fit_hybrid_model
from backend.active_learning.strategies import RandomExperimentSelector, UncertaintyGuidedSelector
from backend.experiments.milestone2_runner import _generate_custom_trajectories
from backend.models.residual_network import ResidualTrainingConfig
from backend.simulator.pendulum import DampedPendulumEnv
from backend.utils.reproducibility import select_device

from .schemas import ALJobStatus, StartActiveLearningRequest


@dataclass
class ALJobState:
    job_id: str
    strategy: str
    status: ALJobStatus
    created_at: str
    config: dict[str, Any]
    current_round: int = 0
    total_rounds: int = 0
    message: str = "Initializing..."
    error: Optional[str] = None
    rounds: list[dict[str, Any]] = field(default_factory=list)
    latest_selection: Optional[dict[str, Any]] = None
    selection_history: list[dict[str, Any]] = field(default_factory=list)
    pause_event: threading.Event = field(default_factory=threading.Event)
    stop_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.RLock = field(default_factory=threading.RLock)


class ActiveLearningService:
    """Runs real Random or Uncertainty-Guided active learning in background threads."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, ALJobState] = {}
        self._active_job_id: Optional[str] = None

    @property
    def active_job_summary(self) -> tuple[Optional[str], ALJobStatus]:
        with self._lock:
            if not self._active_job_id or self._active_job_id not in self._jobs:
                return None, "idle"
            j = self._jobs[self._active_job_id]
            return j.job_id, j.status

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._serialize(j, include_candidates=False) for j in reversed(list(self._jobs.values()))]

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Active learning job '{job_id}' not found.")
            return self._serialize(self._jobs[job_id], include_candidates=True)

    @staticmethod
    def _serialize(job: ALJobState, include_candidates: bool = True) -> dict[str, Any]:
        with job.lock:
            return {
                "job_id": job.job_id,
                "strategy": job.strategy,
                "status": job.status,
                "created_at": job.created_at,
                "config": job.config,
                "current_round": job.current_round,
                "total_rounds": job.total_rounds,
                "message": job.message,
                "error": job.error,
                "rounds": list(job.rounds),
                "latest_selection": job.latest_selection if include_candidates else None,
                "selection_history": list(job.selection_history),
            }

    def control_job(self, job_id: str, action: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Active learning job '{job_id}' not found.")
            job = self._jobs[job_id]
        with job.lock:
            if action == "pause" and job.status == "running":
                job.pause_event.clear()
                job.status = "paused"
                job.message = "Paused between rounds."
            elif action == "resume" and job.status == "paused":
                job.pause_event.set()
                job.status = "running"
                job.message = "Resuming active learning..."
            elif action == "stop" and job.status in ("running", "paused"):
                job.stop_event.set()
                job.pause_event.set()
                job.status = "stopping"
                job.message = "Stopping safely after current step..."
        return self.get_job(job_id)

    def start_job(self, req: StartActiveLearningRequest) -> dict[str, Any]:
        # Refuse overlapping active jobs to protect GTX 1660 memory & responsiveness.
        with self._lock:
            if self._active_job_id and self._active_job_id in self._jobs:
                cur = self._jobs[self._active_job_id]
                if cur.status in ("running", "paused", "stopping"):
                    raise RuntimeError(f"Active learning job '{cur.job_id}' is already running. Stop it first.")

            job_id = f"al_{uuid.uuid4().hex[:8]}"
            job = ALJobState(
                job_id=job_id,
                strategy=req.strategy,
                status="running",
                created_at=datetime.now(timezone.utc).isoformat(),
                config=req.model_dump(),
                total_rounds=req.num_rounds,
            )
            job.pause_event.set()
            self._jobs[job_id] = job
            self._active_job_id = job_id

        thread = threading.Thread(target=self._run_worker, args=(job, req), daemon=True)
        thread.start()
        return self.get_job(job_id)

    def _run_worker(self, job: ALJobState, req: StartActiveLearningRequest) -> None:
        try:
            device = select_device(True)
            dt = 0.02
            env = DampedPendulumEnv(dt=dt, substeps=4, seed=req.seed)
            al_cfg = ActiveLearningConfig(
                dt=dt,
                episode_duration_sec=req.episode_duration_sec,
                num_initial_trajectories=req.num_initial_trajectories,
                num_rounds=req.num_rounds,
                max_torque=req.max_torque,
                num_candidates=req.num_candidates,
                candidate_horizon_steps=min(100, int(round(req.episode_duration_sec / dt))),
                rms_penalty_weight=req.rms_penalty_weight,
                peak_penalty_weight=req.peak_penalty_weight,
                jerk_penalty_weight=req.jerk_penalty_weight,
                feature_mode="periodic",
            )

            init_train, _ = _generate_custom_trajectories(
                env=env,
                count=req.num_initial_trajectories,
                duration_sec=req.episode_duration_sec,
                dt=dt,
                theta_range=(-1.2, 1.2),
                omega_range=(-1.2, 1.2),
                action_types=("zero", "sine", "step", "sine"),
                max_torque=min(1.8, req.max_torque),
                seed=req.seed + 1000,
                prefix=f"ui_init_{job.job_id}",
            )
            val_trajs, _ = _generate_custom_trajectories(
                env=env,
                count=4,
                duration_sec=req.episode_duration_sec,
                dt=dt,
                theta_range=(-np.pi, np.pi),
                omega_range=(-2.5, 2.5),
                action_types=("zero", "sine", "multisine", "step"),
                max_torque=req.max_torque,
                seed=req.seed + 2000,
                prefix=f"ui_val_{job.job_id}",
            )
            # Isolated evaluation set — NEVER passed to selector or training.
            eval_trajs, _ = _generate_custom_trajectories(
                env=env,
                count=8,
                duration_sec=req.episode_duration_sec,
                dt=dt,
                theta_range=(-np.pi, np.pi),
                omega_range=(-3.0, 3.0),
                action_types=("chirp", "square", "impulse_pulse", "multisine"),
                max_torque=req.max_torque,
                seed=req.seed + 3000,
                prefix=f"ui_eval_{job.job_id}",
                is_test=True,
            )

            selector = (
                RandomExperimentSelector(
                    num_steps=al_cfg.steps_per_episode,
                    dt=dt,
                    max_torque=req.max_torque,
                )
                if req.strategy == "random"
                else UncertaintyGuidedSelector(
                    num_steps=al_cfg.steps_per_episode,
                    dt=dt,
                    max_torque=req.max_torque,
                    num_candidates=req.num_candidates,
                    horizon_steps=al_cfg.candidate_horizon_steps,
                    rms_penalty_weight=req.rms_penalty_weight,
                    peak_penalty_weight=req.peak_penalty_weight,
                    jerk_penalty_weight=req.jerk_penalty_weight,
                )
            )
            selector_rng = np.random.default_rng(req.seed + 5000)
            train_pool = list(init_train)

            for r_idx in range(req.num_rounds + 1):
                # Honor pause/stop safely between rounds.
                while not job.pause_event.is_set():
                    if job.stop_event.is_set():
                        break
                    time.sleep(0.15)
                if job.stop_event.is_set():
                    with job.lock:
                        job.status = "completed"
                        job.message = f"Stopped safely after round {r_idx - 1}."
                    return

                with job.lock:
                    job.current_round = r_idx
                    job.message = f"Training 5-member ensemble (round {r_idx}/{req.num_rounds}, {len(train_pool)} trajectories)..."

                train_cfg = ResidualTrainingConfig(
                    hidden_dims=(64, 64),
                    activation="tanh",
                    learning_rate=2.5e-3,
                    weight_decay=1e-5,
                    batch_size=256,
                    max_epochs=req.max_epochs,
                    patience=req.patience,
                    ensemble_size=5,
                    feature_mode="periodic",
                    seed=req.seed + r_idx * 37,
                    prefer_cuda=True,
                )
                model, train_time = _fit_hybrid_model(train_pool, val_trajs, al_cfg, train_cfg, device)
                eval_m = _evaluate_model_on_set(model, eval_trajs)
                bp = model.baseline_params

                rec = {
                    "round_idx": r_idx,
                    "num_train_trajs": len(train_pool),
                    "num_train_steps": sum(t.num_steps for t in train_pool),
                    "training_time_sec": round(train_time, 2),
                    "rollout_theta_rmse": eval_m["rollout_theta_rmse"],
                    "rollout_omega_rmse": eval_m["rollout_omega_rmse"],
                    "one_step_omega_rmse": eval_m["one_step_omega_rmse"],
                    "acc_rmse": eval_m["acc_rmse"],
                    "mean_ensemble_omega_std": eval_m["mean_ensemble_omega_std"],
                    "baseline_k": bp.k,
                    "baseline_c": bp.c,
                    "baseline_a": bp.a,
                }
                with job.lock:
                    job.rounds.append(rec)

                if r_idx == req.num_rounds or job.stop_event.is_set():
                    break

                with job.lock:
                    job.message = f"Evaluating candidate experiments ({req.strategy}) for round {r_idx + 1}..."

                sel = selector.select(hybrid_model=model, rng=selector_rng)
                selected_cand = sel.selected
                # Execute selected torque sequence in the actual simulator.
                actual_traj = env.rollout(
                    initial_state=selected_cand.initial_state,
                    actions=selected_cand.actions,
                    trajectory_id=f"{job.job_id}_r{r_idx + 1}_{selected_cand.action_type}",
                    action_type=selected_cand.action_type,
                )
                train_pool.append(actual_traj)

                cand_summary = [
                    {
                        "index": i,
                        "action_type": c.action_type,
                        "predicted_uncertainty": c.predicted_uncertainty if np.isfinite(c.predicted_uncertainty) else 0.0,
                        "action_penalty": c.action_penalty,
                        "score": c.score if np.isfinite(c.score) else None,
                        "torque_rms": c.torque_rms,
                        "torque_peak": c.torque_peak,
                        "is_selected": i == sel.selected_index,
                    }
                    for i, c in enumerate(sel.candidates)
                ]
                stride = max(1, len(selected_cand.actions) // 100)
                sel_payload = {
                    "round_idx": r_idx + 1,
                    "strategy": sel.strategy_name,
                    "action_type": selected_cand.action_type,
                    "initial_theta": float(selected_cand.initial_state[0]),
                    "initial_omega": float(selected_cand.initial_state[1]),
                    "predicted_uncertainty": selected_cand.predicted_uncertainty if np.isfinite(selected_cand.predicted_uncertainty) else 0.0,
                    "action_penalty": selected_cand.action_penalty,
                    "score": selected_cand.score if np.isfinite(selected_cand.score) else 0.0,
                    "torque_rms": selected_cand.torque_rms,
                    "torque_peak": selected_cand.torque_peak,
                    "torque_sequence": [
                        {"time": round(float(i * dt), 3), "torque": float(selected_cand.actions[i])}
                        for i in range(0, len(selected_cand.actions), stride)
                    ],
                    "actual_omega_sequence": [
                        {"time": round(float(actual_traj.times[i]), 3), "omega": float(actual_traj.omega[i])}
                        for i in range(0, len(actual_traj.times), stride)
                    ],
                    "candidates": cand_summary,
                }
                with job.lock:
                    job.latest_selection = sel_payload
                    job.selection_history.append(
                        {
                            "round_idx": r_idx + 1,
                            "action_type": selected_cand.action_type,
                            "predicted_uncertainty": sel_payload["predicted_uncertainty"],
                            "action_penalty": selected_cand.action_penalty,
                            "score": sel_payload["score"],
                            "torque_rms": selected_cand.torque_rms,
                        }
                    )

            with job.lock:
                job.status = "completed"
                final_rmse = job.rounds[-1]["rollout_omega_rmse"] if job.rounds else float("nan")
                job.message = f"Completed {len(job.rounds) - 1} rounds — final ω RMSE: {final_rmse:.4f} rad/s"
        except Exception as exc:
            with job.lock:
                job.status = "error"
                job.error = str(exc)
                job.message = f"Error: {exc}"
