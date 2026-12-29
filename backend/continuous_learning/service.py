"""Orchestrator service for continuous learning, collection, shadow eval, and promotion."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from backend.api.model_registry import ModelRegistry
from backend.continuous_learning.experience_store import ExperienceStore, TransitionRecord
from backend.continuous_learning.replay_buffer import PersistentReplayBuffer
from backend.continuous_learning.shadow_evaluator import evaluate_shadow_candidate
from backend.continuous_learning.trainer import CandidateTrainingConfig, train_candidate_model
from backend.continuous_learning.version_manager import (
    DEFAULT_MAX_REGRESSION_PCT,
    DEFAULT_MIN_IMPROVEMENT_PCT,
    ModelVersionManager,
)
from backend.models.hybrid_model import HybridWorldModel
from backend.simulator.pendulum import Trajectory
from backend.utils.reproducibility import select_device


@dataclass
class TrainingJobState:
    job_id: str
    version_id: str
    parent_version_id: str
    status: str  # queued | training | evaluating | awaiting_approval | promoted | rejected | failed | cancelled
    created_at: str
    config: dict[str, Any]
    progress_pct: float = 0.0
    message: str = "Queued..."
    error: Optional[str] = None
    live_losses: list[dict[str, float | int]] = field(default_factory=list)
    integrity_report: Optional[dict[str, Any]] = None
    eval_result: Optional[dict[str, Any]] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.RLock = field(default_factory=threading.RLock)


class ContinuousLearningService:
    """Thread-safe coordinator connecting live sim collection to safe model evolution."""

    def __init__(
        self,
        model_registry: ModelRegistry,
        experience_store: ExperienceStore | None = None,
        version_manager: ModelVersionManager | None = None,
    ) -> None:
        self.model_registry = model_registry
        self.experience_store = experience_store or ExperienceStore()
        self.replay_buffer = PersistentReplayBuffer(self.experience_store)
        self.version_manager = version_manager or ModelVersionManager(
            project_root=model_registry.project_root
        )

        # Collection state: disabled by default — requires explicit user enable.
        self._col_lock = threading.RLock()
        self._collection_state: str = "idle"  # idle | collecting | paused
        self._active_collection_session_id: Optional[str] = None
        self._collected_this_run: int = 0

        # Background training task tracking.
        self._job_lock = threading.RLock()
        self._jobs: dict[str, TrainingJobState] = {}
        self._active_job_id: Optional[str] = None

        # Register approved version inside ModelRegistry if it is a promoted candidate.
        self._sync_approved_with_registry()

    def _sync_approved_with_registry(self) -> None:
        try:
            approved = self.version_manager.get_approved_version()
            ckpt = self.version_manager.resolve_checkpoint_path(approved)
            if ckpt.exists():
                self.model_registry.register_dynamic_checkpoint(
                    model_id=approved["version_id"],
                    name=approved["display_name"],
                    description=approved["notes"] or "Approved continuous learning version.",
                    checkpoint_path=ckpt,
                )
        except Exception:
            pass

    # --- Experience Collection Controls ---

    def collection_status(self) -> dict[str, Any]:
        with self._col_lock:
            stats = self.experience_store.get_stats()
            return {
                "state": self._collection_state,
                "active_collection_session_id": self._active_collection_session_id,
                "collected_this_run": self._collected_this_run,
                **stats,
            }

    def set_collection_state(self, action: str) -> dict[str, Any]:
        with self._col_lock:
            if action == "start":
                if self._collection_state == "idle":
                    self._active_collection_session_id = f"col_{uuid.uuid4().hex[:8]}"
                    self._collected_this_run = 0
                self._collection_state = "collecting"
            elif action == "pause":
                if self._collection_state == "collecting":
                    self._collection_state = "paused"
            elif action == "resume":
                if self._collection_state == "paused":
                    self._collection_state = "collecting"
            elif action == "stop":
                if self._active_collection_session_id:
                    self.experience_store.finalize_session_hash(self._active_collection_session_id)
                self._collection_state = "idle"
                self._active_collection_session_id = None
            else:
                raise ValueError(f"Unsupported collection action: '{action}'.")
        return self.collection_status()

    def record_live_transition(
        self,
        sim_session_id: str,
        step_index: int,
        theta_t: float,
        omega_t: float,
        torque_t: float,
        theta_next: float,
        omega_next: float,
        dt: float,
        model_version: str,
        noise_std: float = 0.0,
    ) -> bool:
        """Record a real transition strictly when user-enabled collection is active."""
        with self._col_lock:
            if self._collection_state != "collecting":
                return False
            col_sid = self._active_collection_session_id or f"col_{sim_session_id}"
            self._active_collection_session_id = col_sid

        inserted = self.experience_store.append_transition(
            TransitionRecord(
                session_id=f"{col_sid}_{sim_session_id}",
                step_index=step_index,
                theta_t=theta_t,
                omega_t=omega_t,
                torque_t=torque_t,
                theta_next=theta_next,
                omega_next=omega_next,
                dt=dt,
                model_version=model_version,
                noise_std=noise_std,
            ),
            source="live_simulation",
            action_type="interactive",
        )
        if inserted:
            with self._col_lock:
                self._collected_this_run += 1
        return inserted

    def ingest_trajectory(
        self,
        trajectory: Trajectory,
        model_version: str,
        source: str = "live_simulation",
        noise_std: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.experience_store.store_trajectory(
            trajectory=trajectory,
            model_version=model_version,
            source=source,
            noise_std=noise_std,
            metadata=metadata,
        )

    # --- Background Candidate Training & Shadow Evaluation ---

    def start_training(
        self,
        config: CandidateTrainingConfig,
        session_ids: Sequence[str] | None = None,
        display_name: str = "",
        min_improvement_pct: float = DEFAULT_MIN_IMPROVEMENT_PCT,
        max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
    ) -> dict[str, Any]:
        with self._job_lock:
            if self._active_job_id and self._active_job_id in self._jobs:
                cur = self._jobs[self._active_job_id]
                if cur.status in ("queued", "training", "evaluating"):
                    raise RuntimeError(f"Training job '{cur.job_id}' is already running.")

            approved = self.version_manager.get_approved_version()
            if approved["feature_mode"] != "periodic":
                raise ValueError(
                    f"Approved version '{approved['version_id']}' uses '{approved['feature_mode']}' features; "
                    "continuous fine-tuning requires a periodic [sin θ, cos θ, ω, u] checkpoint."
                )

            version_id = self.version_manager.next_candidate_id()
            job_id = f"tr_{uuid.uuid4().hex[:8]}"
            cfg_dict = {
                **config.to_dict(),
                "session_ids": list(session_ids) if session_ids else None,
                "min_improvement_pct": min_improvement_pct,
                "max_regression_pct": max_regression_pct,
            }
            job = TrainingJobState(
                job_id=job_id,
                version_id=version_id,
                parent_version_id=approved["version_id"],
                status="queued",
                created_at=datetime.now(timezone.utc).isoformat(),
                config=cfg_dict,
                message="Queued for candidate training...",
            )
            self._jobs[job_id] = job
            self._active_job_id = job_id

        ckpt_path = self.version_manager.candidate_checkpoint_path(version_id)
        self.version_manager.register_candidate(
            version_id=version_id,
            display_name=display_name or f"Candidate {version_id} ({config.training_mode})",
            parent_version_id=approved["version_id"],
            checkpoint_path=ckpt_path,
            feature_mode="periodic",
            status="queued",
            config=cfg_dict,
            notes=f"Parent: {approved['version_id']}",
        )

        worker = threading.Thread(
            target=self._run_training_worker,
            args=(job, approved, ckpt_path, config, session_ids, min_improvement_pct, max_regression_pct),
            daemon=True,
        )
        worker.start()
        return self._serialize_job(job)

    def _run_training_worker(
        self,
        job: TrainingJobState,
        approved_meta: dict[str, Any],
        ckpt_path: Any,
        config: CandidateTrainingConfig,
        session_ids: Sequence[str] | None,
        min_improvement_pct: float,
        max_regression_pct: float,
    ) -> None:
        try:
            with job.lock:
                job.status = "training"
                job.message = "Building isolated trajectory-level replay split..."
            self.version_manager.update_version(job.version_id, status="training")

            split = self.replay_buffer.build_training_split(
                session_ids=session_ids,
                val_fraction=config.val_fraction,
                replay_anchor_count=config.replay_anchor_count,
                seed=config.seed,
            )
            with job.lock:
                job.integrity_report = split.integrity_report
                job.message = (
                    f"Fine-tuning candidate {job.version_id} on "
                    f"{len(split.train)} train / {len(split.val)} val trajectories..."
                )

            device = select_device(prefer_cuda=config.prefer_cuda)
            approved_ckpt = self.version_manager.resolve_checkpoint_path(approved_meta)
            # Load an isolated copy so the live approved model in ModelRegistry is never touched.
            base_model = HybridWorldModel.load(approved_ckpt, device=device)

            def _on_progress(p: dict[str, object]) -> None:
                with job.lock:
                    job.progress_pct = float(p["progress_pct"])
                    job.message = (
                        f"Training member {int(p['member_index']) + 1}/{p['ensemble_size']} "
                        f"· epoch {p['epoch']}/{p['max_epochs']} · val_loss={float(p['val_loss']):.5f}"
                    )
                    job.live_losses.append(
                        {
                            "step": len(job.live_losses) + 1,
                            "member": int(p["member_index"]),
                            "epoch": int(p["epoch"]),
                            "train_loss": float(p["train_loss"]),
                            "val_loss": float(p["val_loss"]),
                        }
                    )

            out = train_candidate_model(
                base_model=base_model,
                train_trajectories=split.train,
                val_trajectories=split.val,
                config=config,
                device=device,
                cancel_event=job.cancel_event,
                progress_cb=_on_progress,
            )

            if out.cancelled:
                with job.lock:
                    job.status = "cancelled"
                    job.message = "Training cancelled safely. Approved model unchanged."
                self.version_manager.update_version(job.version_id, status="cancelled", notes="Cancelled by user.")
                return

            # Save candidate checkpoint to isolated Milestone 4 directory.
            out.candidate_model.save(ckpt_path)

            # Verify saved checkpoint reloads cleanly before shadow evaluation.
            reloaded_candidate = HybridWorldModel.load(ckpt_path, device=device)

            training_summary = {
                "training_mode": config.training_mode,
                "training_time_sec": round(out.training_time_sec, 2),
                "device_used": out.device_used,
                "train_samples": out.train_samples,
                "val_samples": out.val_samples,
                "experience_trajectories": split.experience_count,
                "anchor_trajectories": split.anchor_count,
                "best_epochs": out.best_epochs,
                "best_val_losses": out.best_val_losses,
                "train_loss_curve": out.train_loss_curve,
                "val_loss_curve": out.val_loss_curve,
                "integrity_report": split.integrity_report,
            }

            with job.lock:
                job.status = "evaluating"
                job.progress_pct = 92.0
                job.message = "Running shadow evaluation against approved model on held-out trajectories..."
            self.version_manager.update_version(
                job.version_id,
                status="evaluating",
                training_info=training_summary,
            )

            eval_result = evaluate_shadow_candidate(
                approved_model=base_model,
                candidate_model=reloaded_candidate,
                min_improvement_pct=min_improvement_pct,
                max_regression_pct=max_regression_pct,
                eval_seed=9900,
            )

            verdict = eval_result["verdict"]
            final_status = "awaiting_approval"
            imp = verdict["open_loop_omega_improvement_pct"]
            summary_msg = (
                f"Shadow eval complete: open-loop ω RMSE {imp:+.2f}% "
                f"({'ELIGIBLE FOR PROMOTION' if verdict['eligible_for_promotion'] else 'BELOW GATE / REVIEW WARNINGS'})"
            )

            self.version_manager.update_version(
                job.version_id,
                status=final_status,
                training_info=training_summary,
                eval_info=eval_result,
                notes=summary_msg,
            )
            self.model_registry.register_dynamic_checkpoint(
                model_id=job.version_id,
                name=f"Candidate {job.version_id} ({config.training_mode})",
                description=summary_msg,
                checkpoint_path=ckpt_path,
            )

            with job.lock:
                job.status = final_status
                job.progress_pct = 100.0
                job.eval_result = eval_result
                job.message = summary_msg

        except Exception as exc:
            with job.lock:
                job.status = "failed"
                job.error = str(exc)
                job.message = f"Training failed: {exc}"
            try:
                self.version_manager.update_version(job.version_id, status="failed", notes=str(exc))
            except Exception:
                pass

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._job_lock:
            if job_id not in self._jobs:
                raise KeyError(f"Training job '{job_id}' not found.")
            job = self._jobs[job_id]
        with job.lock:
            if job.status in ("queued", "training"):
                job.cancel_event.set()
                job.message = "Cancellation requested — stopping safely after current epoch..."
        return self._serialize_job(job)

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._job_lock:
            if job_id not in self._jobs:
                raise KeyError(f"Training job '{job_id}' not found.")
            return self._serialize_job(self._jobs[job_id])

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._job_lock:
            return [self._serialize_job(j) for j in reversed(list(self._jobs.values()))]

    @property
    def active_job_summary(self) -> tuple[Optional[str], str]:
        with self._job_lock:
            if not self._active_job_id or self._active_job_id not in self._jobs:
                return None, "idle"
            j = self._jobs[self._active_job_id]
            return j.job_id, j.status

    # --- Promotion & Rollback ---

    def promote(self, version_id: str, require_gate: bool = True, note: str = "") -> dict[str, Any]:
        promoted = self.version_manager.promote_version(
            version_id=version_id,
            require_gate=require_gate,
            note=note,
        )
        ckpt = self.version_manager.resolve_checkpoint_path(promoted)
        self.model_registry.register_dynamic_checkpoint(
            model_id=promoted["version_id"],
            name=promoted["display_name"],
            description=promoted["notes"] or "Promoted continuous learning checkpoint.",
            checkpoint_path=ckpt,
        )
        # Load the newly approved version as active in the ModelRegistry.
        self.model_registry.load_model(promoted["version_id"], set_active=True)
        # Update matching job state if present.
        with self._job_lock:
            for j in self._jobs.values():
                if j.version_id == version_id:
                    with j.lock:
                        j.status = "promoted"
                        j.message = f"Promoted {version_id} to approved model."
        return promoted

    def reject(self, version_id: str, reason: str = "") -> dict[str, Any]:
        rejected = self.version_manager.reject_version(version_id=version_id, reason=reason)
        with self._job_lock:
            for j in self._jobs.values():
                if j.version_id == version_id:
                    with j.lock:
                        j.status = "rejected"
                        j.message = f"Rejected {version_id}. Approved model unchanged."
        return rejected

    def rollback(self, version_id: str) -> dict[str, Any]:
        restored = self.version_manager.rollback_to(version_id)
        ckpt = self.version_manager.resolve_checkpoint_path(restored)
        self.model_registry.register_dynamic_checkpoint(
            model_id=restored["version_id"],
            name=restored["display_name"],
            description=restored["notes"] or "Restored approved model checkpoint.",
            checkpoint_path=ckpt,
        )
        self.model_registry.load_model(restored["version_id"], set_active=True)
        return restored

    @staticmethod
    def _serialize_job(job: TrainingJobState) -> dict[str, Any]:
        with job.lock:
            return {
                "job_id": job.job_id,
                "version_id": job.version_id,
                "parent_version_id": job.parent_version_id,
                "status": job.status,
                "created_at": job.created_at,
                "config": job.config,
                "progress_pct": job.progress_pct,
                "message": job.message,
                "error": job.error,
                "live_losses": list(job.live_losses),
                "integrity_report": job.integrity_report,
                "eval_result": job.eval_result,
            }
