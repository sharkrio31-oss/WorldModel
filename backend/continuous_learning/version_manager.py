"""Safe immutable model version registry, promotion gate, and rollback manager.

Original Milestone 1 & 2 checkpoints are registered strictly READ-ONLY.
All newly trained candidate checkpoints are written to
``artifacts/milestone4/versions/<version_id>.pt``.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

DEFAULT_MIN_IMPROVEMENT_PCT = 1.0
DEFAULT_MAX_REGRESSION_PCT = 5.0


class ModelVersionManager:
    """SQLite-backed immutable version lineage for safe continuous model evolution."""

    def __init__(
        self,
        project_root: Path | None = None,
        db_path: Path | None = None,
        versions_dir: Path | None = None,
    ) -> None:
        self.project_root = (project_root or Path(__file__).resolve().parents[2]).resolve()
        self.db_path = db_path or (self.project_root / "data" / "worldmodel_model_versions.sqlite3")
        self.versions_dir = versions_dir or (self.project_root / "artifacts" / "milestone4" / "versions")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()
        self._seed_existing_checkpoints()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS model_versions (
                        version_id TEXT PRIMARY KEY,
                        display_name TEXT NOT NULL,
                        parent_version_id TEXT,
                        checkpoint_path TEXT NOT NULL,
                        is_immutable_origin INTEGER NOT NULL DEFAULT 0,
                        feature_mode TEXT NOT NULL,
                        status TEXT NOT NULL,
                        is_approved INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        promoted_at TEXT,
                        config_json TEXT NOT NULL DEFAULT '{}',
                        training_json TEXT NOT NULL DEFAULT '{}',
                        eval_json TEXT NOT NULL DEFAULT '{}',
                        notes TEXT NOT NULL DEFAULT ''
                    )
                    """
                )
                conn.commit()

    def _seed_existing_checkpoints(self) -> None:
        """Seed read-only Milestone 2 periodic checkpoint as initial approved version."""
        seeds = [
            (
                "v0_milestone2_periodic",
                "M2 Periodic Hybrid (Initial Approved)",
                None,
                "artifacts/milestone2/milestone2_periodic_checkpoint.pt",
                "periodic",
                "promoted",
                1,
                "Original immutable Milestone 2 periodic checkpoint (5-member ensemble).",
            ),
            (
                "v0_milestone2_active",
                "M2 Active-Learned Hybrid (Origin)",
                "v0_milestone2_periodic",
                "artifacts/milestone2/milestone2_active_checkpoint.pt",
                "periodic",
                "historical",
                0,
                "Original immutable Milestone 2 active-learning checkpoint.",
            ),
        ]
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                count = int(conn.execute("SELECT COUNT(*) AS c FROM model_versions").fetchone()["c"])
                if count > 0:
                    return
                for vid, name, parent, rel_path, mode, status, approved, note in seeds:
                    full_path = self.project_root / rel_path
                    if not full_path.exists():
                        continue
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO model_versions
                            (version_id, display_name, parent_version_id, checkpoint_path, is_immutable_origin,
                             feature_mode, status, is_approved, created_at, promoted_at, notes)
                        VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            vid,
                            name,
                            parent,
                            rel_path,
                            mode,
                            status,
                            approved,
                            now,
                            now if approved else None,
                            note,
                        ),
                    )
                conn.commit()

    def next_candidate_id(self) -> str:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute("SELECT version_id FROM model_versions WHERE version_id LIKE 'cand_%'").fetchall()
            nums = []
            for r in rows:
                part = str(r["version_id"]).replace("cand_", "")
                if part.isdigit():
                    nums.append(int(part))
            nxt = max(nums) + 1 if nums else 1
            return f"cand_{nxt:04d}"

    def candidate_checkpoint_path(self, version_id: str) -> Path:
        return self.versions_dir / f"{version_id}.pt"

    def register_candidate(
        self,
        version_id: str,
        display_name: str,
        parent_version_id: str,
        checkpoint_path: Path,
        feature_mode: str,
        status: str,
        config: dict[str, Any],
        training_info: dict[str, Any] | None = None,
        eval_info: dict[str, Any] | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        try:
            rel_path = str(checkpoint_path.resolve().relative_to(self.project_root)).replace("\\", "/")
        except ValueError:
            rel_path = str(checkpoint_path.resolve())
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO model_versions
                        (version_id, display_name, parent_version_id, checkpoint_path, is_immutable_origin,
                         feature_mode, status, is_approved, created_at, config_json, training_json, eval_json, notes)
                    VALUES (?, ?, ?, ?, 0, ?, ?, 0, ?, ?, ?, ?, ?)
                    """,
                    (
                        version_id,
                        display_name,
                        parent_version_id,
                        rel_path,
                        feature_mode,
                        status,
                        now,
                        json.dumps(config),
                        json.dumps(training_info or {}),
                        json.dumps(eval_info or {}),
                        notes,
                    ),
                )
                conn.commit()
        return self.get_version(version_id)  # type: ignore[return-value]

    def update_version(
        self,
        version_id: str,
        status: Optional[str] = None,
        training_info: Optional[dict[str, Any]] = None,
        eval_info: Optional[dict[str, Any]] = None,
        notes: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("SELECT * FROM model_versions WHERE version_id = ?", (version_id,)).fetchone()
                if cur is None:
                    raise KeyError(f"Unknown version_id: '{version_id}'.")
                new_status = status if status is not None else cur["status"]
                new_train = json.dumps(training_info) if training_info is not None else cur["training_json"]
                new_eval = json.dumps(eval_info) if eval_info is not None else cur["eval_json"]
                new_notes = notes if notes is not None else cur["notes"]
                conn.execute(
                    """
                    UPDATE model_versions
                    SET status = ?, training_json = ?, eval_json = ?, notes = ?
                    WHERE version_id = ?
                    """,
                    (new_status, new_train, new_eval, new_notes, version_id),
                )
                conn.commit()
        return self.get_version(version_id)  # type: ignore[return-value]

    def get_approved_version(self) -> dict[str, Any]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM model_versions WHERE is_approved = 1 LIMIT 1"
                ).fetchone()
        if row is None:
            raise RuntimeError("No approved model version is currently set.")
        return self._row_to_dict(row)

    def get_version(self, version_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM model_versions WHERE version_id = ?", (version_id,)
                ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def list_versions(self) -> list[dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM model_versions ORDER BY created_at ASC"
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def resolve_checkpoint_path(self, version: dict[str, Any]) -> Path:
        raw = Path(str(version["checkpoint_path"]))
        return raw if raw.is_absolute() else (self.project_root / raw)

    def promote_version(
        self,
        version_id: str,
        min_improvement_pct: float = DEFAULT_MIN_IMPROVEMENT_PCT,
        require_gate: bool = True,
        note: str = "",
    ) -> dict[str, Any]:
        """Promote a validated candidate to approved while keeping prior checkpoints intact."""
        ver = self.get_version(version_id)
        if ver is None:
            raise KeyError(f"Unknown version_id: '{version_id}'.")
        if ver["status"] not in ("awaiting_approval", "promoted", "superseded"):
            raise ValueError(f"Version '{version_id}' cannot be promoted from status '{ver['status']}'.")
        ckpt = self.resolve_checkpoint_path(ver)
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint file missing: {ckpt}")

        eval_info = ver.get("eval") or {}
        if require_gate and ver["status"] == "awaiting_approval":
            verdict = eval_info.get("verdict") or {}
            imp = float(verdict.get("open_loop_omega_improvement_pct", 0.0))
            if not verdict.get("eligible_for_promotion", False):
                reasons = "; ".join(verdict.get("reasons", ["Did not meet promotion gate criteria."]))
                raise ValueError(
                    f"Promotion blocked by safety gate (improvement={imp:.2f}%, threshold={min_improvement_pct:.2f}%): {reasons}"
                )

        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE model_versions SET is_approved = 0, status = CASE WHEN status = 'promoted' THEN 'superseded' ELSE status END WHERE is_approved = 1"
                )
                conn.execute(
                    """
                    UPDATE model_versions
                    SET is_approved = 1, status = 'promoted', promoted_at = ?, notes = CASE WHEN ? != '' THEN ? ELSE notes END
                    WHERE version_id = ?
                    """,
                    (now, note, note, version_id),
                )
                conn.commit()
        return self.get_version(version_id)  # type: ignore[return-value]

    def reject_version(self, version_id: str, reason: str = "") -> dict[str, Any]:
        ver = self.get_version(version_id)
        if ver is None:
            raise KeyError(f"Unknown version_id: '{version_id}'.")
        if ver["is_approved"]:
            raise ValueError("Cannot reject the currently approved model version. Roll back first.")
        if ver["is_immutable_origin"]:
            raise ValueError("Cannot reject an immutable origin checkpoint.")
        return self.update_version(version_id, status="rejected", notes=reason or ver["notes"])

    def rollback_to(self, version_id: str) -> dict[str, Any]:
        """Restore a previous approved or immutable origin checkpoint safely."""
        ver = self.get_version(version_id)
        if ver is None:
            raise KeyError(f"Unknown version_id: '{version_id}'.")
        if ver["status"] not in ("superseded", "promoted", "historical"):
            raise ValueError(f"Cannot roll back to version '{version_id}' with status '{ver['status']}'.")
        ckpt = self.resolve_checkpoint_path(ver)
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint file missing: {ckpt}")
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE model_versions SET is_approved = 0, status = CASE WHEN status = 'promoted' THEN 'superseded' ELSE status END WHERE is_approved = 1"
                )
                conn.execute(
                    "UPDATE model_versions SET is_approved = 1, status = 'promoted', promoted_at = ? WHERE version_id = ?",
                    (now, version_id),
                )
                conn.commit()
        return self.get_version(version_id)  # type: ignore[return-value]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "version_id": str(row["version_id"]),
            "display_name": str(row["display_name"]),
            "parent_version_id": row["parent_version_id"],
            "checkpoint_path": str(row["checkpoint_path"]),
            "is_immutable_origin": bool(row["is_immutable_origin"]),
            "feature_mode": str(row["feature_mode"]),
            "status": str(row["status"]),
            "is_approved": bool(row["is_approved"]),
            "created_at": str(row["created_at"]),
            "promoted_at": row["promoted_at"],
            "config": json.loads(row["config_json"]),
            "training": json.loads(row["training_json"]),
            "eval": json.loads(row["eval_json"]),
            "notes": str(row["notes"]),
        }
