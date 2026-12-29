"""Persistent SQLite experience store for real simulation transitions.

Stores observed transitions ``[theta_t, omega_t, torque_t, theta_t+1, omega_t+1]``
grouped by session/trajectory with full provenance. Completely separate from
immutable Milestone 1/2 datasets and NEVER records hidden physical parameters.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from backend.simulator.pendulum import Trajectory


def compute_trajectory_hash(
    theta_t: Sequence[float] | np.ndarray,
    omega_t: Sequence[float] | np.ndarray,
    torque_t: Sequence[float] | np.ndarray,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for deduplicating trajectories."""
    th = np.round(np.asarray(theta_t, dtype=np.float64), decimals=6)
    om = np.round(np.asarray(omega_t, dtype=np.float64), decimals=6)
    u = np.round(np.asarray(torque_t, dtype=np.float64), decimals=6)
    payload = th.tobytes() + b"|" + om.tobytes() + b"|" + u.tobytes()
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class TransitionRecord:
    """Single observed transition collected from a real simulator step."""

    session_id: str
    step_index: int
    theta_t: float
    omega_t: float
    torque_t: float
    theta_next: float
    omega_next: float
    dt: float
    model_version: str
    noise_std: float = 0.0
    timestamp: Optional[str] = None


class ExperienceStore:
    """Thread-safe SQLite store for continuous-learning transition logs."""

    def __init__(
        self,
        db_path: Path | None = None,
        max_transitions: int = 50_000,
    ) -> None:
        root = Path(__file__).resolve().parents[2]
        self.db_path = db_path or (root / "data" / "worldmodel_experiences.sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_transitions = int(max(100, max_transitions))
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS collection_sessions (
                        session_id TEXT PRIMARY KEY,
                        source TEXT NOT NULL DEFAULT 'live_simulation',
                        action_type TEXT NOT NULL DEFAULT 'interactive',
                        model_version TEXT NOT NULL,
                        dt REAL NOT NULL,
                        noise_std REAL NOT NULL DEFAULT 0.0,
                        trajectory_hash TEXT,
                        sample_count INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        metadata_json TEXT NOT NULL DEFAULT '{}'
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS transitions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        step_index INTEGER NOT NULL,
                        theta_t REAL NOT NULL,
                        omega_t REAL NOT NULL,
                        torque_t REAL NOT NULL,
                        theta_next REAL NOT NULL,
                        omega_next REAL NOT NULL,
                        dt REAL NOT NULL,
                        model_version TEXT NOT NULL,
                        noise_std REAL NOT NULL DEFAULT 0.0,
                        timestamp TEXT NOT NULL,
                        FOREIGN KEY(session_id) REFERENCES collection_sessions(session_id) ON DELETE CASCADE,
                        UNIQUE(session_id, step_index)
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_transitions_session ON transitions(session_id, step_index)"
                )
                conn.commit()

    def ensure_session(
        self,
        session_id: str,
        model_version: str,
        dt: float,
        source: str = "live_simulation",
        action_type: str = "interactive",
        noise_std: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO collection_sessions
                        (session_id, source, action_type, model_version, dt, noise_std, created_at, updated_at, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        source,
                        action_type,
                        model_version,
                        float(dt),
                        float(noise_std),
                        now,
                        now,
                        json.dumps(metadata or {}),
                    ),
                )
                conn.commit()

    def append_transition(
        self,
        record: TransitionRecord,
        source: str = "live_simulation",
        action_type: str = "interactive",
    ) -> bool:
        """Persist a single observed transition; returns False if duplicate step."""
        values = (
            record.theta_t,
            record.omega_t,
            record.torque_t,
            record.theta_next,
            record.omega_next,
            record.dt,
            record.noise_std,
        )
        if not all(np.isfinite(v) for v in values):
            raise ValueError("Cannot store transition containing NaN or Inf values.")

        now = record.timestamp or datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO collection_sessions
                        (session_id, source, action_type, model_version, dt, noise_std, created_at, updated_at, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, '{}')
                    """,
                    (
                        record.session_id,
                        source,
                        action_type,
                        record.model_version,
                        float(record.dt),
                        float(record.noise_std),
                        now,
                        now,
                    ),
                )
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO transitions
                        (session_id, step_index, theta_t, omega_t, torque_t, theta_next, omega_next, dt, model_version, noise_std, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.session_id,
                        int(record.step_index),
                        float(record.theta_t),
                        float(record.omega_t),
                        float(record.torque_t),
                        float(record.theta_next),
                        float(record.omega_next),
                        float(record.dt),
                        record.model_version,
                        float(record.noise_std),
                        now,
                    ),
                )
                inserted = cur.rowcount > 0
                if inserted:
                    conn.execute(
                        """
                        UPDATE collection_sessions
                        SET sample_count = (SELECT COUNT(*) FROM transitions WHERE session_id = ?),
                            updated_at = ?
                        WHERE session_id = ?
                        """,
                        (record.session_id, now, record.session_id),
                    )
                    self._enforce_capacity_locked(conn, protect_session=record.session_id)
                conn.commit()
                return inserted

    def store_trajectory(
        self,
        trajectory: Trajectory,
        model_version: str,
        source: str = "live_simulation",
        noise_std: float = 0.0,
        metadata: dict[str, Any] | None = None,
        allow_duplicate: bool = False,
    ) -> dict[str, Any]:
        """Atomically store a complete trajectory with duplicate-hash protection."""
        if trajectory.num_steps < 1:
            raise ValueError("Trajectory must contain at least 1 transition.")

        traj_hash = compute_trajectory_hash(
            trajectory.theta[:-1],
            trajectory.omega[:-1],
            trajectory.actions,
        )
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                if not allow_duplicate:
                    dup = conn.execute(
                        "SELECT session_id FROM collection_sessions WHERE trajectory_hash = ? LIMIT 1",
                        (traj_hash,),
                    ).fetchone()
                    if dup is not None:
                        return {
                            "stored": False,
                            "reason": f"Duplicate trajectory matches existing session '{dup['session_id']}'",
                            "session_id": dup["session_id"],
                            "trajectory_hash": traj_hash,
                            "sample_count": 0,
                        }

                # Ensure unique session_id if the same simulation session is exported twice with new steps.
                sid = trajectory.trajectory_id
                conn.execute(
                    """
                    INSERT OR REPLACE INTO collection_sessions
                        (session_id, source, action_type, model_version, dt, noise_std, trajectory_hash, sample_count, created_at, updated_at, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        source,
                        trajectory.action_type,
                        model_version,
                        float(trajectory.dt),
                        float(noise_std),
                        traj_hash,
                        int(trajectory.num_steps),
                        now,
                        now,
                        json.dumps(metadata or {}),
                    ),
                )
                conn.execute("DELETE FROM transitions WHERE session_id = ?", (sid,))
                rows = [
                    (
                        sid,
                        t,
                        float(trajectory.theta[t]),
                        float(trajectory.omega[t]),
                        float(trajectory.actions[t]),
                        float(trajectory.theta[t + 1]),
                        float(trajectory.omega[t + 1]),
                        float(trajectory.dt),
                        model_version,
                        float(noise_std),
                        now,
                    )
                    for t in range(trajectory.num_steps)
                ]
                conn.executemany(
                    """
                    INSERT INTO transitions
                        (session_id, step_index, theta_t, omega_t, torque_t, theta_next, omega_next, dt, model_version, noise_std, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                self._enforce_capacity_locked(conn, protect_session=sid)
                conn.commit()

        return {
            "stored": True,
            "session_id": sid,
            "trajectory_hash": traj_hash,
            "sample_count": int(trajectory.num_steps),
        }

    def finalize_session_hash(self, session_id: str) -> Optional[str]:
        """Compute and save ``trajectory_hash`` for a completed live session."""
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT theta_t, omega_t, torque_t FROM transitions WHERE session_id = ? ORDER BY step_index ASC",
                    (session_id,),
                ).fetchall()
                if not rows:
                    return None
                h = compute_trajectory_hash(
                    [r["theta_t"] for r in rows],
                    [r["omega_t"] for r in rows],
                    [r["torque_t"] for r in rows],
                )
                conn.execute(
                    "UPDATE collection_sessions SET trajectory_hash = ?, sample_count = ? WHERE session_id = ?",
                    (h, len(rows), session_id),
                )
                conn.commit()
                return h

    def _enforce_capacity_locked(self, conn: sqlite3.Connection, protect_session: Optional[str] = None) -> None:
        total = int(conn.execute("SELECT COUNT(*) AS c FROM transitions").fetchone()["c"])
        while total > self.max_transitions:
            oldest = conn.execute(
                """
                SELECT session_id, sample_count FROM collection_sessions
                WHERE session_id != ?
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (protect_session or "",),
            ).fetchone()
            if oldest is None:
                break
            conn.execute("DELETE FROM collection_sessions WHERE session_id = ?", (oldest["session_id"],))
            total = int(conn.execute("SELECT COUNT(*) AS c FROM transitions").fetchone()["c"])

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT COUNT(*) AS sessions, COALESCE(SUM(sample_count), 0) AS total_samples FROM collection_sessions"
                ).fetchone()
                total_rows = int(conn.execute("SELECT COUNT(*) AS c FROM transitions").fetchone()["c"])
                by_source = conn.execute(
                    "SELECT source, COUNT(*) AS sessions, COALESCE(SUM(sample_count), 0) AS samples FROM collection_sessions GROUP BY source"
                ).fetchall()
                by_action = conn.execute(
                    "SELECT action_type, COUNT(*) AS sessions, COALESCE(SUM(sample_count), 0) AS samples FROM collection_sessions GROUP BY action_type"
                ).fetchall()
        return {
            "total_sessions": int(row["sessions"]),
            "total_transitions": total_rows,
            "max_transitions": self.max_transitions,
            "db_path": str(self.db_path),
            "by_source": [dict(r) for r in by_source],
            "by_action_type": [dict(r) for r in by_action],
        }

    def list_sessions(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT session_id, source, action_type, model_version, dt, noise_std,
                           trajectory_hash, sample_count, created_at, updated_at, metadata_json
                    FROM collection_sessions
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
        return [
            {
                **dict(r),
                "metadata": json.loads(r["metadata_json"]),
            }
            for r in rows
        ]

    def get_session_transitions(self, session_id: str, limit: int = 5000) -> list[dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT session_id, step_index, theta_t, omega_t, torque_t,
                           theta_next, omega_next, dt, model_version, noise_std, timestamp
                    FROM transitions
                    WHERE session_id = ?
                    ORDER BY step_index ASC
                    LIMIT ?
                    """,
                    (session_id, int(limit)),
                ).fetchall()
        return [dict(r) for r in rows]

    def delete_sessions(self, session_ids: Sequence[str]) -> int:
        if not session_ids:
            return 0
        deleted = 0
        with self._lock:
            with self._connect() as conn:
                for sid in session_ids:
                    cur = conn.execute("DELETE FROM collection_sessions WHERE session_id = ?", (sid,))
                    deleted += cur.rowcount
                conn.commit()
        return deleted

    def load_trajectories(
        self,
        session_ids: Sequence[str] | None = None,
        min_steps: int = 2,
    ) -> list[Trajectory]:
        """Reconstruct contiguous ``Trajectory`` objects strictly grouped by session."""
        with self._lock:
            with self._connect() as conn:
                if session_ids:
                    placeholders = ",".join("?" for _ in session_ids)
                    sessions = conn.execute(
                        f"SELECT session_id, action_type, dt FROM collection_sessions WHERE session_id IN ({placeholders}) ORDER BY created_at ASC",
                        tuple(session_ids),
                    ).fetchall()
                else:
                    sessions = conn.execute(
                        "SELECT session_id, action_type, dt FROM collection_sessions ORDER BY created_at ASC"
                    ).fetchall()

                trajectories: list[Trajectory] = []
                for s in sessions:
                    rows = conn.execute(
                        """
                        SELECT step_index, theta_t, omega_t, torque_t, theta_next, omega_next, dt
                        FROM transitions
                        WHERE session_id = ?
                        ORDER BY step_index ASC
                        """,
                        (s["session_id"],),
                    ).fetchall()
                    if len(rows) < min_steps:
                        continue
                    dt = float(s["dt"])
                    n = len(rows)
                    times = np.arange(n + 1, dtype=np.float64) * dt
                    theta = np.empty(n + 1, dtype=np.float64)
                    omega = np.empty(n + 1, dtype=np.float64)
                    actions = np.empty(n, dtype=np.float64)
                    for i, r in enumerate(rows):
                        theta[i] = float(r["theta_t"])
                        omega[i] = float(r["omega_t"])
                        actions[i] = float(r["torque_t"])
                    theta[-1] = float(rows[-1]["theta_next"])
                    omega[-1] = float(rows[-1]["omega_next"])

                    trajectories.append(
                        Trajectory(
                            trajectory_id=str(s["session_id"]),
                            action_type=str(s["action_type"]),
                            times=times,
                            theta=theta,
                            omega=omega,
                            actions=actions,
                            dt=dt,
                        )
                    )
                return trajectories

    def export_csv(self, session_ids: Sequence[str] | None = None) -> str:
        """Export stored transitions as CSV text with provenance columns."""
        with self._lock:
            with self._connect() as conn:
                if session_ids:
                    placeholders = ",".join("?" for _ in session_ids)
                    rows = conn.execute(
                        f"""
                        SELECT session_id, step_index, theta_t, omega_t, torque_t,
                               theta_next, omega_next, dt, model_version, noise_std, timestamp
                        FROM transitions
                        WHERE session_id IN ({placeholders})
                        ORDER BY session_id, step_index
                        """,
                        tuple(session_ids),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT session_id, step_index, theta_t, omega_t, torque_t,
                               theta_next, omega_next, dt, model_version, noise_std, timestamp
                        FROM transitions
                        ORDER BY session_id, step_index
                        """
                    ).fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "session_id",
                "step_index",
                "theta_t",
                "omega_t",
                "torque_t",
                "theta_next",
                "omega_next",
                "dt",
                "model_version",
                "noise_std",
                "timestamp",
            ]
        )
        for r in rows:
            writer.writerow(list(r))
        return buf.getvalue()
