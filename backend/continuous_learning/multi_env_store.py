"""Environment-safe multi-environment experience store extending Milestone 4.

Guarantees that incompatible state/action representations (e.g. cart_pole 4-D
vs pendulum 2-D) can NEVER be mixed inside the same replay query or training
batch. Uses its own SQLite file so M1–M4 databases remain untouched.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.environments.base import GeneralTrajectory


class MultiEnvExperienceStore:
    """Thread-safe SQLite store partitioning trajectories strictly by ``env_id``."""

    def __init__(self, db_path: Path | None = None) -> None:
        root = Path(__file__).resolve().parents[2]
        self.db_path = db_path or (root / "data" / "worldmodel_multi_env.sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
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
                    CREATE TABLE IF NOT EXISTS multi_env_sessions (
                        session_id TEXT PRIMARY KEY,
                        env_id TEXT NOT NULL,
                        state_dim INTEGER NOT NULL,
                        action_dim INTEGER NOT NULL,
                        action_type TEXT NOT NULL,
                        dt REAL NOT NULL,
                        model_version TEXT NOT NULL,
                        sample_count INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        states_json TEXT NOT NULL,
                        actions_json TEXT NOT NULL
                    )
                    """
                )
                conn.commit()

    def store_trajectory(
        self,
        traj: GeneralTrajectory,
        model_version: str = "unassigned",
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO multi_env_sessions
                        (session_id, env_id, state_dim, action_dim, action_type, dt, model_version, sample_count, created_at, states_json, actions_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        traj.trajectory_id,
                        traj.env_id,
                        traj.state_dim,
                        traj.action_dim,
                        traj.action_type,
                        float(traj.dt),
                        model_version,
                        int(traj.num_steps),
                        now,
                        json.dumps(traj.states.tolist()),
                        json.dumps(traj.actions.tolist()),
                    ),
                )
                conn.commit()
        return {"stored": True, "session_id": traj.trajectory_id, "env_id": traj.env_id, "sample_count": traj.num_steps}

    def load_trajectories_for_env(
        self,
        env_id: str,
        expected_state_dim: int | None = None,
        expected_action_dim: int | None = None,
    ) -> list[GeneralTrajectory]:
        """Return trajectories strictly matching ``env_id`` and state/action dims."""
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM multi_env_sessions WHERE env_id = ? ORDER BY created_at ASC",
                    (env_id,),
                ).fetchall()
        out: list[GeneralTrajectory] = []
        for r in rows:
            sd, ad = int(r["state_dim"]), int(r["action_dim"])
            if expected_state_dim is not None and sd != expected_state_dim:
                raise ValueError(f"State dimension mismatch in '{r['session_id']}': {sd} vs {expected_state_dim}")
            if expected_action_dim is not None and ad != expected_action_dim:
                raise ValueError(f"Action dimension mismatch in '{r['session_id']}': {ad} vs {expected_action_dim}")
            states = np.asarray(json.loads(r["states_json"]), dtype=np.float64)
            actions = np.asarray(json.loads(r["actions_json"]), dtype=np.float64)
            dt = float(r["dt"])
            times = np.arange(states.shape[0], dtype=np.float64) * dt
            out.append(
                GeneralTrajectory(
                    trajectory_id=str(r["session_id"]),
                    env_id=str(r["env_id"]),
                    action_type=str(r["action_type"]),
                    times=times,
                    states=states,
                    actions=actions,
                    dt=dt,
                )
            )
        return out

    def stats(self) -> list[dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT env_id, state_dim, action_dim, COUNT(*) AS sessions, COALESCE(SUM(sample_count), 0) AS transitions
                    FROM multi_env_sessions
                    GROUP BY env_id, state_dim, action_dim
                    """
                ).fetchall()
        return [dict(r) for r in rows]
