"""SQLite-backed experiment history store (never touches Milestone 1/2 artifacts)."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


class ExperimentStore:
    """Persistent store for user-run reproducible laboratory experiments."""

    def __init__(self, db_path: Path | None = None) -> None:
        root = Path(__file__).resolve().parents[2]
        self.db_path = db_path or (root / "data" / "worldmodel_experiments.sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS experiments (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        description TEXT NOT NULL DEFAULT '',
                        model_id TEXT NOT NULL,
                        seed INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        config_json TEXT NOT NULL,
                        metrics_json TEXT NOT NULL,
                        data_json TEXT NOT NULL
                    )
                    """
                )
                conn.commit()

    def save_experiment(
        self,
        name: str,
        description: str,
        model_id: str,
        seed: int,
        config: dict[str, Any],
        metrics: dict[str, Any],
        data: dict[str, Any],
    ) -> dict[str, Any]:
        exp_id = f"exp_{uuid.uuid4().hex[:10]}"
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO experiments (id, name, description, model_id, seed, created_at, config_json, metrics_json, data_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        exp_id,
                        name,
                        description,
                        model_id,
                        int(seed),
                        created_at,
                        json.dumps(config),
                        json.dumps(metrics),
                        json.dumps(data),
                    ),
                )
                conn.commit()
        return {
            "id": exp_id,
            "name": name,
            "description": description,
            "model_id": model_id,
            "seed": int(seed),
            "created_at": created_at,
            "config": config,
            "metrics": metrics,
        }

    def list_experiments(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, name, description, model_id, seed, created_at, config_json, metrics_json
                    FROM experiments
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
        return [
            {
                "id": row["id"],
                "name": row["name"],
                "description": row["description"],
                "model_id": row["model_id"],
                "seed": row["seed"],
                "created_at": row["created_at"],
                "config": json.loads(row["config_json"]),
                "metrics": json.loads(row["metrics_json"]),
            }
            for row in rows
        ]

    def count(self) -> int:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM experiments").fetchone()
        return int(row["cnt"]) if row else 0

    def get_experiment(self, exp_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT id, name, description, model_id, seed, created_at, config_json, metrics_json, data_json
                    FROM experiments
                    WHERE id = ?
                    """,
                    (exp_id,),
                ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "model_id": row["model_id"],
            "seed": row["seed"],
            "created_at": row["created_at"],
            "config": json.loads(row["config_json"]),
            "metrics": json.loads(row["metrics_json"]),
            "data": json.loads(row["data_json"]),
        }

    def delete_experiment(self, exp_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM experiments WHERE id = ?", (exp_id,))
                conn.commit()
                return cur.rowcount > 0
