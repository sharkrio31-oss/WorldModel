"""Dynamic loader for actual Milestone 1 and Milestone 2 artifact files."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any


def _sanitize_json(value: Any) -> Any:
    """Recursively convert NaN/Inf floats into None for strict RFC 8259 JSON compliance."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json(v) for v in value]
    return value


class ArtifactsService:
    """Reads actual historical metrics, CSV tables, and markdown reports from disk."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = (project_root or Path(__file__).resolve().parents[2]).resolve()

    @staticmethod
    def _read_json(path: Path) -> Any:
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as f:
            return _sanitize_json(json.load(f))

    @staticmethod
    def _read_csv(path: Path, max_rows: int = 2000) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i >= max_rows:
                    break
                parsed: dict[str, Any] = {}
                for k, v in row.items():
                    if v is None or v == "":
                        parsed[k] = None
                    else:
                        try:
                            parsed[k] = float(v)
                        except ValueError:
                            parsed[k] = v
                rows.append(parsed)
        return rows

    @staticmethod
    def _read_text(path: Path) -> str | None:
        if not path.exists():
            return None
        return path.read_text(encoding="utf-8")

    def get_summary(self) -> dict[str, Any]:
        """Return compact historical summary for the Laboratory overview."""
        m1_dir = self.project_root / "artifacts" / "milestone1_pendulum"
        m2_dir = self.project_root / "artifacts" / "milestone2"
        m1 = self._read_json(m1_dir / "metrics.json")
        m2 = self._read_json(m2_dir / "milestone2_metrics.json")

        m1_mtime = (m1_dir / "metrics.json").stat().st_mtime if (m1_dir / "metrics.json").exists() else None
        m2_mtime = (m2_dir / "milestone2_metrics.json").stat().st_mtime if (m2_dir / "milestone2_metrics.json").exists() else None

        return {
            "is_historical": True,
            "milestone1_available": m1 is not None,
            "milestone2_available": m2 is not None,
            "milestone1_timestamp": m1_mtime,
            "milestone2_timestamp": m2_mtime,
            "milestone1": {
                "baseline_theta_rmse": m1["rollout_metrics"]["baseline_theta"]["rmse"],
                "hybrid_theta_rmse": m1["rollout_metrics"]["hybrid_theta"]["rmse"],
                "baseline_omega_rmse": m1["rollout_metrics"]["baseline_omega"]["rmse"],
                "hybrid_omega_rmse": m1["rollout_metrics"]["hybrid_omega"]["rmse"],
                "theta_rmse_reduction_pct": m1["improvements"]["rollout_theta_rmse_reduction_pct"],
                "omega_rmse_reduction_pct": m1["improvements"]["rollout_omega_rmse_reduction_pct"],
                "residual_r2": m1["acceleration_metrics"]["residual_fit"]["r2"],
                "training_time_sec": m1["training_time_sec"],
            } if m1 else None,
            "milestone2": {
                "final_random_omega_rmse": m2["active_learning"]["final_random_omega_rmse_mean"],
                "final_active_omega_rmse": m2["active_learning"]["final_active_omega_rmse_mean"],
                "active_improvement_pct": m2["active_learning"]["final_relative_diff_pct"],
                "raw_shifted_omega_rmse": m2["angular_representation"]["raw"]["shifted_2pi"]["omega_rmse"],
                "periodic_shifted_omega_rmse": m2["angular_representation"]["periodic"]["shifted_2pi"]["omega_rmse"],
                "total_runtime_sec": m2["total_runtime_sec"],
            } if m2 else None,
        }

    def get_all_artifacts(self) -> dict[str, Any]:
        """Return full parsed Milestone 1 & 2 artifacts for Research & Benchmarks."""
        m1_dir = self.project_root / "artifacts" / "milestone1_pendulum"
        m2_dir = self.project_root / "artifacts" / "milestone2"

        # Downsample training_history.csv to keep payload light while preserving curves.
        th_raw = self._read_csv(m1_dir / "training_history.csv", max_rows=3000)
        th_member0 = [r for r in th_raw if r.get("member_index") == 0]

        return {
            "is_historical": True,
            "milestone1": {
                "metrics": self._read_json(m1_dir / "metrics.json"),
                "summary_csv": self._read_csv(m1_dir / "summary_metrics.csv"),
                "horizon_csv": self._read_csv(m1_dir / "horizon_metrics.csv"),
                "per_trajectory_csv": self._read_csv(m1_dir / "per_trajectory_metrics.csv"),
                "training_history_member0": th_member0,
                "report_md": self._read_text(m1_dir / "experiment_report.md"),
            },
            "milestone2": {
                "metrics": self._read_json(m2_dir / "milestone2_metrics.json"),
                "active_learning_curves": self._read_csv(m2_dir / "active_learning_curves.csv"),
                "active_learning_summary": self._read_csv(m2_dir / "active_learning_summary.csv"),
                "angular_representation": self._read_csv(m2_dir / "angular_representation_comparison.csv"),
                "noise_robustness": self._read_csv(m2_dir / "noise_robustness_comparison.csv"),
                "generalization": self._read_csv(m2_dir / "generalization_results.csv"),
                "report_md": self._read_text(m2_dir / "milestone2_report.md"),
            },
        }
