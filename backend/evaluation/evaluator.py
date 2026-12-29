"""Independent three-system evaluator: Baseline vs Hybrid vs Ground Truth.

Produces quantitative metrics (JSON and CSV), diagnostic plots (PNG), and a
concise markdown experiment report generated exclusively from actual run outputs.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from backend.identification.system_identifier import SystemIdentifier, extract_acceleration_dataset
from backend.models.hybrid_model import HybridRolloutResult, HybridWorldModel
from backend.models.residual_network import SingleMemberHistory
from backend.simulator.pendulum import Trajectory

from .metrics import (
    ParameterErrorSummary,
    RegressionMetrics,
    compute_parameter_errors,
    compute_regression_metrics,
)


@dataclass(frozen=True)
class TrajectoryEvaluation:
    """Predictions and errors for a single test trajectory."""

    trajectory: Trajectory
    baseline_theta: np.ndarray
    baseline_omega: np.ndarray
    hybrid_rollout: HybridRolloutResult
    baseline_theta_metrics: RegressionMetrics
    baseline_omega_metrics: RegressionMetrics
    hybrid_theta_metrics: RegressionMetrics
    hybrid_omega_metrics: RegressionMetrics
    theta_within_2sigma_pct: float
    omega_within_2sigma_pct: float


@dataclass(frozen=True)
class EvaluationReport:
    """Complete evaluation summary comparing Systems A, B, and C."""

    metrics_dict: dict[str, object]
    trajectory_results: list[TrajectoryEvaluation]
    output_dir: Path


class WorldModelEvaluator:
    """Evaluates baseline (A) and hybrid (B) models against ground truth (C)."""

    def __init__(
        self,
        identifier: SystemIdentifier,
        hybrid_model: HybridWorldModel,
        horizons: Sequence[int] = (1, 10, 25, 50, 100, 200, 300),
    ) -> None:
        self.identifier = identifier
        self.hybrid_model = hybrid_model
        self.horizons = tuple(int(h) for h in horizons)

    def evaluate(
        self,
        test_trajectories: Sequence[Trajectory],
        histories: Sequence[SingleMemberHistory],
        training_time_sec: float,
        output_dir: str | Path,
        experiment_metadata: dict[str, object] | None = None,
        true_params_for_eval: dict[str, float] | None = None,
    ) -> EvaluationReport:
        """Run full quantitative evaluation, save CSV/JSON, plots, and report."""
        if not test_trajectories:
            raise ValueError("test_trajectories must be non-empty.")

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        traj_results: list[TrajectoryEvaluation] = []
        base_theta_all: list[np.ndarray] = []
        base_omega_all: list[np.ndarray] = []
        hyb_theta_all: list[np.ndarray] = []
        hyb_omega_all: list[np.ndarray] = []
        true_theta_all: list[np.ndarray] = []
        true_omega_all: list[np.ndarray] = []
        hyb_theta_std_all: list[np.ndarray] = []
        hyb_omega_std_all: list[np.ndarray] = []

        # One-step state prediction collectors.
        os_true_theta: list[float] = []
        os_true_omega: list[float] = []
        os_base_theta: list[float] = []
        os_base_omega: list[float] = []
        os_hyb_theta: list[float] = []
        os_hyb_omega: list[float] = []

        for traj in test_trajectories:
            b_th, b_om = self.identifier.rollout(
                initial_state=traj.initial_state,
                actions=traj.actions,
                dt=traj.dt,
                substeps=2,
            )
            h_res = self.hybrid_model.rollout(
                initial_state=traj.initial_state,
                actions=traj.actions,
                dt=traj.dt,
                substeps=2,
            )

            # Skip t=0 (exact initial condition) when scoring rollout errors.
            b_th_m = compute_regression_metrics(traj.theta[1:], b_th[1:])
            b_om_m = compute_regression_metrics(traj.omega[1:], b_om[1:])
            h_th_m = compute_regression_metrics(traj.theta[1:], h_res.theta[1:])
            h_om_m = compute_regression_metrics(traj.omega[1:], h_res.omega[1:])

            th_in_2s = float(
                np.mean(np.abs(traj.theta[1:] - h_res.theta[1:]) <= 2.0 * np.maximum(h_res.theta_std[1:], 1e-12))
                * 100.0
            )
            om_in_2s = float(
                np.mean(np.abs(traj.omega[1:] - h_res.omega[1:]) <= 2.0 * np.maximum(h_res.omega_std[1:], 1e-12))
                * 100.0
            )

            traj_results.append(
                TrajectoryEvaluation(
                    trajectory=traj,
                    baseline_theta=b_th,
                    baseline_omega=b_om,
                    hybrid_rollout=h_res,
                    baseline_theta_metrics=b_th_m,
                    baseline_omega_metrics=b_om_m,
                    hybrid_theta_metrics=h_th_m,
                    hybrid_omega_metrics=h_om_m,
                    theta_within_2sigma_pct=th_in_2s,
                    omega_within_2sigma_pct=om_in_2s,
                )
            )

            true_theta_all.append(traj.theta[1:])
            true_omega_all.append(traj.omega[1:])
            base_theta_all.append(b_th[1:])
            base_omega_all.append(b_om[1:])
            hyb_theta_all.append(h_res.theta[1:])
            hyb_omega_all.append(h_res.omega[1:])
            hyb_theta_std_all.append(h_res.theta_std[1:])
            hyb_omega_std_all.append(h_res.omega_std[1:])

            # Evaluate one-step predictions across the entire test trajectory (subsampled stride=2 for speed).
            for t in range(0, traj.num_steps, 2):
                state = np.array([traj.theta[t], traj.omega[t]], dtype=np.float64)
                act = float(traj.actions[t])
                b_next = self.identifier.predict_next_state(state, act, traj.dt, substeps=2)
                h_next, _ = self.hybrid_model.predict_next_state(state, act, traj.dt, substeps=2)

                os_true_theta.append(float(traj.theta[t + 1]))
                os_true_omega.append(float(traj.omega[t + 1]))
                os_base_theta.append(float(b_next[0]))
                os_base_omega.append(float(b_next[1]))
                os_hyb_theta.append(float(h_next[0]))
                os_hyb_omega.append(float(h_next[1]))

        # Aggregate rollout metrics across all test trajectories and timesteps.
        true_th_flat = np.concatenate(true_theta_all)
        true_om_flat = np.concatenate(true_omega_all)
        base_th_flat = np.concatenate(base_theta_all)
        base_om_flat = np.concatenate(base_omega_all)
        hyb_th_flat = np.concatenate(hyb_theta_all)
        hyb_om_flat = np.concatenate(hyb_omega_all)
        hyb_th_std_flat = np.concatenate(hyb_theta_std_all)
        hyb_om_std_flat = np.concatenate(hyb_omega_std_all)

        baseline_rollout_theta = compute_regression_metrics(true_th_flat, base_th_flat)
        baseline_rollout_omega = compute_regression_metrics(true_om_flat, base_om_flat)
        hybrid_rollout_theta = compute_regression_metrics(true_th_flat, hyb_th_flat)
        hybrid_rollout_omega = compute_regression_metrics(true_om_flat, hyb_om_flat)

        # Acceleration prediction metrics on test set.
        test_acc_ds = extract_acceleration_dataset(
            test_trajectories,
            diff_method=self.identifier.diff_method,
            use_midpoint=self.identifier.use_midpoint,
        )
        base_acc_pred = np.asarray(
            self.identifier.predict_acceleration(
                test_acc_ds.theta, test_acc_ds.omega, test_acc_ds.actions
            ),
            dtype=np.float64,
        )
        hyb_acc_pred, hyb_acc_std = self.hybrid_model.predict_acceleration(
            test_acc_ds.theta, test_acc_ds.omega, test_acc_ds.actions
        )
        true_residual = test_acc_ds.omega_dot - base_acc_pred
        pred_residual, pred_residual_std = self.hybrid_model.predict_residual(
            test_acc_ds.theta, test_acc_ds.omega, test_acc_ds.actions
        )

        baseline_acc_metrics = compute_regression_metrics(test_acc_ds.omega_dot, base_acc_pred)
        hybrid_acc_metrics = compute_regression_metrics(test_acc_ds.omega_dot, hyb_acc_pred)
        residual_metrics = compute_regression_metrics(true_residual, pred_residual)

        # One-step state metrics.
        os_base_th_m = compute_regression_metrics(np.array(os_true_theta), np.array(os_base_theta))
        os_base_om_m = compute_regression_metrics(np.array(os_true_omega), np.array(os_base_omega))
        os_hyb_th_m = compute_regression_metrics(np.array(os_true_theta), np.array(os_hyb_theta))
        os_hyb_om_m = compute_regression_metrics(np.array(os_true_omega), np.array(os_hyb_omega))

        # Multi-step horizon breakdown.
        max_len = min(tr.trajectory.num_steps for tr in traj_results)
        valid_horizons = sorted({h for h in self.horizons if 1 <= h <= max_len})
        if max_len not in valid_horizons:
            valid_horizons.append(max_len)

        horizon_rows: list[dict[str, float | int]] = []
        for h in valid_horizons:
            t_th = np.concatenate([tr.trajectory.theta[1 : h + 1] for tr in traj_results])
            t_om = np.concatenate([tr.trajectory.omega[1 : h + 1] for tr in traj_results])
            b_th_h = np.concatenate([tr.baseline_theta[1 : h + 1] for tr in traj_results])
            b_om_h = np.concatenate([tr.baseline_omega[1 : h + 1] for tr in traj_results])
            h_th_h = np.concatenate([tr.hybrid_rollout.theta[1 : h + 1] for tr in traj_results])
            h_om_h = np.concatenate([tr.hybrid_rollout.omega[1 : h + 1] for tr in traj_results])

            dt = test_trajectories[0].dt
            horizon_rows.append(
                {
                    "horizon_steps": h,
                    "horizon_sec": round(h * dt, 4),
                    "baseline_theta_mae": float(np.mean(np.abs(b_th_h - t_th))),
                    "baseline_theta_rmse": float(np.sqrt(np.mean((b_th_h - t_th) ** 2))),
                    "hybrid_theta_mae": float(np.mean(np.abs(h_th_h - t_th))),
                    "hybrid_theta_rmse": float(np.sqrt(np.mean((h_th_h - t_th) ** 2))),
                    "baseline_omega_mae": float(np.mean(np.abs(b_om_h - t_om))),
                    "baseline_omega_rmse": float(np.sqrt(np.mean((b_om_h - t_om) ** 2))),
                    "hybrid_omega_mae": float(np.mean(np.abs(h_om_h - t_om))),
                    "hybrid_omega_rmse": float(np.sqrt(np.mean((h_om_h - t_om) ** 2))),
                }
            )

        # Per-action-type breakdown.
        action_breakdown: dict[str, dict[str, float | int]] = {}
        action_types = sorted({tr.trajectory.action_type for tr in traj_results})
        for act_type in action_types:
            subset = [tr for tr in traj_results if tr.trajectory.action_type == act_type]
            t_th = np.concatenate([s.trajectory.theta[1:] for s in subset])
            t_om = np.concatenate([s.trajectory.omega[1:] for s in subset])
            b_th_s = np.concatenate([s.baseline_theta[1:] for s in subset])
            b_om_s = np.concatenate([s.baseline_omega[1:] for s in subset])
            h_th_s = np.concatenate([s.hybrid_rollout.theta[1:] for s in subset])
            h_om_s = np.concatenate([s.hybrid_rollout.omega[1:] for s in subset])
            action_breakdown[act_type] = {
                "count": len(subset),
                "baseline_theta_rmse": float(np.sqrt(np.mean((b_th_s - t_th) ** 2))),
                "hybrid_theta_rmse": float(np.sqrt(np.mean((h_th_s - t_th) ** 2))),
                "baseline_omega_rmse": float(np.sqrt(np.mean((b_om_s - t_om) ** 2))),
                "hybrid_omega_rmse": float(np.sqrt(np.mean((h_om_s - t_om) ** 2))),
            }

        # Relative improvements (% error reduction).
        def _reduction_pct(base_val: float, hyb_val: float) -> float:
            if base_val <= 1e-12:
                return 0.0
            return float(((base_val - hyb_val) / base_val) * 100.0)

        improvements = {
            "rollout_theta_mae_reduction_pct": _reduction_pct(
                baseline_rollout_theta.mae, hybrid_rollout_theta.mae
            ),
            "rollout_theta_rmse_reduction_pct": _reduction_pct(
                baseline_rollout_theta.rmse, hybrid_rollout_theta.rmse
            ),
            "rollout_omega_mae_reduction_pct": _reduction_pct(
                baseline_rollout_omega.mae, hybrid_rollout_omega.mae
            ),
            "rollout_omega_rmse_reduction_pct": _reduction_pct(
                baseline_rollout_omega.rmse, hybrid_rollout_omega.rmse
            ),
            "one_step_omega_rmse_reduction_pct": _reduction_pct(
                os_base_om_m.rmse, os_hyb_om_m.rmse
            ),
            "acceleration_rmse_reduction_pct": _reduction_pct(
                baseline_acc_metrics.rmse, hybrid_acc_metrics.rmse
            ),
        }

        param_eval: ParameterErrorSummary | None = None
        if true_params_for_eval is not None and self.identifier.params is not None:
            p = self.identifier.params
            param_eval = compute_parameter_errors(
                estimated_k=p.k,
                estimated_c=p.c,
                estimated_a=p.a,
                true_params=true_params_for_eval,
            )

        # Uncertainty calibration summary across all test rollout points.
        unc_theta_2s = float(
            np.mean(np.abs(true_th_flat - hyb_th_flat) <= 2.0 * np.maximum(hyb_th_std_flat, 1e-12))
            * 100.0
        )
        unc_omega_2s = float(
            np.mean(np.abs(true_om_flat - hyb_om_flat) <= 2.0 * np.maximum(hyb_om_std_flat, 1e-12))
            * 100.0
        )

        metrics_dict: dict[str, object] = {
            "experiment_metadata": experiment_metadata or {},
            "training_time_sec": float(training_time_sec),
            "ensemble_size": self.hybrid_model.residual_ensemble.size,
            "mlp_parameters_per_member": self.hybrid_model.residual_ensemble.parameter_count,
            "baseline_identified_params": (
                self.identifier.params.to_dict() if self.identifier.params else None
            ),
            "parameter_estimation_accuracy": param_eval.to_dict() if param_eval else None,
            "rollout_metrics": {
                "baseline_theta": baseline_rollout_theta.to_dict(),
                "hybrid_theta": hybrid_rollout_theta.to_dict(),
                "baseline_omega": baseline_rollout_omega.to_dict(),
                "hybrid_omega": hybrid_rollout_omega.to_dict(),
            },
            "one_step_metrics": {
                "baseline_theta": os_base_th_m.to_dict(),
                "hybrid_theta": os_hyb_th_m.to_dict(),
                "baseline_omega": os_base_om_m.to_dict(),
                "hybrid_omega": os_hyb_om_m.to_dict(),
            },
            "acceleration_metrics": {
                "baseline": baseline_acc_metrics.to_dict(),
                "hybrid": hybrid_acc_metrics.to_dict(),
                "residual_fit": residual_metrics.to_dict(),
                "mean_hybrid_acc_std": float(np.mean(hyb_acc_std)),
            },
            "uncertainty_calibration": {
                "mean_rollout_theta_std": float(np.mean(hyb_th_std_flat)),
                "mean_rollout_omega_std": float(np.mean(hyb_om_std_flat)),
                "theta_within_2sigma_pct": unc_theta_2s,
                "omega_within_2sigma_pct": unc_omega_2s,
            },
            "improvements": improvements,
            "horizon_metrics": horizon_rows,
            "per_action_type": action_breakdown,
        }

        # Persist JSON and CSV artifacts.
        self._save_json(out_path / "metrics.json", metrics_dict)
        self._save_summary_csv(out_path / "summary_metrics.csv", metrics_dict)
        self._save_per_trajectory_csv(out_path / "per_trajectory_metrics.csv", traj_results)
        self._save_horizon_csv(out_path / "horizon_metrics.csv", horizon_rows)
        self._save_training_history_csv(out_path / "training_history.csv", histories)

        # Generate plots.
        self._plot_state_rollouts(out_path, traj_results)
        self._plot_error_over_time(out_path, traj_results)
        self._plot_model_comparison(out_path, metrics_dict, horizon_rows, action_breakdown)
        self._plot_training_loss(out_path, histories)
        self._plot_residual_discovery(
            out_path=out_path,
            true_residual=true_residual,
            pred_residual=pred_residual,
            pred_residual_std=pred_residual_std,
            residual_metrics=residual_metrics,
            true_params_for_eval=true_params_for_eval,
        )

        # Write concise human-readable markdown report.
        self._write_experiment_report(out_path / "experiment_report.md", metrics_dict)

        return EvaluationReport(
            metrics_dict=metrics_dict,
            trajectory_results=traj_results,
            output_dir=out_path,
        )

    @staticmethod
    def _save_json(path: Path, data: dict[str, object]) -> None:
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def _save_summary_csv(path: Path, metrics: dict[str, object]) -> None:
        rollout = metrics["rollout_metrics"]  # type: ignore[index]
        one_step = metrics["one_step_metrics"]  # type: ignore[index]
        acc = metrics["acceleration_metrics"]  # type: ignore[index]

        rows = [
            ("rollout_theta", "MAE", rollout["baseline_theta"]["mae"], rollout["hybrid_theta"]["mae"]),
            ("rollout_theta", "RMSE", rollout["baseline_theta"]["rmse"], rollout["hybrid_theta"]["rmse"]),
            ("rollout_theta", "R2", rollout["baseline_theta"]["r2"], rollout["hybrid_theta"]["r2"]),
            ("rollout_omega", "MAE", rollout["baseline_omega"]["mae"], rollout["hybrid_omega"]["mae"]),
            ("rollout_omega", "RMSE", rollout["baseline_omega"]["rmse"], rollout["hybrid_omega"]["rmse"]),
            ("rollout_omega", "R2", rollout["baseline_omega"]["r2"], rollout["hybrid_omega"]["r2"]),
            ("one_step_theta", "MAE", one_step["baseline_theta"]["mae"], one_step["hybrid_theta"]["mae"]),
            ("one_step_theta", "RMSE", one_step["baseline_theta"]["rmse"], one_step["hybrid_theta"]["rmse"]),
            ("one_step_omega", "MAE", one_step["baseline_omega"]["mae"], one_step["hybrid_omega"]["mae"]),
            ("one_step_omega", "RMSE", one_step["baseline_omega"]["rmse"], one_step["hybrid_omega"]["rmse"]),
            ("acceleration", "MAE", acc["baseline"]["mae"], acc["hybrid"]["mae"]),
            ("acceleration", "RMSE", acc["baseline"]["rmse"], acc["hybrid"]["rmse"]),
            ("acceleration", "R2", acc["baseline"]["r2"], acc["hybrid"]["r2"]),
        ]
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["category", "metric", "baseline", "hybrid", "reduction_pct"])
            for cat, met, b_val, h_val in rows:
                b_f = float(b_val)
                h_f = float(h_val)
                red = ((b_f - h_f) / b_f * 100.0) if (met != "R2" and b_f > 1e-12) else float("nan")
                writer.writerow([cat, met, f"{b_f:.8f}", f"{h_f:.8f}", f"{red:.2f}" if not np.isnan(red) else ""])

    @staticmethod
    def _save_per_trajectory_csv(
        path: Path,
        results: Sequence[TrajectoryEvaluation],
    ) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "trajectory_id",
                    "action_type",
                    "num_steps",
                    "baseline_theta_mae",
                    "baseline_theta_rmse",
                    "hybrid_theta_mae",
                    "hybrid_theta_rmse",
                    "baseline_omega_mae",
                    "baseline_omega_rmse",
                    "hybrid_omega_mae",
                    "hybrid_omega_rmse",
                    "theta_within_2sigma_pct",
                    "omega_within_2sigma_pct",
                ]
            )
            for r in results:
                writer.writerow(
                    [
                        r.trajectory.trajectory_id,
                        r.trajectory.action_type,
                        r.trajectory.num_steps,
                        f"{r.baseline_theta_metrics.mae:.6f}",
                        f"{r.baseline_theta_metrics.rmse:.6f}",
                        f"{r.hybrid_theta_metrics.mae:.6f}",
                        f"{r.hybrid_theta_metrics.rmse:.6f}",
                        f"{r.baseline_omega_metrics.mae:.6f}",
                        f"{r.baseline_omega_metrics.rmse:.6f}",
                        f"{r.hybrid_omega_metrics.mae:.6f}",
                        f"{r.hybrid_omega_metrics.rmse:.6f}",
                        f"{r.theta_within_2sigma_pct:.2f}",
                        f"{r.omega_within_2sigma_pct:.2f}",
                    ]
                )

    @staticmethod
    def _save_horizon_csv(path: Path, rows: Sequence[dict[str, float | int]]) -> None:
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _save_training_history_csv(
        path: Path,
        histories: Sequence[SingleMemberHistory],
    ) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["member_index", "seed", "epoch", "train_loss", "val_loss", "is_best_epoch"])
            for h in histories:
                for ep_idx, (tr_l, va_l) in enumerate(zip(h.train_losses, h.val_losses), start=1):
                    writer.writerow(
                        [h.member_index, h.seed, ep_idx, f"{tr_l:.8f}", f"{va_l:.8f}", int(ep_idx == h.best_epoch)]
                    )

    @staticmethod
    def _select_representative_trajectories(
        results: Sequence[TrajectoryEvaluation],
        max_plots: int = 4,
    ) -> list[TrajectoryEvaluation]:
        selected: list[TrajectoryEvaluation] = []
        seen_types: set[str] = set()
        for r in results:
            if r.trajectory.action_type not in seen_types:
                selected.append(r)
                seen_types.add(r.trajectory.action_type)
            if len(selected) >= max_plots:
                return selected
        for r in results:
            if r not in selected:
                selected.append(r)
            if len(selected) >= max_plots:
                break
        return selected

    def _plot_state_rollouts(
        self,
        out_path: Path,
        results: Sequence[TrajectoryEvaluation],
    ) -> None:
        reps = self._select_representative_trajectories(results, max_plots=4)
        n = len(reps)
        rows = 2 if n > 2 else 1
        cols = 2 if n > 1 else 1

        for state_name, ylabel, filename in (
            ("theta", "Angular Position θ (rad)", "position_actual_vs_predicted.png"),
            ("omega", "Angular Velocity ω (rad/s)", "velocity_actual_vs_predicted.png"),
        ):
            fig, axes = plt.subplots(rows, cols, figsize=(13, 4.2 * rows), sharex=True)
            axes_flat = np.atleast_1d(axes).ravel()

            for ax, r in zip(axes_flat, reps):
                t = r.trajectory.times
                if state_name == "theta":
                    gt = r.trajectory.theta
                    base = r.baseline_theta
                    hyb = r.hybrid_rollout.theta
                    std = r.hybrid_rollout.theta_std
                    b_rmse = r.baseline_theta_metrics.rmse
                    h_rmse = r.hybrid_theta_metrics.rmse
                else:
                    gt = r.trajectory.omega
                    base = r.baseline_omega
                    hyb = r.hybrid_rollout.omega
                    std = r.hybrid_rollout.omega_std
                    b_rmse = r.baseline_omega_metrics.rmse
                    h_rmse = r.hybrid_omega_metrics.rmse

                ax.plot(t, gt, color="#111827", linewidth=2.0, label="Actual Simulator (GT)")
                ax.plot(t, base, color="#dc2626", linestyle="--", linewidth=1.6, label=f"Baseline (RMSE={b_rmse:.3f})")
                ax.plot(t, hyb, color="#2563eb", linestyle="-", linewidth=1.6, alpha=0.9, label=f"Hybrid (RMSE={h_rmse:.3f})")
                if np.max(std) > 0.0:
                    ax.fill_between(t, hyb - 2.0 * std, hyb + 2.0 * std, color="#3b82f6", alpha=0.18, label="Hybrid ±2σ")
                ax.set_title(f"{r.trajectory.trajectory_id} ({r.trajectory.action_type})", fontsize=10, fontweight="bold")
                ax.set_ylabel(ylabel)
                ax.set_xlabel("Time (s)")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8, loc="best")

            for ax in axes_flat[n:]:
                ax.set_visible(False)

            fig.suptitle(f"Multi-Step Rollout: Actual vs Predicted {state_name.capitalize()}", fontsize=13, fontweight="bold")
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            fig.savefig(out_path / filename, dpi=150)
            plt.close(fig)

    @staticmethod
    def _plot_error_over_time(
        out_path: Path,
        results: Sequence[TrajectoryEvaluation],
    ) -> None:
        min_len = min(len(r.trajectory.times) for r in results)
        t = results[0].trajectory.times[:min_len]

        b_th_err = np.stack([np.abs(r.baseline_theta[:min_len] - r.trajectory.theta[:min_len]) for r in results])
        h_th_err = np.stack([np.abs(r.hybrid_rollout.theta[:min_len] - r.trajectory.theta[:min_len]) for r in results])
        b_om_err = np.stack([np.abs(r.baseline_omega[:min_len] - r.trajectory.omega[:min_len]) for r in results])
        h_om_err = np.stack([np.abs(r.hybrid_rollout.omega[:min_len] - r.trajectory.omega[:min_len]) for r in results])

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for ax, b_err, h_err, title, ylabel in (
            (axes[0], b_th_err, h_th_err, "Angular Position Error Over Time", "Mean |θ_pred − θ_true| (rad)"),
            (axes[1], b_om_err, h_om_err, "Angular Velocity Error Over Time", "Mean |ω_pred − ω_true| (rad/s)"),
        ):
            b_mean, b_std = b_err.mean(axis=0), b_err.std(axis=0)
            h_mean, h_std = h_err.mean(axis=0), h_err.std(axis=0)

            ax.plot(t, b_mean, color="#dc2626", linewidth=2.0, label="Baseline Mean Abs Error")
            ax.fill_between(t, np.maximum(0.0, b_mean - b_std), b_mean + b_std, color="#dc2626", alpha=0.14)
            ax.plot(t, h_mean, color="#2563eb", linewidth=2.0, label="Hybrid Mean Abs Error")
            ax.fill_between(t, np.maximum(0.0, h_mean - h_std), h_mean + h_std, color="#2563eb", alpha=0.18)

            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel("Rollout Time (s)")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=9)

        fig.suptitle(f"Absolute Rollout Error Across {len(results)} Test Trajectories (Mean ± 1σ)", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(out_path / "prediction_error_over_time.png", dpi=150)
        plt.close(fig)

    @staticmethod
    def _plot_model_comparison(
        out_path: Path,
        metrics: dict[str, object],
        horizon_rows: Sequence[dict[str, float | int]],
        action_breakdown: dict[str, dict[str, float | int]],
    ) -> None:
        rollout = metrics["rollout_metrics"]  # type: ignore[index]
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

        # Panel 1: Overall MAE/RMSE bar comparison
        labels = ["θ MAE", "θ RMSE", "ω MAE", "ω RMSE"]
        base_vals = [
            rollout["baseline_theta"]["mae"],
            rollout["baseline_theta"]["rmse"],
            rollout["baseline_omega"]["mae"],
            rollout["baseline_omega"]["rmse"],
        ]
        hyb_vals = [
            rollout["hybrid_theta"]["mae"],
            rollout["hybrid_theta"]["rmse"],
            rollout["hybrid_omega"]["mae"],
            rollout["hybrid_omega"]["rmse"],
        ]
        x = np.arange(len(labels))
        width = 0.36
        b1 = axes[0].bar(x - width / 2, base_vals, width, label="Baseline", color="#dc2626", alpha=0.88)
        b2 = axes[0].bar(x + width / 2, hyb_vals, width, label="Hybrid", color="#2563eb", alpha=0.88)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels)
        axes[0].set_ylabel("Error (rad or rad/s)")
        axes[0].set_title("Overall Test Rollout Metrics", fontweight="bold")
        axes[0].grid(True, axis="y", alpha=0.3)
        axes[0].legend(fontsize=9)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                axes[0].text(bar.get_x() + bar.get_width() / 2, h, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

        # Panel 2: Multi-step horizon curve (omega RMSE)
        hs = [float(r["horizon_sec"]) for r in horizon_rows]
        b_h = [float(r["baseline_omega_rmse"]) for r in horizon_rows]
        h_h = [float(r["hybrid_omega_rmse"]) for r in horizon_rows]
        axes[1].plot(hs, b_h, "o--", color="#dc2626", linewidth=2.0, label="Baseline ω RMSE")
        axes[1].plot(hs, h_h, "o-", color="#2563eb", linewidth=2.0, label="Hybrid ω RMSE")
        axes[1].set_xlabel("Prediction Horizon (s)")
        axes[1].set_ylabel("ω RMSE (rad/s)")
        axes[1].set_title("Error vs Prediction Horizon", fontweight="bold")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=9)

        # Panel 3: Per-action-type omega RMSE
        act_names = list(action_breakdown.keys())
        xa = np.arange(len(act_names))
        b_act = [float(action_breakdown[k]["baseline_omega_rmse"]) for k in act_names]
        h_act = [float(action_breakdown[k]["hybrid_omega_rmse"]) for k in act_names]
        axes[2].bar(xa - width / 2, b_act, width, label="Baseline", color="#dc2626", alpha=0.88)
        axes[2].bar(xa + width / 2, h_act, width, label="Hybrid", color="#2563eb", alpha=0.88)
        axes[2].set_xticks(xa)
        axes[2].set_xticklabels(act_names, rotation=20, ha="right", fontsize=8.5)
        axes[2].set_ylabel("ω RMSE (rad/s)")
        axes[2].set_title("Generalization by Action Sequence", fontweight="bold")
        axes[2].grid(True, axis="y", alpha=0.3)
        axes[2].legend(fontsize=9)

        fig.suptitle("Baseline vs Hybrid World Model Performance", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(out_path / "baseline_vs_hybrid_comparison.png", dpi=150)
        plt.close(fig)

    @staticmethod
    def _plot_training_loss(
        out_path: Path,
        histories: Sequence[SingleMemberHistory],
    ) -> None:
        fig, ax = plt.subplots(figsize=(9, 5))
        for h in histories:
            epochs = np.arange(1, len(h.train_losses) + 1)
            ax.plot(epochs, h.train_losses, color="#2563eb", alpha=0.28, linewidth=1.1)
            ax.plot(epochs, h.val_losses, color="#dc2626", alpha=0.28, linewidth=1.1, linestyle="--")
            ax.scatter(
                [h.best_epoch],
                [h.best_val_loss],
                color="#dc2626",
                s=24,
                zorder=5,
                alpha=0.75,
            )

        # Overlay legend proxies and mean curve up to minimum completed epoch.
        min_ep = min(len(h.train_losses) for h in histories)
        ep_common = np.arange(1, min_ep + 1)
        mean_train = np.mean([h.train_losses[:min_ep] for h in histories], axis=0)
        mean_val = np.mean([h.val_losses[:min_ep] for h in histories], axis=0)
        ax.plot(ep_common, mean_train, color="#1d4ed8", linewidth=2.3, label="Train MSE (mean)")
        ax.plot(ep_common, mean_val, color="#b91c1c", linewidth=2.3, linestyle="--", label="Validation MSE (mean)")
        ax.scatter([], [], color="#dc2626", s=24, label="Best checkpoint epoch")

        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Normalized Residual MSE Loss (log scale)")
        ax.set_title(f"Residual MLP Ensemble Training Curves ({len(histories)} members)", fontweight="bold")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(out_path / "training_and_validation_loss.png", dpi=150)
        plt.close(fig)

    def _plot_residual_discovery(
        self,
        out_path: Path,
        true_residual: np.ndarray,
        pred_residual: np.ndarray,
        pred_residual_std: np.ndarray,
        residual_metrics: RegressionMetrics,
        true_params_for_eval: dict[str, float] | None,
    ) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        # Left panel: parity plot on unseen test residual targets.
        axes[0].scatter(
            true_residual,
            pred_residual,
            s=8,
            alpha=0.3,
            color="#2563eb",
            edgecolors="none",
        )
        lo = float(min(np.min(true_residual), np.min(pred_residual)))
        hi = float(max(np.max(true_residual), np.max(pred_residual)))
        axes[0].plot([lo, hi], [lo, hi], color="#111827", linestyle="--", linewidth=1.6, label="Ideal y = x")
        axes[0].set_xlabel("Actual Unexplained Residual (rad/s²)")
        axes[0].set_ylabel("MLP Predicted Residual (rad/s²)")
        axes[0].set_title(
            f"Test Residual Fit (R²={residual_metrics.r2:.4f}, RMSE={residual_metrics.rmse:.4f})",
            fontweight="bold",
        )
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=9)

        # Right panel: slice at theta=0, u=0 vs angular velocity omega.
        omega_grid = np.linspace(-4.5, 4.5, 240)
        zeros = np.zeros_like(omega_grid)
        nn_mean, nn_std = self.hybrid_model.predict_residual(zeros, omega_grid, zeros)

        axes[1].plot(omega_grid, nn_mean, color="#2563eb", linewidth=2.2, label="Learned Neural Residual (θ=0, u=0)")
        if np.max(nn_std) > 0.0:
            axes[1].fill_between(
                omega_grid,
                nn_mean - 2.0 * nn_std,
                nn_mean + 2.0 * nn_std,
                color="#3b82f6",
                alpha=0.2,
                label="Ensemble ±2σ",
            )

        if true_params_for_eval is not None and self.identifier.params is not None:
            p = self.identifier.params
            c_true = float(true_params_for_eval["c"])
            q_true = float(true_params_for_eval["q"])
            true_missing = (p.c - c_true) * omega_grid - q_true * omega_grid * np.abs(omega_grid)
            axes[1].plot(
                omega_grid,
                true_missing,
                color="#111827",
                linestyle="--",
                linewidth=1.9,
                label="True Missing Physics: (ĉ−c)ω − qω|ω|",
            )
            pure_drag = -q_true * omega_grid * np.abs(omega_grid)
            axes[1].plot(
                omega_grid,
                pure_drag,
                color="#6b7280",
                linestyle=":",
                linewidth=1.4,
                label="Pure Drag Term: −qω|ω|",
            )

        axes[1].set_xlabel("Angular Velocity ω (rad/s)")
        axes[1].set_ylabel("Residual Acceleration (rad/s²)")
        axes[1].set_title("Discovered Nonlinear Drag Law", fontweight="bold")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=8.5, loc="best")

        fig.suptitle("Residual Network Physics Discovery (Test Set)", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(out_path / "residual_drag_discovery.png", dpi=150)
        plt.close(fig)

    @staticmethod
    def _write_experiment_report(path: Path, metrics: dict[str, object]) -> None:
        rollout = metrics["rollout_metrics"]  # type: ignore[index]
        one_step = metrics["one_step_metrics"]  # type: ignore[index]
        acc = metrics["acceleration_metrics"]  # type: ignore[index]
        imp = metrics["improvements"]  # type: ignore[index]
        param_eval = metrics.get("parameter_estimation_accuracy")
        meta = metrics.get("experiment_metadata", {})
        unc = metrics["uncertainty_calibration"]  # type: ignore[index]
        env = meta.get("environment", {}) if isinstance(meta, dict) else {}

        lines = [
            "# WORLDMODEL Milestone 1 — Experiment Report",
            "",
            f"- **Device:** `{env.get('device_used', 'unknown')}`"
            + (f" ({env.get('gpu_name')}, {env.get('gpu_memory_mb')} MB)" if env.get("gpu_name") else ""),
            f"- **Total training time:** `{metrics['training_time_sec']:.2f} s`",
            f"- **Residual MLP ensemble size:** `{metrics['ensemble_size']}` ({metrics['mlp_parameters_per_member']} trainable params/member)",
            "",
            "## 1. System Identification (Baseline Linear-Damping Model)",
            "",
        ]

        if isinstance(param_eval, dict):
            tp = param_eval["true_params"]
            ep = param_eval["estimated_params"]
            ae = param_eval["abs_errors"]
            re_pct = param_eval["rel_errors_pct"]
            lines.extend(
                [
                    "| Parameter | True | Estimated | Abs Error | Rel Error (%) |",
                    "|---|---:|---:|---:|---:|",
                    f"| `k` (gravity/length) | {tp['k']:.4f} | {ep['k']:.4f} | {ae['k']:.4f} | {re_pct['k']:.2f}% |",
                    f"| `c` (linear damping) | {tp['c']:.4f} | {ep['c']:.4f} | {ae['c']:.4f} | {re_pct['c']:.2f}% |",
                    f"| `a` (actuator gain) | {tp['a']:.4f} | {ep['a']:.4f} | {ae['a']:.4f} | {re_pct['a']:.2f}% |",
                    "",
                    f"> Note: The true nonlinear drag term `{param_eval['omitted_term']}` "
                    f"(`q = {param_eval['omitted_parameter_value']:.4f}`) is intentionally omitted from the baseline, "
                    "causing the least-squares estimate of `c` to absorb part of the quadratic drag as a biased effective linear damping.",
                    "",
                ]
            )

        lines.extend(
            [
                "## 2. Test Set Performance: Baseline vs Hybrid",
                "",
                "| Evaluation | Metric | Baseline (A) | Hybrid (B) | Error Reduction |",
                "|---|---|---:|---:|---:|",
                f"| Full rollout θ (rad) | MAE | {rollout['baseline_theta']['mae']:.5f} | {rollout['hybrid_theta']['mae']:.5f} | {imp['rollout_theta_mae_reduction_pct']:.1f}% |",
                f"| Full rollout θ (rad) | RMSE | {rollout['baseline_theta']['rmse']:.5f} | {rollout['hybrid_theta']['rmse']:.5f} | {imp['rollout_theta_rmse_reduction_pct']:.1f}% |",
                f"| Full rollout ω (rad/s) | MAE | {rollout['baseline_omega']['mae']:.5f} | {rollout['hybrid_omega']['mae']:.5f} | {imp['rollout_omega_mae_reduction_pct']:.1f}% |",
                f"| Full rollout ω (rad/s) | RMSE | {rollout['baseline_omega']['rmse']:.5f} | {rollout['hybrid_omega']['rmse']:.5f} | {imp['rollout_omega_rmse_reduction_pct']:.1f}% |",
                f"| One-step θ (rad) | RMSE | {one_step['baseline_theta']['rmse']:.6f} | {one_step['hybrid_theta']['rmse']:.6f} | — |",
                f"| One-step ω (rad/s) | RMSE | {one_step['baseline_omega']['rmse']:.6f} | {one_step['hybrid_omega']['rmse']:.6f} | {imp['one_step_omega_rmse_reduction_pct']:.1f}% |",
                f"| Acceleration ω' (rad/s²) | RMSE | {acc['baseline']['rmse']:.5f} | {acc['hybrid']['rmse']:.5f} | {imp['acceleration_rmse_reduction_pct']:.1f}% |",
                f"| Acceleration residual fit | R² | — | {acc['residual_fit']['r2']:.5f} | — |",
                "",
                "## 3. Uncertainty Calibration (Ensemble ±2σ)",
                "",
                f"- Position θ coverage within ±2σ: `{unc['theta_within_2sigma_pct']:.1f}%` (mean σ = `{unc['mean_rollout_theta_std']:.5f} rad`)",
                f"- Velocity ω coverage within ±2σ: `{unc['omega_within_2sigma_pct']:.1f}%` (mean σ = `{unc['mean_rollout_omega_std']:.5f} rad/s`)",
                "",
                "## 4. Generalization by Test Action Sequence",
                "",
                "| Action Type | Count | Baseline ω RMSE | Hybrid ω RMSE |",
                "|---|---:|---:|---:|",
            ]
        )

        action_bd = metrics["per_action_type"]  # type: ignore[index]
        for act_name, vals in action_bd.items():
            lines.append(
                f"| `{act_name}` | {vals['count']} | {vals['baseline_omega_rmse']:.5f} | {vals['hybrid_omega_rmse']:.5f} |"
            )

        lines.extend(
            [
                "",
                "## 5. Generated Artifacts",
                "",
                "- `metrics.json`, `summary_metrics.csv`, `per_trajectory_metrics.csv`, `horizon_metrics.csv`, `training_history.csv`",
                "- `position_actual_vs_predicted.png`, `velocity_actual_vs_predicted.png`, `prediction_error_over_time.png`",
                "- `baseline_vs_hybrid_comparison.png`, `training_and_validation_loss.png`, `residual_drag_discovery.png`",
                "- `model_checkpoint.pt`",
                "",
            ]
        )

        path.write_text("\n".join(lines), encoding="utf-8")
