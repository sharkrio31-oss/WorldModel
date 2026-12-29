"""Tests for evaluation metrics and artifact generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from backend.evaluation.evaluator import WorldModelEvaluator
from backend.evaluation.metrics import compute_parameter_errors, compute_regression_metrics
from backend.experiments.dataset_generator import DatasetConfig, generate_dataset_split
from backend.identification.system_identifier import SystemIdentifier, extract_acceleration_dataset
from backend.models.hybrid_model import HybridWorldModel
from backend.models.residual_network import ResidualTrainingConfig, train_residual_ensemble
from backend.simulator.pendulum import DampedPendulumEnv


def test_regression_metrics() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 2.5, 2.5, 4.0])
    m = compute_regression_metrics(y_true, y_pred)
    assert np.isclose(m.mae, 0.25)
    assert np.isclose(m.rmse, np.sqrt(0.125))
    assert np.isclose(m.max_abs_error, 0.5)
    assert 0.8 < m.r2 < 1.0


def test_parameter_error_summary() -> None:
    summary = compute_parameter_errors(
        estimated_k=9.80,
        estimated_c=0.50,
        estimated_a=1.50,
        true_params={"k": 9.81, "c": 0.25, "a": 1.50, "q": 0.60},
    )
    assert np.isclose(summary.abs_errors["k"], 0.01)
    assert np.isclose(summary.rel_errors_pct["c"], 100.0)
    assert np.isclose(summary.abs_errors["a"], 0.0)
    assert summary.omitted_parameter_value == 0.60


def test_evaluator_generates_expected_artifacts(tmp_path: Path) -> None:
    true_params = {"k": 9.81, "c": 0.25, "a": 1.50, "q": 0.60}
    env = DampedPendulumEnv(dt=0.02, _hidden_params=true_params)
    cfg = DatasetConfig(
        dt=0.02,
        episode_duration_sec=1.0,
        num_train_trajectories=5,
        num_val_trajectories=2,
        num_test_trajectories=3,
        seed=3,
    )
    split = generate_dataset_split(env, cfg)

    identifier = SystemIdentifier()
    identifier.fit(split.train)
    tr_ds = extract_acceleration_dataset(split.train)
    va_ds = extract_acceleration_dataset(split.val)
    tr_res = tr_ds.omega_dot - identifier.predict_acceleration(tr_ds.theta, tr_ds.omega, tr_ds.actions)
    va_res = va_ds.omega_dot - identifier.predict_acceleration(va_ds.theta, va_ds.omega, va_ds.actions)

    train_res = train_residual_ensemble(
        tr_ds.features,
        tr_res,
        va_ds.features,
        va_res,
        ResidualTrainingConfig(
            hidden_dims=(16, 16),
            max_epochs=5,
            patience=5,
            ensemble_size=2,
            prefer_cuda=False,
        ),
        device=torch.device("cpu"),
    )
    hybrid = HybridWorldModel(identifier, train_res.ensemble)
    evaluator = WorldModelEvaluator(identifier, hybrid, horizons=(1, 10, 25))
    report = evaluator.evaluate(
        test_trajectories=split.test,
        histories=train_res.histories,
        training_time_sec=train_res.total_training_time_sec,
        output_dir=tmp_path,
        true_params_for_eval=true_params,
    )

    expected_files = [
        "metrics.json",
        "summary_metrics.csv",
        "per_trajectory_metrics.csv",
        "horizon_metrics.csv",
        "training_history.csv",
        "experiment_report.md",
        "position_actual_vs_predicted.png",
        "velocity_actual_vs_predicted.png",
        "prediction_error_over_time.png",
        "baseline_vs_hybrid_comparison.png",
        "training_and_validation_loss.png",
        "residual_drag_discovery.png",
    ]
    for name in expected_files:
        assert (report.output_dir / name).exists(), f"Missing artifact: {name}"
