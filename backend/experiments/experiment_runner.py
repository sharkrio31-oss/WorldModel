"""End-to-end Milestone 1 experiment orchestration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from backend.evaluation.evaluator import EvaluationReport, WorldModelEvaluator
from backend.experiments.dataset_generator import DatasetConfig, generate_dataset_split
from backend.identification.system_identifier import (
    DiffMethod,
    SystemIdentifier,
    extract_acceleration_dataset,
)
from backend.models.hybrid_model import HybridWorldModel
from backend.models.residual_network import ResidualTrainingConfig, train_residual_ensemble
from backend.simulator.pendulum import DampedPendulumEnv
from backend.utils.reproducibility import collect_environment_info, select_device, set_global_seed


@dataclass(frozen=True)
class ExperimentConfig:
    """Full reproducible configuration for a WORLDMODEL experiment."""

    run_name: str = "milestone1_pendulum"
    seed: int = 42
    dt: float = 0.02
    substeps: int = 4
    observation_noise_std: float = 0.0
    episode_duration_sec: float = 6.0
    num_train_trajectories: int = 40
    num_val_trajectories: int = 10
    num_test_trajectories: int = 15
    max_torque: float = 5.0
    diff_method: DiffMethod = "forward"
    use_midpoint: bool = True
    hidden_dims: tuple[int, ...] = (64, 64)
    activation: str = "tanh"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 250
    patience: int = 25
    ensemble_size: int = 5
    prefer_cuda: bool = True
    experiments_dir: str = "experiments"
    artifacts_dir: str = "artifacts"

    def to_dict(self) -> dict[str, object]:
        """Serialize configuration to a JSON-friendly dictionary."""
        data = asdict(self)
        data["hidden_dims"] = list(self.hidden_dims)
        return data


def run_milestone1_experiment(
    config: ExperimentConfig | None = None,
    true_params_for_eval: dict[str, float] | None = None,
) -> EvaluationReport:
    """Execute simulation, identification, residual training, and evaluation.

    Note: ``true_params_for_eval`` is strictly isolated from the learning
    pipeline — it is only passed to ``WorldModelEvaluator`` for computing
    parameter estimation accuracy and diagnostic physics plots.
    """
    cfg = config if config is not None else ExperimentConfig()
    set_global_seed(cfg.seed)
    device = select_device(prefer_cuda=cfg.prefer_cuda)
    env_info = collect_environment_info(device)

    # 1. Create hidden physics environment (learning system never sees true params).
    env = DampedPendulumEnv(
        dt=cfg.dt,
        substeps=cfg.substeps,
        observation_noise_std=cfg.observation_noise_std,
        seed=cfg.seed,
        _hidden_params=true_params_for_eval,
    )

    # 2. Generate trajectory-separated datasets with unseen test action types.
    dataset_cfg = DatasetConfig(
        dt=cfg.dt,
        episode_duration_sec=cfg.episode_duration_sec,
        num_train_trajectories=cfg.num_train_trajectories,
        num_val_trajectories=cfg.num_val_trajectories,
        num_test_trajectories=cfg.num_test_trajectories,
        max_torque=cfg.max_torque,
        seed=cfg.seed + 100,
    )
    split = generate_dataset_split(env=env, config=dataset_cfg)

    # 3. Fit mathematical baseline system identifier (k, c, a) via least squares.
    identifier = SystemIdentifier(
        diff_method=cfg.diff_method,
        use_midpoint=cfg.use_midpoint,
    )
    identified_params = identifier.fit(split.train)

    # 4. Build residual learning dataset strictly from train & val trajectories.
    train_acc_ds = extract_acceleration_dataset(
        split.train,
        diff_method=cfg.diff_method,
        use_midpoint=cfg.use_midpoint,
    )
    val_acc_ds = extract_acceleration_dataset(
        split.val,
        diff_method=cfg.diff_method,
        use_midpoint=cfg.use_midpoint,
    )

    train_base_acc = identifier.predict_acceleration(
        train_acc_ds.theta, train_acc_ds.omega, train_acc_ds.actions
    )
    val_base_acc = identifier.predict_acceleration(
        val_acc_ds.theta, val_acc_ds.omega, val_acc_ds.actions
    )

    train_residual_target = train_acc_ds.omega_dot - train_base_acc
    val_residual_target = val_acc_ds.omega_dot - val_base_acc

    # 5. Train PyTorch residual MLP ensemble with early stopping.
    train_cfg = ResidualTrainingConfig(
        hidden_dims=cfg.hidden_dims,
        activation=cfg.activation,  # type: ignore[arg-type]
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        batch_size=cfg.batch_size,
        max_epochs=cfg.max_epochs,
        patience=cfg.patience,
        ensemble_size=cfg.ensemble_size,
        seed=cfg.seed,
        prefer_cuda=cfg.prefer_cuda,
    )
    train_result = train_residual_ensemble(
        x_train=train_acc_ds.features,
        y_train=train_residual_target,
        x_val=val_acc_ds.features,
        y_val=val_residual_target,
        config=train_cfg,
        device=device,
    )

    # 6. Assemble hybrid world model and save checkpoint.
    hybrid_model = HybridWorldModel(
        identifier=identifier,
        residual_ensemble=train_result.ensemble,
    )

    artifacts_dir = Path(cfg.artifacts_dir) / cfg.run_name
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir = Path(cfg.experiments_dir)
    experiments_dir.mkdir(parents=True, exist_ok=True)

    hybrid_model.save(artifacts_dir / "model_checkpoint.pt")

    metadata: dict[str, object] = {
        "experiment_config": cfg.to_dict(),
        "dataset_config": dataset_cfg.to_dict(),
        "dataset_summary": split.summary(),
        "training_config": train_cfg.to_dict(),
        "environment": env_info,
        "identified_baseline_summary": identified_params.to_dict(),
    }
    config_log_path = experiments_dir / f"{cfg.run_name}_config.json"
    with config_log_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # 7. Run independent three-system evaluation (Baseline vs Hybrid vs GT).
    evaluator = WorldModelEvaluator(
        identifier=identifier,
        hybrid_model=hybrid_model,
    )
    report = evaluator.evaluate(
        test_trajectories=split.test,
        histories=train_result.histories,
        training_time_sec=train_result.total_training_time_sec,
        output_dir=artifacts_dir,
        experiment_metadata=metadata,
        true_params_for_eval=true_params_for_eval,
    )
    return report
