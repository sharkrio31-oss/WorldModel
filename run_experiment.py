"""CLI entrypoint to run the WORLDMODEL Milestone 1 experiment."""

from __future__ import annotations

import argparse

from backend.experiments.experiment_runner import ExperimentConfig, run_milestone1_experiment

# Reference hidden parameters used to construct the environment and evaluate
# parameter estimation accuracy strictly AFTER training. Never passed to any
# system identification or neural network training component.
_SIMULATOR_GROUND_TRUTH_PARAMS = {
    "k": 9.81,
    "c": 0.25,
    "a": 1.50,
    "q": 0.60,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run WORLDMODEL Milestone 1: Damped Pendulum Hybrid World Model."
    )
    parser.add_argument("--run-name", type=str, default="milestone1_pendulum")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--train-trajs", type=int, default=40)
    parser.add_argument("--val-trajs", type=int, default=10)
    parser.add_argument("--test-trajs", type=int, default=15)
    parser.add_argument("--max-epochs", type=int, default=250)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--activation", type=str, choices=["tanh", "relu"], default="tanh")
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(
        run_name=args.run_name,
        seed=args.seed,
        dt=args.dt,
        episode_duration_sec=args.duration,
        num_train_trajectories=args.train_trajs,
        num_val_trajectories=args.val_trajs,
        num_test_trajectories=args.test_trajs,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        ensemble_size=args.ensemble_size,
        activation=args.activation,
        observation_noise_std=args.noise_std,
        prefer_cuda=not args.cpu,
    )

    print(f"Running WORLDMODEL experiment '{cfg.run_name}' (seed={cfg.seed})...")
    report = run_milestone1_experiment(
        config=cfg,
        true_params_for_eval=_SIMULATOR_GROUND_TRUTH_PARAMS,
    )

    m = report.metrics_dict
    rollout = m["rollout_metrics"]  # type: ignore[index]
    one_step = m["one_step_metrics"]  # type: ignore[index]
    acc = m["acceleration_metrics"]  # type: ignore[index]
    imp = m["improvements"]  # type: ignore[index]
    param_eval = m["parameter_estimation_accuracy"]  # type: ignore[index]

    print("\n=== Experiment Complete ===")
    print(f"Artifacts saved to: {report.output_dir.resolve()}")
    print(f"Training time:      {m['training_time_sec']:.2f} s")
    print(f"Baseline params:    k={param_eval['estimated_params']['k']:.4f} (true {param_eval['true_params']['k']:.4f}, err {param_eval['rel_errors_pct']['k']:.2f}%), "
          f"c={param_eval['estimated_params']['c']:.4f} (true {param_eval['true_params']['c']:.4f}, err {param_eval['rel_errors_pct']['c']:.2f}%), "
          f"a={param_eval['estimated_params']['a']:.4f} (true {param_eval['true_params']['a']:.4f}, err {param_eval['rel_errors_pct']['a']:.2f}%)")
    print(f"Rollout theta RMSE: Baseline={rollout['baseline_theta']['rmse']:.5f} rad | Hybrid={rollout['hybrid_theta']['rmse']:.5f} rad ({imp['rollout_theta_rmse_reduction_pct']:.1f}% reduction)")
    print(f"Rollout omega RMSE: Baseline={rollout['baseline_omega']['rmse']:.5f} rad/s | Hybrid={rollout['hybrid_omega']['rmse']:.5f} rad/s ({imp['rollout_omega_rmse_reduction_pct']:.1f}% reduction)")
    print(f"One-step omega RMSE: Baseline={one_step['baseline_omega']['rmse']:.6f} rad/s | Hybrid={one_step['hybrid_omega']['rmse']:.6f} rad/s")
    print(f"Acceleration RMSE:  Baseline={acc['baseline']['rmse']:.5f} | Hybrid={acc['hybrid']['rmse']:.5f} ({imp['acceleration_rmse_reduction_pct']:.1f}% reduction)")
    print(f"Residual fit R^2:   {acc['residual_fit']['r2']:.5f}")


if __name__ == "__main__":
    main()
