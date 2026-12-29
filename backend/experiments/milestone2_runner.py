"""Milestone 2 experiment suite: Active Learning, Representation, Generalization, Noise.

All ground-truth physical parameter dicts are held strictly inside the runner
and evaluator layers — never passed to system identification, residual network
training, or active experiment selectors.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from backend.active_learning.loop import (
    ActiveLearningConfig,
    RoundRecord,
    TrialResult,
    compute_interactions_to_target,
    run_active_learning_trial,
)
from backend.evaluation.metrics import compute_parameter_errors, compute_regression_metrics
from backend.evaluation.milestone2_evaluator import generate_milestone2_artifacts
from backend.experiments.dataset_generator import (
    DatasetConfig,
    _generate_action_sequence,
    generate_dataset_split,
)
from backend.identification.system_identifier import (
    DiffMethod,
    SystemIdentifier,
    extract_acceleration_dataset,
)
from backend.models.hybrid_model import HybridWorldModel
from backend.models.residual_network import (
    FeatureMode,
    ResidualTrainingConfig,
    train_residual_ensemble,
)
from backend.simulator.pendulum import DampedPendulumEnv, Trajectory
from backend.utils.reproducibility import collect_environment_info, select_device, set_global_seed

# Ground-truth hidden parameter configurations (strictly isolated from learners).
PENDULUM_CONFIGS: dict[str, dict[str, float]] = {
    "nominal": {"k": 9.81, "c": 0.25, "a": 1.50, "q": 0.60},
    "heavy_damped": {"k": 7.50, "c": 0.55, "a": 1.20, "q": 0.95},
    "light_fast": {"k": 14.00, "c": 0.10, "a": 2.10, "q": 0.35},
    "high_drag": {"k": 9.81, "c": 0.15, "a": 1.50, "q": 1.40},
}


@dataclass(frozen=True)
class Milestone2Config:
    """Master configuration for all Milestone 2 experiments."""

    run_name: str = "milestone2"
    seeds: tuple[int, ...] = (42, 101, 202)
    dt: float = 0.02
    substeps: int = 4
    al_episode_duration_sec: float = 3.5
    al_num_initial: int = 4
    al_num_rounds: int = 8
    al_num_candidates: int = 36
    al_max_torque: float = 5.0
    al_rms_penalty: float = 0.03
    al_peak_penalty: float = 0.01
    al_jerk_penalty: float = 0.005
    noise_levels: tuple[float, ...] = (0.0, 0.005, 0.02, 0.05)
    noise_methods: tuple[DiffMethod, ...] = ("forward", "savitzky_golay", "weak_form")
    ensemble_size: int = 5
    sweep_ensemble_size: int = 3
    hidden_dims: tuple[int, ...] = (64, 64)
    learning_rate: float = 2.5e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 100
    patience: int = 16
    prefer_cuda: bool = True
    experiments_dir: str = "experiments"
    artifacts_dir: str = "artifacts"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["seeds"] = list(self.seeds)
        data["noise_levels"] = list(self.noise_levels)
        data["noise_methods"] = list(self.noise_methods)
        data["hidden_dims"] = list(self.hidden_dims)
        return data


def _generate_custom_trajectories(
    env: DampedPendulumEnv,
    count: int,
    duration_sec: float,
    dt: float,
    theta_range: tuple[float, float],
    omega_range: tuple[float, float],
    action_types: tuple[str, ...],
    max_torque: float,
    seed: int,
    prefix: str,
    is_test: bool = False,
) -> tuple[list[Trajectory], list[Trajectory]]:
    rng = np.random.default_rng(seed)
    num_steps = int(round(duration_sec / dt))
    obs_list: list[Trajectory] = []
    gt_list: list[Trajectory] = []

    for i in range(count):
        act_type = action_types[i % len(action_types)]
        theta0 = float(rng.uniform(*theta_range))
        omega0 = float(rng.uniform(*omega_range))
        if act_type == "multi_rev":
            # Strong sustained oscillating/biased drive pushing pendulum past multiple revolutions.
            t = np.arange(num_steps, dtype=np.float64) * dt
            direction = -1.0 if (i % 2 == 1) else 1.0
            actions = direction * (0.85 * max_torque + 0.55 * max_torque * np.sin(2.0 * np.pi * 0.45 * t))
            actions = np.clip(actions, -1.4 * max_torque, 1.4 * max_torque)
            omega0 = direction * float(rng.uniform(3.5, 5.5))
        else:
            actions = _generate_action_sequence(
                action_type=act_type,
                num_steps=num_steps,
                dt=dt,
                max_torque=max_torque,
                rng=rng,
                is_test=is_test,
            )
        obs_t, gt_t = env.rollout_with_ground_truth(
            initial_state=(theta0, omega0),
            actions=actions,
            trajectory_id=f"{prefix}_{i:03d}_{act_type}",
            action_type=act_type,
        )
        obs_list.append(obs_t)
        gt_list.append(gt_t)
    return obs_list, gt_list


def _evaluate_rollout_metrics(
    model: HybridWorldModel,
    eval_trajs: Sequence[Trajectory],
) -> dict[str, float]:
    true_th: list[np.ndarray] = []
    true_om: list[np.ndarray] = []
    pred_th: list[np.ndarray] = []
    pred_om: list[np.ndarray] = []
    os_true_om: list[float] = []
    os_pred_om: list[float] = []

    for traj in eval_trajs:
        h_res = model.rollout(traj.initial_state, traj.actions, dt=traj.dt, substeps=2)
        true_th.append(traj.theta[1:])
        true_om.append(traj.omega[1:])
        pred_th.append(h_res.theta[1:])
        pred_om.append(h_res.omega[1:])
        for t in range(0, traj.num_steps, 4):
            state = np.array([traj.theta[t], traj.omega[t]], dtype=np.float64)
            nxt, _ = model.predict_next_state(state, float(traj.actions[t]), traj.dt, substeps=2)
            os_true_om.append(float(traj.omega[t + 1]))
            os_pred_om.append(float(nxt[1]))

    th_m = compute_regression_metrics(np.concatenate(true_th), np.concatenate(pred_th))
    om_m = compute_regression_metrics(np.concatenate(true_om), np.concatenate(pred_om))
    os_om_m = compute_regression_metrics(np.asarray(os_true_om), np.asarray(os_pred_om))
    return {
        "theta_mae": th_m.mae,
        "theta_rmse": th_m.rmse,
        "omega_mae": om_m.mae,
        "omega_rmse": om_m.rmse,
        "one_step_omega_rmse": os_om_m.rmse,
    }


def _train_model(
    train_trajs: Sequence[Trajectory],
    val_trajs: Sequence[Trajectory],
    diff_method: DiffMethod,
    feature_mode: FeatureMode,
    train_cfg: ResidualTrainingConfig,
    device: torch.device,
) -> tuple[HybridWorldModel, float]:
    identifier = SystemIdentifier(diff_method=diff_method, use_midpoint=True)
    identifier.fit(train_trajs)

    tr_ds = extract_acceleration_dataset(train_trajs, diff_method=diff_method, use_midpoint=True)
    va_ds = extract_acceleration_dataset(val_trajs, diff_method=diff_method, use_midpoint=True)
    tr_res = tr_ds.omega_dot - identifier.predict_acceleration(tr_ds.theta, tr_ds.omega, tr_ds.actions)
    va_res = va_ds.omega_dot - identifier.predict_acceleration(va_ds.theta, va_ds.omega, va_ds.actions)

    cfg = ResidualTrainingConfig(
        hidden_dims=train_cfg.hidden_dims,
        activation=train_cfg.activation,
        learning_rate=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
        batch_size=train_cfg.batch_size,
        max_epochs=train_cfg.max_epochs,
        patience=train_cfg.patience,
        ensemble_size=train_cfg.ensemble_size,
        feature_mode=feature_mode,
        seed=train_cfg.seed,
        prefer_cuda=train_cfg.prefer_cuda,
    )
    res = train_residual_ensemble(
        x_train=tr_ds.features,
        y_train=tr_res,
        x_val=va_ds.features,
        y_val=va_res,
        config=cfg,
        device=device,
    )
    return HybridWorldModel(identifier=identifier, residual_ensemble=res.ensemble), res.total_training_time_sec


def _run_active_vs_random(
    cfg: Milestone2Config,
    device: torch.device,
) -> tuple[dict[str, Any], list[RoundRecord], TrialResult | None]:
    print("\n[1/4] Running Active vs Random Learning Comparison...", flush=True)
    nominal_env = DampedPendulumEnv(
        dt=cfg.dt,
        substeps=cfg.substeps,
        _hidden_params=PENDULUM_CONFIGS["nominal"],
    )

    al_cfg = ActiveLearningConfig(
        dt=cfg.dt,
        episode_duration_sec=cfg.al_episode_duration_sec,
        num_initial_trajectories=cfg.al_num_initial,
        num_rounds=cfg.al_num_rounds,
        max_torque=cfg.al_max_torque,
        num_candidates=cfg.al_num_candidates,
        candidate_horizon_steps=120,
        rms_penalty_weight=cfg.al_rms_penalty,
        peak_penalty_weight=cfg.al_peak_penalty,
        jerk_penalty_weight=cfg.al_jerk_penalty,
        feature_mode="periodic",
    )
    train_cfg = ResidualTrainingConfig(
        hidden_dims=cfg.hidden_dims,
        activation="tanh",
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        batch_size=cfg.batch_size,
        max_epochs=cfg.max_epochs,
        patience=cfg.patience,
        ensemble_size=cfg.ensemble_size,
        feature_mode="periodic",
        prefer_cuda=cfg.prefer_cuda,
    )

    all_records: list[RoundRecord] = []
    efficiency_rows: list[dict[str, Any]] = []
    sample_active_trial: TrialResult | None = None

    for seed in cfg.seeds:
        # Modest low-excitation initial dataset so active exploration has meaningful headroom.
        init_train, _ = _generate_custom_trajectories(
            env=nominal_env,
            count=cfg.al_num_initial,
            duration_sec=cfg.al_episode_duration_sec,
            dt=cfg.dt,
            theta_range=(-1.2, 1.2),
            omega_range=(-1.2, 1.2),
            action_types=("zero", "sine", "step", "sine"),
            max_torque=1.8,
            seed=seed + 1000,
            prefix=f"init_s{seed}",
        )
        val_trajs, _ = _generate_custom_trajectories(
            env=nominal_env,
            count=6,
            duration_sec=cfg.al_episode_duration_sec,
            dt=cfg.dt,
            theta_range=(-np.pi, np.pi),
            omega_range=(-2.5, 2.5),
            action_types=("zero", "sine", "multisine", "step", "random_pwc"),
            max_torque=cfg.al_max_torque,
            seed=seed + 2000,
            prefix=f"val_s{seed}",
        )
        eval_trajs, _ = _generate_custom_trajectories(
            env=nominal_env,
            count=12,
            duration_sec=cfg.al_episode_duration_sec,
            dt=cfg.dt,
            theta_range=(-np.pi, np.pi),
            omega_range=(-3.0, 3.0),
            action_types=("chirp", "square", "impulse_pulse", "multisine"),
            max_torque=cfg.al_max_torque,
            seed=seed + 3000,
            prefix=f"eval_s{seed}",
            is_test=True,
        )

        for strategy in ("random", "active"):
            t0 = time.perf_counter()
            trial = run_active_learning_trial(
                strategy=strategy,
                initial_train=init_train,
                val_trajectories=val_trajs,
                eval_trajectories=eval_trajs,
                env=nominal_env,
                al_config=al_cfg,
                train_config=train_cfg,
                seed=seed,
                device=device,
            )
            elapsed = time.perf_counter() - t0
            all_records.extend(trial.rounds)
            final = trial.rounds[-1]
            print(
                f"  seed={seed} | {strategy:6s} | initial ω RMSE={trial.rounds[0].rollout_omega_rmse:.4f} "
                f"-> final ω RMSE={final.rollout_omega_rmse:.4f} ({elapsed:.1f}s)",
                flush=True,
            )

            eff: dict[str, Any] = {"seed": seed, "strategy": strategy}
            for thr in al_cfg.target_omega_rmse_thresholds:
                eff[f"steps_to_{thr}"] = compute_interactions_to_target(trial.rounds, thr)["steps"]
                eff[f"trajs_to_{thr}"] = compute_interactions_to_target(trial.rounds, thr)["trajectories"]
            efficiency_rows.append(eff)

            if strategy == "active" and sample_active_trial is None:
                sample_active_trial = trial

    # Aggregate mean/std curves by (strategy, round_idx).
    curve_summary: dict[str, list[dict[str, float]]] = {"random": [], "active": []}
    for strategy in ("random", "active"):
        for r_idx in range(cfg.al_num_rounds + 1):
            subset = [r for r in all_records if r.strategy == strategy and r.round_idx == r_idx]
            curve_summary[strategy].append(
                {
                    "round_idx": r_idx,
                    "num_train_trajs": subset[0].num_train_trajs,
                    "num_train_steps": subset[0].num_train_steps,
                    "omega_rmse_mean": float(np.mean([r.rollout_omega_rmse for r in subset])),
                    "omega_rmse_std": float(np.std([r.rollout_omega_rmse for r in subset])),
                    "theta_rmse_mean": float(np.mean([r.rollout_theta_rmse for r in subset])),
                    "theta_rmse_std": float(np.std([r.rollout_theta_rmse for r in subset])),
                    "one_step_omega_rmse_mean": float(np.mean([r.one_step_omega_rmse for r in subset])),
                    "one_step_omega_rmse_std": float(np.std([r.one_step_omega_rmse for r in subset])),
                    "selected_torque_rms_mean": (
                        float(np.mean([r.selected_torque_rms for r in subset if r.selected_torque_rms is not None]))
                        if any(r.selected_torque_rms is not None for r in subset)
                        else float("nan")
                    ),
                }
            )

    rand_final = curve_summary["random"][-1]["omega_rmse_mean"]
    act_final = curve_summary["active"][-1]["omega_rmse_mean"]
    rand_mid = curve_summary["random"][cfg.al_num_rounds // 2]["omega_rmse_mean"]
    act_mid = curve_summary["active"][cfg.al_num_rounds // 2]["omega_rmse_mean"]

    summary = {
        "config": al_cfg.to_dict(),
        "seeds": list(cfg.seeds),
        "curve_summary": curve_summary,
        "efficiency": efficiency_rows,
        "final_random_omega_rmse_mean": rand_final,
        "final_active_omega_rmse_mean": act_final,
        "final_relative_diff_pct": float(((rand_final - act_final) / max(rand_final, 1e-12)) * 100.0),
        "mid_random_omega_rmse_mean": rand_mid,
        "mid_active_omega_rmse_mean": act_mid,
        "mid_relative_diff_pct": float(((rand_mid - act_mid) / max(rand_mid, 1e-12)) * 100.0),
        "mean_selected_torque_rms_random": float(
            np.mean([r.selected_torque_rms for r in all_records if r.strategy == "random" and r.selected_torque_rms is not None])
        ),
        "mean_selected_torque_rms_active": float(
            np.mean([r.selected_torque_rms for r in all_records if r.strategy == "active" and r.selected_torque_rms is not None])
        ),
    }
    return summary, all_records, sample_active_trial


def _run_angular_representation_comparison(
    cfg: Milestone2Config,
    device: torch.device,
) -> tuple[dict[str, Any], HybridWorldModel, dict[str, Any]]:
    print("\n[2/4] Running Angular Representation Comparison (raw vs periodic)...", flush=True)
    nominal_env = DampedPendulumEnv(
        dt=cfg.dt,
        substeps=cfg.substeps,
        _hidden_params=PENDULUM_CONFIGS["nominal"],
    )
    ds_cfg = DatasetConfig(
        dt=cfg.dt,
        episode_duration_sec=5.0,
        num_train_trajectories=25,
        num_val_trajectories=8,
        num_test_trajectories=10,
        max_torque=cfg.al_max_torque,
        seed=4040,
    )
    split = generate_dataset_split(nominal_env, ds_cfg)

    # Shifted exact physical states (+2*pi and -2*pi).
    shifted_test: list[Trajectory] = []
    for i, tr in enumerate(split.test):
        shift = 2.0 * np.pi if i % 2 == 0 else -2.0 * np.pi
        shifted_test.append(
            Trajectory(
                trajectory_id=f"shifted_{i:02d}_{tr.action_type}",
                action_type=tr.action_type,
                times=tr.times.copy(),
                theta=tr.theta + shift,
                omega=tr.omega.copy(),
                actions=tr.actions.copy(),
                dt=tr.dt,
            )
        )

    # Multi-revolution strongly driven trajectories.
    multi_rev_test, _ = _generate_custom_trajectories(
        env=nominal_env,
        count=8,
        duration_sec=5.0,
        dt=cfg.dt,
        theta_range=(-np.pi, np.pi),
        omega_range=(3.0, 5.0),
        action_types=("multi_rev",),
        max_torque=cfg.al_max_torque,
        seed=4099,
        prefix="multirev",
    )

    train_cfg = ResidualTrainingConfig(
        hidden_dims=cfg.hidden_dims,
        activation="tanh",
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        batch_size=cfg.batch_size,
        max_epochs=150,
        patience=20,
        ensemble_size=cfg.ensemble_size,
        seed=cfg.seeds[0],
        prefer_cuda=cfg.prefer_cuda,
    )

    results: dict[str, Any] = {}
    models: dict[str, HybridWorldModel] = {}
    for mode in ("raw", "periodic"):
        model, t_sec = _train_model(
            train_trajs=split.train,
            val_trajs=split.val,
            diff_method="forward",
            feature_mode=mode,
            train_cfg=train_cfg,
            device=device,
        )
        models[mode] = model
        in_range = _evaluate_rollout_metrics(model, split.test)
        shifted = _evaluate_rollout_metrics(model, shifted_test)
        multi_rev = _evaluate_rollout_metrics(model, multi_rev_test)
        results[mode] = {
            "training_time_sec": t_sec,
            "input_dim": model.residual_ensemble.input_dim,
            "in_range": in_range,
            "shifted_2pi": shifted,
            "multi_revolution": multi_rev,
        }
        print(
            f"  mode={mode:8s} | in_range ω RMSE={in_range['omega_rmse']:.5f} | "
            f"shifted ±2π ω RMSE={shifted['omega_rmse']:.5f} | multi_rev ω RMSE={multi_rev['omega_rmse']:.5f}",
            flush=True,
        )

    # Capture a representative multi-revolution rollout trace for plotting.
    rep_traj = multi_rev_test[0]
    raw_roll = models["raw"].rollout(rep_traj.initial_state, rep_traj.actions, rep_traj.dt, substeps=2)
    per_roll = models["periodic"].rollout(rep_traj.initial_state, rep_traj.actions, rep_traj.dt, substeps=2)
    rep_plot_data = {
        "times": rep_traj.times,
        "gt_theta": rep_traj.theta,
        "gt_omega": rep_traj.omega,
        "raw_theta": raw_roll.theta,
        "raw_omega": raw_roll.omega,
        "periodic_theta": per_roll.theta,
        "periodic_omega": per_roll.omega,
        "trajectory_id": rep_traj.trajectory_id,
    }
    return results, models["periodic"], rep_plot_data


def _run_cross_parameter_generalization(
    cfg: Milestone2Config,
    nominal_model: HybridWorldModel,
    device: torch.device,
) -> dict[str, Any]:
    print("\n[3/4] Running Cross-Parameter Generalization (3 Scenarios)...", flush=True)
    results: dict[str, Any] = {"scenarios": {}}

    # Scenario 1: Same physical parameters, unfamiliar action sequences.
    nom_env = DampedPendulumEnv(dt=cfg.dt, substeps=cfg.substeps, _hidden_params=PENDULUM_CONFIGS["nominal"])
    unfamiliar_test, _ = _generate_custom_trajectories(
        env=nom_env,
        count=10,
        duration_sec=5.0,
        dt=cfg.dt,
        theta_range=(-np.pi, np.pi),
        omega_range=(-3.0, 3.0),
        action_types=("chirp", "square", "impulse_pulse", "multi_rev"),
        max_torque=cfg.al_max_torque,
        seed=5100,
        prefix="scen1",
        is_test=True,
    )
    scen1_m = _evaluate_rollout_metrics(nominal_model, unfamiliar_test)
    results["scenarios"]["scenario1_same_params_unseen_actions"] = {
        "nominal": scen1_m,
    }
    print(
        f"  Scenario 1 (nominal, unseen actions): θ RMSE={scen1_m['theta_rmse']:.5f}, ω RMSE={scen1_m['omega_rmse']:.5f}",
        flush=True,
    )

    scen2_results: dict[str, Any] = {}
    scen3_results: dict[str, Any] = {}

    cal_train_cfg = ResidualTrainingConfig(
        hidden_dims=cfg.hidden_dims,
        activation="tanh",
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        batch_size=cfg.batch_size,
        max_epochs=cfg.max_epochs,
        patience=cfg.patience,
        ensemble_size=cfg.sweep_ensemble_size,
        feature_mode="periodic",
        seed=cfg.seeds[0],
        prefer_cuda=cfg.prefer_cuda,
    )

    for name, params in PENDULUM_CONFIGS.items():
        if name == "nominal":
            continue
        env = DampedPendulumEnv(dt=cfg.dt, substeps=cfg.substeps, _hidden_params=params)
        cal_train, _ = _generate_custom_trajectories(
            env=env,
            count=6,
            duration_sec=4.0,
            dt=cfg.dt,
            theta_range=(-np.pi, np.pi),
            omega_range=(-3.0, 3.0),
            action_types=("zero", "sine", "multisine", "step", "random_pwc"),
            max_torque=cfg.al_max_torque,
            seed=5200 + abs(hash(name)) % 500,
            prefix=f"cal_{name}",
        )
        cal_val, _ = _generate_custom_trajectories(
            env=env,
            count=2,
            duration_sec=4.0,
            dt=cfg.dt,
            theta_range=(-np.pi, np.pi),
            omega_range=(-2.5, 2.5),
            action_types=("sine", "multisine"),
            max_torque=cfg.al_max_torque,
            seed=5700 + abs(hash(name)) % 500,
            prefix=f"calval_{name}",
        )
        eval_set, _ = _generate_custom_trajectories(
            env=env,
            count=8,
            duration_sec=4.0,
            dt=cfg.dt,
            theta_range=(-np.pi, np.pi),
            omega_range=(-3.0, 3.0),
            action_types=("chirp", "square", "impulse_pulse", "multisine"),
            max_torque=cfg.al_max_torque,
            seed=6100 + abs(hash(name)) % 500,
            prefix=f"eval_{name}",
            is_test=True,
        )

        # Scenario 3: Zero-shot nominal model WITHOUT calibration.
        zero_shot_m = _evaluate_rollout_metrics(nominal_model, eval_set)
        scen3_results[name] = {
            "true_params": dict(params),
            "zero_shot_metrics": zero_shot_m,
        }

        # Scenario 2a: Baseline re-identified only (no NN retraining).
        cal_id = SystemIdentifier(diff_method="forward", use_midpoint=True)
        cal_bp = cal_id.fit(cal_train)
        base_th, base_om, t_th, t_om = [], [], [], []
        for tr in eval_set:
            bth, bom = cal_id.rollout(tr.initial_state, tr.actions, dt=tr.dt, substeps=2)
            base_th.append(bth[1:])
            base_om.append(bom[1:])
            t_th.append(tr.theta[1:])
            t_om.append(tr.omega[1:])
        base_only_m = {
            "theta_rmse": compute_regression_metrics(np.concatenate(t_th), np.concatenate(base_th)).rmse,
            "omega_rmse": compute_regression_metrics(np.concatenate(t_om), np.concatenate(base_om)).rmse,
        }

        # Scenario 2b: Full parameter-specific calibration (baseline refit + residual retrain).
        cal_model, cal_t = _train_model(
            train_trajs=cal_train,
            val_trajs=cal_val,
            diff_method="forward",
            feature_mode="periodic",
            train_cfg=cal_train_cfg,
            device=device,
        )
        cal_m = _evaluate_rollout_metrics(cal_model, eval_set)
        param_err = compute_parameter_errors(cal_bp.k, cal_bp.c, cal_bp.a, params)
        scen2_results[name] = {
            "true_params": dict(params),
            "calibration_trajectories": len(cal_train),
            "baseline_reid_only": base_only_m,
            "calibrated_hybrid": cal_m,
            "training_time_sec": cal_t,
            "param_errors": param_err.to_dict(),
        }
        print(
            f"  {name:12s} | zero-shot ω RMSE={zero_shot_m['omega_rmse']:.4f} | "
            f"baseline-reid={base_only_m['omega_rmse']:.4f} | calibrated-hybrid={cal_m['omega_rmse']:.4f}",
            flush=True,
        )

    results["scenarios"]["scenario2_different_params_with_calibration"] = scen2_results
    results["scenarios"]["scenario3_different_params_without_calibration"] = scen3_results
    return results


def _run_noise_robustness_sweep(
    cfg: Milestone2Config,
    device: torch.device,
) -> dict[str, Any]:
    print("\n[4/4] Running Sensor Noise Robustness Sweep...", flush=True)
    nominal_params = PENDULUM_CONFIGS["nominal"]
    results: list[dict[str, Any]] = []

    train_cfg = ResidualTrainingConfig(
        hidden_dims=cfg.hidden_dims,
        activation="tanh",
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        batch_size=cfg.batch_size,
        max_epochs=cfg.max_epochs,
        patience=cfg.patience,
        ensemble_size=cfg.sweep_ensemble_size,
        feature_mode="periodic",
        seed=cfg.seeds[0],
        prefer_cuda=cfg.prefer_cuda,
    )

    # Generate ONE shared clean ground-truth test set for apples-to-apples scoring.
    clean_env = DampedPendulumEnv(dt=cfg.dt, substeps=cfg.substeps, observation_noise_std=0.0, _hidden_params=nominal_params)
    _, clean_test_gt = _generate_custom_trajectories(
        env=clean_env,
        count=10,
        duration_sec=4.5,
        dt=cfg.dt,
        theta_range=(-np.pi, np.pi),
        omega_range=(-3.0, 3.0),
        action_types=("chirp", "square", "impulse_pulse", "multisine"),
        max_torque=cfg.al_max_torque,
        seed=7100,
        prefix="noise_test",
        is_test=True,
    )

    for noise_std in cfg.noise_levels:
        noisy_env = DampedPendulumEnv(
            dt=cfg.dt,
            substeps=cfg.substeps,
            observation_noise_std=noise_std,
            seed=7200 + int(noise_std * 10000),
            _hidden_params=nominal_params,
        )
        noisy_train, _ = _generate_custom_trajectories(
            env=noisy_env,
            count=20,
            duration_sec=4.5,
            dt=cfg.dt,
            theta_range=(-np.pi, np.pi),
            omega_range=(-3.0, 3.0),
            action_types=("zero", "sine", "multisine", "step", "random_pwc"),
            max_torque=cfg.al_max_torque,
            seed=7300,
            prefix=f"ntrain_{noise_std}",
        )
        noisy_val, _ = _generate_custom_trajectories(
            env=noisy_env,
            count=5,
            duration_sec=4.5,
            dt=cfg.dt,
            theta_range=(-np.pi, np.pi),
            omega_range=(-2.5, 2.5),
            action_types=("zero", "sine", "multisine", "step", "random_pwc"),
            max_torque=cfg.al_max_torque,
            seed=7400,
            prefix=f"nval_{noise_std}",
        )

        for method in cfg.noise_methods:
            model, t_sec = _train_model(
                train_trajs=noisy_train,
                val_trajs=noisy_val,
                diff_method=method,
                feature_mode="periodic",
                train_cfg=train_cfg,
                device=device,
            )
            # Score strictly against clean ground-truth states.
            eval_m = _evaluate_rollout_metrics(model, clean_test_gt)
            bp = model.baseline_params
            param_err = compute_parameter_errors(bp.k, bp.c, bp.a, nominal_params)
            row = {
                "noise_std": noise_std,
                "method": method,
                "theta_rmse": eval_m["theta_rmse"],
                "omega_rmse": eval_m["omega_rmse"],
                "one_step_omega_rmse": eval_m["one_step_omega_rmse"],
                "k_est": bp.k,
                "k_rel_err_pct": param_err.rel_errors_pct["k"],
                "a_est": bp.a,
                "a_rel_err_pct": param_err.rel_errors_pct["a"],
                "c_est": bp.c,
                "training_time_sec": t_sec,
            }
            results.append(row)
            print(
                f"  noise={noise_std:.3f} | {method:14s} | clean ω RMSE={eval_m['omega_rmse']:.5f} | "
                f"k err={param_err.rel_errors_pct['k']:.2f}% | a err={param_err.rel_errors_pct['a']:.2f}%",
                flush=True,
            )

    return {"noise_levels": list(cfg.noise_levels), "methods": list(cfg.noise_methods), "rows": results}


def run_milestone2_suite(cfg: Milestone2Config | None = None) -> dict[str, Any]:
    """Execute the full Milestone 2 suite and save all metrics, checkpoints, and plots."""
    config = cfg if cfg is not None else Milestone2Config()
    set_global_seed(config.seeds[0])
    device = select_device(prefer_cuda=config.prefer_cuda)
    env_info = collect_environment_info(device)

    out_dir = Path(config.artifacts_dir) / config.run_name
    exp_dir = Path(config.experiments_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    suite_t0 = time.perf_counter()

    al_summary, al_records, sample_active_trial = _run_active_vs_random(config, device)
    rep_summary, nominal_periodic_model, rep_plot_data = _run_angular_representation_comparison(config, device)
    gen_summary = _run_cross_parameter_generalization(config, nominal_periodic_model, device)
    noise_summary = _run_noise_robustness_sweep(config, device)

    total_time = time.perf_counter() - suite_t0

    # Save Milestone 2 periodic model checkpoint (never overwrites Milestone 1 checkpoint!).
    nominal_periodic_model.save(out_dir / "milestone2_periodic_checkpoint.pt")
    if sample_active_trial is not None:
        sample_active_trial.final_model.save(out_dir / "milestone2_active_checkpoint.pt")

    full_results: dict[str, Any] = {
        "config": config.to_dict(),
        "environment": env_info,
        "total_runtime_sec": total_time,
        "active_learning": al_summary,
        "angular_representation": rep_summary,
        "generalization": gen_summary,
        "noise_robustness": noise_summary,
    }

    with (exp_dir / f"{config.run_name}_config.json").open("w", encoding="utf-8") as f:
        json.dump({"config": config.to_dict(), "environment": env_info}, f, indent=2)

    generate_milestone2_artifacts(
        output_dir=out_dir,
        metrics=full_results,
        al_records=al_records,
        sample_active_trial=sample_active_trial,
        rep_plot_data=rep_plot_data,
    )
    print(f"\n=== Milestone 2 Suite Complete in {total_time:.1f}s ===", flush=True)
    print(f"Artifacts saved to: {out_dir.resolve()}", flush=True)
    return full_results
