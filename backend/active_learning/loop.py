"""Active learning loop for fair random vs uncertainty-guided comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Sequence

import numpy as np
import torch

from backend.evaluation.metrics import compute_regression_metrics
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
from backend.utils.reproducibility import select_device

from .strategies import (
    RandomExperimentSelector,
    SelectionResult,
    UncertaintyGuidedSelector,
)

StrategyName = Literal["random", "active"]


@dataclass(frozen=True)
class ActiveLearningConfig:
    """Configuration shared identically by random and active learning trials."""

    dt: float = 0.02
    episode_duration_sec: float = 4.0
    num_initial_trajectories: int = 4
    num_rounds: int = 10
    max_torque: float = 5.0
    num_candidates: int = 36
    candidate_horizon_steps: int | None = 120
    rms_penalty_weight: float = 0.03
    peak_penalty_weight: float = 0.01
    jerk_penalty_weight: float = 0.005
    diff_method: DiffMethod = "forward"
    use_midpoint: bool = True
    feature_mode: FeatureMode = "periodic"
    target_omega_rmse_thresholds: tuple[float, ...] = (0.15, 0.08, 0.04, 0.02)

    @property
    def steps_per_episode(self) -> int:
        return int(round(self.episode_duration_sec / self.dt))

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["target_omega_rmse_thresholds"] = list(self.target_omega_rmse_thresholds)
        data["steps_per_episode"] = self.steps_per_episode
        return data


@dataclass(frozen=True)
class RoundRecord:
    """Metrics and selection diagnostics recorded at one active learning round."""

    strategy: str
    seed: int
    round_idx: int
    num_train_trajs: int
    num_train_steps: int
    training_time_sec: float
    baseline_k: float
    baseline_c: float
    baseline_a: float
    rollout_theta_mae: float
    rollout_theta_rmse: float
    rollout_omega_mae: float
    rollout_omega_rmse: float
    one_step_omega_rmse: float
    acc_rmse: float
    mean_ensemble_theta_std: float
    mean_ensemble_omega_std: float
    selected_action_type: str | None = None
    selected_torque_rms: float | None = None
    selected_predicted_uncertainty: float | None = None
    selected_action_penalty: float | None = None
    selected_score: float | None = None
    pool_mean_uncertainty: float | None = None
    pool_max_uncertainty: float | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TrialResult:
    """Full trajectory of rounds and final model for one (strategy, seed) run."""

    strategy: StrategyName
    seed: int
    rounds: list[RoundRecord]
    final_model: HybridWorldModel
    collected_trajectories: list[Trajectory]
    sample_selection: SelectionResult | None = None
    sample_actual_trajectory: Trajectory | None = None


def _fit_hybrid_model(
    train_trajs: Sequence[Trajectory],
    val_trajs: Sequence[Trajectory],
    al_cfg: ActiveLearningConfig,
    train_cfg: ResidualTrainingConfig,
    device: torch.device,
) -> tuple[HybridWorldModel, float]:
    identifier = SystemIdentifier(
        diff_method=al_cfg.diff_method,
        use_midpoint=al_cfg.use_midpoint,
    )
    identifier.fit(train_trajs)

    tr_ds = extract_acceleration_dataset(train_trajs, diff_method=al_cfg.diff_method, use_midpoint=al_cfg.use_midpoint)
    va_ds = extract_acceleration_dataset(val_trajs, diff_method=al_cfg.diff_method, use_midpoint=al_cfg.use_midpoint)
    tr_res = tr_ds.omega_dot - identifier.predict_acceleration(tr_ds.theta, tr_ds.omega, tr_ds.actions)
    va_res = va_ds.omega_dot - identifier.predict_acceleration(va_ds.theta, va_ds.omega, va_ds.actions)

    res = train_residual_ensemble(
        x_train=tr_ds.features,
        y_train=tr_res,
        x_val=va_ds.features,
        y_val=va_res,
        config=train_cfg,
        device=device,
    )
    return HybridWorldModel(identifier=identifier, residual_ensemble=res.ensemble), res.total_training_time_sec


def _evaluate_model_on_set(
    model: HybridWorldModel,
    eval_trajs: Sequence[Trajectory],
) -> dict[str, float]:
    true_th: list[np.ndarray] = []
    true_om: list[np.ndarray] = []
    pred_th: list[np.ndarray] = []
    pred_om: list[np.ndarray] = []
    std_th: list[np.ndarray] = []
    std_om: list[np.ndarray] = []
    os_true_om: list[float] = []
    os_pred_om: list[float] = []

    for traj in eval_trajs:
        h_res = model.rollout(traj.initial_state, traj.actions, dt=traj.dt, substeps=2)
        true_th.append(traj.theta[1:])
        true_om.append(traj.omega[1:])
        pred_th.append(h_res.theta[1:])
        pred_om.append(h_res.omega[1:])
        std_th.append(h_res.theta_std[1:])
        std_om.append(h_res.omega_std[1:])

        for t in range(0, traj.num_steps, 4):
            state = np.array([traj.theta[t], traj.omega[t]], dtype=np.float64)
            nxt, _ = model.predict_next_state(state, float(traj.actions[t]), traj.dt, substeps=2)
            os_true_om.append(float(traj.omega[t + 1]))
            os_pred_om.append(float(nxt[1]))

    th_m = compute_regression_metrics(np.concatenate(true_th), np.concatenate(pred_th))
    om_m = compute_regression_metrics(np.concatenate(true_om), np.concatenate(pred_om))
    os_om_m = compute_regression_metrics(np.asarray(os_true_om), np.asarray(os_pred_om))

    acc_ds = extract_acceleration_dataset(eval_trajs, diff_method="forward", use_midpoint=True)
    hyb_acc, _ = model.predict_acceleration(acc_ds.theta, acc_ds.omega, acc_ds.actions)
    acc_m = compute_regression_metrics(acc_ds.omega_dot, hyb_acc)

    return {
        "rollout_theta_mae": th_m.mae,
        "rollout_theta_rmse": th_m.rmse,
        "rollout_omega_mae": om_m.mae,
        "rollout_omega_rmse": om_m.rmse,
        "one_step_omega_rmse": os_om_m.rmse,
        "acc_rmse": acc_m.rmse,
        "mean_ensemble_theta_std": float(np.mean(np.concatenate(std_th))),
        "mean_ensemble_omega_std": float(np.mean(np.concatenate(std_om))),
    }


def compute_interactions_to_target(
    rounds: Sequence[RoundRecord],
    target_omega_rmse: float,
) -> dict[str, int | None]:
    """Return first trajectory/step count achieving ``rollout_omega_rmse <= target``."""
    for rec in rounds:
        if rec.rollout_omega_rmse <= target_omega_rmse:
            return {
                "trajectories": rec.num_train_trajs,
                "steps": rec.num_train_steps,
                "round_idx": rec.round_idx,
            }
    return {"trajectories": None, "steps": None, "round_idx": None}


def run_active_learning_trial(
    strategy: StrategyName,
    initial_train: Sequence[Trajectory],
    val_trajectories: Sequence[Trajectory],
    eval_trajectories: Sequence[Trajectory],
    env: DampedPendulumEnv,
    al_config: ActiveLearningConfig,
    train_config: ResidualTrainingConfig,
    seed: int,
    device: torch.device | None = None,
) -> TrialResult:
    """Execute one complete sequential learning trial for ``random`` or ``active``.

    ``eval_trajectories`` is strictly read-only for logging round metrics — it is
    NEVER passed to either experiment selector or to training.
    """
    chosen_device = device if device is not None else select_device(train_config.prefer_cuda)
    selector_rng = np.random.default_rng(seed + 5000)

    if strategy == "random":
        selector: RandomExperimentSelector | UncertaintyGuidedSelector = RandomExperimentSelector(
            num_steps=al_config.steps_per_episode,
            dt=al_config.dt,
            max_torque=al_config.max_torque,
        )
    elif strategy == "active":
        selector = UncertaintyGuidedSelector(
            num_steps=al_config.steps_per_episode,
            dt=al_config.dt,
            max_torque=al_config.max_torque,
            num_candidates=al_config.num_candidates,
            horizon_steps=al_config.candidate_horizon_steps,
            rms_penalty_weight=al_config.rms_penalty_weight,
            peak_penalty_weight=al_config.peak_penalty_weight,
            jerk_penalty_weight=al_config.jerk_penalty_weight,
        )
    else:
        raise ValueError(f"Unsupported strategy: {strategy!r}")

    train_pool: list[Trajectory] = list(initial_train)
    collected: list[Trajectory] = []
    rounds: list[RoundRecord] = []

    sample_selection: SelectionResult | None = None
    sample_actual: Trajectory | None = None
    max_observed_uncertainty = -1.0

    # Round 0: train on identical initial dataset before any new experiment selection.
    pending_selection: SelectionResult | None = None

    for round_idx in range(al_config.num_rounds + 1):
        round_train_cfg = ResidualTrainingConfig(
            hidden_dims=train_config.hidden_dims,
            activation=train_config.activation,
            learning_rate=train_config.learning_rate,
            weight_decay=train_config.weight_decay,
            batch_size=train_config.batch_size,
            max_epochs=train_config.max_epochs,
            patience=train_config.patience,
            min_delta=train_config.min_delta,
            ensemble_size=train_config.ensemble_size,
            feature_mode=al_config.feature_mode,
            seed=seed + round_idx * 37,
            prefer_cuda=train_config.prefer_cuda,
        )
        model, train_time = _fit_hybrid_model(
            train_trajs=train_pool,
            val_trajs=val_trajectories,
            al_cfg=al_config,
            train_cfg=round_train_cfg,
            device=chosen_device,
        )
        metrics = _evaluate_model_on_set(model, eval_trajectories)
        bp = model.baseline_params

        pool_mean_unc: float | None = None
        pool_max_unc: float | None = None
        if pending_selection is not None:
            finite_uncs = [
                c.predicted_uncertainty
                for c in pending_selection.candidates
                if np.isfinite(c.predicted_uncertainty)
            ]
            if finite_uncs:
                pool_mean_unc = float(np.mean(finite_uncs))
                pool_max_unc = float(np.max(finite_uncs))

        rec = RoundRecord(
            strategy=strategy,
            seed=seed,
            round_idx=round_idx,
            num_train_trajs=len(train_pool),
            num_train_steps=sum(t.num_steps for t in train_pool),
            training_time_sec=train_time,
            baseline_k=bp.k,
            baseline_c=bp.c,
            baseline_a=bp.a,
            rollout_theta_mae=metrics["rollout_theta_mae"],
            rollout_theta_rmse=metrics["rollout_theta_rmse"],
            rollout_omega_mae=metrics["rollout_omega_mae"],
            rollout_omega_rmse=metrics["rollout_omega_rmse"],
            one_step_omega_rmse=metrics["one_step_omega_rmse"],
            acc_rmse=metrics["acc_rmse"],
            mean_ensemble_theta_std=metrics["mean_ensemble_theta_std"],
            mean_ensemble_omega_std=metrics["mean_ensemble_omega_std"],
            selected_action_type=pending_selection.selected.action_type if pending_selection else None,
            selected_torque_rms=pending_selection.selected.torque_rms if pending_selection else None,
            selected_predicted_uncertainty=(
                pending_selection.selected.predicted_uncertainty if pending_selection else None
            ),
            selected_action_penalty=pending_selection.selected.action_penalty if pending_selection else None,
            selected_score=pending_selection.selected.score if pending_selection else None,
            pool_mean_uncertainty=pool_mean_unc,
            pool_max_uncertainty=pool_max_unc,
        )
        rounds.append(rec)

        if round_idx == al_config.num_rounds:
            return TrialResult(
                strategy=strategy,
                seed=seed,
                rounds=rounds,
                final_model=model,
                collected_trajectories=collected,
                sample_selection=sample_selection,
                sample_actual_trajectory=sample_actual,
            )

        # Select next experiment strictly from the current model (NO eval data access).
        sel = selector.select(hybrid_model=model, rng=selector_rng)
        new_traj = env.rollout(
            initial_state=sel.selected.initial_state,
            actions=sel.selected.actions,
            trajectory_id=f"{strategy}_s{seed}_r{round_idx + 1}_{sel.selected.action_type}",
            action_type=sel.selected.action_type,
        )
        train_pool.append(new_traj)
        collected.append(new_traj)
        pending_selection = sel

        # Keep the most informative active selection snapshot for visualization.
        sel_unc = sel.selected.predicted_uncertainty
        if strategy == "active" and np.isfinite(sel_unc) and sel_unc > max_observed_uncertainty:
            max_observed_uncertainty = sel_unc
            sample_selection = sel
            sample_actual = new_traj

    raise RuntimeError("Unreachable loop exit.")
