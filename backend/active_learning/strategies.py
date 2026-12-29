"""Experiment selection strategies for active dynamics learning.

Implements:
- Strategy A: ``RandomExperimentSelector`` (bounded random torque sequences)
- Strategy B: ``UncertaintyGuidedSelector`` (ensemble disagreement minus an
  extreme-action penalty)

Neither selector ever receives test trajectories or ground-truth parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.experiments.dataset_generator import _generate_action_sequence
from backend.models.hybrid_model import HybridRolloutResult, HybridWorldModel

DEFAULT_POOL_ACTION_TYPES: tuple[str, ...] = (
    "zero",
    "sine",
    "multisine",
    "step",
    "random_pwc",
)


@dataclass(frozen=True)
class CandidateExperiment:
    """A single bounded candidate experiment evaluated before simulator execution."""

    initial_state: np.ndarray  # shape (2,)
    actions: np.ndarray  # shape (T,)
    action_type: str
    predicted_uncertainty: float
    action_penalty: float
    score: float
    torque_rms: float
    torque_peak: float
    predicted_rollout: HybridRolloutResult | None = None


@dataclass(frozen=True)
class SelectionResult:
    """Selected experiment together with candidate-pool diagnostics for plotting."""

    strategy_name: str
    selected: CandidateExperiment
    selected_index: int
    candidates: list[CandidateExperiment]


def compute_action_penalty(
    actions: np.ndarray,
    max_torque: float,
    rms_weight: float = 0.03,
    peak_weight: float = 0.01,
    jerk_weight: float = 0.005,
) -> float:
    """Penalize unnecessarily large, saturated, or rapidly chattering torques."""
    if max_torque <= 0.0:
        raise ValueError(f"max_torque must be positive, got {max_torque}")
    u = np.asarray(actions, dtype=np.float64).reshape(-1)
    u_norm = u / max_torque
    rms_term = float(np.mean(u_norm ** 2))
    peak_term = float(np.max(np.abs(u_norm)) ** 2)
    if u_norm.size > 1:
        jerk_term = float(np.mean(np.diff(u_norm) ** 2))
    else:
        jerk_term = 0.0
    return rms_weight * rms_term + peak_weight * peak_term + jerk_weight * jerk_term


def _sample_bounded_candidate(
    num_steps: int,
    dt: float,
    max_torque: float,
    theta_init_range: tuple[float, float],
    omega_init_range: tuple[float, float],
    action_types: tuple[str, ...],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, str]:
    action_type = str(action_types[int(rng.integers(0, len(action_types)))])
    theta0 = float(rng.uniform(*theta_init_range))
    omega0 = float(rng.uniform(*omega_init_range))
    if action_type == "zero" and abs(omega0) < 0.6:
        omega0 = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, max(1.6, abs(omega_init_range[1]))))
    actions = _generate_action_sequence(
        action_type=action_type,
        num_steps=num_steps,
        dt=dt,
        max_torque=max_torque,
        rng=rng,
        is_test=False,
    )
    # Enforce hard actuator bounds.
    actions = np.clip(actions, -max_torque, max_torque)
    initial_state = np.array([theta0, omega0], dtype=np.float64)
    return initial_state, actions, action_type


class RandomExperimentSelector:
    """Strategy A: uniform random sampling over bounded candidate experiments."""

    def __init__(
        self,
        num_steps: int,
        dt: float,
        max_torque: float = 5.0,
        theta_init_range: tuple[float, float] = (-np.pi, np.pi),
        omega_init_range: tuple[float, float] = (-3.5, 3.5),
        action_types: tuple[str, ...] = DEFAULT_POOL_ACTION_TYPES,
    ) -> None:
        self.num_steps = int(num_steps)
        self.dt = float(dt)
        self.max_torque = float(max_torque)
        self.theta_init_range = theta_init_range
        self.omega_init_range = omega_init_range
        self.action_types = action_types

    def select(
        self,
        hybrid_model: HybridWorldModel,
        rng: np.random.Generator,
    ) -> SelectionResult:
        """Sample a single random bounded experiment and log its predicted disagreement."""
        init_state, actions, action_type = _sample_bounded_candidate(
            num_steps=self.num_steps,
            dt=self.dt,
            max_torque=self.max_torque,
            theta_init_range=self.theta_init_range,
            omega_init_range=self.omega_init_range,
            action_types=self.action_types,
            rng=rng,
        )
        # Predict rollout strictly for diagnostic logging (does not influence selection).
        rollout = hybrid_model.rollout(init_state, actions, dt=self.dt, substeps=1)
        omega_std = rollout.omega_std[1:]
        theta_std = rollout.theta_std[1:]
        if np.all(np.isfinite(omega_std)) and np.all(np.isfinite(theta_std)):
            uncertainty = float(np.mean(omega_std) + 0.5 * np.mean(theta_std))
        else:
            uncertainty = float("nan")

        penalty = compute_action_penalty(actions, self.max_torque)
        cand = CandidateExperiment(
            initial_state=init_state,
            actions=actions,
            action_type=action_type,
            predicted_uncertainty=uncertainty,
            action_penalty=penalty,
            score=uncertainty - penalty if np.isfinite(uncertainty) else float("-inf"),
            torque_rms=float(np.sqrt(np.mean(actions ** 2))),
            torque_peak=float(np.max(np.abs(actions))),
            predicted_rollout=rollout,
        )
        return SelectionResult(
            strategy_name="random",
            selected=cand,
            selected_index=0,
            candidates=[cand],
        )


class UncertaintyGuidedSelector:
    """Strategy B: selects informative experiments via ensemble disagreement.

    Evaluates a pool of bounded candidate experiments under the current hybrid
    world model ensemble and selects the candidate maximizing:
        score = clipped_ensemble_disagreement - extreme_action_penalty
    """

    def __init__(
        self,
        num_steps: int,
        dt: float,
        max_torque: float = 5.0,
        num_candidates: int = 36,
        horizon_steps: int | None = None,
        theta_init_range: tuple[float, float] = (-np.pi, np.pi),
        omega_init_range: tuple[float, float] = (-3.5, 3.5),
        action_types: tuple[str, ...] = DEFAULT_POOL_ACTION_TYPES,
        rms_penalty_weight: float = 0.03,
        peak_penalty_weight: float = 0.01,
        jerk_penalty_weight: float = 0.005,
        max_uncertainty_cap: float = 5.0,
        max_predicted_speed: float = 25.0,
    ) -> None:
        if num_candidates < 2:
            raise ValueError(f"num_candidates must be >= 2, got {num_candidates}")
        self.num_steps = int(num_steps)
        self.dt = float(dt)
        self.max_torque = float(max_torque)
        self.num_candidates = int(num_candidates)
        self.horizon_steps = int(horizon_steps) if horizon_steps is not None else int(num_steps)
        self.theta_init_range = theta_init_range
        self.omega_init_range = omega_init_range
        self.action_types = action_types
        self.rms_penalty_weight = float(rms_penalty_weight)
        self.peak_penalty_weight = float(peak_penalty_weight)
        self.jerk_penalty_weight = float(jerk_penalty_weight)
        self.max_uncertainty_cap = float(max_uncertainty_cap)
        self.max_predicted_speed = float(max_predicted_speed)

    def select(
        self,
        hybrid_model: HybridWorldModel,
        rng: np.random.Generator,
    ) -> SelectionResult:
        """Evaluate candidate pool under ensemble and pick highest-scoring experiment."""
        candidates: list[CandidateExperiment] = []
        best_idx = 0
        best_score = float("-inf")

        for idx in range(self.num_candidates):
            init_state, actions, action_type = _sample_bounded_candidate(
                num_steps=self.num_steps,
                dt=self.dt,
                max_torque=self.max_torque,
                theta_init_range=self.theta_init_range,
                omega_init_range=self.omega_init_range,
                action_types=self.action_types,
                rng=rng,
            )
            rollout = hybrid_model.rollout(
                init_state,
                actions,
                dt=self.dt,
                horizon=self.horizon_steps,
                substeps=1,
            )
            omega_std = rollout.omega_std[1:]
            theta_std = rollout.theta_std[1:]
            penalty = compute_action_penalty(
                actions=actions,
                max_torque=self.max_torque,
                rms_weight=self.rms_penalty_weight,
                peak_weight=self.peak_penalty_weight,
                jerk_weight=self.jerk_penalty_weight,
            )

            finite_ok = (
                np.all(np.isfinite(omega_std))
                and np.all(np.isfinite(theta_std))
                and np.all(np.isfinite(rollout.omega))
            )
            speed_ok = bool(finite_ok and np.max(np.abs(rollout.omega)) <= self.max_predicted_speed)

            if finite_ok and speed_ok:
                raw_unc = float(np.mean(omega_std) + 0.5 * np.mean(theta_std))
                uncertainty = min(raw_unc, self.max_uncertainty_cap)
                score = uncertainty - penalty
            else:
                uncertainty = 0.0
                score = float("-inf")

            cand = CandidateExperiment(
                initial_state=init_state,
                actions=actions,
                action_type=action_type,
                predicted_uncertainty=uncertainty,
                action_penalty=penalty,
                score=score,
                torque_rms=float(np.sqrt(np.mean(actions ** 2))),
                torque_peak=float(np.max(np.abs(actions))),
                predicted_rollout=rollout,
            )
            candidates.append(cand)
            if score > best_score:
                best_score = score
                best_idx = idx

        # Safety fallback if every candidate exceeded speed cap.
        if best_score == float("-inf"):
            best_idx = 0

        return SelectionResult(
            strategy_name="active",
            selected=candidates[best_idx],
            selected_index=best_idx,
            candidates=candidates,
        )
