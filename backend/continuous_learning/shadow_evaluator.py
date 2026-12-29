"""Head-to-head shadow evaluation of Candidate vs Approved world models.

Evaluates BOTH models on identical strictly held-out trajectories spanning:
- Unseen action sequence families (chirp, square, impulse_pulse, multisine)
- Multi-horizon open-loop rollouts (10, 25, 50, 100, full)
- Teacher-forced one-step MAE & RMSE
- Shifted ``±2π`` angle invariance
- Noisy sensor observations (scored against clean ground truth)
- Ensemble epistemic uncertainty & ±2σ coverage calibration

Never relies on training loss to claim improvement.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from backend.evaluation.metrics import compute_regression_metrics
from backend.experiments.dataset_generator import _generate_action_sequence
from backend.models.hybrid_model import HybridWorldModel
from backend.simulator.pendulum import DampedPendulumEnv, Trajectory


def build_held_out_eval_suite(
    dt: float = 0.02,
    duration_sec: float = 3.5,
    seed: int = 9900,
    noise_std: float = 0.01,
) -> dict[str, list[Trajectory]]:
    """Build deterministic held-out evaluation suites strictly disjoint from training."""
    num_steps = int(round(duration_sec / dt))
    rng = np.random.default_rng(seed)

    clean_env = DampedPendulumEnv(dt=dt, substeps=4, observation_noise_std=0.0, seed=seed)
    unseen_types = ("chirp", "square", "impulse_pulse", "multisine")

    standard: list[Trajectory] = []
    shifted_2pi: list[Trajectory] = []
    noisy_obs: list[Trajectory] = []
    noisy_gt: list[Trajectory] = []

    for i in range(8):
        act_type = unseen_types[i % len(unseen_types)]
        theta0 = float(rng.uniform(-np.pi, np.pi))
        omega0 = float(rng.uniform(-3.0, 3.0))
        actions = _generate_action_sequence(
            action_type=act_type,
            num_steps=num_steps,
            dt=dt,
            max_torque=5.0,
            rng=rng,
            is_test=True,
        )
        tr = clean_env.rollout((theta0, omega0), actions, trajectory_id=f"shadow_std_{i}_{act_type}", action_type=act_type)
        standard.append(tr)

        shift = 2.0 * np.pi if i % 2 == 0 else -2.0 * np.pi
        shifted_2pi.append(
            Trajectory(
                trajectory_id=f"shadow_shift_{i}_{act_type}",
                action_type=act_type,
                times=tr.times.copy(),
                theta=tr.theta + shift,
                omega=tr.omega.copy(),
                actions=tr.actions.copy(),
                dt=tr.dt,
            )
        )

    noisy_env = DampedPendulumEnv(dt=dt, substeps=4, observation_noise_std=noise_std, seed=seed + 77)
    for i in range(4):
        act_type = unseen_types[i % len(unseen_types)]
        theta0 = float(rng.uniform(-2.5, 2.5))
        omega0 = float(rng.uniform(-2.5, 2.5))
        actions = _generate_action_sequence(
            action_type=act_type,
            num_steps=num_steps,
            dt=dt,
            max_torque=4.5,
            rng=rng,
            is_test=True,
        )
        obs_t, gt_t = noisy_env.rollout_with_ground_truth(
            (theta0, omega0), actions, trajectory_id=f"shadow_noisy_{i}_{act_type}", action_type=act_type
        )
        noisy_obs.append(obs_t)
        noisy_gt.append(gt_t)

    return {
        "standard": standard,
        "shifted_2pi": shifted_2pi,
        "noisy_obs": noisy_obs,
        "noisy_gt": noisy_gt,
    }


def _eval_single_model_on_suite(
    model: HybridWorldModel,
    suite: dict[str, list[Trajectory]],
    horizons: Sequence[int] = (10, 25, 50, 100, 175),
) -> dict[str, Any]:
    standard = suite["standard"]
    max_len = min(t.num_steps for t in standard)
    valid_h = sorted({h for h in horizons if 1 <= h <= max_len})
    if max_len not in valid_h:
        valid_h.append(max_len)

    gt_th_list: list[np.ndarray] = []
    gt_om_list: list[np.ndarray] = []
    pr_th_list: list[np.ndarray] = []
    pr_om_list: list[np.ndarray] = []
    std_om_list: list[np.ndarray] = []
    std_th_list: list[np.ndarray] = []

    os_gt_th: list[float] = []
    os_gt_om: list[float] = []
    os_pr_th: list[float] = []
    os_pr_om: list[float] = []

    rollouts: list[tuple[Trajectory, np.ndarray, np.ndarray, np.ndarray]] = []

    for tr in standard:
        res = model.rollout(tr.initial_state, tr.actions, dt=tr.dt, substeps=2)
        rollouts.append((tr, res.theta, res.omega, res.omega_std))
        gt_th_list.append(tr.theta[1:])
        gt_om_list.append(tr.omega[1:])
        pr_th_list.append(res.theta[1:])
        pr_om_list.append(res.omega[1:])
        std_th_list.append(res.theta_std[1:])
        std_om_list.append(res.omega_std[1:])

        for t in range(0, tr.num_steps, 4):
            s = np.array([tr.theta[t], tr.omega[t]], dtype=np.float64)
            nxt, _ = model.predict_next_state(s, float(tr.actions[t]), tr.dt, substeps=2)
            os_gt_th.append(float(tr.theta[t + 1]))
            os_gt_om.append(float(tr.omega[t + 1]))
            os_pr_th.append(float(nxt[0]))
            os_pr_om.append(float(nxt[1]))

    gt_th = np.concatenate(gt_th_list)
    gt_om = np.concatenate(gt_om_list)
    pr_th = np.concatenate(pr_th_list)
    pr_om = np.concatenate(pr_om_list)
    st_th = np.concatenate(std_th_list)
    st_om = np.concatenate(std_om_list)

    ol_th_m = compute_regression_metrics(gt_th, pr_th)
    ol_om_m = compute_regression_metrics(gt_om, pr_om)
    os_th_m = compute_regression_metrics(np.asarray(os_gt_th), np.asarray(os_pr_th))
    os_om_m = compute_regression_metrics(np.asarray(os_gt_om), np.asarray(os_pr_om))

    cov_2s_om = float(np.mean(np.abs(gt_om - pr_om) <= 2.0 * np.maximum(st_om, 1e-12)) * 100.0)
    cov_2s_th = float(np.mean(np.abs(gt_th - pr_th) <= 2.0 * np.maximum(st_th, 1e-12)) * 100.0)

    horizon_curve: list[dict[str, float | int]] = []
    dt = standard[0].dt
    for h in valid_h:
        h_gt = np.concatenate([tr.omega[1 : h + 1] for tr, _, _, _ in rollouts])
        h_pr = np.concatenate([om[1 : h + 1] for _, _, om, _ in rollouts])
        h_gt_t = np.concatenate([tr.theta[1 : h + 1] for tr, _, _, _ in rollouts])
        h_pr_t = np.concatenate([th[1 : h + 1] for _, th, _, _ in rollouts])
        horizon_curve.append(
            {
                "horizon_steps": h,
                "horizon_sec": round(h * dt, 3),
                "theta_rmse": float(np.sqrt(np.mean((h_pr_t - h_gt_t) ** 2))),
                "omega_rmse": float(np.sqrt(np.mean((h_pr - h_gt) ** 2))),
            }
        )

    # Shifted ±2π check.
    sh_gt = np.concatenate([t.omega[1:] for t in suite["shifted_2pi"]])
    sh_pr = np.concatenate([
        model.rollout(t.initial_state, t.actions, dt=t.dt, substeps=2).omega[1:]
        for t in suite["shifted_2pi"]
    ])
    shifted_om_rmse = float(np.sqrt(np.mean((sh_pr - sh_gt) ** 2)))

    # Noisy initial state check (scored vs clean ground truth).
    n_gt_list = []
    n_pr_list = []
    for obs_t, gt_t in zip(suite["noisy_obs"], suite["noisy_gt"]):
        n_res = model.rollout(obs_t.initial_state, obs_t.actions, dt=obs_t.dt, substeps=2)
        n_gt_list.append(gt_t.omega[1:])
        n_pr_list.append(n_res.omega[1:])
    noisy_om_rmse = float(np.sqrt(np.mean((np.concatenate(n_pr_list) - np.concatenate(n_gt_list)) ** 2)))

    # Save first trajectory sample (downsampled) for side-by-side UI plotting.
    rep_tr, rep_th, rep_om, rep_std = rollouts[0]
    stride = max(1, len(rep_tr.times) // 100)
    sample_trace = [
        {
            "time": round(float(rep_tr.times[i]), 3),
            "gt_theta": float(rep_tr.theta[i]),
            "gt_omega": float(rep_tr.omega[i]),
            "pred_theta": float(rep_th[i]),
            "pred_omega": float(rep_om[i]),
            "pred_omega_std": float(rep_std[i]),
        }
        for i in range(0, len(rep_tr.times), stride)
    ]

    return {
        "one_step": {
            "theta_mae": os_th_m.mae,
            "theta_rmse": os_th_m.rmse,
            "omega_mae": os_om_m.mae,
            "omega_rmse": os_om_m.rmse,
        },
        "open_loop": {
            "theta_mae": ol_th_m.mae,
            "theta_rmse": ol_th_m.rmse,
            "omega_mae": ol_om_m.mae,
            "omega_rmse": ol_om_m.rmse,
        },
        "shifted_2pi_omega_rmse": shifted_om_rmse,
        "noisy_omega_rmse": noisy_om_rmse,
        "uncertainty": {
            "mean_omega_std": float(np.mean(st_om)),
            "mean_theta_std": float(np.mean(st_th)),
            "omega_within_2sigma_pct": cov_2s_om,
            "theta_within_2sigma_pct": cov_2s_th,
        },
        "horizon_curve": horizon_curve,
        "sample_trace": sample_trace,
        "sample_trajectory_id": rep_tr.trajectory_id,
    }


def _pct_improvement(base_val: float, cand_val: float) -> float:
    if base_val <= 1e-12:
        return 0.0
    return float(((base_val - cand_val) / base_val) * 100.0)


def evaluate_shadow_candidate(
    approved_model: HybridWorldModel,
    candidate_model: HybridWorldModel,
    min_improvement_pct: float = 1.0,
    max_regression_pct: float = 5.0,
    eval_seed: int = 9900,
    dt: float = 0.02,
    duration_sec: float = 3.5,
) -> dict[str, Any]:
    """Compare candidate against approved model on identical held-out suites."""
    suite = build_held_out_eval_suite(dt=dt, duration_sec=duration_sec, seed=eval_seed)
    approved_m = _eval_single_model_on_suite(approved_model, suite)
    candidate_m = _eval_single_model_on_suite(candidate_model, suite)

    ol_om_imp = _pct_improvement(approved_m["open_loop"]["omega_rmse"], candidate_m["open_loop"]["omega_rmse"])
    ol_th_imp = _pct_improvement(approved_m["open_loop"]["theta_rmse"], candidate_m["open_loop"]["theta_rmse"])
    os_om_imp = _pct_improvement(approved_m["one_step"]["omega_rmse"], candidate_m["one_step"]["omega_rmse"])
    sh_imp = _pct_improvement(approved_m["shifted_2pi_omega_rmse"], candidate_m["shifted_2pi_omega_rmse"])
    ny_imp = _pct_improvement(approved_m["noisy_omega_rmse"], candidate_m["noisy_omega_rmse"])

    reasons: list[str] = []
    warnings: list[str] = []
    eligible = True

    if ol_om_imp < min_improvement_pct:
        eligible = False
        reasons.append(
            f"Open-loop ω RMSE improvement ({ol_om_imp:+.2f}%) is below required threshold (+{min_improvement_pct:.2f}%)."
        )

    for label, imp_pct in (
        ("open-loop θ RMSE", ol_th_imp),
        ("one-step ω RMSE", os_om_imp),
        ("shifted ±2π ω RMSE", sh_imp),
        ("noisy ω RMSE", ny_imp),
    ):
        if imp_pct < -max_regression_pct:
            eligible = False
            reasons.append(f"Unacceptable regression on {label} ({imp_pct:+.2f}%, limit -{max_regression_pct:.2f}%).")
        elif imp_pct < 0.0:
            warnings.append(f"Minor regression on {label} ({imp_pct:+.2f}%).")

    return {
        "eval_seed": eval_seed,
        "approved": approved_m,
        "candidate": candidate_m,
        "deltas_pct": {
            "open_loop_omega_improvement_pct": ol_om_imp,
            "open_loop_theta_improvement_pct": ol_th_imp,
            "one_step_omega_improvement_pct": os_om_imp,
            "shifted_2pi_improvement_pct": sh_imp,
            "noisy_improvement_pct": ny_imp,
        },
        "verdict": {
            "eligible_for_promotion": eligible,
            "min_improvement_pct": min_improvement_pct,
            "max_regression_pct": max_regression_pct,
            "open_loop_omega_improvement_pct": ol_om_imp,
            "reasons": reasons,
            "warnings": warnings,
        },
    }
