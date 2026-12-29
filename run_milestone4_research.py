"""Reproducible Milestone 4 research experiments & real continuous-learning cycle.

Investigates:
1. Additional interaction data vs prediction accuracy (0, 4, 10, 20 trajs)
2. Replay anchoring vs no-replay (catastrophic forgetting on narrow data)
3. Continuous fine-tuning vs retraining from scratch
4. Impact of noisy collected observations (std=0.02)
5. Generalization on unseen held-out action sequences

Never modifies Milestone 1, 2, or 3 checkpoints or artifacts.
All outputs are written to ``artifacts/milestone4/research/``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from backend.continuous_learning.experience_store import ExperienceStore
from backend.continuous_learning.replay_buffer import (
    generate_historical_replay_anchors,
    verify_split_integrity,
)
from backend.continuous_learning.shadow_evaluator import (
    build_held_out_eval_suite,
    evaluate_shadow_candidate,
)
from backend.continuous_learning.trainer import CandidateTrainingConfig, train_candidate_model
from backend.experiments.dataset_generator import _generate_action_sequence
from backend.models.hybrid_model import HybridWorldModel
from backend.simulator.pendulum import DampedPendulumEnv, Trajectory
from backend.utils.reproducibility import collect_environment_info, select_device, set_global_seed


def _generate_experience_pool(
    count: int,
    seed: int,
    noise_std: float = 0.0,
    action_types: tuple[str, ...] = ("sine", "multisine", "step", "random_pwc"),
    omega_range: tuple[float, float] = (-4.0, 4.0),
    max_torque: float = 5.0,
    duration_sec: float = 4.0,
    dt: float = 0.02,
    prefix: str = "exp",
) -> list[Trajectory]:
    env = DampedPendulumEnv(dt=dt, substeps=4, observation_noise_std=noise_std, seed=seed)
    rng = np.random.default_rng(seed)
    num_steps = int(round(duration_sec / dt))
    trajs: list[Trajectory] = []
    for i in range(count):
        act_type = action_types[i % len(action_types)]
        theta0 = float(rng.uniform(-np.pi, np.pi))
        omega0 = float(rng.uniform(*omega_range))
        actions = _generate_action_sequence(
            action_type=act_type,
            num_steps=num_steps,
            dt=dt,
            max_torque=max_torque,
            rng=rng,
            is_test=False,
        )
        trajs.append(
            env.rollout((theta0, omega0), actions, trajectory_id=f"{prefix}_{i:02d}_{act_type}", action_type=act_type)
        )
    return trajs


def _split_tr_va(items: list[Trajectory], val_frac: float = 0.25) -> tuple[list[Trajectory], list[Trajectory]]:
    n_val = max(1, int(round(len(items) * val_frac)))
    return items[:-n_val], items[-n_val:]


def main() -> None:
    t_start = time.perf_counter()
    seed = 42
    set_global_seed(seed)
    device = select_device(True)
    env_info = collect_environment_info(device)

    out_dir = Path("artifacts/milestone4/research")
    out_dir.mkdir(parents=True, exist_ok=True)

    base_ckpt = Path("artifacts/milestone2/milestone2_periodic_checkpoint.pt")
    approved_model = HybridWorldModel.load(base_ckpt, device=device)

    # Disjoint held-out evaluation suite (also used for reference baseline).
    eval_seed = 9900
    eval_suite = build_held_out_eval_suite(dt=0.02, duration_sec=3.5, seed=eval_seed)
    # Verify zero leakage against generated pools below.
    anchors = generate_historical_replay_anchors(count=12, dt=0.02, duration_sec=4.0, seed=8100)
    anc_tr, anc_va = _split_tr_va(anchors)

    # Generate real experience pools including higher-velocity states to test improvement!
    clean_pool_20 = _generate_experience_pool(20, seed=6100, noise_std=0.0, omega_range=(-4.2, 4.2), prefix="clean")
    narrow_pool_8 = _generate_experience_pool(8, seed=6200, noise_std=0.0, action_types=("step",), omega_range=(1.5, 4.0), prefix="narrow")
    noisy_pool_12 = _generate_experience_pool(12, seed=6300, noise_std=0.02, omega_range=(-4.0, 4.0), prefix="noisy")

    # Persist the clean experience pool into a dedicated research SQLite DB for auditability.
    res_store = ExperienceStore(db_path=out_dir / "research_experiences.sqlite3")
    for tr in clean_pool_20:
        res_store.store_trajectory(tr, model_version="v0_milestone2_periodic", source="research_clean", noise_std=0.0)

    def _run_case(
        name: str,
        tr_list: list[Trajectory],
        va_list: list[Trajectory],
        mode: str = "fine_tune",
        max_epochs: int = 35,
        lr: float = 4e-4,
    ) -> dict[str, Any]:
        verify_split_integrity(tr_list, va_list, eval_suite["standard"])
        cfg = CandidateTrainingConfig(
            training_mode=mode,  # type: ignore[arg-type]
            max_epochs=max_epochs,
            patience=10,
            batch_size=128,
            learning_rate=lr,
            seed=seed,
            prefer_cuda=True,
        )
        out = train_candidate_model(approved_model, tr_list, va_list, cfg, device=device)
        ckpt = out_dir / f"{name}.pt"
        out.candidate_model.save(ckpt)
        ev = evaluate_shadow_candidate(
            approved_model=approved_model,
            candidate_model=out.candidate_model,
            min_improvement_pct=1.0,
            max_regression_pct=5.0,
            eval_seed=eval_seed,
        )
        row = {
            "experiment": name,
            "mode": mode,
            "train_trajectories": len(tr_list),
            "train_samples": out.train_samples,
            "val_samples": out.val_samples,
            "training_time_sec": round(out.training_time_sec, 2),
            "approved_ol_omega_rmse": ev["approved"]["open_loop"]["omega_rmse"],
            "candidate_ol_omega_rmse": ev["candidate"]["open_loop"]["omega_rmse"],
            "approved_1s_omega_rmse": ev["approved"]["one_step"]["omega_rmse"],
            "candidate_1s_omega_rmse": ev["candidate"]["one_step"]["omega_rmse"],
            "ol_omega_improvement_pct": ev["deltas_pct"]["open_loop_omega_improvement_pct"],
            "shifted_2pi_omega_rmse": ev["candidate"]["shifted_2pi_omega_rmse"],
            "noisy_omega_rmse": ev["candidate"]["noisy_omega_rmse"],
            "eligible_for_promotion": ev["verdict"]["eligible_for_promotion"],
            "warnings": ev["verdict"]["warnings"],
            "reasons": ev["verdict"]["reasons"],
            "checkpoint": str(ckpt),
        }
        print(
            f"  {name:26s} | OL ω: {row['approved_ol_omega_rmse']:.5f} -> {row['candidate_ol_omega_rmse']:.5f} "
            f"({row['ol_omega_improvement_pct']:+.2f}%) | gate={row['eligible_for_promotion']} ({row['training_time_sec']}s)",
            flush=True,
        )
        return row

    print("=== Running Milestone 4 Research Experiments ===", flush=True)
    results: list[dict[str, Any]] = []

    # 1. Data scaling: 4, 10, 20 new clean trajectories (+ replay anchors)
    for n in (4, 10, 20):
        c_tr, c_va = _split_tr_va(clean_pool_20[:n])
        results.append(_run_case(f"scale_{n:02d}_trajs_ft_replay", c_tr + anc_tr, c_va + anc_va, mode="fine_tune", max_epochs=35, lr=4e-4))

    # 2. Catastrophic forgetting test: narrow distribution WITH vs WITHOUT replay
    nr_tr, nr_va = _split_tr_va(narrow_pool_8)
    results.append(_run_case("narrow_no_replay_ft", nr_tr, nr_va, mode="fine_tune", max_epochs=40, lr=6e-4))
    results.append(_run_case("narrow_with_replay_ft", nr_tr + anc_tr, nr_va + anc_va, mode="fine_tune", max_epochs=40, lr=6e-4))

    # 3. Fine-tune vs From-Scratch on same 12 clean + anchors
    c12_tr, c12_va = _split_tr_va(clean_pool_20[:12])
    results.append(_run_case("from_scratch_12_plus_anc", c12_tr + anc_tr, c12_va + anc_va, mode="from_scratch", max_epochs=60, lr=2e-3))

    # 4. Noisy observations (std=0.02)
    ny_tr, ny_va = _split_tr_va(noisy_pool_12)
    results.append(_run_case("noisy_0.02_ft_replay", ny_tr + anc_tr, ny_va + anc_va, mode="fine_tune", max_epochs=35, lr=4e-4))

    total_sec = round(time.perf_counter() - t_start, 1)
    payload = {
        "environment": env_info,
        "seed": seed,
        "eval_seed": eval_seed,
        "base_checkpoint": str(base_ckpt),
        "total_runtime_sec": total_sec,
        "experiments": results,
    }
    (out_dir / "milestone4_research_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write concise honest markdown report.
    lines = [
        "# WORLDMODEL Milestone 4 — Research Experiments Report",
        "",
        f"- **Base approved checkpoint:** `{base_ckpt}`",
        f"- **Device:** `{env_info.get('device_used')}`" + (f" ({env_info.get('gpu_name')})" if env_info.get("gpu_name") else ""),
        f"- **Total runtime:** `{total_sec} s`",
        f"- **Held-out eval seed:** `{eval_seed}` (strictly disjoint from training & replay anchors)",
        "",
        "| Experiment | Mode | Train Samples | Approved OL ω RMSE | Candidate OL ω RMSE | Improvement | 1-Step ω RMSE | Gate |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r['experiment']}` | `{r['mode']}` | {r['train_samples']} | "
            f"{r['approved_ol_omega_rmse']:.5f} | {r['candidate_ol_omega_rmse']:.5f} | "
            f"{r['ol_omega_improvement_pct']:+.2f}% | {r['candidate_1s_omega_rmse']:.5f} | "
            f"{'PASS' if r['eligible_for_promotion'] else 'BLOCKED'} |"
        )
    lines.append("")
    (out_dir / "milestone4_research_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n=== Saved Milestone 4 research outputs to {out_dir.resolve()} ({total_sec}s) ===", flush=True)


if __name__ == "__main__":
    main()
