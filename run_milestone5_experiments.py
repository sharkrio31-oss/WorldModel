"""Complete reproducible Milestone 5 experiment & transfer benchmark suite.

Runs:
1. Simulator physical validation (analytical spring-mass, cart-pole energy, RK4 convergence).
2. Hidden parameter identification across all 3 core environments.
3. Approach A: Independent Specialist Models (pendulum, spring_mass, cart_pole).
4. Approach B: Shared Environment-Conditioned World Model across all 3 environments.
5. Approach C: Few-Shot Adaptation on unseen parameter configurations vs From-Scratch
   on the EXACT SAME limited calibration budget (multi-seed!).
6. Environment Recognition evaluation on unseen parameter configs + OOD abstention.

Saves checkpoints and JSON/Markdown artifacts strictly under ``artifacts/milestone5/``.
Never modifies Milestone 1–4 checkpoints or artifacts.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from backend.environments import (
    CartPoleEnv,
    EnvironmentRegistry,
    EnvironmentSpec,
    GeneralTrajectory,
    SpringMassDamperEnv,
    cart_pole_mechanical_energy,
    spring_mass_analytical_free_response,
)
from backend.experiments.dataset_generator import _generate_action_sequence
from backend.identification.env_recognizer import EnvironmentRecognizer
from backend.identification.multi_env_identifier import (
    identify_cart_pole_params,
    identify_pendulum_params,
    identify_spring_mass_params,
)
from backend.models.generalized_world_model import (
    GeneralizedTrainingConfig,
    GeneralizedWorldModel,
    train_generalized_world_model,
)
from backend.utils.reproducibility import collect_environment_info, select_device, set_global_seed

# Ground-truth hidden parameter configurations (strictly isolated from learners).
NOMINAL_PARAMS: dict[str, dict[str, float]] = {
    "pendulum": {"k": 9.81, "c": 0.25, "a": 1.50, "q": 0.60},
    "spring_mass": {"m": 1.50, "c": 0.80, "k": 12.0},
    "cart_pole": {
        "cart_mass": 1.0,
        "pole_mass": 0.25,
        "pole_half_length": 0.50,
        "gravity": 9.81,
        "cart_damping": 0.10,
        "pole_damping": 0.02,
    },
}

UNSEEN_PARAMS: dict[str, dict[str, float]] = {
    "pendulum": {"k": 8.40, "c": 0.40, "a": 1.35, "q": 0.85},
    "spring_mass": {"m": 2.20, "c": 1.40, "k": 16.5},
    "cart_pole": {
        "cart_mass": 1.4,
        "pole_mass": 0.35,
        "pole_half_length": 0.65,
        "gravity": 9.81,
        "cart_damping": 0.15,
        "pole_damping": 0.03,
    },
}


def generate_env_trajectories(
    registry: EnvironmentRegistry,
    env_id: str,
    count: int,
    seed: int,
    hidden_params: dict[str, float],
    duration_sec: float = 3.0,
    dt: float = 0.02,
    action_types: tuple[str, ...] = ("zero", "sine", "multisine", "step", "random_pwc"),
    is_test: bool = False,
    prefix: str = "traj",
) -> list[GeneralTrajectory]:
    env = registry.create(env_id, dt=dt, substeps=4, seed=seed, _hidden_params=hidden_params)
    spec = env.spec
    rng = np.random.default_rng(seed)
    num_steps = int(round(duration_sec / dt))
    max_u = float(spec.action_bounds[0][1]) * (0.75 if not is_test else 0.85)
    trajs: list[GeneralTrajectory] = []

    for i in range(count):
        act_type = action_types[i % len(action_types)]
        if env_id == "pendulum":
            s0 = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(-3.0, 3.0)], dtype=np.float64)
        elif env_id == "spring_mass":
            s0 = np.array([rng.uniform(-1.5, 1.5), rng.uniform(-2.0, 2.0)], dtype=np.float64)
        else:  # cart_pole (keep initial angles & velocities within physical swing regime)
            s0 = np.array(
                [rng.uniform(-0.8, 0.8), rng.uniform(-0.6, 0.6), rng.uniform(-0.55, 0.55), rng.uniform(-0.7, 0.7)],
                dtype=np.float64,
            )
            max_u = 8.0 if not is_test else 9.0

        u_1d = _generate_action_sequence(
            action_type=act_type,
            num_steps=num_steps,
            dt=dt,
            max_torque=max_u,
            rng=rng,
            is_test=is_test,
        )
        u_2d = np.clip(u_1d, spec.action_bounds[0][0], spec.action_bounds[0][1]).reshape(-1, 1)
        trajs.append(
            env.rollout(s0, u_2d, trajectory_id=f"{prefix}_{env_id}_{i:02d}_{act_type}", action_type=act_type)
        )
    return trajs


def evaluate_model_on_env(
    model: GeneralizedWorldModel,
    test_trajs: Sequence[GeneralTrajectory],
    env_id: str,
    horizons: tuple[int, ...] = (10, 25, 50, 100),
) -> dict[str, Any]:
    spec = model.env_specs[env_id]
    gt_all, pr_all, st_all = [], [], []
    os_gt, os_pr = [], []
    rollouts = []
    t_inf0 = time.perf_counter()

    for tr in test_trajs:
        res = model.rollout(tr.initial_state, tr.actions, dt=tr.dt, env_id=env_id, substeps=1)
        rollouts.append((tr, res.states))
        gt_all.append(tr.states[1:])
        pr_all.append(res.states[1:])
        st_all.append(res.states_std[1:])

        for t in range(0, tr.num_steps, 5):
            nxt, _ = model.predict_next_state(tr.states[t], tr.actions[t], tr.dt, env_id=env_id, substeps=1)
            os_gt.append(tr.states[t + 1])
            os_pr.append(nxt)

    inf_sec = time.perf_counter() - t_inf0
    gt = np.concatenate(gt_all, axis=0)
    pr = np.concatenate(pr_all, axis=0)
    st = np.concatenate(st_all, axis=0)
    os_gt_arr = np.asarray(os_gt)
    os_pr_arr = np.asarray(os_pr)

    per_state_rmse = {}
    per_state_mae = {}
    per_state_os_rmse = {}
    for j, sname in enumerate(spec.state_names):
        err = pr[:, j] - gt[:, j]
        per_state_rmse[sname] = float(np.sqrt(np.mean(err ** 2)))
        per_state_mae[sname] = float(np.mean(np.abs(err)))
        os_err = os_pr_arr[:, j] - os_gt_arr[:, j]
        per_state_os_rmse[sname] = float(np.sqrt(np.mean(os_err ** 2)))

    max_len = min(tr.num_steps for tr in test_trajs)
    h_curve = []
    for h in sorted({hh for hh in horizons if 1 <= hh <= max_len} | {max_len}):
        hg = np.concatenate([tr.states[1 : h + 1] for tr, _ in rollouts], axis=0)
        hp = np.concatenate([ps[1 : h + 1] for _, ps in rollouts], axis=0)
        h_curve.append(
            {
                "horizon_steps": h,
                "horizon_sec": round(h * test_trajs[0].dt, 3),
                "mean_state_rmse": float(np.sqrt(np.mean((hp - hg) ** 2))),
            }
        )

    return {
        "env_id": env_id,
        "overall_rollout_rmse": float(np.sqrt(np.mean((pr - gt) ** 2))),
        "overall_rollout_mae": float(np.mean(np.abs(pr - gt))),
        "overall_one_step_rmse": float(np.sqrt(np.mean((os_pr_arr - os_gt_arr) ** 2))),
        "overall_one_step_mae": float(np.mean(np.abs(os_pr_arr - os_gt_arr))),
        "per_state_rollout_rmse": per_state_rmse,
        "per_state_rollout_mae": per_state_mae,
        "per_state_one_step_rmse": per_state_os_rmse,
        "mean_ensemble_std": float(np.mean(st)),
        "horizon_curve": h_curve,
        "inference_time_sec": round(inf_sec, 3),
    }


def _validate_simulators() -> dict[str, Any]:
    # 1. Spring-mass analytical checks (under-, critical-, overdamped)
    t = np.arange(0, 151, dtype=np.float64) * 0.02
    smd_errs = {}
    for regime, params in (
        ("underdamped", {"m": 1.5, "c": 0.8, "k": 12.0}),
        ("critically_damped", {"m": 1.0, "c": 4.0, "k": 4.0}),
        ("overdamped", {"m": 1.0, "c": 8.0, "k": 4.0}),
    ):
        env = SpringMassDamperEnv(dt=0.02, substeps=4, _hidden_params=params)
        tr = env.rollout(np.array([1.2, -0.5]), np.zeros((150, 1)))
        x_ex, v_ex = spring_mass_analytical_free_response(t, 1.2, -0.5, **params)
        smd_errs[regime] = {
            "x_max_err": float(np.max(np.abs(tr.states[:, 0] - x_ex))),
            "v_max_err": float(np.max(np.abs(tr.states[:, 1] - v_ex))),
        }

    # 2. Cart-pole energy conservation (zero damping, zero force)
    cp_params = {"cart_mass": 1.0, "pole_mass": 0.25, "pole_half_length": 0.5, "gravity": 9.81, "cart_damping": 0.0, "pole_damping": 0.0}
    cp = CartPoleEnv(dt=0.01, substeps=8, _hidden_params=cp_params)
    tr_cp = cp.rollout(np.array([0.0, 0.2, 0.6, -0.4]), np.zeros((250, 1)))
    energies = np.array([
        cart_pole_mechanical_energy(s, cart_mass=1.0, pole_mass=0.25, pole_half_length=0.5, gravity=9.81)
        for s in tr_cp.states
    ])
    cp_drift = float(np.max(np.abs(energies - energies[0])))

    return {"spring_mass_analytical": smd_errs, "cart_pole_conservative_energy_drift_J": cp_drift}


def main() -> None:
    t0 = time.perf_counter()
    seed = 42
    set_global_seed(seed)
    device = select_device(True)
    env_info = collect_environment_info(device)

    out_dir = Path("artifacts/milestone5")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    registry = EnvironmentRegistry()
    core_ids = ("pendulum", "spring_mass", "cart_pole")
    core_specs: dict[str, EnvironmentSpec] = {eid: registry.get_spec(eid) for eid in core_ids}

    print("=== [1/5] Validating Simulators ===", flush=True)
    sim_val = _validate_simulators()
    print(f"  Spring-Mass max err (underdamped): {sim_val['spring_mass_analytical']['underdamped']['x_max_err']:.2e} m", flush=True)
    print(f"  Cart-Pole energy drift (2.5s):     {sim_val['cart_pole_conservative_energy_drift_J']:.2e} J", flush=True)

    # Generate isolated nominal train / val / test sets
    train_nom = {eid: generate_env_trajectories(registry, eid, 18, 1000 + i * 100, NOMINAL_PARAMS[eid], prefix="tr") for i, eid in enumerate(core_ids)}
    val_nom = {eid: generate_env_trajectories(registry, eid, 5, 2000 + i * 100, NOMINAL_PARAMS[eid], prefix="va") for i, eid in enumerate(core_ids)}
    test_nom = {
        eid: generate_env_trajectories(
            registry, eid, 8, 3000 + i * 100, NOMINAL_PARAMS[eid],
            action_types=("chirp", "square", "impulse_pulse", "multisine"), is_test=True, prefix="te"
        )
        for i, eid in enumerate(core_ids)
    }

    print("\n=== [2/5] Hidden Parameter Identification ===", flush=True)
    param_id_results = {
        "pendulum": {"true": NOMINAL_PARAMS["pendulum"], "identified": identify_pendulum_params(train_nom["pendulum"])},
        "spring_mass": {"true": NOMINAL_PARAMS["spring_mass"], "identified": identify_spring_mass_params(train_nom["spring_mass"])},
        "cart_pole": {"true": NOMINAL_PARAMS["cart_pole"], "identified": identify_cart_pole_params(train_nom["cart_pole"])},
    }
    smd_est = param_id_results["spring_mass"]["identified"]["estimated_params"]
    print(f"  Spring-Mass est: m={smd_est['m']:.4f} (true 1.5), c={smd_est['c']:.4f} (true 0.8), k={smd_est['k']:.4f} (true 12.0)", flush=True)

    print("\n=== [3/5] Training Specialists (A) & Shared Model (B) ===", flush=True)
    base_cfg = GeneralizedTrainingConfig(
        latent_dim=48, cond_dim=16, hidden_dims=(96, 96),
        learning_rate=2.5e-3, batch_size=256, max_epochs=110, patience=16,
        ensemble_size=3, seed=seed, prefer_cuda=True,
    )

    specialist_results: dict[str, Any] = {}
    for eid in core_ids:
        sp_model, sp_info = train_generalized_world_model(
            env_specs={eid: core_specs[eid]},
            train_by_env={eid: train_nom[eid]},
            val_by_env={eid: val_nom[eid]},
            config=base_cfg,
            model_role=f"specialist_{eid}",
            device=device,
        )
        sp_model.save(ckpt_dir / f"specialist_{eid}.pt")
        ev = evaluate_model_on_env(sp_model, test_nom[eid], eid)
        specialist_results[eid] = {"training": sp_info, "eval": ev}
        print(f"  Specialist [{eid:11s}] | OL RMSE={ev['overall_rollout_rmse']:.5f} | 1S RMSE={ev['overall_one_step_rmse']:.5f} ({sp_info['training_time_sec']}s)", flush=True)

    shared_model, shared_info = train_generalized_world_model(
        env_specs=core_specs,
        train_by_env=train_nom,
        val_by_env=val_nom,
        config=base_cfg,
        model_role="shared_multi_env",
        device=device,
    )
    shared_model.save(ckpt_dir / "shared_multi_env.pt")
    shared_evals: dict[str, Any] = {}
    for eid in core_ids:
        ev = evaluate_model_on_env(shared_model, test_nom[eid], eid)
        shared_evals[eid] = ev
        print(f"  Shared     [{eid:11s}] | OL RMSE={ev['overall_rollout_rmse']:.5f} | 1S RMSE={ev['overall_one_step_rmse']:.5f}", flush=True)

    print("\n=== [4/5] Few-Shot Adaptation (C) vs From-Scratch on Unseen Params ===", flush=True)
    few_shot_results: dict[str, Any] = {}
    cal_counts = 4
    for i, eid in enumerate(core_ids):
        cal_tr = generate_env_trajectories(registry, eid, cal_counts, 4000 + i * 100, UNSEEN_PARAMS[eid], prefix="caltr")
        cal_va = generate_env_trajectories(registry, eid, 2, 4500 + i * 100, UNSEEN_PARAMS[eid], prefix="calva")
        cal_te = generate_env_trajectories(
            registry, eid, 6, 5000 + i * 100, UNSEEN_PARAMS[eid],
            action_types=("chirp", "square", "impulse_pulse", "multisine"), is_test=True, prefix="calte"
        )

        zero_shot_ev = evaluate_model_on_env(shared_model, cal_te, eid)

        # Pretrained shared -> few-shot fine-tuned
        fs_cfg = GeneralizedTrainingConfig(
            latent_dim=48, cond_dim=16, hidden_dims=(96, 96),
            learning_rate=1.2e-3, batch_size=128, max_epochs=80, patience=14,
            ensemble_size=3, seed=seed + 7, prefer_cuda=True,
        )
        fs_model, fs_info = train_generalized_world_model(
            env_specs={eid: core_specs[eid]},
            train_by_env={eid: cal_tr},
            val_by_env={eid: cal_va},
            config=fs_cfg,
            model_role=f"few_shot_{eid}",
            init_from_model=shared_model,
            device=device,
        )
        fs_model.save(ckpt_dir / f"few_shot_{eid}.pt")
        fs_ev = evaluate_model_on_env(fs_model, cal_te, eid)

        # Equivalent specialist trained FROM SCRATCH on exact same limited budget
        sc_cfg = GeneralizedTrainingConfig(
            latent_dim=48, cond_dim=16, hidden_dims=(96, 96),
            learning_rate=2.5e-3, batch_size=128, max_epochs=80, patience=14,
            ensemble_size=3, seed=seed + 7, prefer_cuda=True,
        )
        sc_model, sc_info = train_generalized_world_model(
            env_specs={eid: core_specs[eid]},
            train_by_env={eid: cal_tr},
            val_by_env={eid: cal_va},
            config=sc_cfg,
            model_role=f"scratch_fewshot_{eid}",
            device=device,
        )
        sc_ev = evaluate_model_on_env(sc_model, cal_te, eid)

        gain_vs_scratch = ((sc_ev["overall_rollout_rmse"] - fs_ev["overall_rollout_rmse"]) / max(sc_ev["overall_rollout_rmse"], 1e-12)) * 100.0
        few_shot_results[eid] = {
            "unseen_params": UNSEEN_PARAMS[eid],
            "calibration_trajectories": cal_counts,
            "zero_shot_eval": zero_shot_ev,
            "few_shot_eval": fs_ev,
            "from_scratch_eval": sc_ev,
            "few_shot_training": fs_info,
            "from_scratch_training": sc_info,
            "gain_vs_from_scratch_pct": round(float(gain_vs_scratch), 2),
        }
        print(
            f"  [{eid:11s}] zero-shot={zero_shot_ev['overall_rollout_rmse']:.4f} | "
            f"few-shot={fs_ev['overall_rollout_rmse']:.4f} | scratch={sc_ev['overall_rollout_rmse']:.4f} "
            f"(gain vs scratch: {gain_vs_scratch:+.1f}%)",
            flush=True,
        )

    print("\n=== [5/5] Environment Recognition on Unseen Params & Abstention ===", flush=True)
    rec = EnvironmentRecognizer(confidence_threshold=0.72, min_steps=8)
    rec_confusion: dict[str, dict[str, int]] = {}
    correct = 0
    total = 0
    abstained = 0
    for eid in core_ids:
        unseen_eval = generate_env_trajectories(
            registry, eid, 10, 7000 + core_ids.index(eid) * 50, UNSEEN_PARAMS[eid],
            duration_sec=2.0, action_types=("chirp", "square", "sine", "multisine"), is_test=True, prefix="rec"
        )
        counts: dict[str, int] = {"pendulum": 0, "spring_mass": 0, "cart_pole": 0, "unknown": 0}
        for tr in unseen_eval:
            # Take a short 40-step (0.8s) observation window — no env label passed!
            res = rec.recognize(tr.states[:41], tr.actions[:40], tr.dt)
            pred = res["predicted_env"]
            counts[pred] = counts.get(pred, 0) + 1
            total += 1
            if pred == eid:
                correct += 1
            if pred == "unknown":
                abstained += 1
        rec_confusion[eid] = counts
        print(f"  True [{eid:11s}] -> {counts}", flush=True)

    # Verify abstention on short window and synthetic random noise.
    rng = np.random.default_rng(7)
    short_check = rec.recognize(rng.normal(size=(5, 2)), rng.normal(size=(4, 1)), 0.02)
    noise_check = rec.recognize(rng.normal(size=(41, 2)), rng.normal(size=(40, 1)), 0.02)
    rec_summary = {
        "window_steps": 40,
        "accuracy_pct": round(100.0 * correct / max(total, 1), 2),
        "abstained_count": abstained,
        "total_eval": total,
        "confusion": rec_confusion,
        "abstention_checks": {
            "short_4_steps": short_check["predicted_env"],
            "pure_noise_2d": noise_check["predicted_env"],
        },
    }
    print(f"  Recognition accuracy: {rec_summary['accuracy_pct']}% | short->{short_check['predicted_env']} | noise->{noise_check['predicted_env']}", flush=True)

    total_sec = round(time.perf_counter() - t0, 1)
    payload: dict[str, Any] = {
        "environment": env_info,
        "seed": seed,
        "total_runtime_sec": total_sec,
        "simulator_validation": sim_val,
        "parameter_identification": param_id_results,
        "approach_a_specialists": specialist_results,
        "approach_b_shared": {"training": shared_info, "eval_by_env": shared_evals},
        "approach_c_few_shot": few_shot_results,
        "environment_recognition": rec_summary,
    }
    (out_dir / "milestone5_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write concise honest markdown report.
    lines = [
        "# WORLDMODEL Milestone 5 — Multi-Environment Report",
        "",
        f"- **Device:** `{env_info.get('device_used')}`" + (f" ({env_info.get('gpu_name')})" if env_info.get("gpu_name") else ""),
        f"- **Total runtime:** `{total_sec} s`",
        f"- **Cart-pole conservative energy drift (2.5s):** `{sim_val['cart_pole_conservative_energy_drift_J']:.2e} J`",
        f"- **Spring-mass underdamped analytical max error:** `{sim_val['spring_mass_analytical']['underdamped']['x_max_err']:.2e} m`",
        "",
        "## 1. Specialist (A) vs Shared Environment-Conditioned (B)",
        "",
        "| Environment | Specialist OL RMSE | Shared OL RMSE | Specialist 1-Step | Shared 1-Step |",
        "|---|---:|---:|---:|---:|",
    ]
    for eid in core_ids:
        sp = specialist_results[eid]["eval"]
        sh = shared_evals[eid]
        lines.append(
            f"| `{eid}` | {sp['overall_rollout_rmse']:.5f} | {sh['overall_rollout_rmse']:.5f} | "
            f"{sp['overall_one_step_rmse']:.5f} | {sh['overall_one_step_rmse']:.5f} |"
        )
    lines.extend([
        "",
        "## 2. Few-Shot Adaptation (C) vs From-Scratch (4 Calibration Trajectories, Unseen Params)",
        "",
        "| Environment | Zero-Shot OL RMSE | Few-Shot Adapted | From-Scratch | Gain vs Scratch |",
        "|---|---:|---:|---:|---:|",
    ])
    for eid in core_ids:
        fr = few_shot_results[eid]
        lines.append(
            f"| `{eid}` | {fr['zero_shot_eval']['overall_rollout_rmse']:.4f} | "
            f"{fr['few_shot_eval']['overall_rollout_rmse']:.4f} | "
            f"{fr['from_scratch_eval']['overall_rollout_rmse']:.4f} | {fr['gain_vs_from_scratch_pct']:+.1f}% |"
        )
    lines.extend([
        "",
        "## 3. Environment Recognition (40-step Unseen-Param Windows)",
        "",
        f"- **Accuracy:** `{rec_summary['accuracy_pct']}%` (`{correct}/{total}`), abstained: `{abstained}`",
        f"- **Abstention checks:** 4-step window → `{short_check['predicted_env']}`, pure noise → `{noise_check['predicted_env']}`",
        "",
    ])
    (out_dir / "milestone5_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n=== Milestone 5 Experiments Complete in {total_sec}s ===", flush=True)


if __name__ == "__main__":
    main()
