"""Artifact, CSV/JSON, report, and plot generation for Milestone 2."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from backend.active_learning.loop import RoundRecord, TrialResult


def generate_milestone2_artifacts(
    output_dir: Path,
    metrics: dict[str, Any],
    al_records: Sequence[RoundRecord],
    sample_active_trial: TrialResult | None,
    rep_plot_data: dict[str, Any],
) -> None:
    """Persist JSON, CSV tables, diagnostic plots, and markdown report."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "milestone2_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    _save_al_csvs(output_dir, al_records, metrics["active_learning"])
    _save_rep_csv(output_dir, metrics["angular_representation"])
    _save_noise_csv(output_dir, metrics["noise_robustness"])
    _save_gen_csv(output_dir, metrics["generalization"])

    _plot_active_vs_random_curves(output_dir, metrics["active_learning"])
    _plot_error_vs_budget(output_dir, metrics["active_learning"])
    _plot_ensemble_disagreement(output_dir, sample_active_trial)
    _plot_angular_representation(output_dir, metrics["angular_representation"], rep_plot_data)
    _plot_noise_robustness(output_dir, metrics["noise_robustness"])
    _plot_generalization(output_dir, metrics["generalization"])
    _write_report(output_dir / "milestone2_report.md", metrics)


def _save_al_csvs(out_dir: Path, records: Sequence[RoundRecord], al_summary: dict[str, Any]) -> None:
    if records:
        fieldnames = list(records[0].to_dict().keys())
        with (out_dir / "active_learning_curves.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                writer.writerow(r.to_dict())

    eff = al_summary.get("efficiency", [])
    if eff:
        with (out_dir / "active_learning_summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(eff[0].keys()))
            writer.writeheader()
            writer.writerows(eff)


def _save_rep_csv(out_dir: Path, rep: dict[str, Any]) -> None:
    with (out_dir / "angular_representation_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["feature_mode", "input_dim", "regime", "theta_mae", "theta_rmse", "omega_mae", "omega_rmse", "one_step_omega_rmse"])
        for mode, data in rep.items():
            for regime in ("in_range", "shifted_2pi", "multi_revolution"):
                m = data[regime]
                writer.writerow([
                    mode,
                    data["input_dim"],
                    regime,
                    f"{m['theta_mae']:.6f}",
                    f"{m['theta_rmse']:.6f}",
                    f"{m['omega_mae']:.6f}",
                    f"{m['omega_rmse']:.6f}",
                    f"{m['one_step_omega_rmse']:.6f}",
                ])


def _save_noise_csv(out_dir: Path, noise: dict[str, Any]) -> None:
    rows = noise["rows"]
    if not rows:
        return
    with (out_dir / "noise_robustness_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _save_gen_csv(out_dir: Path, gen: dict[str, Any]) -> None:
    sc = gen["scenarios"]
    with (out_dir / "generalization_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "config_name", "method", "theta_rmse", "omega_rmse", "one_step_omega_rmse"])
        s1 = sc["scenario1_same_params_unseen_actions"]["nominal"]
        writer.writerow(["scenario1_same_params_unseen_actions", "nominal", "nominal_hybrid", f"{s1['theta_rmse']:.6f}", f"{s1['omega_rmse']:.6f}", f"{s1['one_step_omega_rmse']:.6f}"])
        for name, data in sc["scenario2_different_params_with_calibration"].items():
            bo = data["baseline_reid_only"]
            ch = data["calibrated_hybrid"]
            writer.writerow(["scenario2_with_calibration", name, "baseline_reid_only", f"{bo['theta_rmse']:.6f}", f"{bo['omega_rmse']:.6f}", ""])
            writer.writerow(["scenario2_with_calibration", name, "calibrated_hybrid", f"{ch['theta_rmse']:.6f}", f"{ch['omega_rmse']:.6f}", f"{ch['one_step_omega_rmse']:.6f}"])
        for name, data in sc["scenario3_different_params_without_calibration"].items():
            zs = data["zero_shot_metrics"]
            writer.writerow(["scenario3_zero_shot", name, "nominal_hybrid_uncalibrated", f"{zs['theta_rmse']:.6f}", f"{zs['omega_rmse']:.6f}", f"{zs['one_step_omega_rmse']:.6f}"])


def _plot_active_vs_random_curves(out_dir: Path, al: dict[str, Any]) -> None:
    cs = al["curve_summary"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    specs = [
        ("omega_rmse_mean", "omega_rmse_std", "Test Rollout ω RMSE (rad/s)", "Rollout Velocity Error"),
        ("theta_rmse_mean", "theta_rmse_std", "Test Rollout θ RMSE (rad)", "Rollout Position Error"),
        ("one_step_omega_rmse_mean", "one_step_omega_rmse_std", "One-Step ω RMSE (rad/s)", "One-Step Velocity Error"),
    ]
    colors = {"random": "#dc2626", "active": "#2563eb"}
    labels = {"random": "Random Exploration", "active": "Uncertainty-Guided (Active)"}

    for ax, (mean_k, std_k, ylabel, title) in zip(axes, specs):
        for strat in ("random", "active"):
            pts = cs[strat]
            x = np.array([p["num_train_steps"] for p in pts])
            y = np.array([p[mean_k] for p in pts])
            s = np.array([p[std_k] for p in pts])
            ax.plot(x, y, "o-", color=colors[strat], linewidth=2.0, markersize=4.5, label=labels[strat])
            ax.fill_between(x, np.maximum(0.0, y - s), y + s, color=colors[strat], alpha=0.16)
        ax.set_xlabel("Collected Training Steps")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    n_seeds = len(al["seeds"])
    fig.suptitle(f"Active vs Random Learning Curves (Mean ± 1σ Across {n_seeds} Seeds)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "active_vs_random_learning_curves.png", dpi=150)
    plt.close(fig)


def _plot_error_vs_budget(out_dir: Path, al: dict[str, Any]) -> None:
    cs = al["curve_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panel 1: ω RMSE at early / mid / final observation budget
    total_rounds = len(cs["random"])
    pick_idxs = sorted({0, total_rounds // 4, total_rounds // 2, (3 * total_rounds) // 4, total_rounds - 1})
    labels = [f"{cs['random'][i]['num_train_trajs']} trajs" for i in pick_idxs]
    x = np.arange(len(pick_idxs))
    w = 0.36
    r_vals = [cs["random"][i]["omega_rmse_mean"] for i in pick_idxs]
    a_vals = [cs["active"][i]["omega_rmse_mean"] for i in pick_idxs]
    axes[0].bar(x - w / 2, r_vals, w, color="#dc2626", alpha=0.88, label="Random")
    axes[0].bar(x + w / 2, a_vals, w, color="#2563eb", alpha=0.88, label="Active")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Test Rollout ω RMSE (rad/s)")
    axes[0].set_title("Error vs Observation Budget", fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=9)

    # Panel 2: Mean selected torque RMS (verifying penalty prevents reckless saturation)
    rounds = [p["round_idx"] for p in cs["random"][1:]]
    r_trq = [p["selected_torque_rms_mean"] for p in cs["random"][1:]]
    a_trq = [p["selected_torque_rms_mean"] for p in cs["active"][1:]]
    axes[1].plot(rounds, r_trq, "o--", color="#dc2626", linewidth=2.0, label="Random Torque RMS")
    axes[1].plot(rounds, a_trq, "o-", color="#2563eb", linewidth=2.0, label="Active Torque RMS")
    axes[1].axhline(al["config"]["max_torque"], color="#6b7280", linestyle=":", linewidth=1.4, label="Max Torque Bound")
    axes[1].set_xlabel("Active Learning Round")
    axes[1].set_ylabel("Selected Torque RMS (N·m)")
    axes[1].set_title("Control Effort of Selected Experiments", fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9)

    fig.suptitle("Observation Budget Efficiency & Action Magnitude Check", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "error_vs_observation_budget.png", dpi=150)
    plt.close(fig)


def _plot_ensemble_disagreement(out_dir: Path, sample_trial: TrialResult | None) -> None:
    if sample_trial is None or sample_trial.sample_selection is None:
        return
    sel = sample_trial.sample_selection
    cands = [c for c in sel.candidates if np.isfinite(c.score)]
    if not cands:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    pens = np.array([c.action_penalty for c in cands])
    uncs = np.array([c.predicted_uncertainty for c in cands])
    scores = np.array([c.score for c in cands])

    sc = axes[0].scatter(pens, uncs, c=scores, cmap="viridis", s=55, alpha=0.88, edgecolors="#111827", linewidths=0.4)
    axes[0].scatter(
        [sel.selected.action_penalty],
        [sel.selected.predicted_uncertainty],
        color="#dc2626",
        s=150,
        marker="*",
        zorder=6,
        label=f"Selected ({sel.selected.action_type})",
    )
    cbar = fig.colorbar(sc, ax=axes[0])
    cbar.set_label("Selection Score")
    axes[0].set_xlabel("Extreme-Action Penalty")
    axes[0].set_ylabel("Ensemble Disagreement (ω_std + 0.5 θ_std)")
    axes[0].set_title(f"Candidate Pool ({len(sel.candidates)} candidates)", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9)

    roll = sel.selected.predicted_rollout
    actual = sample_trial.sample_actual_trajectory
    if roll is not None:
        t_pred = np.arange(len(roll.omega)) * (actual.dt if actual is not None else 0.02)
        for m_idx in range(roll.member_omega.shape[0]):
            axes[1].plot(
                t_pred,
                roll.member_omega[m_idx],
                color="#3b82f6",
                alpha=0.45,
                linewidth=1.1,
                label="Ensemble members" if m_idx == 0 else None,
            )
        axes[1].fill_between(
            t_pred,
            roll.omega - 2.0 * roll.omega_std,
            roll.omega + 2.0 * roll.omega_std,
            color="#93c5fd",
            alpha=0.3,
            label="Predicted ±2σ",
        )
        if actual is not None:
            axes[1].plot(actual.times, actual.omega, color="#111827", linewidth=2.0, linestyle="--", label="Actual Simulator (GT)")
        axes[1].set_xlabel("Time (s)")
        axes[1].set_ylabel("Angular Velocity ω (rad/s)")
        axes[1].set_title(f"Disagreement Forecast vs Reality ({sel.selected.action_type})", fontweight="bold")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=8.5)

    fig.suptitle("Uncertainty-Guided Active Selection Diagnostics", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "ensemble_disagreement_visualization.png", dpi=150)
    plt.close(fig)


def _plot_angular_representation(out_dir: Path, rep: dict[str, Any], rep_plot: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))

    regimes = ["in_range", "shifted_2pi", "multi_revolution"]
    r_labels = ["In-Range\n[-π, π]", "Shifted\n±2π", "Multi-Rev\n(|θ| > 3π)"]
    x = np.arange(len(regimes))
    w = 0.36
    raw_v = [rep["raw"][r]["omega_rmse"] for r in regimes]
    per_v = [rep["periodic"][r]["omega_rmse"] for r in regimes]

    b1 = axes[0].bar(x - w / 2, raw_v, w, color="#dc2626", alpha=0.88, label="Raw [θ, ω, u]")
    b2 = axes[0].bar(x + w / 2, per_v, w, color="#2563eb", alpha=0.88, label="Periodic [sin θ, cos θ, ω, u]")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(r_labels)
    axes[0].set_ylabel("Test Rollout ω RMSE (rad/s)")
    axes[0].set_yscale("log")
    axes[0].set_title("Angular Extrapolation RMSE (log scale)", fontweight="bold")
    axes[0].grid(True, axis="y", which="both", alpha=0.3)
    axes[0].legend(fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h * 1.08, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    t = rep_plot["times"]
    axes[1].plot(t, rep_plot["gt_omega"], color="#111827", linewidth=2.1, label="Actual Simulator (GT)")
    axes[1].plot(t, rep_plot["raw_omega"], color="#dc2626", linestyle="--", linewidth=1.6, label="Raw [θ, ω, u]")
    axes[1].plot(t, rep_plot["periodic_omega"], color="#2563eb", linewidth=1.7, alpha=0.9, label="Periodic [sin θ, cos θ, ω, u]")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Angular Velocity ω (rad/s)")
    axes[1].set_title(f"Multi-Revolution Rollout ({rep_plot['trajectory_id']})", fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Angular Representation Comparison: Raw vs Periodic", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "angular_representation_comparison.png", dpi=150)
    plt.close(fig)


def _plot_noise_robustness(out_dir: Path, noise: dict[str, Any]) -> None:
    rows = noise["rows"]
    levels = noise["noise_levels"]
    methods = noise["methods"]
    colors = {"forward": "#dc2626", "savitzky_golay": "#d97706", "weak_form": "#2563eb"}
    labels = {
        "forward": "Raw Forward Diff",
        "savitzky_golay": "Savitzky-Golay Smoothing",
        "weak_form": "Weak-Form ID + SG Residual",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        sub.sort(key=lambda d: d["noise_std"])
        x = [r["noise_std"] for r in sub]
        axes[0].plot(x, [r["omega_rmse"] for r in sub], "o-", color=colors.get(m, "#111827"), linewidth=2.0, label=labels.get(m, m))
        axes[1].plot(x, [r["k_rel_err_pct"] for r in sub], "o-", color=colors.get(m, "#111827"), linewidth=2.0, label=labels.get(m, m))

    axes[0].set_xlabel("Observation Noise Std (rad / rad·s⁻¹)")
    axes[0].set_ylabel("Clean-GT Test Rollout ω RMSE (rad/s)")
    axes[0].set_title("Hybrid Rollout Error vs Sensor Noise", fontweight="bold")
    axes[0].set_xticks(levels)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].set_xlabel("Observation Noise Std (rad / rad·s⁻¹)")
    axes[1].set_ylabel("Baseline `k` Relative Error (%)")
    axes[1].set_title("Parameter Identification Error vs Sensor Noise", fontweight="bold")
    axes[1].set_xticks(levels)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Sensor Noise Robustness: Raw vs Smoothed vs Weak-Form Estimation", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "noise_robustness_comparison.png", dpi=150)
    plt.close(fig)


def _plot_generalization(out_dir: Path, gen: dict[str, Any]) -> None:
    sc = gen["scenarios"]
    s1 = sc["scenario1_same_params_unseen_actions"]["nominal"]["omega_rmse"]
    s2 = sc["scenario2_different_params_with_calibration"]
    s3 = sc["scenario3_different_params_without_calibration"]

    configs = list(s2.keys())
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(configs))
    w = 0.26

    zero_shot = [s3[c]["zero_shot_metrics"]["omega_rmse"] for c in configs]
    base_cal = [s2[c]["baseline_reid_only"]["omega_rmse"] for c in configs]
    hyb_cal = [s2[c]["calibrated_hybrid"]["omega_rmse"] for c in configs]

    b1 = ax.bar(x - w, zero_shot, w, color="#dc2626", alpha=0.88, label="Scenario 3: Zero-Shot (No Calibration)")
    b2 = ax.bar(x, base_cal, w, color="#d97706", alpha=0.88, label="Scenario 2a: Baseline Re-ID Only")
    b3 = ax.bar(x + w, hyb_cal, w, color="#2563eb", alpha=0.88, label="Scenario 2b: Calibrated Hybrid (Retrained)")
    ax.axhline(s1, color="#16a34a", linestyle="--", linewidth=1.8, label=f"Scenario 1: Nominal Unseen Actions ({s1:.4f})")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.set_ylabel("Test Rollout ω RMSE (rad/s)")
    ax.set_title("Cross-Parameter Generalization Across Hidden Pendulum Configurations", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "cross_parameter_generalization.png", dpi=150)
    plt.close(fig)


def _write_report(path: Path, metrics: dict[str, Any]) -> None:
    al = metrics["active_learning"]
    rep = metrics["angular_representation"]
    gen = metrics["generalization"]["scenarios"]
    noise = metrics["noise_robustness"]["rows"]
    env = metrics["environment"]

    lines = [
        "# WORLDMODEL Milestone 2 — Experiment Report",
        "",
        f"- **Device:** `{env.get('device_used')}`"
        + (f" ({env.get('gpu_name')}, {env.get('gpu_memory_mb')} MB)" if env.get("gpu_name") else ""),
        f"- **Total suite runtime:** `{metrics['total_runtime_sec']:.1f} s`",
        f"- **Seeds:** `{al['seeds']}`",
        "",
        "## 1. Active vs Random Experimentation",
        "",
        f"- **Initial dataset:** {al['config']['num_initial_trajectories']} low-excitation trajectories",
        f"- **Active rounds:** {al['config']['num_rounds']} (+1 trajectory/round, identical budgets)",
        f"- **Mid-budget ω RMSE:** Random `{al['mid_random_omega_rmse_mean']:.5f}` vs Active `{al['mid_active_omega_rmse_mean']:.5f}` ({al['mid_relative_diff_pct']:+.1f}%)",
        f"- **Final ω RMSE:** Random `{al['final_random_omega_rmse_mean']:.5f}` vs Active `{al['final_active_omega_rmse_mean']:.5f}` ({al['final_relative_diff_pct']:+.1f}%)",
        f"- **Mean selected torque RMS:** Random `{al['mean_selected_torque_rms_random']:.3f}` vs Active `{al['mean_selected_torque_rms_active']:.3f}` (bound `{al['config']['max_torque']:.1f}`)",
        "",
        "| Seed | Strategy | Steps to ω RMSE ≤ 0.15 | Steps to ≤ 0.08 | Steps to ≤ 0.04 | Steps to ≤ 0.02 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for e in al["efficiency"]:
        def _fmt(val: Any) -> str:
            return str(val) if val is not None else "—"
        lines.append(
            f"| {e['seed']} | `{e['strategy']}` | {_fmt(e['steps_to_0.15'])} | {_fmt(e['steps_to_0.08'])} | {_fmt(e['steps_to_0.04'])} | {_fmt(e['steps_to_0.02'])} |"
        )

    lines.extend([
        "",
        "## 2. Angular Representation: Raw `[θ, ω, u]` vs Periodic `[sin θ, cos θ, ω, u]`",
        "",
        "| Mode | In-Range ω RMSE | Shifted ±2π ω RMSE | Multi-Rev ω RMSE |",
        "|---|---:|---:|---:|",
        f"| `raw` (3D) | {rep['raw']['in_range']['omega_rmse']:.5f} | {rep['raw']['shifted_2pi']['omega_rmse']:.5f} | {rep['raw']['multi_revolution']['omega_rmse']:.5f} |",
        f"| `periodic` (4D) | {rep['periodic']['in_range']['omega_rmse']:.5f} | {rep['periodic']['shifted_2pi']['omega_rmse']:.5f} | {rep['periodic']['multi_revolution']['omega_rmse']:.5f} |",
        "",
        "## 3. Cross-Parameter Generalization",
        "",
        f"- **Scenario 1 (same nominal params, unfamiliar actions):** `ω RMSE = {gen['scenario1_same_params_unseen_actions']['nominal']['omega_rmse']:.5f} rad/s`",
        "",
        "| Pendulum Config | Scenario 3: Zero-Shot ω RMSE | Scenario 2a: Baseline Re-ID Only | Scenario 2b: Calibrated Hybrid | `k` Rel Err |",
        "|---|---:|---:|---:|---:|",
    ])
    for name in gen["scenario2_different_params_with_calibration"]:
        s2 = gen["scenario2_different_params_with_calibration"][name]
        s3 = gen["scenario3_different_params_without_calibration"][name]
        k_err = s2["param_errors"]["rel_errors_pct"]["k"]
        lines.append(
            f"| `{name}` | {s3['zero_shot_metrics']['omega_rmse']:.5f} | {s2['baseline_reid_only']['omega_rmse']:.5f} | {s2['calibrated_hybrid']['omega_rmse']:.5f} | {k_err:.2f}% |"
        )

    lines.extend([
        "",
        "> Note: Zero-shot transfer (Scenario 3) does **not** generalize across changed physical parameters. Scenario 2b uses parameter-specific retraining on 6 calibration trajectories from the target environment.",
        "",
        "## 4. Sensor Noise Robustness (Evaluated on Clean Ground Truth)",
        "",
        "| Noise Std | Method | Clean ω RMSE | `k` Rel Err (%) | `a` Rel Err (%) |",
        "|---:|---|---:|---:|---:|",
    ])
    for r in noise:
        lines.append(
            f"| {r['noise_std']:.3f} | `{r['method']}` | {r['omega_rmse']:.5f} | {r['k_rel_err_pct']:.2f}% | {r['a_rel_err_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## 5. Generated Artifacts",
        "",
        "- `milestone2_metrics.json`, `active_learning_curves.csv`, `active_learning_summary.csv`, `angular_representation_comparison.csv`, `noise_robustness_comparison.csv`, `generalization_results.csv`",
        "- `active_vs_random_learning_curves.png`, `error_vs_observation_budget.png`, `ensemble_disagreement_visualization.png`",
        "- `angular_representation_comparison.png`, `noise_robustness_comparison.png`, `cross_parameter_generalization.png`",
        "- `milestone2_periodic_checkpoint.pt`, `milestone2_active_checkpoint.pt`",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")
