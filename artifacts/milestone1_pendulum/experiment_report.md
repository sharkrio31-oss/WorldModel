# WORLDMODEL Milestone 1 — Experiment Report

- **Device:** `cuda` (NVIDIA GeForce GTX 1660, 6143.6 MB)
- **Total training time:** `381.96 s`
- **Residual MLP ensemble size:** `5` (4481 trainable params/member)

## 1. System Identification (Baseline Linear-Damping Model)

| Parameter | True | Estimated | Abs Error | Rel Error (%) |
|---|---:|---:|---:|---:|
| `k` (gravity/length) | 9.8100 | 9.3494 | 0.4606 | 4.69% |
| `c` (linear damping) | 0.2500 | 1.6144 | 1.3644 | 545.74% |
| `a` (actuator gain) | 1.5000 | 1.4639 | 0.0361 | 2.41% |

> Note: The true nonlinear drag term `-q * omega * |omega|` (`q = 0.6000`) is intentionally omitted from the baseline, causing the least-squares estimate of `c` to absorb part of the quadratic drag as a biased effective linear damping.

## 2. Test Set Performance: Baseline vs Hybrid

| Evaluation | Metric | Baseline (A) | Hybrid (B) | Error Reduction |
|---|---|---:|---:|---:|
| Full rollout θ (rad) | MAE | 0.10623 | 0.00092 | 99.1% |
| Full rollout θ (rad) | RMSE | 0.15890 | 0.00262 | 98.4% |
| Full rollout ω (rad/s) | MAE | 0.25607 | 0.00248 | 99.0% |
| Full rollout ω (rad/s) | RMSE | 0.34879 | 0.00684 | 98.0% |
| One-step θ (rad) | RMSE | 0.000183 | 0.000007 | — |
| One-step ω (rad/s) | RMSE | 0.018150 | 0.000735 | 96.0% |
| Acceleration ω' (rad/s²) | RMSE | 0.92309 | 0.03863 | 95.8% |
| Acceleration residual fit | R² | — | 0.99825 | — |

## 3. Uncertainty Calibration (Ensemble ±2σ)

- Position θ coverage within ±2σ: `87.7%` (mean σ = `0.00079 rad`)
- Velocity ω coverage within ±2σ: `85.2%` (mean σ = `0.00194 rad/s`)

## 4. Generalization by Test Action Sequence

| Action Type | Count | Baseline ω RMSE | Hybrid ω RMSE |
|---|---:|---:|---:|
| `chirp` | 3 | 0.34798 | 0.01417 |
| `impulse_pulse` | 3 | 0.25717 | 0.00125 |
| `multisine` | 3 | 0.36245 | 0.00282 |
| `square` | 3 | 0.35635 | 0.00455 |
| `step` | 3 | 0.40336 | 0.00178 |

## 5. Generated Artifacts

- `metrics.json`, `summary_metrics.csv`, `per_trajectory_metrics.csv`, `horizon_metrics.csv`, `training_history.csv`
- `position_actual_vs_predicted.png`, `velocity_actual_vs_predicted.png`, `prediction_error_over_time.png`
- `baseline_vs_hybrid_comparison.png`, `training_and_validation_loss.png`, `residual_drag_discovery.png`
- `model_checkpoint.pt`
