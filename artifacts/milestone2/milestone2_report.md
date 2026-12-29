# WORLDMODEL Milestone 2 — Experiment Report

- **Device:** `cuda` (NVIDIA GeForce GTX 1660, 6143.6 MB)
- **Total suite runtime:** `1487.0 s`
- **Seeds:** `[42, 101, 202]`

## 1. Active vs Random Experimentation

- **Initial dataset:** 4 low-excitation trajectories
- **Active rounds:** 8 (+1 trajectory/round, identical budgets)
- **Mid-budget ω RMSE:** Random `0.30914` vs Active `0.11580` (+62.5%)
- **Final ω RMSE:** Random `0.19358` vs Active `0.06828` (+64.7%)
- **Mean selected torque RMS:** Random `2.069` vs Active `1.999` (bound `5.0`)

| Seed | Strategy | Steps to ω RMSE ≤ 0.15 | Steps to ≤ 0.08 | Steps to ≤ 0.04 | Steps to ≤ 0.02 |
|---:|---|---:|---:|---:|---:|
| 42 | `random` | 1925 | — | — | — |
| 42 | `active` | 1400 | 1575 | 1925 | — |
| 101 | `random` | 1050 | 1225 | 1750 | — |
| 101 | `active` | 1575 | 1925 | — | — |
| 202 | `random` | — | — | — | — |
| 202 | `active` | 1225 | 1225 | — | — |

## 2. Angular Representation: Raw `[θ, ω, u]` vs Periodic `[sin θ, cos θ, ω, u]`

| Mode | In-Range ω RMSE | Shifted ±2π ω RMSE | Multi-Rev ω RMSE |
|---|---:|---:|---:|
| `raw` (3D) | 0.01353 | 0.05814 | 0.43924 |
| `periodic` (4D) | 0.01789 | 0.01789 | 0.50399 |

## 3. Cross-Parameter Generalization

- **Scenario 1 (same nominal params, unfamiliar actions):** `ω RMSE = 0.37270 rad/s`

| Pendulum Config | Scenario 3: Zero-Shot ω RMSE | Scenario 2a: Baseline Re-ID Only | Scenario 2b: Calibrated Hybrid | `k` Rel Err |
|---|---:|---:|---:|---:|
| `heavy_damped` | 0.67412 | 0.15996 | 0.08870 | 5.36% |
| `light_fast` | 1.44336 | 1.11223 | 0.36159 | 1.36% |
| `high_drag` | 0.50859 | 0.27812 | 0.11986 | 14.63% |

> Note: Zero-shot transfer (Scenario 3) does **not** generalize across changed physical parameters. Scenario 2b uses parameter-specific retraining on 6 calibration trajectories from the target environment.

## 4. Sensor Noise Robustness (Evaluated on Clean Ground Truth)

| Noise Std | Method | Clean ω RMSE | `k` Rel Err (%) | `a` Rel Err (%) |
|---:|---|---:|---:|---:|
| 0.000 | `forward` | 0.01613 | 3.68% | 2.38% |
| 0.000 | `savitzky_golay` | 0.09952 | 4.98% | 4.69% |
| 0.000 | `weak_form` | 0.09848 | 3.43% | 2.13% |
| 0.005 | `forward` | 0.03466 | 3.68% | 2.38% |
| 0.005 | `savitzky_golay` | 0.09646 | 4.98% | 4.72% |
| 0.005 | `weak_form` | 0.09646 | 3.42% | 2.15% |
| 0.020 | `forward` | 0.06316 | 3.85% | 2.64% |
| 0.020 | `savitzky_golay` | 0.09483 | 5.08% | 4.96% |
| 0.020 | `weak_form` | 0.09031 | 3.52% | 2.38% |
| 0.050 | `forward` | 0.09726 | 4.08% | 2.54% |
| 0.050 | `savitzky_golay` | 0.09643 | 5.24% | 4.96% |
| 0.050 | `weak_form` | 0.09639 | 3.49% | 2.42% |

## 5. Generated Artifacts

- `milestone2_metrics.json`, `active_learning_curves.csv`, `active_learning_summary.csv`, `angular_representation_comparison.csv`, `noise_robustness_comparison.csv`, `generalization_results.csv`
- `active_vs_random_learning_curves.png`, `error_vs_observation_budget.png`, `ensemble_disagreement_visualization.png`
- `angular_representation_comparison.png`, `noise_robustness_comparison.png`, `cross_parameter_generalization.png`
- `milestone2_periodic_checkpoint.pt`, `milestone2_active_checkpoint.pt`
