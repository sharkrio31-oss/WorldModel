# WORLDMODEL Milestone 5 — Multi-Environment Report

- **Device:** `cuda` (NVIDIA GeForce GTX 1660)
- **Total runtime:** `347.5 s`
- **Cart-pole conservative energy drift (2.5s):** `5.47e-11 J`
- **Spring-mass underdamped analytical max error:** `1.48e-09 m`

## 1. Specialist (A) vs Shared Environment-Conditioned (B)

| Environment | Specialist OL RMSE | Shared OL RMSE | Specialist 1-Step | Shared 1-Step |
|---|---:|---:|---:|---:|
| `pendulum` | 0.16031 | 0.19757 | 0.00662 | 0.00691 |
| `spring_mass` | 0.19498 | 0.18671 | 0.01175 | 0.01164 |
| `cart_pole` | 0.70274 | 0.63549 | 0.01550 | 0.01432 |

## 2. Few-Shot Adaptation (C) vs From-Scratch (4 Calibration Trajectories, Unseen Params)

| Environment | Zero-Shot OL RMSE | Few-Shot Adapted | From-Scratch | Gain vs Scratch |
|---|---:|---:|---:|---:|
| `pendulum` | 0.6856 | 0.6156 | 0.4948 | -24.4% |
| `spring_mass` | 0.3269 | 0.0375 | 0.3048 | +87.7% |
| `cart_pole` | 4.1752 | 1.1787 | 2.7269 | +56.8% |

## 3. Environment Recognition (40-step Unseen-Param Windows)

- **Accuracy:** `100.0%` (`30/30`), abstained: `0`
- **Abstention checks:** 4-step window → `unknown`, pure noise → `unknown`
