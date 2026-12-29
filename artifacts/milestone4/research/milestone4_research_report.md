# WORLDMODEL Milestone 4 — Research Experiments Report

- **Base approved checkpoint:** `artifacts\milestone2\milestone2_periodic_checkpoint.pt`
- **Device:** `cuda` (NVIDIA GeForce GTX 1660)
- **Total runtime:** `236.5 s`
- **Held-out eval seed:** `9900` (strictly disjoint from training & replay anchors)

| Experiment | Mode | Train Samples | Approved OL ω RMSE | Candidate OL ω RMSE | Improvement | 1-Step ω RMSE | Gate |
|---|---|---:|---:|---:|---:|---:|---|
| `scale_04_trajs_ft_replay` | `fine_tune` | 2400 | 0.02044 | 0.01931 | +5.53% | 0.00096 | PASS |
| `scale_10_trajs_ft_replay` | `fine_tune` | 3400 | 0.02044 | 0.01718 | +15.93% | 0.00071 | PASS |
| `scale_20_trajs_ft_replay` | `fine_tune` | 4800 | 0.02044 | 0.01484 | +27.39% | 0.00063 | PASS |
| `narrow_no_replay_ft` | `fine_tune` | 1200 | 0.02044 | 0.02420 | -18.43% | 0.00129 | BLOCKED |
| `narrow_with_replay_ft` | `fine_tune` | 3000 | 0.02044 | 0.01856 | +9.19% | 0.00125 | PASS |
| `from_scratch_12_plus_anc` | `from_scratch` | 3600 | 0.02044 | 0.01433 | +29.88% | 0.00121 | PASS |
| `noisy_0.02_ft_replay` | `fine_tune` | 3600 | 0.02044 | 0.04419 | -116.23% | 0.00172 | BLOCKED |
