# WORLDMODEL

**Learning the dynamics of physical systems through experimentation.**

WORLDMODEL is an experimental AI research platform that discovers, predicts, and adapts to the dynamics of simulated physical systems strictly from observations and controlled actions — without ever receiving the simulator's hidden physical parameters.

Built across five completed research milestones (M1–M5), it combines analytical system identification, PyTorch neural residual ensembles, uncertainty-guided active experimentation, safe continuous learning with shadow evaluation, multi-environment representation learning, and a live interactive 3D scientific laboratory.

---

## 1. Project Overview

Most AI demos simulate intelligence with hardcoded animations or external language-model APIs. WORLDMODEL takes a grounded scientific approach:

- **Real physics simulators** integrated with fourth-order Runge-Kutta (RK4) in Python/NumPy.
- **Real neural network training** in PyTorch with automatic CUDA acceleration and CPU fallback.
- **Strict parameter isolation** so models must infer dynamics purely from trajectories and applied actions.
- **Measured evaluation** comparing predictions against ground-truth simulators over held-out trajectories and unseen action profiles.
- **100% local execution** with no cloud services or external LLM APIs required.

## 2. Problem Statement

Given only time-series observations of a physical system's state and externally applied actions — and no access to true masses, lengths, gravity, spring stiffness, damping, or nonlinear drag — can a learning system:

1. Identify an interpretable mathematical baseline model?
2. Learn the unmodeled nonlinear dynamics from residual errors?
3. Quantify its own prediction uncertainty and actively choose informative experiments?
4. Safely improve over time from accumulated interaction data without catastrophic forgetting?
5. Generalize or adapt quickly across multiple distinct physical environments?

## 3. Research Objectives

- **Hybrid physics + ML modeling** combining least-squares system identification with neural residual learning inside an RK4 rollout engine.
- **Sample-efficient active experimentation** using neural ensemble disagreement with bounded action penalties.
- **Safe continuous learning** via persistent experience replay, shadow evaluation, promotion gates, and version rollback.
- **Cross-environment dynamics learning** comparing specialist models, a shared environment-conditioned model, and few-shot adaptation.
- **Scientific transparency** through reproducible configurations, isolated test sets, automated tests, and honest reporting of both improvements and failures.

## 4. Architecture Diagram

```mermaid
flowchart LR
    subgraph Sim["Ground-Truth Simulators (Hidden Params)"]
        P["Pendulum (RK4)"]
        S["Spring-Mass-Damper (RK4)"]
        C["Cart-Pole (RK4)"]
    end

    subgraph Engine["Python Learning Engine (PyTorch + NumPy)"]
        ID["System Identification\n(Least Squares / Weak-Form)"]
        NN["Residual / Conditioned\nNeural Ensemble"]
        HY["Hybrid / Generalized\nRK4 Rollout Engine"]
        AL["Active Learning\n(Disagreement Selector)"]
        CL["Continuous Learning\n(Replay + Shadow Gate)"]
        REC["Environment Recognizer\n(with Abstention)"]
    end

    subgraph API["FastAPI + WebSocket Server"]
        REST["REST Endpoints (/api/*)"]
        WS["Live State Stream (WebSocket)"]
    end

    subgraph UI["React + Three.js 3D Laboratory"]
        VIS["3D Ground Truth (Cyan)\nvs AI Open-Loop (Magenta)"]
        CHARTS["Live Telemetry & Benchmarks"]
    end

    Sim -->|"(state, action, next_state)"| ID
    Sim -->|"observations only"| NN
    ID --> HY
    NN --> HY
    HY --> AL
    AL -->|"selected actions"| Sim
    Sim -->|"optional user-enabled"| CL
    CL -->|"approved promotion"| HY
    Sim --> REC
    Engine --> API
    API --> UI
```

## 5. Completed Milestones (M1–M5)

| Milestone | Title | Core Contribution | Status |
|---|---|---|---|
| **M1** | Scientific Simulation & Learning Engine | Hidden-parameter nonlinear pendulum (RK4), OLS baseline ID, 5-member PyTorch residual MLP ensemble, hybrid rollouts, full evaluation suite | Complete |
| **M2** | Active Experimentation, Generalization & Robustness | Uncertainty-guided vs random exploration, periodic `[sin θ, cos θ, ω, u]` encoding, cross-parameter generalization study, sensor noise smoothing (Savitzky-Golay & weak-form) | Complete |
| **M3** | Interactive 3D Scientific Laboratory | FastAPI + WebSocket backend, React/TypeScript/Three.js workstation with 8+ pages, live cyan (GT) vs magenta (AI) pendulum, active learning controls, artifact explorer | Complete |
| **M4** | Continuous Learning & Safe Model Evolution | Persistent SQLite experience collector, trajectory-grouped replay buffer, shadow candidate evaluation, promotion gates, rollback, catastrophic-forgetting experiments | Complete |
| **M5** | Multi-Environment World Learning & Transfer | Generalized environment interface, spring-mass-damper & cart-pole RK4 simulators, specialist vs shared conditioned model, few-shot adaptation, environment recognition with abstention | Complete |

> **Note:** Further research on multi-step stability, conformal uncertainty calibration, and noisy weak-form recognition is planned as future work and is not part of this M1–M5 release.

## 6. Supported Physical Environments

| Environment | State Vector | Action | Governing Dynamics | Validation |
|---|---|---|---|---|
| **Damped Nonlinear Pendulum** (`backend/simulator/pendulum.py`) | `[θ, ω]` | Torque `u` | $\theta' = \omega,\; \omega' = -k\sin\theta - c\omega + au - q\omega|\omega|$ | RK4 convergence, hidden-param isolation tests |
| **Spring-Mass-Damper** (`backend/environments/spring_mass.py`) | `[x, x']` | Force `F` | $m x'' + c x' + kx = F$ | Analytical underdamped max error: `1.48e-09 m` |
| **Cart-Pole** (`backend/environments/cart_pole.py`) | `[x, x', θ, θ']` | Horizontal force `F` | Coupled nonlinear cart-pole equations (`θ = 0` upright) | Conservative energy drift (2.5 s): `5.47e-11 J` |

A simple 2D **particle collisions** environment (`backend/environments/particles.py`) is also included as an optional physics sandbox module with momentum and energy checks. It is not yet integrated into the neural training benchmarks.

## 7. AI Architecture

### Pendulum Hybrid Model (M1–M4)

$$\hat{\omega}' = \underbrace{-\hat{k}\sin(\theta) - \hat{c}\omega + \hat{a}u}_{\text{Least-Squares Baseline}} + \underbrace{f_\phi(\text{input})}_{\text{5-Member PyTorch MLP Ensemble}}$$

- **M1 raw input:** `[θ, ω, u]` → `64 → 64 → 1` (`Tanh`, 4,481 params/member).
- **M2+ periodic input:** `[sin θ, cos θ, ω, u]` → `64 → 64 → 1` (`Tanh`, 4,545 params/member).
- **Training:** Training-only z-score normalization, Adam optimizer, validation-set early stopping, reproducible seeds.
- **Rollouts:** Both baseline and learned residual acceleration are integrated inside RK4. In open-loop forecasts, each model consumes strictly its own prior predicted states — never future ground-truth states.

### Generalized Multi-Environment Model (M5)

`backend/models/generalized_world_model.py` supports heterogeneous state and action dimensions without mixing incompatible representations:

- **Per-environment input encoders:** Periodically encodes angular indices as `(sin θ, cos θ)` while leaving linear positions (`x`) untouched.
- **Per-environment input adapters:** Project encoded state-action vectors into a shared latent space (`LayerNorm + Tanh`).
- **Shared dynamics backbone:** Conditioned on a learned environment family embedding (never hidden physical parameters).
- **Per-environment output adapters:** Predict state-specific accelerations integrated with exact kinematics in RK4.

## 8. Active Learning (M2)

`backend/active_learning/` compares two strategies under **identical** initial datasets, simulator settings, training configs, and interaction budgets across seeds `[42, 101, 202]`:

- **Random Exploration (`RandomExperimentSelector`):** Samples bounded random torque sequences.
- **Uncertainty-Guided Exploration (`UncertaintyGuidedSelector`):** Evaluates candidate torque sequences through the 5-member ensemble, measures trajectory disagreement, penalizes unnecessarily extreme actions, and executes only the highest-utility sequence in the real simulator.

Test trajectories are strictly isolated from active selection.

## 9. Continuous Learning (M4)

`backend/continuous_learning/` enables safe, opt-in learning from live simulator interactions:

1. **Experience Collection:** When explicitly enabled, stores real `[θ_t, ω_t, u_t, θ_{t+1}, ω_{t+1}]` transitions in a local SQLite database separate from M1–M2 datasets.
2. **Replay Buffer:** Groups samples by complete trajectory, prevents duplicates, and balances anchor trajectories to mitigate catastrophic forgetting.
3. **Shadow Training & Evaluation:** Fine-tunes an isolated candidate copy and evaluates both the approved model and candidate on held-out trajectories across one-step and multi-step open-loop horizons.
4. **Promotion Gates & Rollback:** Candidates are **never** promoted automatically. Inferior candidates are blocked/retained for inspection, and approved promotions preserve prior checkpoints for one-click rollback.

## 10. Specialist vs Shared Model Experiments (M5)

All three approaches were trained and evaluated on the same held-out trajectories and unseen action profiles (`chirp`, `square`, `impulse_pulse`, `multisine`):

- **Approach A (Specialist):** Independent ensemble trained per environment.
- **Approach B (Shared Conditioned):** Single shared backbone conditioned on environment identity.
- **Approach C (Few-Shot Adaptation):** Pretrained shared model fine-tuned on only 4 calibration trajectories from an unseen physical parameter configuration, compared against training from scratch on the same 4 trajectories.

## 11. Few-Shot Adaptation Results (M5)

Using **4 calibration trajectories** on unseen physical parameters (measured from `artifacts/milestone5/milestone5_metrics.json`):

| Environment | Zero-Shot OL RMSE | Few-Shot Adapted | From-Scratch (4 trajs) | Gain vs From-Scratch |
|---|---:|---:|---:|---:|
| `pendulum` | 0.6856 | 0.6156 | 0.4948 | **-24.4%** *(negative transfer)* |
| `spring_mass` | 0.3269 | 0.0375 | 0.3048 | **+87.7%** |
| `cart_pole` | 4.1752 | 1.1787 | 2.7269 | **+56.8%** |

## 12. Measured Benchmark Tables

All figures below are copied directly from the saved M1–M5 evaluation reports generated on **NVIDIA GeForce GTX 1660 (6 GB VRAM)**.

### Milestone 1 — Pendulum System Identification & Hybrid Rollout

| Parameter | True (Hidden) | Baseline Estimate | Rel Error |
|---|---:|---:|---:|
| `k` (gravity/length) | 9.8100 | 9.3494 | 4.69% |
| `c` (linear damping) | 0.2500 | 1.6144 | 545.74% *(absorbs omitted drag)* |
| `a` (actuator gain) | 1.5000 | 1.4639 | 2.41% |

| Metric | Baseline (A) | Hybrid (B) | Error Reduction |
|---|---:|---:|---:|
| Full rollout θ RMSE (rad) | 0.15890 | 0.00262 | **98.4%** |
| Full rollout ω RMSE (rad/s) | 0.34879 | 0.00684 | **98.0%** |
| One-step ω RMSE (rad/s) | 0.018150 | 0.000735 | **96.0%** |
| Acceleration residual fit R² | — | 0.99825 | — |

### Milestone 2 — Active vs Random Learning (Seeds `[42, 101, 202]`)

| Budget Stage | Random ω RMSE | Active ω RMSE | Improvement |
|---|---:|---:|---:|
| Mid-budget | 0.30914 | 0.11580 | **+62.5%** |
| Final budget | 0.19358 | 0.06828 | **+64.7%** |

*Mean selected torque RMS:* Random `2.069` vs Active `1.999` (bound `5.0`).

### Milestone 2 — Angular Representation Comparison

| Input Mode | In-Range ω RMSE | Shifted ±2π ω RMSE | Multi-Rev ω RMSE |
|---|---:|---:|---:|
| `raw` `[θ, ω, u]` | 0.01353 | 0.05814 | 0.43924 |
| `periodic` `[sin θ, cos θ, ω, u]` | 0.01789 | **0.01789** | 0.50399 |

### Milestone 4 — Continuous Learning & Replay Ablations (Held-out Eval Seed `9900`)

| Experiment | Mode | Train Samples | Approved ω RMSE | Candidate ω RMSE | Improvement | Gate |
|---|---|---:|---:|---:|---:|---|
| `scale_04_trajs_ft_replay` | `fine_tune` | 2400 | 0.02044 | 0.01931 | +5.53% | PASS |
| `scale_10_trajs_ft_replay` | `fine_tune` | 3400 | 0.02044 | 0.01718 | +15.93% | PASS |
| `scale_20_trajs_ft_replay` | `fine_tune` | 4800 | 0.02044 | 0.01484 | +27.39% | PASS |
| `narrow_no_replay_ft` | `fine_tune` | 1200 | 0.02044 | 0.02420 | -18.43% | BLOCKED |
| `narrow_with_replay_ft` | `fine_tune` | 3000 | 0.02044 | 0.01856 | +9.19% | PASS |
| `from_scratch_12_plus_anc` | `from_scratch` | 3600 | 0.02044 | 0.01433 | +29.88% | PASS |
| `noisy_0.02_ft_replay` | `fine_tune` | 3600 | 0.02044 | 0.04419 | -116.23% | BLOCKED |

### Milestone 5 — Specialist vs Shared Conditioned Model

| Environment | Specialist OL RMSE | Shared OL RMSE | Specialist 1-Step | Shared 1-Step |
|---|---:|---:|---:|---:|
| `pendulum` | **0.16031** | 0.19757 | **0.00662** | 0.00691 |
| `spring_mass` | 0.19498 | **0.18671** | 0.01175 | **0.01164** |
| `cart_pole` | 0.70274 | **0.63549** | 0.01550 | **0.01432** |

### Milestone 5 — Environment Recognition (Clean 40-step Unseen-Param Windows)

- **Clean accuracy:** `100.0%` (`30/30`), abstained: `0`.
- **Abstention checks:** 4-step window → `unknown`, pure noise → `unknown`.

## 13. Research Limitations

Honest reporting of measured limitations is central to WORLDMODEL:

- **Zero-shot cross-parameter transfer fails:** Models trained on nominal pendulum parameters do **not** generalize zero-shot to heavily shifted parameters (e.g., `light_fast` ω RMSE `1.44336 rad/s` without calibration in M2).
- **Negative transfer on pendulum in M5:** The shared conditioned model improved `spring_mass` and `cart_pole`, but trailed the specialist model on `pendulum` (`0.19757` vs `0.16031`) and underperformed from-scratch on 4-trajectory pendulum few-shot adaptation (`-24.4%`).
- **Compounding multi-step rollout error:** `cart_pole` achieved accurate 1-step predictions (`0.01432`) yet accumulated `0.63549` RMSE over 3.0 s open-loop rollouts.
- **High-velocity multi-revolution error:** Periodic `[sin θ, cos θ, ω, u]` encoding eliminated the `±2π` shift jump (`0.01789` vs `0.05814`), but multi-revolution extrapolation remained higher error (`0.50399`).
- **Sensor noise degrades raw finite-difference learning & recognition:** In M4, fine-tuning directly on `σ = 0.02` noisy observations degraded ω RMSE by `-116.23%` (properly caught and blocked by the shadow gate). M5's finite-difference environment recognizer likewise targets clean trajectories and degrades rapidly under observation noise.
- **Under-dispersed raw ensemble uncertainty:** M1's `±2σ` coverage (`87.7%` θ / `85.2%` ω) falls below nominal `95%`, showing that raw ensemble disagreement alone is not a calibrated prediction interval.
- **Simulated scope only:** Results apply to low-dimensional synthetic rigid-body environments, not arbitrary real-world physics or sensor pipelines.

## 14. Interactive Application Screenshots

### Laboratory Overview
![Laboratory Overview](docs/screenshots/laboratory.png)

### Live 3D Pendulum Simulation (Ground Truth Cyan vs Open-Loop AI Magenta)
![Live 3D Pendulum Simulation](docs/screenshots/live_simulation.png)

### Continuous Learning Center (Experience Collector, Shadow Evaluation & Rollback)
![Continuous Learning Center](docs/screenshots/continuous_learning.png)

### Multi-Environment Lab — Spring-Mass-Damper & Live Recognition
![Spring-Mass-Damper 3D](docs/screenshots/multi_env_spring_mass.png)

### Multi-Environment Lab — Cart-Pole & Specialist vs Shared Comparison
![Cart-Pole 3D](docs/screenshots/multi_env_cart_pole.png)

![Specialist vs Shared Benchmark Comparison](docs/screenshots/multi_env_comparison.png)

## 15. Installation Instructions

On a fresh machine, create a Python virtual environment and install both backend and frontend dependencies before running the launcher.

### Backend (Python 3.12)

```powershell
git clone https://github.com/sharkrio31-oss/WorldModel.git
cd WorldModel

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optional CUDA-enabled PyTorch (Windows, CUDA 12.4):

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### Frontend (Node.js 18+)

```powershell
cd frontend
npm install
cd ..
```

## 16. Windows Startup Instructions

Launch both the FastAPI backend (`http://127.0.0.1:8000`) and the React/Three.js frontend (`http://127.0.0.1:5173`) with one command:

```powershell
.\start_worldmodel.ps1
```

Manual startup (two terminals):

```powershell
# Terminal 1 — Backend API (interactive Swagger docs at /docs)
.\.venv\Scripts\python.exe -m uvicorn backend.api.server:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend UI
cd frontend
npm run dev
```

## 17. Testing & Reproducibility Instructions

Run the complete automated backend and ML test suite (M1–M5):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Verify the frontend TypeScript types and production bundle:

```powershell
cd frontend
npm run typecheck
npm run build
```

Reproduce milestone research suites (note: full re-runs take several minutes on a GTX 1660):

```powershell
# Milestone 1: Hybrid pendulum baseline vs residual learning
.\.venv\Scripts\python.exe run_experiment.py

# Milestone 2: Active learning, periodic encoding, generalization & noise
.\.venv\Scripts\python.exe run_milestone2.py

# Milestone 4: Continuous learning replay & forgetting experiments
.\.venv\Scripts\python.exe run_milestone4_research.py

# Milestone 5: Multi-environment specialist, shared, few-shot & recognition
.\.venv\Scripts\python.exe run_milestone5_experiments.py
```

Interactive REST API documentation is available automatically at `http://127.0.0.1:8000/docs` while the backend is running.

## 18. Hardware Requirements

Reference workstation used for all reported benchmarks:

- **CPU:** Intel Core i7-3770 (or equivalent 4-core CPU)
- **GPU:** NVIDIA GeForce GTX 1660 (6 GB VRAM) — *optional; CPU fallback is supported*
- **RAM:** 16 GB system RAM (8 GB minimum for interactive laboratory)
- **OS:** Windows 10/11 (PowerShell) — core Python engine is cross-platform
- **Runtime:** Python 3.12, Node.js 18+

All models are intentionally compact (~4.5K params/member for pendulum specialists; compact latent MLPs for multi-env models) so training and inference stay accessible on consumer hardware.

## 19. Project Structure

```text
WorldModel/
├── backend/
│   ├── simulator/              # M1 RK4 integrator & hidden-parameter pendulum
│   ├── environments/           # M5 generalized interface, spring-mass, cart-pole, particles
│   ├── identification/         # OLS ID, Savitzky-Golay/weak-form smoothing, env recognizer
│   ├── models/                 # Residual MLP, hybrid model, generalized multi-env model
│   ├── active_learning/        # Random & uncertainty-guided experiment selectors
│   ├── continuous_learning/    # Experience store, replay buffer, shadow eval, version manager
│   ├── experiments/            # Dataset generators & reproducible experiment runners
│   ├── evaluation/             # Metrics, plots, JSON/CSV/markdown evaluators
│   ├── api/                    # FastAPI REST endpoints, WebSocket streaming, model registry
│   └── utils/                  # Deterministic seeding & CUDA/CPU selection
├── frontend/
│   ├── src/components/         # Three.js scenes (Pendulum, Spring-Mass, Cart-Pole), charts, nav
│   ├── src/pages/              # Laboratory, Live Sim, Multi-Env, Predictions, AL, CL, Research
│   ├── src/utils/              # WebSocket state streaming hook
│   └── package.json
├── tests/                      # Automated pytest suite (M1–M5: 51 tests)
├── experiments/                # Saved M1 & M2 JSON configurations and random seeds
├── artifacts/                  # Preserved M1, M2, M4 & M5 metrics, reports, plots, checkpoints
├── docs/screenshots/           # Application screenshots referenced in this README
├── run_experiment.py           # M1 CLI entrypoint
├── run_milestone2.py           # M2 CLI entrypoint
├── run_milestone4_research.py  # M4 CLI entrypoint
├── run_milestone5_experiments.py # M5 CLI entrypoint
├── start_worldmodel.ps1        # One-command Windows launcher
├── requirements.txt
├── CONTRIBUTING.md
└── README.md
```

Local runtime SQLite databases (`data/*.sqlite3` and `artifacts/milestone4/research/research_experiences.sqlite3`) are intentionally excluded from version control and created automatically when you run the app or M4 research scripts.

## 20. Future Research Directions

The following are **proposed future directions** not yet implemented in this M1–M5 release:

- **Multi-step rollout stability:** Training with differentiable multi-step RK4 shooting loss and curriculum horizons to reduce long-horizon drift on coupled systems like `cart_pole`.
- **Reducing negative transfer:** Partially shared architectures with lightweight environment-specific residual adapters and balanced per-environment loss weighting.
- **Calibrated uncertainty:** Split conformal prediction intervals conditioned on horizon and environment to achieve reliable empirical coverage.
- **Noise-robust environment recognition:** Replacing raw finite-difference checks with differentiation-free weak-form integral evidence and Bayesian model selection under sensor noise.
- **Multi-seed paired benchmarking:** Expanding evaluations to 10+ independent random seeds with bootstrap confidence intervals and dataset provenance hashes.
- **Particle collision dynamics:** Integrating the existing 2D particle environment into the generalized neural learning and evaluation pipeline.
