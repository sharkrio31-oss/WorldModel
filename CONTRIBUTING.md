# Contributing to WORLDMODEL

Thank you for your interest in contributing to **WORLDMODEL**, an experimental AI research platform for learning, predicting, and adapting to physical dynamics through experimentation.

## Core Principles

1. **Ground-truth integrity**: Physics simulators remain the sole source of truth and must never expose hidden physical parameters to learning models, system identification, or recognition modules.
2. **Honest reporting**: Report measured results as produced by actual experiments, including negative findings, failed ablations, and limitations. Never hardcode or fabricate metrics.
3. **Strict data isolation**: Split training, validation, calibration, and test datasets by complete trajectories or physical configurations — never randomly shuffled timesteps.
4. **Preserve historical artifacts**: Do not overwrite prior milestone checkpoints or benchmark reports when adding new experiments.
5. **Local reproducibility**: Keep core experiments runnable locally on consumer hardware (CPU fallback supported alongside CUDA) without mandatory cloud APIs or external LLMs.

## Local Development Setup

### Prerequisites

- Windows 10/11 (PowerShell) or Linux/macOS
- Python 3.12 (recommended)
- Node.js 18+ and npm
- Optional: NVIDIA GPU with CUDA drivers for faster PyTorch training

### Backend Environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optional CUDA-enabled PyTorch (Windows example for CUDA 12.4):

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### Frontend Environment

```powershell
cd frontend
npm install
```

## Running Tests & Checks

Before opening a pull request, run:

```powershell
# Full backend & ML test suite (M1-M5)
.\.venv\Scripts\python.exe -m pytest -v

# Frontend TypeScript check & production build
cd frontend
npm run typecheck
npm run build
```

## Adding a New Physical Environment

1. Implement the `PhysicalEnvironment` interface in `backend/environments/`.
2. Register the environment in `backend/environments/registry.py`.
3. Add unit tests validating:
   - RK4 numerical accuracy or analytical solution agreement
   - Conservation laws / equilibrium / symmetry checks
   - Determinism under fixed random seeds
   - Isolation of hidden physical parameters from observations
   - Action bounds enforcement
4. Add a matching 3D visualization component in `frontend/src/components/` if exposing the environment in the Multi-Env Lab.

## Pull Request Checklist

- [ ] No secrets, `.env` files, personal paths, or SQLite databases staged.
- [ ] All existing tests pass (`pytest -v`) and new features include automated tests.
- [ ] Frontend compiles cleanly (`npm run typecheck && npm run build`).
- [ ] Any reported metrics cite the script and configuration that produced them.
- [ ] Existing milestone checkpoints remain unmodified.
