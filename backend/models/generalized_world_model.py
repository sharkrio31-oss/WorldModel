"""Generalized environment-conditioned neural world model for Milestone 5.

Architecture:
1. Environment-specific input adapter: encodes angles as ``[sin(θ), cos(θ)]``,
   applies per-environment training-only z-score normalization, and projects into
   a standardized latent vector ``z in R^latent_dim``.
2. Learned environment conditioning embedding ``e_cond in R^cond_dim``
   (strictly identifies environment *family* — never hidden physical parameters).
3. Shared dynamics backbone MLP mapping ``[z, e_cond] -> h in R^hidden_dim``.
4. Environment-specific output adapter mapping ``h -> generalized_accelerations``
   (exact kinematics ``dx/dt = v`` handles positions inside RK4 integration).

Supports:
- Approach A: Specialist models (trained on a single environment).
- Approach B: Shared environment-conditioned model (trained across multiple envs).
- Approach C: Few-shot adaptation (isolated fine-tune on small target calibration data).
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from backend.environments.base import EnvironmentSpec, GeneralTrajectory
from backend.models.residual_network import Normalizer
from backend.simulator.integrator import rk4_step
from backend.utils.reproducibility import select_device, set_global_seed


def encode_env_input(
    states: np.ndarray,
    actions: np.ndarray,
    spec: EnvironmentSpec,
) -> np.ndarray:
    """Encode ``(states, actions)`` with periodic ``[sin θ, cos θ]`` for angles."""
    s = np.asarray(states, dtype=np.float64)
    a = np.asarray(actions, dtype=np.float64)
    if s.ndim == 1:
        s = s.reshape(1, -1)
    if a.ndim == 1:
        a = a.reshape(1, -1) if s.shape[0] == 1 else a.reshape(-1, spec.action_dim)

    cols: list[np.ndarray] = []
    angle_set = set(spec.angle_indices)
    for j in range(spec.state_dim):
        if j in angle_set:
            cols.append(np.sin(s[:, j]))
            cols.append(np.cos(s[:, j]))
        else:
            cols.append(s[:, j])
    for j in range(spec.action_dim):
        cols.append(a[:, j])
    return np.column_stack(cols)


def encoded_input_dim(spec: EnvironmentSpec) -> int:
    """Total encoded input dimensionality for ``spec``."""
    return spec.state_dim + len(spec.angle_indices) + spec.action_dim


def extract_env_accel_samples(
    trajectories: Sequence[GeneralTrajectory],
    spec: EnvironmentSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract midpoint-aligned encoded inputs and finite-difference accelerations."""
    if not trajectories:
        raise ValueError(f"Empty trajectory list for environment '{spec.env_id}'.")

    vel_idx = list(spec.velocity_indices)
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    for traj in trajectories:
        if traj.env_id != spec.env_id:
            raise ValueError(
                f"Incompatible trajectory env_id='{traj.env_id}' passed to '{spec.env_id}' extractor."
            )
        dt = traj.dt
        s_mid = 0.5 * (traj.states[:-1] + traj.states[1:])
        acc = (traj.states[1:, vel_idx] - traj.states[:-1, vel_idx]) / dt
        x_parts.append(encode_env_input(s_mid, traj.actions, spec))
        y_parts.append(acc)

    return (
        np.concatenate(x_parts, axis=0).astype(np.float64),
        np.concatenate(y_parts, axis=0).astype(np.float64),
    )


class ConditionedDynamicsNet(nn.Module):
    """Single ensemble member: env input adapters + shared backbone + env output adapters."""

    def __init__(
        self,
        env_specs: Sequence[EnvironmentSpec],
        latent_dim: int = 48,
        cond_dim: int = 16,
        hidden_dims: tuple[int, ...] = (96, 96),
    ) -> None:
        super().__init__()
        self.env_ids = [s.env_id for s in env_specs]
        self.env_to_idx = {eid: i for i, eid in enumerate(self.env_ids)}
        self.latent_dim = int(latent_dim)
        self.cond_dim = int(cond_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)

        self.input_adapters = nn.ModuleDict(
            {
                s.env_id: nn.Sequential(
                    nn.Linear(encoded_input_dim(s), self.latent_dim),
                    nn.LayerNorm(self.latent_dim),
                    nn.Tanh(),
                )
                for s in env_specs
            }
        )
        self.env_embedding = nn.Embedding(len(env_specs), self.cond_dim)

        layers: list[nn.Module] = []
        in_f = self.latent_dim + self.cond_dim
        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(in_f, h_dim))
            layers.append(nn.Tanh())
            in_f = h_dim
        self.shared_backbone = nn.Sequential(*layers)

        self.output_adapters = nn.ModuleDict(
            {
                s.env_id: nn.Linear(in_f, len(s.velocity_indices))
                for s in env_specs
            }
        )

    def forward(self, x_norm: torch.Tensor, env_id: str) -> torch.Tensor:
        if env_id not in self.input_adapters:
            raise ValueError(f"Unsupported env_id='{env_id}'. Known: {self.env_ids}")
        z = self.input_adapters[env_id](x_norm)
        idx = torch.full((x_norm.shape[0],), self.env_to_idx[env_id], dtype=torch.long, device=x_norm.device)
        cond = self.env_embedding(idx)
        h = self.shared_backbone(torch.cat([z, cond], dim=-1))
        return self.output_adapters[env_id](h)


@dataclass(frozen=True)
class GeneralizedTrainingConfig:
    """Hyperparameters for specialist, shared, or few-shot training."""

    latent_dim: int = 48
    cond_dim: int = 16
    hidden_dims: tuple[int, ...] = (96, 96)
    learning_rate: float = 2e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 120
    patience: int = 18
    ensemble_size: int = 3
    seed: int = 42
    prefer_cuda: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["hidden_dims"] = list(self.hidden_dims)
        return d


@dataclass(frozen=True)
class GeneralizedRollout:
    """Multi-step state forecast with ensemble uncertainty for any environment."""

    states: np.ndarray  # shape (H + 1, state_dim)
    states_std: np.ndarray  # shape (H + 1, state_dim)
    member_states: np.ndarray  # shape (M, H + 1, state_dim)


class GeneralizedWorldModel:
    """Ensemble wrapper for specialist or shared environment-conditioned dynamics."""

    def __init__(
        self,
        env_specs: dict[str, EnvironmentSpec],
        models: list[ConditionedDynamicsNet],
        x_normalizers: dict[str, Normalizer],
        y_normalizers: dict[str, Normalizer],
        device: torch.device,
        model_role: str = "shared",
    ) -> None:
        self.env_specs = dict(env_specs)
        self.models = [m.to(device).eval() for m in models]
        self.x_normalizers = dict(x_normalizers)
        self.y_normalizers = dict(y_normalizers)
        self.device = device
        self.model_role = model_role

        # Mirror small networks on CPU for fast sequential RK4 rollouts.
        self._cpu_models = [copy.deepcopy(m).to(torch.device("cpu")).eval() for m in self.models]

    @property
    def env_ids(self) -> list[str]:
        return list(self.env_specs.keys())

    @property
    def ensemble_size(self) -> int:
        return len(self.models)

    @property
    def params_per_member(self) -> int:
        return sum(p.numel() for p in self.models[0].parameters())

    def supports_env(self, env_id: str) -> bool:
        return env_id in self.env_specs

    def _require_env(self, env_id: str) -> EnvironmentSpec:
        if env_id not in self.env_specs:
            raise ValueError(
                f"Model (role={self.model_role}) does not support env_id='{env_id}'. "
                f"Supported: {self.env_ids}"
            )
        return self.env_specs[env_id]

    def _predict_acc_member_scalar(
        self,
        member_idx: int,
        state: np.ndarray,
        action: np.ndarray,
        env_id: str,
    ) -> np.ndarray:
        spec = self.env_specs[env_id]
        x_enc = encode_env_input(state, action, spec)
        xn = self.x_normalizers[env_id]
        yn = self.y_normalizers[env_id]
        x_norm = ((x_enc - xn.mean) / xn.std).astype(np.float32)
        with torch.no_grad():
            out_n = self._cpu_models[member_idx](torch.from_numpy(x_norm), env_id).numpy().astype(np.float64)[0]
        return out_n * yn.std + yn.mean

    def predict_accelerations(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        env_id: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batch-predict generalized acceleration ``(mean, std)`` for ``env_id``."""
        spec = self._require_env(env_id)
        x_enc = encode_env_input(states, actions, spec)
        xn = self.x_normalizers[env_id]
        yn = self.y_normalizers[env_id]
        x_t = torch.from_numpy(((x_enc - xn.mean) / xn.std).astype(np.float32)).to(self.device)
        preds = []
        with torch.no_grad():
            for m in self.models:
                out_n = m(x_t, env_id).cpu().numpy().astype(np.float64)
                preds.append(out_n * yn.std + yn.mean)
        stacked = np.stack(preds, axis=0)
        return np.mean(stacked, axis=0), np.std(stacked, axis=0, ddof=0) if self.ensemble_size > 1 else np.zeros_like(stacked[0])

    def _member_derivative(
        self,
        member_idx: int,
        state: np.ndarray,
        action_vec: np.ndarray,
        env_id: str,
    ) -> np.ndarray:
        spec = self.env_specs[env_id]
        acc = self._predict_acc_member_scalar(member_idx, state, action_vec, env_id)
        deriv = np.zeros(spec.state_dim, dtype=np.float64)
        for p_i, v_i in zip(spec.position_indices, spec.velocity_indices):
            deriv[p_i] = float(state[v_i])
        for k, v_i in enumerate(spec.velocity_indices):
            deriv[v_i] = float(acc[k])
        return deriv

    def predict_next_state(
        self,
        state: np.ndarray,
        action: np.ndarray | float,
        dt: float,
        env_id: str,
        substeps: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One-step RK4 state prediction returning ``(mean_next, std_next)``."""
        spec = self._require_env(env_id)
        y0 = np.asarray(state, dtype=np.float64).reshape(-1)
        u_vec = np.atleast_1d(np.asarray(action, dtype=np.float64)).reshape(-1)
        m_count = self.ensemble_size
        member_next = np.empty((m_count, spec.state_dim), dtype=np.float64)

        for m_idx in range(m_count):
            def _deriv(s: np.ndarray, _u: float, i: int = m_idx) -> np.ndarray:
                return self._member_derivative(i, s, u_vec, env_id)
            member_next[m_idx] = rk4_step(_deriv, y0, 0.0, dt, substeps=substeps)

        mean = np.mean(member_next, axis=0)
        std = np.std(member_next, axis=0, ddof=0) if m_count > 1 else np.zeros(spec.state_dim, dtype=np.float64)
        return mean, std

    def rollout(
        self,
        initial_state: np.ndarray,
        actions: np.ndarray,
        dt: float,
        env_id: str,
        horizon: int | None = None,
        substeps: int = 1,
    ) -> GeneralizedRollout:
        """Open-loop multi-step RK4 rollout using only ``initial_state`` & ``actions``."""
        spec = self._require_env(env_id)
        act_arr = np.asarray(actions, dtype=np.float64)
        if act_arr.ndim == 1:
            act_arr = act_arr.reshape(-1, spec.action_dim)
        steps = act_arr.shape[0] if horizon is None else min(int(horizon), act_arr.shape[0])
        m_count = self.ensemble_size

        member_states = np.empty((m_count, steps + 1, spec.state_dim), dtype=np.float64)
        y0 = np.asarray(initial_state, dtype=np.float64).reshape(-1)

        for m_idx in range(m_count):
            s = y0.copy()
            member_states[m_idx, 0] = s
            for t in range(steps):
                u_vec = act_arr[t]
                def _deriv(st: np.ndarray, _u: float, i: int = m_idx, u: np.ndarray = u_vec) -> np.ndarray:
                    return self._member_derivative(i, st, u, env_id)
                s = rk4_step(_deriv, s, 0.0, dt, substeps=substeps)
                member_states[m_idx, t + 1] = s

        mean = np.mean(member_states, axis=0)
        std = np.std(member_states, axis=0, ddof=0) if m_count > 1 else np.zeros_like(mean)
        return GeneralizedRollout(states=mean, states_std=std, member_states=member_states)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        first = self.models[0]
        payload = {
            "format": "generalized_world_model_v1",
            "model_role": self.model_role,
            "env_specs": {eid: asdict(s) for eid, s in self.env_specs.items()},
            "latent_dim": first.latent_dim,
            "cond_dim": first.cond_dim,
            "hidden_dims": list(first.hidden_dims),
            "state_dicts": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self.models],
            "x_normalizers": {eid: n.to_dict() for eid, n in self.x_normalizers.items()},
            "y_normalizers": {eid: n.to_dict() for eid, n in self.y_normalizers.items()},
        }
        torch.save(payload, target)

    @classmethod
    def load(cls, path: str | Path, device: torch.device | None = None) -> "GeneralizedWorldModel":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("format") != "generalized_world_model_v1":
            raise ValueError("Incompatible checkpoint format (expected 'generalized_world_model_v1').")
        target_device = device if device is not None else select_device(True)
        specs: dict[str, EnvironmentSpec] = {}
        for eid, sd in payload["env_specs"].items():
            specs[eid] = EnvironmentSpec(
                env_id=sd["env_id"],
                name=sd["name"],
                description=sd["description"],
                state_dim=int(sd["state_dim"]),
                action_dim=int(sd["action_dim"]),
                state_names=tuple(sd["state_names"]),
                state_units=tuple(sd["state_units"]),
                action_names=tuple(sd["action_names"]),
                action_units=tuple(sd["action_units"]),
                action_bounds=tuple((float(b[0]), float(b[1])) for b in sd["action_bounds"]),
                position_indices=tuple(int(i) for i in sd["position_indices"]),
                velocity_indices=tuple(int(i) for i in sd["velocity_indices"]),
                angle_indices=tuple(int(i) for i in sd["angle_indices"]),
                default_dt=float(sd["default_dt"]),
                default_initial_state=tuple(float(v) for v in sd["default_initial_state"]),
            )
        spec_list = list(specs.values())
        models = []
        for sdict in payload["state_dicts"]:
            m = ConditionedDynamicsNet(
                env_specs=spec_list,
                latent_dim=int(payload["latent_dim"]),
                cond_dim=int(payload["cond_dim"]),
                hidden_dims=tuple(int(h) for h in payload["hidden_dims"]),
            )
            m.load_state_dict(sdict)
            models.append(m)
        x_norms = {eid: Normalizer.from_dict(d) for eid, d in payload["x_normalizers"].items()}
        y_norms = {eid: Normalizer.from_dict(d) for eid, d in payload["y_normalizers"].items()}
        return cls(
            env_specs=specs,
            models=models,
            x_normalizers=x_norms,
            y_normalizers=y_norms,
            device=target_device,
            model_role=str(payload.get("model_role", "shared")),
        )


def train_generalized_world_model(
    env_specs: dict[str, EnvironmentSpec],
    train_by_env: dict[str, list[GeneralTrajectory]],
    val_by_env: dict[str, list[GeneralTrajectory]],
    config: GeneralizedTrainingConfig,
    model_role: str = "shared",
    init_from_model: GeneralizedWorldModel | None = None,
    device: torch.device | None = None,
) -> tuple[GeneralizedWorldModel, dict[str, Any]]:
    """Train a specialist, shared multi-env, or few-shot adapted ``GeneralizedWorldModel``."""
    chosen_device = device if device is not None else select_device(config.prefer_cuda)
    env_ids = list(env_specs.keys())

    x_tr_raw: dict[str, np.ndarray] = {}
    y_tr_raw: dict[str, np.ndarray] = {}
    x_va_raw: dict[str, np.ndarray] = {}
    y_va_raw: dict[str, np.ndarray] = {}
    x_norms: dict[str, Normalizer] = {}
    y_norms: dict[str, Normalizer] = {}

    for eid in env_ids:
        spec = env_specs[eid]
        xtr, ytr = extract_env_accel_samples(train_by_env[eid], spec)
        xva, yva = extract_env_accel_samples(val_by_env[eid], spec)
        x_tr_raw[eid], y_tr_raw[eid] = xtr, ytr
        x_va_raw[eid], y_va_raw[eid] = xva, yva
        if init_from_model is not None and eid in init_from_model.x_normalizers:
            x_norms[eid] = copy.deepcopy(init_from_model.x_normalizers[eid])
            y_norms[eid] = copy.deepcopy(init_from_model.y_normalizers[eid])
        else:
            x_norms[eid] = Normalizer.fit(xtr)
            y_norms[eid] = Normalizer.fit(ytr)

    x_tr_t = {eid: torch.from_numpy(x_norms[eid].transform(x_tr_raw[eid]).astype(np.float32)).to(chosen_device) for eid in env_ids}
    y_tr_t = {eid: torch.from_numpy(y_norms[eid].transform(y_tr_raw[eid]).astype(np.float32)).to(chosen_device) for eid in env_ids}
    x_va_t = {eid: torch.from_numpy(x_norms[eid].transform(x_va_raw[eid]).astype(np.float32)).to(chosen_device) for eid in env_ids}
    y_va_t = {eid: torch.from_numpy(y_norms[eid].transform(y_va_raw[eid]).astype(np.float32)).to(chosen_device) for eid in env_ids}

    spec_list = [env_specs[eid] for eid in env_ids]
    criterion = nn.MSELoss()
    t0 = time.perf_counter()

    trained_models: list[ConditionedDynamicsNet] = []
    best_val_losses: list[float] = []
    best_epochs: list[int] = []
    mean_tr_hist: list[list[float]] = []
    mean_va_hist: list[list[float]] = []

    for m_idx in range(config.ensemble_size):
        m_seed = config.seed + m_idx * 1009
        set_global_seed(m_seed)

        if init_from_model is not None:
            src_idx = m_idx % init_from_model.ensemble_size
            model = ConditionedDynamicsNet(
                env_specs=[init_from_model.env_specs[e] for e in init_from_model.env_ids],
                latent_dim=init_from_model.models[src_idx].latent_dim,
                cond_dim=init_from_model.models[src_idx].cond_dim,
                hidden_dims=init_from_model.models[src_idx].hidden_dims,
            )
            model.load_state_dict({k: v.detach().cpu().clone() for k, v in init_from_model.models[src_idx].state_dict().items()})
            model = model.to(chosen_device)
        else:
            model = ConditionedDynamicsNet(
                env_specs=spec_list,
                latent_dim=config.latent_dim,
                cond_dim=config.cond_dim,
                hidden_dims=config.hidden_dims,
            ).to(chosen_device)

        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        gen = torch.Generator()
        gen.manual_seed(m_seed)

        def _val_loss() -> float:
            model.eval()
            with torch.no_grad():
                vals = [float(criterion(model(x_va_t[e], e), y_va_t[e]).item()) for e in env_ids]
            return float(np.mean(vals))

        best_val = _val_loss() if init_from_model is not None else float("inf")
        best_ep = 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        no_improve = 0
        tr_curve: list[float] = []
        va_curve: list[float] = []

        # Balanced per-environment mini-batching per epoch.
        max_n = max(x_tr_t[e].shape[0] for e in env_ids)
        bs = min(config.batch_size, max(32, max_n))
        n_steps = max(1, (max_n + bs - 1) // bs)

        for ep in range(1, config.max_epochs + 1):
            model.train()
            perms = {e: torch.randperm(x_tr_t[e].shape[0], generator=gen).to(chosen_device) for e in env_ids}
            ep_loss_sum = 0.0

            for step_i in range(n_steps):
                optimizer.zero_grad(set_to_none=True)
                total_loss = torch.zeros((), device=chosen_device)
                for e in env_ids:
                    n_e = x_tr_t[e].shape[0]
                    start = (step_i * bs) % n_e
                    end = min(start + bs, n_e)
                    idx = perms[e][start:end]
                    if idx.numel() == 0:
                        idx = perms[e][: min(bs, n_e)]
                    total_loss = total_loss + criterion(model(x_tr_t[e][idx], e), y_tr_t[e][idx])
                total_loss = total_loss / len(env_ids)
                total_loss.backward()
                optimizer.step()
                ep_loss_sum += float(total_loss.item())

            ep_tr = ep_loss_sum / n_steps
            ep_va = _val_loss()
            tr_curve.append(ep_tr)
            va_curve.append(ep_va)

            if ep_va < best_val - 1e-7:
                best_val = ep_va
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= config.patience:
                    break

        model.load_state_dict({k: v.to(chosen_device) for k, v in best_state.items()})
        model.eval()
        trained_models.append(model)
        best_val_losses.append(best_val)
        best_epochs.append(best_ep)
        mean_tr_hist.append(tr_curve)
        mean_va_hist.append(va_curve)

    elapsed = time.perf_counter() - t0
    final_specs = init_from_model.env_specs if init_from_model is not None else env_specs
    final_x_norms = init_from_model.x_normalizers if init_from_model is not None else x_norms
    final_y_norms = init_from_model.y_normalizers if init_from_model is not None else y_norms

    wrapped = GeneralizedWorldModel(
        env_specs=final_specs,
        models=trained_models,
        x_normalizers=final_x_norms,
        y_normalizers=final_y_norms,
        device=chosen_device,
        model_role=model_role,
    )
    info = {
        "training_time_sec": round(elapsed, 2),
        "device_used": str(chosen_device),
        "params_per_member": wrapped.params_per_member,
        "best_epochs": best_epochs,
        "best_val_losses": best_val_losses,
        "train_samples": {e: int(x_tr_raw[e].shape[0]) for e in env_ids},
        "val_samples": {e: int(x_va_raw[e].shape[0]) for e in env_ids},
    }
    return wrapped, info
