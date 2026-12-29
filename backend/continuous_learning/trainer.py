"""Candidate continuous fine-tuning engine for the 5-member residual MLP ensemble.

Creates an isolated copy of the approved checkpoint, preserves its mathematical
baseline ``(k, c, a)`` and input/target normalizers (during fine-tuning),
enforces periodic ``[sin(theta), cos(theta), omega, u]`` feature compatibility,
and supports reproducible cancellation-safe background training.
"""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import asdict, dataclass
from typing import Callable, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn

from backend.identification.system_identifier import SystemIdentifier, extract_acceleration_dataset
from backend.models.hybrid_model import HybridWorldModel
from backend.models.residual_network import (
    Normalizer,
    ResidualEnsemble,
    ResidualMLP,
    encode_feature_matrix,
)
from backend.simulator.pendulum import Trajectory
from backend.utils.reproducibility import select_device, set_global_seed

TrainingMode = Literal["fine_tune", "from_scratch"]


@dataclass(frozen=True)
class CandidateTrainingConfig:
    """Reproducible configuration for candidate model training."""

    training_mode: TrainingMode = "fine_tune"
    max_epochs: int = 40
    patience: int = 10
    batch_size: int = 128
    learning_rate: float = 4e-4
    weight_decay: float = 1e-5
    min_delta: float = 1e-7
    replay_anchor_count: int = 10
    val_fraction: float = 0.25
    seed: int = 42
    prefer_cuda: bool = True

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateTrainingOutput:
    """Trained candidate model with per-member curves and metadata."""

    candidate_model: HybridWorldModel
    train_loss_curve: list[float]
    val_loss_curve: list[float]
    best_epochs: list[int]
    best_val_losses: list[float]
    training_time_sec: float
    device_used: str
    cancelled: bool
    train_samples: int
    val_samples: int


def _clone_member(member: ResidualMLP, device: torch.device, reinit: bool, seed: int) -> ResidualMLP:
    if reinit:
        set_global_seed(seed)
        fresh = ResidualMLP(
            input_dim=member.input_dim,
            hidden_dims=member.hidden_dims,
            activation=member.activation_name,
        ).to(device)
        return fresh
    cloned = ResidualMLP(
        input_dim=member.input_dim,
        hidden_dims=member.hidden_dims,
        activation=member.activation_name,
    )
    cloned.load_state_dict({k: v.detach().cpu().clone() for k, v in member.state_dict().items()})
    return cloned.to(device)


def train_candidate_model(
    base_model: HybridWorldModel,
    train_trajectories: Sequence[Trajectory],
    val_trajectories: Sequence[Trajectory],
    config: CandidateTrainingConfig,
    device: torch.device | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[dict[str, object]], None] | None = None,
) -> CandidateTrainingOutput:
    """Fine-tune (or retrain from scratch) an isolated copy of ``base_model``.

    Never mutates ``base_model`` in place. Enforces matching periodic feature
    representation and preserves the approved mathematical baseline parameters.
    """
    if base_model.feature_mode != "periodic":
        raise ValueError(
            f"Continuous learning requires periodic [sin(θ), cos(θ), ω, u] checkpoint, "
            f"got feature_mode='{base_model.feature_mode}'."
        )
    if not train_trajectories or not val_trajectories:
        raise ValueError("Both train_trajectories and val_trajectories must be non-empty.")

    chosen_device = device if device is not None else select_device(config.prefer_cuda)
    feature_mode = "periodic"

    # Preserve exact mathematical baseline parameters from approved model.
    ident_copy = SystemIdentifier(
        diff_method=base_model.identifier.diff_method,
        use_midpoint=base_model.identifier.use_midpoint,
    )
    ident_copy.params = copy.deepcopy(base_model.baseline_params)

    # Extract residual learning targets strictly using approved baseline.
    tr_ds = extract_acceleration_dataset(train_trajectories, diff_method="forward", use_midpoint=True)
    va_ds = extract_acceleration_dataset(val_trajectories, diff_method="forward", use_midpoint=True)

    tr_base_acc = ident_copy.predict_acceleration(tr_ds.theta, tr_ds.omega, tr_ds.actions)
    va_base_acc = ident_copy.predict_acceleration(va_ds.theta, va_ds.omega, va_ds.actions)
    tr_y_raw = (tr_ds.omega_dot - tr_base_acc).reshape(-1, 1)
    va_y_raw = (va_ds.omega_dot - va_base_acc).reshape(-1, 1)

    tr_x_raw = encode_feature_matrix(tr_ds.features, feature_mode=feature_mode)
    va_x_raw = encode_feature_matrix(va_ds.features, feature_mode=feature_mode)

    # Fine-tuning preserves approved normalizers so existing weights stay aligned;
    # from-scratch training fits normalizers strictly on the training split.
    if config.training_mode == "fine_tune":
        x_norm = copy.deepcopy(base_model.residual_ensemble.x_normalizer)
        y_norm = copy.deepcopy(base_model.residual_ensemble.y_normalizer)
    else:
        x_norm = Normalizer.fit(tr_x_raw)
        y_norm = Normalizer.fit(tr_y_raw)

    x_tr_t = torch.from_numpy(x_norm.transform(tr_x_raw).astype(np.float32)).to(chosen_device)
    y_tr_t = torch.from_numpy(y_norm.transform(tr_y_raw).astype(np.float32)).to(chosen_device)
    x_va_t = torch.from_numpy(x_norm.transform(va_x_raw).astype(np.float32)).to(chosen_device)
    y_va_t = torch.from_numpy(y_norm.transform(va_y_raw).astype(np.float32)).to(chosen_device)

    n_train = x_tr_t.shape[0]
    batch_size = min(max(16, config.batch_size), n_train)
    ens_size = base_model.residual_ensemble.size

    criterion = nn.MSELoss()
    trained_models: list[ResidualMLP] = []
    member_train_curves: list[list[float]] = []
    member_val_curves: list[list[float]] = []
    best_epochs: list[int] = []
    best_val_losses: list[float] = []
    cancelled = False

    t0 = time.perf_counter()

    for m_idx in range(ens_size):
        if cancel_event and cancel_event.is_set():
            cancelled = True
            break

        m_seed = config.seed + m_idx * 1009
        set_global_seed(m_seed)
        member = _clone_member(
            base_model.residual_ensemble.models[m_idx],
            device=chosen_device,
            reinit=(config.training_mode == "from_scratch"),
            seed=m_seed,
        )
        optimizer = torch.optim.Adam(
            member.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        gen = torch.Generator()
        gen.manual_seed(m_seed)

        # Evaluate initial validation loss before any update so regression is impossible to hide.
        member.eval()
        with torch.no_grad():
            init_val_loss = float(criterion(member(x_va_t), y_va_t).item())

        best_val = init_val_loss
        best_ep = 0
        best_state = {k: v.detach().cpu().clone() for k, v in member.state_dict().items()}
        no_improve = 0
        tr_hist: list[float] = []
        va_hist: list[float] = []

        for epoch in range(1, config.max_epochs + 1):
            if cancel_event and cancel_event.is_set():
                cancelled = True
                break

            member.train()
            perm = torch.randperm(n_train, generator=gen).to(chosen_device)
            running = 0.0
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                bx = x_tr_t[idx]
                by = y_tr_t[idx]
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(member(bx), by)
                loss.backward()
                optimizer.step()
                running += float(loss.item()) * bx.shape[0]

            ep_tr = running / max(n_train, 1)
            member.eval()
            with torch.no_grad():
                ep_va = float(criterion(member(x_va_t), y_va_t).item())

            tr_hist.append(ep_tr)
            va_hist.append(ep_va)

            if ep_va < best_val - config.min_delta:
                best_val = ep_va
                best_ep = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in member.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= config.patience:
                    break

            if progress_cb and (epoch == 1 or epoch % 5 == 0 or epoch == config.max_epochs):
                overall_frac = ((m_idx + epoch / max(config.max_epochs, 1)) / ens_size) * 100.0
                progress_cb(
                    {
                        "member_index": m_idx,
                        "ensemble_size": ens_size,
                        "epoch": epoch,
                        "max_epochs": config.max_epochs,
                        "train_loss": ep_tr,
                        "val_loss": ep_va,
                        "progress_pct": round(min(99.0, overall_frac), 1),
                    }
                )

        member.load_state_dict({k: v.to(chosen_device) for k, v in best_state.items()})
        member.eval()
        trained_models.append(member)
        member_train_curves.append(tr_hist)
        member_val_curves.append(va_hist)
        best_epochs.append(best_ep)
        best_val_losses.append(best_val)

    elapsed = time.perf_counter() - t0

    # Pad ragged early-stopped curves to average cleanly across completed members.
    mean_tr_curve: list[float] = []
    mean_va_curve: list[float] = []
    if member_train_curves:
        max_len = max(len(c) for c in member_train_curves)
        for ep_i in range(max_len):
            tr_vals = [c[min(ep_i, len(c) - 1)] for c in member_train_curves if c]
            va_vals = [c[min(ep_i, len(c) - 1)] for c in member_val_curves if c]
            mean_tr_curve.append(float(np.mean(tr_vals)))
            mean_va_curve.append(float(np.mean(va_vals)))

    if not trained_models:
        # Fully cancelled before finishing even member 0.
        candidate_ensemble = ResidualEnsemble(
            models=[copy.deepcopy(m).to(chosen_device).eval() for m in base_model.residual_ensemble.models],
            x_normalizer=x_norm,
            y_normalizer=y_norm,
            device=chosen_device,
            feature_mode=feature_mode,
        )
    else:
        # If cancelled mid-ensemble, keep already-finished members (caller discards on cancel).
        candidate_ensemble = ResidualEnsemble(
            models=trained_models,
            x_normalizer=x_norm,
            y_normalizer=y_norm,
            device=chosen_device,
            feature_mode=feature_mode,
        )

    return CandidateTrainingOutput(
        candidate_model=HybridWorldModel(identifier=ident_copy, residual_ensemble=candidate_ensemble),
        train_loss_curve=mean_tr_curve,
        val_loss_curve=mean_va_curve,
        best_epochs=best_epochs,
        best_val_losses=best_val_losses,
        training_time_sec=elapsed,
        device_used=str(chosen_device),
        cancelled=cancelled,
        train_samples=int(n_train),
        val_samples=int(x_va_t.shape[0]),
    )
