"""PyTorch MLP residual model with normalization, early stopping, and ensembling.

The network takes normalized inputs ``[theta, omega, u]`` and predicts the
acceleration residual unexplained by the mathematical baseline model:
    residual_target = observed_omega_dot - baseline_omega_dot
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from backend.utils.reproducibility import select_device, set_global_seed

ActivationName = Literal["tanh", "relu"]
FeatureMode = Literal["raw", "periodic"]


def feature_dim_for_mode(feature_mode: FeatureMode) -> int:
    """Return input dimensionality for the selected angular representation."""
    if feature_mode == "raw":
        return 3
    if feature_mode == "periodic":
        return 4
    raise ValueError(f"Unsupported feature_mode: {feature_mode!r}")


def encode_features(
    theta: np.ndarray | float,
    omega: np.ndarray | float,
    action: np.ndarray | float,
    feature_mode: FeatureMode = "raw",
) -> np.ndarray:
    """Encode ``(theta, omega, u)`` into either raw or periodic features.

    - ``"raw"``: ``[theta, omega, u]`` (Milestone 1 compatible)
    - ``"periodic"``: ``[sin(theta), cos(theta), omega, u]``
    """
    th = np.asarray(theta, dtype=np.float64).reshape(-1)
    om = np.asarray(omega, dtype=np.float64).reshape(-1)
    act = np.asarray(action, dtype=np.float64).reshape(-1)
    if feature_mode == "raw":
        return np.column_stack([th, om, act])
    if feature_mode == "periodic":
        return np.column_stack([np.sin(th), np.cos(th), om, act])
    raise ValueError(f"Unsupported feature_mode: {feature_mode!r}")


def encode_feature_matrix(
    raw_features: np.ndarray,
    feature_mode: FeatureMode = "raw",
) -> np.ndarray:
    """Convert raw ``(N, 3)`` matrix ``[theta, omega, u]`` to target representation."""
    arr = np.asarray(raw_features, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if feature_mode == "raw":
        if arr.shape[1] != 3:
            raise ValueError(f"Expected 3 features for raw mode, got {arr.shape}")
        return arr
    if feature_mode == "periodic":
        if arr.shape[1] == 4:
            return arr
        if arr.shape[1] != 3:
            raise ValueError(f"Expected 3 raw features to encode as periodic, got {arr.shape}")
        return encode_features(arr[:, 0], arr[:, 1], arr[:, 2], feature_mode="periodic")
    raise ValueError(f"Unsupported feature_mode: {feature_mode!r}")


@dataclass(frozen=True)
class Normalizer:
    """Feature or target z-score normalizer computed strictly on training data."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray, eps: float = 1e-8) -> "Normalizer":
        """Fit mean and standard deviation along axis 0."""
        arr = np.asarray(values, dtype=np.float64)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std = np.where(std < eps, 1.0, std)
        return cls(mean=mean, std=std)

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Apply standardization ``(x - mean) / std``."""
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        """Invert standardization ``x * std + mean``."""
        return np.asarray(values, dtype=np.float64) * self.std + self.mean

    def to_dict(self) -> dict[str, list[float]]:
        """Serialize statistics to Python lists."""
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> "Normalizer":
        """Reconstruct a ``Normalizer`` from serialized lists."""
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float64),
            std=np.asarray(data["std"], dtype=np.float64),
        )


class ResidualMLP(nn.Module):
    """Small multilayer perceptron mapping ``[theta, omega, u] -> residual_acc``."""

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dims: tuple[int, ...] = (64, 64),
        activation: ActivationName = "tanh",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.activation_name: ActivationName = activation

        act_cls: type[nn.Module]
        if activation == "tanh":
            act_cls = nn.Tanh
        elif activation == "relu":
            act_cls = nn.ReLU
        else:
            raise ValueError(f"Unsupported activation: {activation!r}")

        layers: list[nn.Module] = []
        in_features = input_dim
        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(in_features, h_dim))
            layers.append(act_cls())
            in_features = h_dim
        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning tensor of shape ``(batch, 1)``."""
        return self.network(x)


@dataclass(frozen=True)
class ResidualTrainingConfig:
    """Hyperparameters for residual network ensemble training."""

    hidden_dims: tuple[int, ...] = (64, 64)
    activation: ActivationName = "tanh"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 250
    patience: int = 25
    min_delta: float = 1e-7
    ensemble_size: int = 5
    feature_mode: FeatureMode = "raw"
    seed: int = 42
    prefer_cuda: bool = True

    def to_dict(self) -> dict[str, object]:
        """Serialize configuration to a JSON-friendly dict."""
        data = asdict(self)
        data["hidden_dims"] = list(self.hidden_dims)
        return data


@dataclass(frozen=True)
class SingleMemberHistory:
    """Training history and summary statistics for one ensemble member."""

    member_index: int
    seed: int
    train_losses: list[float]
    val_losses: list[float]
    best_epoch: int
    best_val_loss: float
    training_time_sec: float


@dataclass(frozen=True)
class ResidualTrainingResult:
    """Result object returned by ``train_residual_ensemble``."""

    ensemble: "ResidualEnsemble"
    histories: list[SingleMemberHistory]
    total_training_time_sec: float
    device_used: str


class ResidualEnsemble:
    """Ensemble wrapper around one or more trained ``ResidualMLP`` networks.

    Handles feature standardization, target un-scaling, and epistemic
    uncertainty estimation via ensemble disagreement.
    """

    def __init__(
        self,
        models: list[ResidualMLP],
        x_normalizer: Normalizer,
        y_normalizer: Normalizer,
        device: torch.device,
        feature_mode: FeatureMode = "raw",
    ) -> None:
        if not models:
            raise ValueError("ResidualEnsemble requires at least one model.")
        self.models = [m.to(device).eval() for m in models]
        self.x_normalizer = x_normalizer
        self.y_normalizer = y_normalizer
        self.device = device
        self.feature_mode: FeatureMode = feature_mode
        self.input_dim: int = feature_dim_for_mode(feature_mode)

        # Pre-compute flat NumPy normalizer constants and weight mirrors for fast scalar RK4 steps.
        self._x_mean = x_normalizer.mean.astype(np.float64)
        self._x_std = x_normalizer.std.astype(np.float64)
        self._y_mean = float(y_normalizer.mean[0])
        self._y_std = float(y_normalizer.std[0])
        self._np_layers: list[list[tuple[np.ndarray, np.ndarray]]] = [
            [
                (
                    layer.weight.detach().cpu().numpy().astype(np.float64),
                    layer.bias.detach().cpu().numpy().astype(np.float64),
                )
                for layer in model.network
                if isinstance(layer, nn.Linear)
            ]
            for model in self.models
        ]
        self._activations: list[ActivationName] = [m.activation_name for m in self.models]

    @property
    def size(self) -> int:
        """Number of neural networks in the ensemble."""
        return len(self.models)

    @property
    def parameter_count(self) -> int:
        """Total trainable parameters across one member."""
        return sum(p.numel() for p in self.models[0].parameters())

    def predict_all_members(self, features: np.ndarray) -> np.ndarray:
        """Predict residuals from every ensemble member.

        Parameters
        ----------
        features:
            Raw ``(N, 3)`` array ``[theta, omega, u]``, or already-encoded
            ``(N, input_dim)`` array matching ``self.feature_mode``.

        Returns
        -------
        np.ndarray
            Predictions of shape ``(ensemble_size, N)`` in physical units (rad/s^2).
        """
        arr = encode_feature_matrix(features, feature_mode=self.feature_mode)
        x_norm = ((arr - self.x_normalizer.mean) / self.x_normalizer.std).astype(np.float32)
        x_tensor = torch.from_numpy(x_norm).to(self.device)

        preds: list[np.ndarray] = []
        with torch.no_grad():
            for model in self.models:
                out_norm = model(x_tensor).squeeze(-1).cpu().numpy().astype(np.float64)
                out_phys = out_norm * self._y_std + self._y_mean
                preds.append(out_phys)

        return np.stack(preds, axis=0)

    def _encode_scalar(self, theta: float, omega: float, action: float) -> np.ndarray:
        if self.feature_mode == "periodic":
            return np.array(
                [
                    (math.sin(theta) - self._x_mean[0]) / self._x_std[0],
                    (math.cos(theta) - self._x_mean[1]) / self._x_std[1],
                    (omega - self._x_mean[2]) / self._x_std[2],
                    (action - self._x_mean[3]) / self._x_std[3],
                ],
                dtype=np.float64,
            )
        return np.array(
            [
                (theta - self._x_mean[0]) / self._x_std[0],
                (omega - self._x_mean[1]) / self._x_std[1],
                (action - self._x_mean[2]) / self._x_std[2],
            ],
            dtype=np.float64,
        )

    def _np_forward_single(self, member_index: int, x_norm: np.ndarray) -> float:
        layers = self._np_layers[member_index]
        act = self._activations[member_index]
        h = x_norm
        last_idx = len(layers) - 1
        for i, (w, b) in enumerate(layers):
            h = w @ h + b
            if i < last_idx:
                h = np.tanh(h) if act == "tanh" else np.maximum(0.0, h)
        return float(h[0])

    def predict_member_scalar(self, member_index: int, theta: float, omega: float, action: float) -> float:
        """Fast scalar prediction for a single ensemble member during RK4 rollout."""
        x_norm = self._encode_scalar(theta, omega, action)
        out_norm = self._np_forward_single(member_index, x_norm)
        return out_norm * self._y_std + self._y_mean

    def predict_mean_scalar(self, theta: float, omega: float, action: float) -> float:
        """Fast scalar ensemble-mean residual prediction."""
        x_norm = self._encode_scalar(theta, omega, action)
        total = sum(self._np_forward_single(idx, x_norm) for idx in range(len(self.models)))
        mean_norm = total / len(self.models)
        return mean_norm * self._y_std + self._y_mean

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ensemble ``(mean, std)`` residual acceleration predictions."""
        member_preds = self.predict_all_members(features)
        mean = np.mean(member_preds, axis=0)
        std = np.std(member_preds, axis=0, ddof=0) if self.size > 1 else np.zeros_like(mean)
        return mean, std

    def to_cpu_copy(self) -> "ResidualEnsemble":
        """Return a CPU copy for low-overhead sequential RK4 rollouts."""
        cpu_device = torch.device("cpu")
        cpu_models = [copy.deepcopy(m).to(cpu_device).eval() for m in self.models]
        return ResidualEnsemble(
            models=cpu_models,
            x_normalizer=self.x_normalizer,
            y_normalizer=self.y_normalizer,
            device=cpu_device,
            feature_mode=self.feature_mode,
        )

    def state_payload(self) -> dict[str, object]:
        """Build serializable payload for ``torch.save``."""
        first = self.models[0]
        return {
            "input_dim": first.input_dim,
            "feature_mode": self.feature_mode,
            "hidden_dims": list(first.hidden_dims),
            "activation": first.activation_name,
            "state_dicts": [
                {k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self.models
            ],
            "x_normalizer": self.x_normalizer.to_dict(),
            "y_normalizer": self.y_normalizer.to_dict(),
        }

    @classmethod
    def from_payload(
        cls,
        payload: dict[str, object],
        device: torch.device | None = None,
    ) -> "ResidualEnsemble":
        """Reconstruct a ``ResidualEnsemble`` from a loaded checkpoint payload.

        Backward-compatible with Milestone 1 checkpoints lacking ``feature_mode``.
        """
        target_device = device if device is not None else select_device()
        input_dim = int(payload["input_dim"])
        # Infer feature_mode for legacy Milestone 1 checkpoints.
        raw_mode = payload.get("feature_mode")
        if raw_mode is None:
            feature_mode: FeatureMode = "periodic" if input_dim == 4 else "raw"
        else:
            feature_mode = str(raw_mode)  # type: ignore[assignment]
        hidden_dims = tuple(int(h) for h in payload["hidden_dims"])  # type: ignore[union-attr]
        activation: ActivationName = str(payload["activation"])  # type: ignore[assignment]

        models: list[ResidualMLP] = []
        for state_dict in payload["state_dicts"]:  # type: ignore[union-attr]
            model = ResidualMLP(
                input_dim=input_dim,
                hidden_dims=hidden_dims,
                activation=activation,
            )
            model.load_state_dict(state_dict)
            models.append(model)

        return cls(
            models=models,
            x_normalizer=Normalizer.from_dict(payload["x_normalizer"]),  # type: ignore[arg-type]
            y_normalizer=Normalizer.from_dict(payload["y_normalizer"]),  # type: ignore[arg-type]
            device=target_device,
            feature_mode=feature_mode,
        )


def _train_single_member(
    member_index: int,
    seed: int,
    x_train_norm: np.ndarray,
    y_train_norm: np.ndarray,
    x_val_norm: np.ndarray,
    y_val_norm: np.ndarray,
    config: ResidualTrainingConfig,
    device: torch.device,
) -> tuple[ResidualMLP, SingleMemberHistory]:
    set_global_seed(seed)
    start_time = time.perf_counter()

    model = ResidualMLP(
        input_dim=x_train_norm.shape[1],
        hidden_dims=config.hidden_dims,
        activation=config.activation,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = nn.MSELoss()

    x_train_t = torch.from_numpy(x_train_norm.astype(np.float32)).to(device)
    y_train_t = torch.from_numpy(y_train_norm.astype(np.float32)).to(device)
    n_train = x_train_t.shape[0]
    batch_size = min(config.batch_size, n_train)
    generator = torch.Generator()
    generator.manual_seed(seed)

    x_val_t = torch.from_numpy(x_val_norm.astype(np.float32)).to(device)
    y_val_t = torch.from_numpy(y_val_norm.astype(np.float32)).to(device)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    train_losses: list[float] = []
    val_losses: list[float] = []

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        running_loss = 0.0
        perm = torch.randperm(n_train, generator=generator).to(device)

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx = x_train_t[idx]
            by = y_train_t[idx]
            optimizer.zero_grad(set_to_none=True)
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * bx.shape[0]

        epoch_train_loss = running_loss / max(n_train, 1)

        model.eval()
        with torch.no_grad():
            val_pred = model(x_val_t)
            epoch_val_loss = float(criterion(val_pred, y_val_t).item())

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        if epoch_val_loss < best_val_loss - config.min_delta:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    elapsed = time.perf_counter() - start_time
    history = SingleMemberHistory(
        member_index=member_index,
        seed=seed,
        train_losses=train_losses,
        val_losses=val_losses,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        training_time_sec=elapsed,
    )
    return model, history


def train_residual_ensemble(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    config: ResidualTrainingConfig,
    device: torch.device | None = None,
) -> ResidualTrainingResult:
    """Train a reproducible ensemble of residual MLPs with early stopping.

    Input and target normalizers are fitted strictly on ``x_train`` and ``y_train``
    to prevent any data leakage from validation or test trajectories.
    """
    if config.ensemble_size < 1:
        raise ValueError(f"ensemble_size must be >= 1, got {config.ensemble_size}")

    chosen_device = device if device is not None else select_device(config.prefer_cuda)

    x_train_arr = encode_feature_matrix(x_train, feature_mode=config.feature_mode)
    y_train_arr = np.asarray(y_train, dtype=np.float64).reshape(-1, 1)
    x_val_arr = encode_feature_matrix(x_val, feature_mode=config.feature_mode)
    y_val_arr = np.asarray(y_val, dtype=np.float64).reshape(-1, 1)

    x_norm = Normalizer.fit(x_train_arr)
    y_norm = Normalizer.fit(y_train_arr)

    x_train_scaled = x_norm.transform(x_train_arr)
    y_train_scaled = y_norm.transform(y_train_arr)
    x_val_scaled = x_norm.transform(x_val_arr)
    y_val_scaled = y_norm.transform(y_val_arr)

    total_start = time.perf_counter()
    models: list[ResidualMLP] = []
    histories: list[SingleMemberHistory] = []

    for idx in range(config.ensemble_size):
        member_seed = config.seed + idx * 1009
        model, hist = _train_single_member(
            member_index=idx,
            seed=member_seed,
            x_train_norm=x_train_scaled,
            y_train_norm=y_train_scaled,
            x_val_norm=x_val_scaled,
            y_val_norm=y_val_scaled,
            config=config,
            device=chosen_device,
        )
        models.append(model)
        histories.append(hist)

    total_elapsed = time.perf_counter() - total_start
    ensemble = ResidualEnsemble(
        models=models,
        x_normalizer=x_norm,
        y_normalizer=y_norm,
        device=chosen_device,
        feature_mode=config.feature_mode,
    )
    return ResidualTrainingResult(
        ensemble=ensemble,
        histories=histories,
        total_training_time_sec=total_elapsed,
        device_used=str(chosen_device),
    )
