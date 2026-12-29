"""Model registry for discovering, validating, and inspecting real checkpoints."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from backend.models.hybrid_model import HybridWorldModel
from backend.utils.reproducibility import select_device

from .schemas import LayerSpec, ModelEntryResponse, ModelInspectResponse


@dataclass(frozen=True)
class RegisteredCheckpoint:
    model_id: str
    name: str
    description: str
    relative_path: str


DEFAULT_CHECKPOINTS: tuple[RegisteredCheckpoint, ...] = (
    RegisteredCheckpoint(
        model_id="milestone2_periodic",
        name="Milestone 2 — Periodic Hybrid",
        description="5-member residual MLP ensemble using [sin(θ), cos(θ), ω, u] trained on 25 diverse trajectories.",
        relative_path="artifacts/milestone2/milestone2_periodic_checkpoint.pt",
    ),
    RegisteredCheckpoint(
        model_id="milestone2_active",
        name="Milestone 2 — Active-Learned Hybrid",
        description="5-member periodic residual ensemble trained sequentially via uncertainty-guided active experimentation.",
        relative_path="artifacts/milestone2/milestone2_active_checkpoint.pt",
    ),
    RegisteredCheckpoint(
        model_id="milestone1_raw",
        name="Milestone 1 — Raw Feature Hybrid",
        description="Original 5-member residual MLP ensemble using raw [θ, ω, u] features (40 training trajectories).",
        relative_path="artifacts/milestone1_pendulum/model_checkpoint.pt",
    ),
)


class ModelRegistry:
    """Thread-safe registry loading and inspecting existing PyTorch checkpoints."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = (project_root or Path(__file__).resolve().parents[2]).resolve()
        self._lock = threading.RLock()
        self._specs: dict[str, RegisteredCheckpoint] = {c.model_id: c for c in DEFAULT_CHECKPOINTS}
        self._loaded_models: dict[str, HybridWorldModel] = {}
        self._active_model_id: Optional[str] = None
        self._active_member_index: Optional[int] = None
        self._active_device: str = str(select_device(True))
        self._probe_cache: dict[str, tuple[float, int, bool, Optional[str], dict[str, Any]]] = {}

    def _resolve_path(self, spec: RegisteredCheckpoint) -> Path:
        raw = Path(spec.relative_path)
        return raw if raw.is_absolute() else (self.project_root / raw)

    def register_dynamic_checkpoint(
        self,
        model_id: str,
        name: str,
        description: str,
        checkpoint_path: Path,
    ) -> None:
        """Register a Milestone 4 candidate/promoted checkpoint without overwriting M1/M2."""
        with self._lock:
            if model_id in ("milestone1_raw", "milestone2_periodic", "milestone2_active"):
                return
            try:
                rel = str(checkpoint_path.resolve().relative_to(self.project_root)).replace("\\", "/")
            except ValueError:
                rel = str(checkpoint_path.resolve())
            self._specs[model_id] = RegisteredCheckpoint(
                model_id=model_id,
                name=name,
                description=description,
                relative_path=rel,
            )

    def _probe_checkpoint(self, path: Path) -> tuple[bool, Optional[str], dict[str, Any]]:
        if not path.exists():
            return False, f"Checkpoint file missing: {path.name}", {}
        stat = path.stat()
        key = str(path)
        cached = self._probe_cache.get(key)
        if cached and cached[0] == stat.st_mtime and cached[1] == stat.st_size:
            return cached[2], cached[3], cached[4]
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(payload, dict):
                result: tuple[bool, Optional[str], dict[str, Any]] = (False, "Invalid checkpoint payload (expected dict).", {})
            elif "baseline_params" not in payload or "residual_ensemble" not in payload:
                result = (False, "Missing 'baseline_params' or 'residual_ensemble' keys.", {})
            else:
                bp = payload["baseline_params"]
                ens = payload["residual_ensemble"]
                missing_bp = next((r for r in ("k", "c", "a", "diff_method", "use_midpoint") if r not in bp), None)
                missing_ens = next((r for r in ("input_dim", "hidden_dims", "activation", "state_dicts", "x_normalizer", "y_normalizer") if r not in ens), None)
                if missing_bp:
                    result = (False, f"Missing baseline parameter key '{missing_bp}'.", {})
                elif missing_ens:
                    result = (False, f"Missing ensemble key '{missing_ens}'.", {})
                elif int(ens["input_dim"]) not in (3, 4):
                    result = (False, f"Incompatible input_dim={int(ens['input_dim'])} (expected 3 for raw or 4 for periodic).", {})
                elif str(ens["activation"]) not in ("tanh", "relu"):
                    result = (False, f"Unsupported activation '{ens['activation']}'.", {})
                else:
                    result = (True, None, payload)
        except Exception as exc:
            result = (False, f"Checkpoint failed compatibility probe: {exc}", {})
        self._probe_cache[key] = (stat.st_mtime, stat.st_size, result[0], result[1], result[2])
        return result

    def list_models(self) -> list[ModelEntryResponse]:
        with self._lock:
            entries: list[ModelEntryResponse] = []
            for model_id, spec in self._specs.items():
                path = self._resolve_path(spec)
                exists = path.exists()
                compat, reason, payload = self._probe_checkpoint(path) if exists else (False, "File not found", {})
                if compat:
                    bp = payload["baseline_params"]
                    ens = payload["residual_ensemble"]
                    input_dim = int(ens["input_dim"])
                    mode = str(ens.get("feature_mode") or ("periodic" if input_dim == 4 else "raw"))
                    hidden_dims = [int(h) for h in ens["hidden_dims"]]
                    state_dicts = ens["state_dicts"]
                    params_per = sum(int(t.numel()) for t in state_dicts[0].values()) if state_dicts else 0
                    ens_size = len(state_dicts)
                    entries.append(
                        ModelEntryResponse(
                            model_id=model_id,
                            name=spec.name,
                            description=spec.description,
                            checkpoint_path=spec.relative_path,
                            exists=True,
                            compatible=True,
                            loaded=(model_id == self._active_model_id),
                            feature_mode=mode,
                            input_dim=input_dim,
                            hidden_dims=hidden_dims,
                            activation=str(ens["activation"]),
                            ensemble_size=ens_size,
                            params_per_member=params_per,
                            total_params=params_per * ens_size,
                            device=self._active_device if model_id == self._active_model_id else None,
                            baseline_params={"k": float(bp["k"]), "c": float(bp["c"]), "a": float(bp["a"])},
                            diff_method=str(bp["diff_method"]),
                            file_size_bytes=path.stat().st_size,
                        )
                    )
                else:
                    entries.append(
                        ModelEntryResponse(
                            model_id=model_id,
                            name=spec.name,
                            description=spec.description,
                            checkpoint_path=spec.relative_path,
                            exists=exists,
                            compatible=False,
                            incompatibility_reason=reason,
                            loaded=False,
                            file_size_bytes=path.stat().st_size if exists else None,
                        )
                    )
            return entries

    def load_model(
        self,
        model_id: str,
        member_index: Optional[int] = None,
        prefer_cuda: bool = True,
        set_active: bool = True,
    ) -> HybridWorldModel:
        with self._lock:
            if model_id not in self._specs:
                raise KeyError(f"Unknown model_id: '{model_id}'.")
            spec = self._specs[model_id]
            path = self._resolve_path(spec)
            compat, reason, _ = self._probe_checkpoint(path)
            if not compat:
                raise ValueError(reason or f"Checkpoint '{model_id}' is incompatible.")

            device = select_device(prefer_cuda=prefer_cuda)
            if model_id not in self._loaded_models or str(self._loaded_models[model_id].residual_ensemble.device) != str(device):
                self._loaded_models[model_id] = HybridWorldModel.load(path, device=device)

            model = self._loaded_models[model_id]
            if member_index is not None and member_index >= model.residual_ensemble.size:
                raise ValueError(
                    f"member_index={member_index} out of range for ensemble size {model.residual_ensemble.size}."
                )

            if set_active:
                self._active_model_id = model_id
                self._active_member_index = member_index
                self._active_device = str(device)
            return model

    def get_model(self, model_id: Optional[str] = None) -> tuple[str, HybridWorldModel]:
        with self._lock:
            target = model_id or self._active_model_id
            if target is None:
                # Auto-load the preferred default compatible checkpoint on first access.
                for candidate_id in self._specs:
                    path = self._resolve_path(self._specs[candidate_id])
                    if path.exists():
                        model = self.load_model(candidate_id, set_active=True)
                        return candidate_id, model
                raise FileNotFoundError("No compatible model checkpoints found under artifacts/.")
            if target not in self._loaded_models:
                model = self.load_model(target, set_active=(model_id is None))
                return target, model
            return target, self._loaded_models[target]

    @property
    def active_model_id(self) -> Optional[str]:
        return self._active_model_id

    @property
    def active_model_info(self) -> dict[str, Optional[str]]:
        with self._lock:
            if not self._active_model_id:
                return {"model_id": None, "name": None, "feature_mode": None, "device": None}
            spec = self._specs[self._active_model_id]
            model = self._loaded_models.get(self._active_model_id)
            return {
                "model_id": self._active_model_id,
                "name": spec.name,
                "feature_mode": model.feature_mode if model else None,
                "device": str(model.residual_ensemble.device) if model else self._active_device,
            }

    def inspect_model(self, model_id: str) -> ModelInspectResponse:
        with self._lock:
            spec = self._specs.get(model_id)
            if spec is None:
                raise KeyError(f"Unknown model_id: '{model_id}'.")
            _, model = self.get_model(model_id)
            ens = model.residual_ensemble
            first = ens.models[0]

            layers: list[LayerSpec] = []
            idx = 0
            for layer in first.network:
                if isinstance(layer, nn.Linear):
                    layers.append(
                        LayerSpec(
                            index=idx,
                            layer_type="Linear",
                            in_features=int(layer.in_features),
                            out_features=int(layer.out_features),
                            param_count=sum(p.numel() for p in layer.parameters()),
                        )
                    )
                else:
                    layers.append(
                        LayerSpec(
                            index=idx,
                            layer_type=layer.__class__.__name__,
                            activation=layer.__class__.__name__.lower(),
                            param_count=0,
                        )
                    )
                idx += 1

            feat_names = (
                ["sin(θ)", "cos(θ)", "ω", "u"] if model.feature_mode == "periodic" else ["θ", "ω", "u"]
            )
            params_per = ens.parameter_count
            return ModelInspectResponse(
                model_id=model_id,
                name=spec.name,
                checkpoint_path=spec.relative_path,
                feature_mode=model.feature_mode,
                feature_names=feat_names,
                input_dim=ens.input_dim,
                output_meaning="Unexplained angular acceleration residual r(x, u) in rad/s²",
                hidden_dims=list(first.hidden_dims),
                activation=first.activation_name,
                ensemble_size=ens.size,
                params_per_member=params_per,
                total_params=params_per * ens.size,
                device=str(ens.device),
                layers=layers,
                baseline_params=model.baseline_params.to_dict(),
                x_normalizer=ens.x_normalizer.to_dict(),
                y_normalizer=ens.y_normalizer.to_dict(),
                checkpoint_metadata={
                    "file_size_bytes": self._resolve_path(spec).stat().st_size,
                    "description": spec.description,
                },
            )

    def decompose_acceleration(
        self,
        model_id: Optional[str],
        theta: float,
        omega: float,
        torque: float,
        sweep_omega_min: float,
        sweep_omega_max: float,
        sweep_points: int,
    ) -> dict[str, Any]:
        mid, model = self.get_model(model_id)
        ens = model.residual_ensemble
        ident = model.identifier

        base_pt = float(ident.predict_acceleration(theta, omega, torque))
        raw_feat = np.array([[theta, omega, torque]], dtype=np.float64)
        member_res = ens.predict_all_members(raw_feat)[:, 0]
        res_mean = float(np.mean(member_res))
        res_std = float(np.std(member_res))
        point = {
            "theta": theta,
            "omega": omega,
            "torque": torque,
            "baseline_acc": base_pt,
            "residual_mean": res_mean,
            "residual_std": res_std,
            "hybrid_acc": base_pt + res_mean,
            "member_residuals": [float(v) for v in member_res],
            "member_hybrids": [float(base_pt + v) for v in member_res],
        }

        om_grid = np.linspace(sweep_omega_min, sweep_omega_max, sweep_points, dtype=np.float64)
        th_grid = np.full_like(om_grid, theta)
        u_grid = np.full_like(om_grid, torque)
        base_sw = np.asarray(ident.predict_acceleration(th_grid, om_grid, u_grid), dtype=np.float64)
        res_sw_mean, res_sw_std = model.predict_residual(th_grid, om_grid, u_grid)

        sweep = [
            {
                "omega": float(om_grid[i]),
                "baseline_acc": float(base_sw[i]),
                "residual_mean": float(res_sw_mean[i]),
                "residual_std": float(res_sw_std[i]),
                "hybrid_acc": float(base_sw[i] + res_sw_mean[i]),
            }
            for i in range(len(om_grid))
        ]
        return {"model_id": mid, "feature_mode": model.feature_mode, "point": point, "sweep": sweep}
