"""Pydantic v2 request and response schemas for the WORLDMODEL API."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

ControlAction = Literal["start", "pause", "resume", "reset", "step"]
SimulationStatus = Literal["idle", "running", "paused"]
ALStrategy = Literal["random", "active"]
ALJobStatus = Literal["idle", "running", "paused", "stopping", "completed", "error"]
ActionProfileType = Literal["constant", "sine", "multisine", "step", "square", "chirp", "impulse_pulse", "zero"]


class HardwareInfoResponse(BaseModel):
    python_version: str
    platform: str
    numpy_version: str
    torch_version: str
    cuda_available: bool
    device_used: str
    gpu_name: Optional[str] = None
    gpu_memory_mb: Optional[float] = None
    gpu_memory_used_mb: Optional[float] = None
    cpu_count: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    backend_version: str
    loaded_model_id: Optional[str] = None
    loaded_model_name: Optional[str] = None
    loaded_model_feature_mode: Optional[str] = None
    loaded_model_device: Optional[str] = None
    cuda_available: bool
    active_simulation_id: Optional[str] = None
    simulation_status: SimulationStatus = "idle"
    active_al_job_id: Optional[str] = None
    active_al_status: ALJobStatus = "idle"
    experiments_count: int = 0
    cl_collection_state: str = "idle"
    cl_total_transitions: int = 0
    cl_training_status: str = "idle"
    cl_approved_version: Optional[str] = None


class ModelEntryResponse(BaseModel):
    model_id: str
    name: str
    description: str
    checkpoint_path: str
    exists: bool
    compatible: bool
    incompatibility_reason: Optional[str] = None
    loaded: bool = False
    feature_mode: Optional[str] = None
    input_dim: Optional[int] = None
    hidden_dims: Optional[list[int]] = None
    activation: Optional[str] = None
    ensemble_size: Optional[int] = None
    params_per_member: Optional[int] = None
    total_params: Optional[int] = None
    device: Optional[str] = None
    baseline_params: Optional[dict[str, float]] = None
    diff_method: Optional[str] = None
    file_size_bytes: Optional[int] = None


class LoadModelRequest(BaseModel):
    model_id: str
    member_index: Optional[int] = Field(default=None, ge=0)
    prefer_cuda: bool = True


class LayerSpec(BaseModel):
    index: int
    layer_type: str
    in_features: Optional[int] = None
    out_features: Optional[int] = None
    activation: Optional[str] = None
    param_count: int = 0


class ModelInspectResponse(BaseModel):
    model_id: str
    name: str
    checkpoint_path: str
    feature_mode: str
    feature_names: list[str]
    input_dim: int
    output_meaning: str
    hidden_dims: list[int]
    activation: str
    ensemble_size: int
    params_per_member: int
    total_params: int
    device: str
    layers: list[LayerSpec]
    baseline_params: dict[str, Any]
    x_normalizer: dict[str, list[float]]
    y_normalizer: dict[str, list[float]]
    checkpoint_metadata: dict[str, Any]


class DecomposeRequest(BaseModel):
    model_id: Optional[str] = None
    theta: float = Field(default=0.0, ge=-25.0, le=25.0)
    omega: float = Field(default=2.0, ge=-15.0, le=15.0)
    torque: float = Field(default=0.0, ge=-10.0, le=10.0)
    sweep_omega_min: float = Field(default=-4.5, ge=-12.0, le=0.0)
    sweep_omega_max: float = Field(default=4.5, ge=0.0, le=12.0)
    sweep_points: int = Field(default=81, ge=11, le=250)


class DecomposeResponse(BaseModel):
    model_id: str
    feature_mode: str
    point: dict[str, Any]
    sweep: list[dict[str, float]]


class CompareModelsRequest(BaseModel):
    model_ids: list[str] = Field(min_length=1, max_length=6)
    include_members_for: Optional[str] = None
    initial_theta: float = Field(default=1.4, ge=-18.85, le=18.85)
    initial_omega: float = Field(default=0.5, ge=-10.0, le=10.0)
    action_type: ActionProfileType = "chirp"
    torque_amplitude: float = Field(default=3.5, ge=0.0, le=6.0)
    dt: float = Field(default=0.02, ge=0.005, le=0.05)
    horizon_steps: int = Field(default=200, ge=10, le=500)
    seed: int = 42


class CreateSimulationRequest(BaseModel):
    initial_theta: float = Field(default=1.35, ge=-18.85, le=18.85)
    initial_omega: float = Field(default=0.4, ge=-10.0, le=10.0)
    torque: float = Field(default=0.0, ge=-6.0, le=6.0)
    torque_duration_sec: Optional[float] = Field(default=None, ge=0.0, le=30.0)
    dt: float = Field(default=0.02, ge=0.005, le=0.05)
    speed: float = Field(default=1.0, ge=0.1, le=4.0)
    prediction_horizon_steps: int = Field(default=100, ge=5, le=400)
    model_id: Optional[str] = None
    seed: int = 42


class SimulationControlRequest(BaseModel):
    action: ControlAction
    initial_theta: Optional[float] = Field(default=None, ge=-18.85, le=18.85)
    initial_omega: Optional[float] = Field(default=None, ge=-10.0, le=10.0)
    dt: Optional[float] = Field(default=None, ge=0.005, le=0.05)
    speed: Optional[float] = Field(default=None, ge=0.1, le=4.0)
    prediction_horizon_steps: Optional[int] = Field(default=None, ge=5, le=400)


class TorqueUpdateRequest(BaseModel):
    torque: float = Field(ge=-6.0, le=6.0)
    duration_sec: Optional[float] = Field(default=None, ge=0.0, le=30.0)


class PredictRequest(BaseModel):
    mode: Literal["one_step", "open_loop", "both"] = "both"
    horizon_steps: Optional[int] = Field(default=None, ge=1, le=400)
    future_torque: Optional[float] = Field(default=None, ge=-6.0, le=6.0)
    action_type: ActionProfileType = "constant"
    model_id: Optional[str] = None
    use_member_index: Optional[int] = Field(default=None, ge=0)


class StartActiveLearningRequest(BaseModel):
    strategy: ALStrategy = "active"
    num_initial_trajectories: int = Field(default=4, ge=2, le=12)
    num_rounds: int = Field(default=5, ge=1, le=12)
    num_candidates: int = Field(default=24, ge=4, le=64)
    episode_duration_sec: float = Field(default=3.0, ge=1.0, le=6.0)
    max_torque: float = Field(default=5.0, ge=1.0, le=6.0)
    rms_penalty_weight: float = Field(default=0.03, ge=0.0, le=0.5)
    peak_penalty_weight: float = Field(default=0.01, ge=0.0, le=0.5)
    jerk_penalty_weight: float = Field(default=0.005, ge=0.0, le=0.2)
    max_epochs: int = Field(default=60, ge=10, le=200)
    patience: int = Field(default=12, ge=3, le=50)
    seed: int = 42


class ALControlRequest(BaseModel):
    action: Literal["pause", "resume", "stop"]


class CreateExperimentRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=400)
    model_id: str
    initial_theta: float = Field(default=1.4, ge=-18.85, le=18.85)
    initial_omega: float = Field(default=0.5, ge=-10.0, le=10.0)
    action_type: ActionProfileType = "chirp"
    torque_amplitude: float = Field(default=3.5, ge=0.0, le=6.0)
    dt: float = Field(default=0.02, ge=0.005, le=0.05)
    horizon_steps: int = Field(default=200, ge=10, le=500)
    seed: int = 42
    prediction_mode: Literal["open_loop", "one_step", "both"] = "both"


class CollectionControlRequest(BaseModel):
    action: Literal["start", "pause", "resume", "stop"]


class DeleteExperiencesRequest(BaseModel):
    session_ids: list[str] = Field(min_length=1)


class StartCandidateTrainingRequest(BaseModel):
    training_mode: Literal["fine_tune", "from_scratch"] = "fine_tune"
    display_name: str = Field(default="", max_length=120)
    session_ids: Optional[list[str]] = None
    max_epochs: int = Field(default=40, ge=5, le=200)
    patience: int = Field(default=10, ge=3, le=50)
    batch_size: int = Field(default=128, ge=16, le=1024)
    learning_rate: float = Field(default=4e-4, ge=1e-6, le=1e-1)
    weight_decay: float = Field(default=1e-5, ge=0.0, le=1e-2)
    replay_anchor_count: int = Field(default=10, ge=0, le=40)
    val_fraction: float = Field(default=0.25, ge=0.1, le=0.5)
    min_improvement_pct: float = Field(default=1.0, ge=0.0, le=50.0)
    max_regression_pct: float = Field(default=5.0, ge=0.1, le=100.0)
    seed: int = 42
    prefer_cuda: bool = True


class PromoteVersionRequest(BaseModel):
    version_id: str
    require_gate: bool = True
    note: str = Field(default="", max_length=300)


class RejectVersionRequest(BaseModel):
    version_id: str
    reason: str = Field(default="", max_length=300)


class RollbackVersionRequest(BaseModel):
    version_id: str
