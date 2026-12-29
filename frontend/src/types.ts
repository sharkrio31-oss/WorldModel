export type PageKey =
  | "laboratory"
  | "simulation"
  | "multi-env"
  | "predictions"
  | "active-learning"
  | "continuous-learning"
  | "experiments"
  | "inspector"
  | "research"
  | "settings";

export interface HealthResponse {
  status: "ok" | "degraded";
  backend_version: string;
  loaded_model_id: string | null;
  loaded_model_name: string | null;
  loaded_model_feature_mode: string | null;
  loaded_model_device: string | null;
  cuda_available: boolean;
  active_simulation_id: string | null;
  simulation_status: "idle" | "running" | "paused";
  active_al_job_id: string | null;
  active_al_status: "idle" | "running" | "paused" | "stopping" | "completed" | "error";
  experiments_count: number;
  cl_collection_state?: string;
  cl_total_transitions?: number;
  cl_training_status?: string;
  cl_approved_version?: string | null;
}

export interface HardwareInfo {
  python_version: string;
  platform: string;
  numpy_version: string;
  torch_version: string;
  cuda_available: boolean;
  device_used: string;
  gpu_name: string | null;
  gpu_memory_mb: number | null;
  gpu_memory_used_mb: number | null;
  cpu_count: number;
}

export interface ModelEntry {
  model_id: string;
  name: string;
  description: string;
  checkpoint_path: string;
  exists: boolean;
  compatible: boolean;
  incompatibility_reason: string | null;
  loaded: boolean;
  feature_mode: string | null;
  input_dim: number | null;
  hidden_dims: number[] | null;
  activation: string | null;
  ensemble_size: number | null;
  params_per_member: number | null;
  total_params: number | null;
  device: string | null;
  baseline_params: { k: number; c: number; a: number } | null;
  diff_method: string | null;
  file_size_bytes: number | null;
}

export interface LayerSpec {
  index: number;
  layer_type: string;
  in_features: number | null;
  out_features: number | null;
  activation: string | null;
  param_count: number;
}

export interface ModelInspect {
  model_id: string;
  name: string;
  checkpoint_path: string;
  feature_mode: string;
  feature_names: string[];
  input_dim: number;
  output_meaning: string;
  hidden_dims: number[];
  activation: string;
  ensemble_size: number;
  params_per_member: number;
  total_params: number;
  device: string;
  layers: LayerSpec[];
  baseline_params: Record<string, unknown>;
  x_normalizer: { mean: number[]; std: number[] };
  y_normalizer: { mean: number[]; std: number[] };
  checkpoint_metadata: Record<string, unknown>;
}

export interface DecomposeResponse {
  model_id: string;
  feature_mode: string;
  point: {
    theta: number;
    omega: number;
    torque: number;
    baseline_acc: number;
    residual_mean: number;
    residual_std: number;
    hybrid_acc: number;
    member_residuals: number[];
    member_hybrids: number[];
  };
  sweep: Array<{
    omega: number;
    baseline_acc: number;
    residual_mean: number;
    residual_std: number;
    hybrid_acc: number;
  }>;
}

export interface HistoryPoint {
  step: number;
  time: number;
  gt_theta: number;
  gt_omega: number;
  ai_ol_theta: number;
  ai_ol_omega: number;
  ai_ol_theta_std: number;
  ai_ol_omega_std: number;
  ai_os_theta: number;
  ai_os_omega: number;
  ai_os_omega_std: number;
  ol_theta_error: number;
  ol_omega_error: number;
  os_theta_error: number;
  os_omega_error: number;
  torque: number;
}

export interface ForecastResult {
  model_id: string;
  feature_mode: string;
  member_index: number | null;
  action_type: string;
  horizon_steps: number;
  dt: number;
  start_state: { theta: number; omega: number };
  open_loop: {
    label: string;
    uses_future_ground_truth: boolean;
    theta_rmse: number;
    omega_rmse: number;
    points: Array<{
      step: number;
      time: number;
      gt_theta: number;
      gt_omega: number;
      pred_theta: number;
      pred_omega: number;
      pred_theta_std: number;
      pred_omega_std: number;
      theta_error: number;
      omega_error: number;
      torque: number;
    }>;
  } | null;
  one_step: {
    label: string;
    uses_future_ground_truth: boolean;
    theta_rmse: number;
    omega_rmse: number;
    points: Array<{
      step: number;
      time: number;
      gt_theta: number;
      gt_omega: number;
      pred_theta: number;
      pred_omega: number;
      pred_omega_std: number;
      theta_error: number;
      omega_error: number;
      torque: number;
    }>;
  } | null;
}

export interface SimulationSnapshot {
  session_id: string;
  status: "idle" | "running" | "paused";
  model_id: string;
  seed: number;
  dt: number;
  speed: number;
  prediction_horizon_steps: number;
  step: number;
  time: number;
  torque: number;
  torque_remaining_sec: number | null;
  initial_theta: number;
  initial_omega: number;
  actual: { theta: number; omega: number };
  ai_open_loop: { theta: number; omega: number; theta_std: number; omega_std: number };
  ai_one_step: { theta: number; omega: number; omega_std: number };
  error: {
    open_loop_theta: number;
    open_loop_omega: number;
    one_step_theta: number;
    one_step_omega: number;
  };
  latest_forecast: ForecastResult | null;
  history?: HistoryPoint[];
}

export interface CompareResponse {
  config: Record<string, unknown>;
  times: number[];
  torque: number[];
  ground_truth: { theta: number[]; omega: number[] };
  models: Array<{
    model_id: string;
    feature_mode: string;
    ensemble_size: number;
    device: string;
    theta_rmse: number;
    omega_rmse: number;
    theta_mae: number;
    omega_mae: number;
    mean_omega_std: number;
    theta: number[];
    omega: number[];
    omega_std: number[];
    members: Array<{
      member_index: number;
      omega: number[];
      theta: number[];
      omega_rmse: number;
    }> | null;
  }>;
}

export interface ALJob {
  job_id: string;
  strategy: "random" | "active";
  status: "idle" | "running" | "paused" | "stopping" | "completed" | "error";
  created_at: string;
  config: Record<string, unknown>;
  current_round: number;
  total_rounds: number;
  message: string;
  error: string | null;
  rounds: Array<{
    round_idx: number;
    num_train_trajs: number;
    num_train_steps: number;
    training_time_sec: number;
    rollout_theta_rmse: number;
    rollout_omega_rmse: number;
    one_step_omega_rmse: number;
    acc_rmse: number;
    mean_ensemble_omega_std: number;
    baseline_k: number;
    baseline_c: number;
    baseline_a: number;
  }>;
  latest_selection: {
    round_idx: number;
    strategy: string;
    action_type: string;
    initial_theta: number;
    initial_omega: number;
    predicted_uncertainty: number;
    action_penalty: number;
    score: number;
    torque_rms: number;
    torque_peak: number;
    torque_sequence: Array<{ time: number; torque: number }>;
    actual_omega_sequence: Array<{ time: number; omega: number }>;
    candidates: Array<{
      index: number;
      action_type: string;
      predicted_uncertainty: number;
      action_penalty: number;
      score: number | null;
      torque_rms: number;
      torque_peak: number;
      is_selected: boolean;
    }>;
  } | null;
  selection_history: Array<{
    round_idx: number;
    action_type: string;
    predicted_uncertainty: number;
    action_penalty: number;
    score: number;
    torque_rms: number;
  }>;
}

export interface SavedExperiment {
  id: string;
  name: string;
  description: string;
  model_id: string;
  seed: number;
  created_at: string;
  config: Record<string, unknown>;
  metrics: Record<string, number | string>;
  data?: {
    times: number[];
    torque: number[];
    gt_theta: number[];
    gt_omega: number[];
    pred_theta: number[];
    pred_omega: number[];
    pred_omega_std: number[];
    one_step_omega: number[];
  };
}

export interface ResearchSummary {
  is_historical: boolean;
  milestone1_available: boolean;
  milestone2_available: boolean;
  milestone1_timestamp: number | null;
  milestone2_timestamp: number | null;
  milestone1: {
    baseline_theta_rmse: number;
    hybrid_theta_rmse: number;
    baseline_omega_rmse: number;
    hybrid_omega_rmse: number;
    theta_rmse_reduction_pct: number;
    omega_rmse_reduction_pct: number;
    residual_r2: number;
    training_time_sec: number;
  } | null;
  milestone2: {
    final_random_omega_rmse: number;
    final_active_omega_rmse: number;
    active_improvement_pct: number;
    raw_shifted_omega_rmse: number;
    periodic_shifted_omega_rmse: number;
    total_runtime_sec: number;
  } | null;
}

export interface CLCollectionStatus {
  state: "idle" | "collecting" | "paused";
  active_collection_session_id: string | null;
  collected_this_run: number;
  total_sessions: number;
  total_transitions: number;
  max_transitions: number;
  db_path: string;
  by_source: Array<{ source: string; sessions: number; samples: number }>;
  by_action_type: Array<{ action_type: string; sessions: number; samples: number }>;
}

export interface CLSessionEntry {
  session_id: string;
  source: string;
  action_type: string;
  model_version: string;
  dt: number;
  noise_std: number;
  sample_count: number;
  created_at: string;
  updated_at: string;
  trajectory_hash: string | null;
}

export interface CLEvalMetricsBlock {
  one_step: { theta_mae: number; theta_rmse: number; omega_mae: number; omega_rmse: number };
  open_loop: { theta_mae: number; theta_rmse: number; omega_mae: number; omega_rmse: number };
  shifted_2pi_omega_rmse: number;
  noisy_omega_rmse: number;
  uncertainty: {
    mean_omega_std: number;
    mean_theta_std: number;
    omega_within_2sigma_pct: number;
    theta_within_2sigma_pct: number;
  };
  horizon_curve: Array<{ horizon_steps: number; horizon_sec: number; theta_rmse: number; omega_rmse: number }>;
  sample_trace: Array<{
    time: number;
    gt_theta: number;
    gt_omega: number;
    pred_theta: number;
    pred_omega: number;
    pred_omega_std: number;
  }>;
  sample_trajectory_id: string;
}

export interface CLEvalResult {
  eval_seed: number;
  approved: CLEvalMetricsBlock;
  candidate: CLEvalMetricsBlock;
  deltas_pct: {
    open_loop_omega_improvement_pct: number;
    open_loop_theta_improvement_pct: number;
    one_step_omega_improvement_pct: number;
    shifted_2pi_improvement_pct: number;
    noisy_improvement_pct: number;
  };
  verdict: {
    eligible_for_promotion: boolean;
    min_improvement_pct: number;
    max_regression_pct: number;
    open_loop_omega_improvement_pct: number;
    reasons: string[];
    warnings: string[];
  };
}

export interface CLModelVersion {
  version_id: string;
  display_name: string;
  parent_version_id: string | null;
  checkpoint_path: string;
  is_immutable_origin: boolean;
  feature_mode: string;
  status: string;
  is_approved: boolean;
  created_at: string;
  promoted_at: string | null;
  config: Record<string, unknown>;
  training: Record<string, unknown>;
  eval: CLEvalResult | Record<string, never>;
  notes: string;
}

export interface CLTrainingJob {
  job_id: string;
  version_id: string;
  parent_version_id: string;
  status: string;
  created_at: string;
  config: Record<string, unknown>;
  progress_pct: number;
  message: string;
  error: string | null;
  live_losses: Array<{ step: number; member: number; epoch: number; train_loss: number; val_loss: number }>;
  integrity_report: Record<string, unknown> | null;
  eval_result: CLEvalResult | null;
}

export interface CLStatusResponse {
  collection: CLCollectionStatus;
  approved_version: CLModelVersion;
  latest_candidate: CLModelVersion | null;
  active_job: CLTrainingJob | null;
  version_count: number;
}
