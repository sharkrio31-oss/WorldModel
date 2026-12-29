import type {
  ALJob,
  CLCollectionStatus,
  CLModelVersion,
  CLSessionEntry,
  CLStatusResponse,
  CLTrainingJob,
  CompareResponse,
  DecomposeResponse,
  ForecastResult,
  HardwareInfo,
  HealthResponse,
  ModelEntry,
  ModelInspect,
  ResearchSummary,
  SavedExperiment,
  SimulationSnapshot,
} from "./types";

async function req<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options?.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => req<HealthResponse>("/api/health"),
  hardware: () => req<HardwareInfo>("/api/hardware"),
  models: () => req<{ models: ModelEntry[]; active_model_id: string | null }>("/api/models"),
  loadModel: (model_id: string, prefer_cuda = true) =>
    req<{ status: string; model_id: string; feature_mode: string; ensemble_size: number; device: string }>(
      "/api/models/load",
      { method: "POST", body: JSON.stringify({ model_id, prefer_cuda }) }
    ),
  inspectModel: (model_id: string) => req<ModelInspect>(`/api/models/${model_id}/inspect`),
  decompose: (body: {
    model_id?: string;
    theta: number;
    omega: number;
    torque: number;
    sweep_omega_min?: number;
    sweep_omega_max?: number;
    sweep_points?: number;
  }) => req<DecomposeResponse>("/api/models/decompose", { method: "POST", body: JSON.stringify(body) }),
  compareModels: (body: {
    model_ids: string[];
    include_members_for?: string | null;
    initial_theta: number;
    initial_omega: number;
    action_type: string;
    torque_amplitude: number;
    dt: number;
    horizon_steps: number;
    seed: number;
  }) => req<CompareResponse>("/api/models/compare", { method: "POST", body: JSON.stringify(body) }),

  createSim: (body: {
    initial_theta?: number;
    initial_omega?: number;
    torque?: number;
    torque_duration_sec?: number | null;
    dt?: number;
    speed?: number;
    prediction_horizon_steps?: number;
    model_id?: string | null;
    seed?: number;
  }) => req<SimulationSnapshot>("/api/simulation", { method: "POST", body: JSON.stringify(body) }),
  getSim: (id: string) => req<SimulationSnapshot>(`/api/simulation/${id}`),
  controlSim: (id: string, body: Record<string, unknown>) =>
    req<SimulationSnapshot>(`/api/simulation/${id}/control`, { method: "POST", body: JSON.stringify(body) }),
  setTorque: (id: string, torque: number, duration_sec: number | null = null) =>
    req<SimulationSnapshot>(`/api/simulation/${id}/torque`, {
      method: "POST",
      body: JSON.stringify({ torque, duration_sec }),
    }),
  clearSimHistory: (id: string) =>
    req<SimulationSnapshot>(`/api/simulation/${id}/clear-history`, { method: "POST" }),
  predictSim: (
    id: string,
    body: {
      mode?: "one_step" | "open_loop" | "both";
      horizon_steps?: number;
      future_torque?: number;
      action_type?: string;
      model_id?: string;
      use_member_index?: number | null;
    }
  ) => req<ForecastResult>(`/api/simulation/${id}/predict`, { method: "POST", body: JSON.stringify(body) }),

  listAL: () => req<{ jobs: ALJob[] }>("/api/active-learning"),
  getAL: (id: string) => req<ALJob>(`/api/active-learning/${id}`),
  startAL: (body: Record<string, unknown>) =>
    req<ALJob>("/api/active-learning/start", { method: "POST", body: JSON.stringify(body) }),
  controlAL: (id: string, action: "pause" | "resume" | "stop") =>
    req<ALJob>(`/api/active-learning/${id}/control`, { method: "POST", body: JSON.stringify({ action }) }),

  listExperiments: () => req<{ experiments: SavedExperiment[] }>("/api/experiments"),
  getExperiment: (id: string) => req<SavedExperiment>(`/api/experiments/${id}`),
  createExperiment: (body: Record<string, unknown>) =>
    req<SavedExperiment>("/api/experiments", { method: "POST", body: JSON.stringify(body) }),
  deleteExperiment: (id: string) =>
    req<{ status: string }>(`/api/experiments/${id}`, { method: "DELETE" }),

  researchSummary: () => req<ResearchSummary>("/api/research/summary"),
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  researchArtifacts: () => req<any>("/api/research/artifacts"),

  clStatus: () => req<CLStatusResponse>("/api/continuous-learning/status"),
  clCollectionControl: (action: "start" | "pause" | "resume" | "stop") =>
    req<CLCollectionStatus>("/api/continuous-learning/collection/control", {
      method: "POST",
      body: JSON.stringify({ action }),
    }),
  clIngestSimulation: (sessionId: string) =>
    req<{ stored: boolean; reason?: string; session_id: string; sample_count: number; collection: CLCollectionStatus }>(
      `/api/continuous-learning/collection/ingest-simulation/${sessionId}`,
      { method: "POST" }
    ),
  clExperiences: () =>
    req<{ stats: CLCollectionStatus; sessions: CLSessionEntry[] }>("/api/continuous-learning/experiences"),
  clDeleteExperiences: (session_ids: string[]) =>
    req<{ deleted_sessions: number; stats: CLCollectionStatus }>("/api/continuous-learning/experiences", {
      method: "DELETE",
      body: JSON.stringify({ session_ids }),
    }),
  clStartTraining: (body: Record<string, unknown>) =>
    req<CLTrainingJob>("/api/continuous-learning/train", { method: "POST", body: JSON.stringify(body) }),
  clJobs: () => req<{ jobs: CLTrainingJob[] }>("/api/continuous-learning/jobs"),
  clCancelJob: (jobId: string) =>
    req<CLTrainingJob>(`/api/continuous-learning/jobs/${jobId}/cancel`, { method: "POST" }),
  clVersions: () =>
    req<{ approved_version_id: string; versions: CLModelVersion[] }>("/api/continuous-learning/versions"),
  clPromote: (version_id: string, require_gate = true, note = "") =>
    req<{ status: string; version: CLModelVersion }>("/api/continuous-learning/versions/promote", {
      method: "POST",
      body: JSON.stringify({ version_id, require_gate, note }),
    }),
  clReject: (version_id: string, reason = "") =>
    req<{ status: string; version: CLModelVersion }>("/api/continuous-learning/versions/reject", {
      method: "POST",
      body: JSON.stringify({ version_id, reason }),
    }),
  clRollback: (version_id: string) =>
    req<{ status: string; version: CLModelVersion }>("/api/continuous-learning/versions/rollback", {
      method: "POST",
      body: JSON.stringify({ version_id }),
    }),
};

export function downloadCsv(filename: string, rows: Array<Record<string, unknown>>): void {
  if (!rows.length) return;
  const headers = Object.keys(rows[0]);
  const csv = [
    headers.join(","),
    ...rows.map((r) => headers.map((h) => JSON.stringify(r[h] ?? "")).join(",")),
  ].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
