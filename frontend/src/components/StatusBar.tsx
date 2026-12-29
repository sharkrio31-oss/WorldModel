import type { HealthResponse } from "../types";

interface StatusBarProps {
  health: HealthResponse | null;
  backendOnline: boolean;
  wsConnected: boolean;
  liveSimStatus?: "idle" | "running" | "paused" | null;
}

export function StatusBar({ health, backendOnline, wsConnected, liveSimStatus }: StatusBarProps) {
  const effectiveSimStatus = liveSimStatus || health?.simulation_status || "idle";
  const gpuDot = health?.cuda_available ? "green" : "amber";
  const simDot =
    effectiveSimStatus === "running"
      ? "cyan"
      : effectiveSimStatus === "paused"
      ? "amber"
      : "gray";
  const alDot =
    health?.active_al_status === "running"
      ? "magenta"
      : health?.active_al_status === "paused"
      ? "amber"
      : health?.active_al_status === "error"
      ? "red"
      : "gray";

  return (
    <header className="status-bar">
      <div className="status-group">
        <span className="status-pill">
          <span className={`dot ${backendOnline ? "green" : "red"}`} />
          API {backendOnline ? "ONLINE" : "OFFLINE"}
        </span>
        <span className="status-pill">
          <span className={`dot ${wsConnected ? "cyan" : "gray"}`} />
          WS {wsConnected ? "STREAMING" : "IDLE"}
        </span>
        <span className="status-pill">
          <span className={`dot ${gpuDot}`} />
          {health?.cuda_available ? "CUDA READY" : "CPU MODE"}
        </span>
      </div>

      <div className="status-group">
        <span className="status-pill" title={health?.loaded_model_name || ""}>
          <span className={`dot ${health?.loaded_model_id ? "magenta" : "gray"}`} />
          MODEL:{" "}
          <strong style={{ color: "#e6edf7", fontWeight: 600 }}>
            {health?.loaded_model_id || "NONE"}
          </strong>
          {health?.loaded_model_feature_mode ? ` (${health.loaded_model_feature_mode})` : ""}
        </span>
        <span className="status-pill">
          <span className={`dot ${simDot}`} />
          SIM: {effectiveSimStatus.toUpperCase()}
        </span>
        <span className="status-pill">
          <span className={`dot ${alDot}`} />
          AL: {(health?.active_al_status || "idle").toUpperCase()}
        </span>
        {health?.cl_collection_state === "collecting" && (
          <span className="status-pill" style={{ color: "#10b981" }}>
            <span className="dot green" />
            REC: {health.cl_total_transitions ?? 0}
          </span>
        )}
      </div>
    </header>
  );
}
