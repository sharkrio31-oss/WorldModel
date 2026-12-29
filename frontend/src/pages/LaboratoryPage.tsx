import { Activity, Cpu, FolderKanban, GitCompareArrows, Sparkles, ArrowRight } from "lucide-react";
import type { HealthResponse, ModelEntry, PageKey, ResearchSummary, SavedExperiment } from "../types";

interface LaboratoryPageProps {
  health: HealthResponse | null;
  models: ModelEntry[];
  summary: ResearchSummary | null;
  experiments: SavedExperiment[];
  onNavigate: (page: PageKey) => void;
  onSelectExperiment: (expId: string) => void;
}

function fmtDate(ts: number | string | null | undefined): string {
  if (!ts) return "—";
  const d = typeof ts === "number" ? new Date(ts * 1000) : new Date(ts);
  return isNaN(d.getTime()) ? "—" : d.toLocaleString();
}

export function LaboratoryPage({
  health,
  models,
  summary,
  experiments,
  onNavigate,
  onSelectExperiment,
}: LaboratoryPageProps) {
  const activeModel = models.find((m) => m.loaded) || models.find((m) => m.model_id === health?.loaded_model_id);
  const m1 = summary?.milestone1;
  const m2 = summary?.milestone2;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Laboratory Overview</h1>
          <p className="page-subtitle">
            Local physics-informed world model workstation powered by actual PyTorch checkpoints and NumPy RK4 simulation.
          </p>
        </div>
        <div className="btn-row">
          <button type="button" className="btn primary" onClick={() => onNavigate("simulation")}>
            <Activity size={14} /> Open Live Simulation
          </button>
          <button type="button" className="btn magenta" onClick={() => onNavigate("active-learning")}>
            <Sparkles size={14} /> Start Active Experiment
          </button>
        </div>
      </div>

      {/* Model Status */}
      <div className="panel" style={{ marginBottom: 14 }}>
        <div className="panel-title">
          <span>Active Model Status</span>
          <span className={`badge ${activeModel ? "green" : "amber"}`}>
            {activeModel ? "CHECKPOINT LOADED" : "NOT LOADED"}
          </span>
        </div>
        {activeModel ? (
          <div className="grid-4">
            <div>
              <div className="kpi-label">Loaded Checkpoint</div>
              <div className="kpi-value" style={{ fontSize: 14.5 }}>{activeModel.name}</div>
              <div className="kpi-sub">{activeModel.checkpoint_path}</div>
            </div>
            <div>
              <div className="kpi-label">Architecture</div>
              <div className="kpi-value" style={{ fontSize: 15 }}>
                {activeModel.input_dim} → {(activeModel.hidden_dims || []).join(" → ")} → 1
              </div>
              <div className="kpi-sub">
                {(activeModel.activation || "").toUpperCase()} · {activeModel.params_per_member?.toLocaleString()} params/member
              </div>
            </div>
            <div>
              <div className="kpi-label">Representation & Ensemble</div>
              <div className="kpi-value" style={{ fontSize: 15 }}>
                {activeModel.feature_mode === "periodic" ? "[sin θ, cos θ, ω, u]" : "[θ, ω, u]"}
              </div>
              <div className="kpi-sub">{activeModel.ensemble_size}-member ensemble · {activeModel.total_params?.toLocaleString()} total params</div>
            </div>
            <div>
              <div className="kpi-label">Execution Device</div>
              <div className="kpi-value" style={{ fontSize: 15, color: activeModel.device === "cuda" ? "#10b981" : "#f59e0b" }}>
                {(activeModel.device || "cpu").toUpperCase()}
              </div>
              <div className="kpi-sub">
                Baseline: k={activeModel.baseline_params?.k.toFixed(3)}, c={activeModel.baseline_params?.c.toFixed(3)}, a={activeModel.baseline_params?.a.toFixed(3)}
              </div>
            </div>
          </div>
        ) : (
          <div className="alert amber">No trained checkpoint is currently loaded. Check the Model Inspector or backend logs.</div>
        )}
      </div>

      {/* Historical Benchmark Metrics */}
      <div className="panel" style={{ marginBottom: 14 }}>
        <div className="panel-title">
          <span>Historical Benchmark Metrics (From Saved Artifacts)</span>
          <span className="badge amber">Historical — Not Live Measurements</span>
        </div>
        <div className="grid-4">
          <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
            <div className="kpi-label">M1 Baseline ω RMSE</div>
            <div className="kpi-value" style={{ color: "#f43f5e" }}>
              {m1 ? m1.baseline_omega_rmse.toFixed(5) : "—"}
            </div>
            <div className="kpi-sub">rad/s · Linear damping only</div>
          </div>
          <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
            <div className="kpi-label">M1 Hybrid ω RMSE</div>
            <div className="kpi-value" style={{ color: "#22d3ee" }}>
              {m1 ? m1.hybrid_omega_rmse.toFixed(5) : "—"}
            </div>
            <div className="kpi-sub">
              {m1 ? `${m1.omega_rmse_reduction_pct.toFixed(1)}% error reduction · R²=${m1.residual_r2.toFixed(4)}` : "—"}
            </div>
          </div>
          <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
            <div className="kpi-label">M2 Active vs Random</div>
            <div className="kpi-value" style={{ color: "#e879f9" }}>
              {m2 ? `${m2.final_active_omega_rmse.toFixed(4)}` : "—"}
            </div>
            <div className="kpi-sub">
              {m2 ? `vs ${m2.final_random_omega_rmse.toFixed(4)} random (${m2.active_improvement_pct.toFixed(1)}% better)` : "—"}
            </div>
          </div>
          <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
            <div className="kpi-label">Saved Lab Experiments</div>
            <div className="kpi-value" style={{ color: "#10b981" }}>{experiments.length}</div>
            <div className="kpi-sub">
              Latest artifact: {fmtDate(summary?.milestone2_timestamp || summary?.milestone1_timestamp)}
            </div>
          </div>
        </div>
      </div>

      <div className="grid-2">
        {/* Quick Actions */}
        <div className="panel">
          <div className="panel-title">Quick Actions</div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 9 }}>
            {[
              { title: "Live 3D Simulation", sub: "Interactive pendulum & torque control", icon: Activity, page: "simulation" as PageKey, cls: "primary" },
              { title: "Run Prediction / Compare", sub: "Open-loop vs 1-step & model bench", icon: GitCompareArrows, page: "predictions" as PageKey, cls: "" },
              { title: "Active Learning", sub: "Uncertainty-guided exploration", icon: Sparkles, page: "active-learning" as PageKey, cls: "magenta" },
              { title: "Model Inspector", sub: "Hybrid decomposition & layers", icon: Cpu, page: "inspector" as PageKey, cls: "" },
            ].map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.page}
                  type="button"
                  className={`btn ${item.cls}`}
                  style={{ flexDirection: "column", alignItems: "flex-start", padding: "11px 12px", textAlign: "left", gap: 4 }}
                  onClick={() => onNavigate(item.page)}
                >
                  <span style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
                    <Icon size={14} /> {item.title}
                  </span>
                  <span style={{ fontSize: 11, color: "var(--text-secondary)", fontWeight: 400 }}>{item.sub}</span>
                </button>
              );
            })}
          </div>
          <button
            type="button"
            className="btn"
            style={{ width: "100%", marginTop: 9, justifyContent: "space-between" }}
            onClick={() => onNavigate("experiments")}
          >
            <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <FolderKanban size={14} /> Open Experiment Manager
            </span>
            <ArrowRight size={14} />
          </button>
        </div>

        {/* Recent Experiments */}
        <div className="panel">
          <div className="panel-title">
            <span>Recent Experiments (SQLite History)</span>
            <span className="badge">{experiments.length} RECORDED</span>
          </div>
          {experiments.length === 0 ? (
            <div style={{ padding: "24px 8px", textAlign: "center", color: "var(--text-muted)", fontSize: 12.5 }}>
              No user experiments recorded yet. Run an experiment from the Experiment Manager to persist results here.
            </div>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Model</th>
                  <th>ω RMSE</th>
                  <th>Created</th>
                </tr>
              </thead>
              <tbody>
                {experiments.slice(0, 5).map((exp) => (
                  <tr
                    key={exp.id}
                    style={{ cursor: "pointer" }}
                    onClick={() => onSelectExperiment(exp.id)}
                  >
                    <td style={{ color: "var(--gt-cyan)", fontWeight: 550 }}>{exp.name}</td>
                    <td className="mono" style={{ fontSize: 11 }}>{exp.model_id}</td>
                    <td className="mono">{Number(exp.metrics.open_loop_omega_rmse ?? 0).toFixed(4)}</td>
                    <td style={{ fontSize: 11, color: "var(--text-muted)" }}>{fmtDate(exp.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}
