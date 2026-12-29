import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import type { DecomposeResponse, ModelEntry, ModelInspect } from "../types";

interface ModelInspectorPageProps {
  models: ModelEntry[];
  onModelLoaded: () => void;
}

const TOOLTIP_STYLE = {
  backgroundColor: "#0c111b",
  border: "1px solid #2b3b5b",
  borderRadius: "6px",
  fontSize: "11px",
  fontFamily: "var(--font-mono)",
};

export function ModelInspectorPage({ models, onModelLoaded }: ModelInspectorPageProps) {
  const compatible = models.filter((m) => m.compatible);
  const [selectedId, setSelectedId] = useState(
    models.find((m) => m.loaded)?.model_id || compatible[0]?.model_id || ""
  );
  const [inspect, setInspect] = useState<ModelInspect | null>(null);
  const [theta, setTheta] = useState(0.0);
  const [omega, setOmega] = useState(2.5);
  const [torque, setTorque] = useState(0.0);
  const [decomp, setDecomp] = useState<DecomposeResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedId) return;
    setError(null);
    api.inspectModel(selectedId).then(setInspect).catch((e) => setError(e.message));
  }, [selectedId]);

  useEffect(() => {
    if (!selectedId) return;
    const t = window.setTimeout(() => {
      api
        .decompose({ model_id: selectedId, theta, omega, torque, sweep_omega_min: -4.5, sweep_omega_max: 4.5, sweep_points: 81 })
        .then(setDecomp)
        .catch((e) => setError(e.message));
    }, 80);
    return () => window.clearTimeout(t);
  }, [selectedId, theta, omega, torque]);

  const setActiveModel = async (id: string) => {
    try {
      await api.loadModel(id, true);
      setSelectedId(id);
      onModelLoaded();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Model Inspector & Hybrid Decomposition</h1>
          <p className="page-subtitle">
            Inspect checkpoint layers, normalization statistics, baseline system-ID parameters, and live residual decomposition.
          </p>
        </div>
        <div className="btn-row">
          <select
            value={selectedId}
            onChange={(e) => setSelectedId(e.target.value)}
            style={{ background: "var(--bg-input)", border: "1px solid var(--border)", color: "var(--text-primary)", padding: "6px 10px", borderRadius: 5, fontFamily: "var(--font-mono)", fontSize: 12 }}
          >
            {compatible.map((m) => (
              <option key={m.model_id} value={m.model_id}>{m.model_id} ({m.feature_mode})</option>
            ))}
          </select>
          <button type="button" className="btn primary" onClick={() => setActiveModel(selectedId)} disabled={!selectedId}>
            Activate for Live Sim
          </button>
        </div>
      </div>

      {error && <div className="alert red">{error}</div>}

      {inspect && (
        <div className="grid-2" style={{ marginBottom: 14 }}>
          <div className="panel">
            <div className="panel-title">
              <span>Residual MLP Architecture ({inspect.ensemble_size}-Member Ensemble)</span>
              <span className="badge cyan">{inspect.feature_mode}</span>
            </div>
            <div className="row-kv"><span>Checkpoint</span><span className="mono" style={{ fontSize: 11 }}>{inspect.checkpoint_path}</span></div>
            <div className="row-kv"><span>Inputs</span><span className="mono">[{inspect.feature_names.join(", ")}] ({inspect.input_dim}D)</span></div>
            <div className="row-kv"><span>Output</span><span style={{ fontSize: 11.5 }}>{inspect.output_meaning}</span></div>
            <div className="row-kv"><span>Trainable Params</span><span className="mono">{inspect.params_per_member.toLocaleString()} / member ({inspect.total_params.toLocaleString()} total)</span></div>
            <div className="row-kv"><span>Device</span><span className="mono" style={{ color: inspect.device === "cuda" ? "#10b981" : "#f59e0b" }}>{inspect.device.toUpperCase()}</span></div>
            <hr className="divider" />
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {inspect.layers.map((l) => (
                <div
                  key={l.index}
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    padding: "6px 10px",
                    borderRadius: 5,
                    background: l.layer_type === "Linear" ? "rgba(34,211,238,0.06)" : "rgba(232,121,249,0.06)",
                    border: `1px solid ${l.layer_type === "Linear" ? "rgba(34,211,238,0.25)" : "rgba(232,121,249,0.25)"}`,
                    fontFamily: "var(--font-mono)",
                    fontSize: 11.5,
                  }}
                >
                  <span>Layer {l.index}: {l.layer_type}</span>
                  <span>
                    {l.layer_type === "Linear" ? `${l.in_features} → ${l.out_features} (${l.param_count} params)` : l.activation}
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="panel">
            <div className="panel-title">Identified Baseline & Normalizer Statistics</div>
            <div className="row-kv"><span>k (gravity / length)</span><span className="mono">{Number(inspect.baseline_params.k).toFixed(5)}</span></div>
            <div className="row-kv"><span>c (effective linear damping)</span><span className="mono" style={{ color: "var(--warn-amber)" }}>{Number(inspect.baseline_params.c).toFixed(5)}</span></div>
            <div className="row-kv"><span>a (actuator gain)</span><span className="mono">{Number(inspect.baseline_params.a).toFixed(5)}</span></div>
            <div className="row-kv"><span>ID Method</span><span className="mono">{String(inspect.baseline_params.diff_method)}</span></div>
            <div className="row-kv"><span>ID Fit R²</span><span className="mono">{Number(inspect.baseline_params.r2_score).toFixed(5)}</span></div>
            <hr className="divider" />
            <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 6 }}>Input Z-Score Normalizer (Training Set Only)</div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Mean</th>
                  <th>Std</th>
                </tr>
              </thead>
              <tbody>
                {inspect.feature_names.map((fn, i) => (
                  <tr key={fn}>
                    <td className="mono">{fn}</td>
                    <td className="mono">{inspect.x_normalizer.mean[i]?.toFixed(4)}</td>
                    <td className="mono">{inspect.x_normalizer.std[i]?.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Live Hybrid Acceleration Decomposition */}
      <div className="panel">
        <div className="panel-title">
          <span>Hybrid Acceleration Decomposition: <span className="keep-case">ω'_hybrid = ω'_baseline + r_nn(x, u)</span></span>
          <span className="badge magenta">LIVE INFERENCE</span>
        </div>

        <div className="grid-3" style={{ marginBottom: 14 }}>
          <div className="field">
            <label><span>Probe θ (rad)</span><span className="mono">{theta.toFixed(2)}</span></label>
            <input type="range" min={-3.14} max={3.14} step={0.05} value={theta} onChange={(e) => setTheta(parseFloat(e.target.value))} />
          </div>
          <div className="field">
            <label><span>Probe ω (rad/s)</span><span className="mono">{omega.toFixed(2)}</span></label>
            <input type="range" min={-4.5} max={4.5} step={0.1} value={omega} onChange={(e) => setOmega(parseFloat(e.target.value))} />
          </div>
          <div className="field">
            <label><span>Probe Torque u (N·m)</span><span className="mono">{torque.toFixed(2)}</span></label>
            <input type="range" min={-5} max={5} step={0.1} value={torque} onChange={(e) => setTorque(parseFloat(e.target.value))} />
          </div>
        </div>

        {decomp && (
          <>
            <div className="grid-4" style={{ marginBottom: 14 }}>
              <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
                <div className="kpi-label">Baseline <span className="keep-case">ω'</span> (Math)</div>
                <div className="kpi-value" style={{ fontSize: 17, color: "#38bdf8" }}>{decomp.point.baseline_acc.toFixed(4)}</div>
              </div>
              <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
                <div className="kpi-label">+ Neural Residual <span className="keep-case">r_nn</span></div>
                <div className="kpi-value" style={{ fontSize: 17, color: "#e879f9" }}>{decomp.point.residual_mean.toFixed(4)}</div>
              </div>
              <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
                <div className="kpi-label">= Combined Hybrid <span className="keep-case">ω'</span></div>
                <div className="kpi-value" style={{ fontSize: 17, color: "#10b981" }}>{decomp.point.hybrid_acc.toFixed(4)}</div>
              </div>
              <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
                <div className="kpi-label">Residual Uncertainty <span className="keep-case">(σ)</span></div>
                <div className="kpi-value" style={{ fontSize: 17, color: "#f59e0b" }}>{decomp.point.residual_std.toFixed(4)}</div>
              </div>
            </div>

            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={decomp.sweep}>
                <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                <XAxis dataKey="omega" stroke="#64748b" fontSize={10} unit=" rad/s" />
                <YAxis stroke="#64748b" fontSize={10} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="baseline_acc" name="Baseline ω' (rad/s²)" stroke="#38bdf8" dot={false} strokeWidth={1.9} strokeDasharray="4 3" isAnimationActive={false} />
                <Line type="monotone" dataKey="residual_mean" name="Neural Residual r_nn (rad/s²)" stroke="#e879f9" dot={false} strokeWidth={2.2} isAnimationActive={false} />
                <Line type="monotone" dataKey="hybrid_acc" name="Combined Hybrid ω' (rad/s²)" stroke="#10b981" dot={false} strokeWidth={2.1} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </>
        )}
      </div>
    </div>
  );
}
