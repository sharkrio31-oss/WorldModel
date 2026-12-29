import { useState } from "react";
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
import { GitCompareArrows, Play } from "lucide-react";
import { api } from "../api";
import type { CompareResponse, ModelEntry } from "../types";

interface PredictionsPageProps {
  models: ModelEntry[];
}

const COLORS = ["#e879f9", "#f59e0b", "#10b981", "#a855f7", "#fb7185"];
const TOOLTIP_STYLE = {
  backgroundColor: "#0c111b",
  border: "1px solid #2b3b5b",
  borderRadius: "6px",
  fontSize: "11px",
  fontFamily: "var(--font-mono)",
};

export function PredictionsPage({ models }: PredictionsPageProps) {
  const compatible = models.filter((m) => m.compatible);
  const [selectedIds, setSelectedIds] = useState<string[]>(() =>
    compatible.slice(0, 3).map((m) => m.model_id)
  );
  const [includeMembersFor, setIncludeMembersFor] = useState<string>("");
  const [initTheta, setInitTheta] = useState(1.5);
  const [initOmega, setInitOmega] = useState(0.5);
  const [actionType, setActionType] = useState("chirp");
  const [torqueAmp, setTorqueAmp] = useState(3.5);
  const [horizon, setHorizon] = useState(200);
  const [seed, setSeed] = useState(42);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<CompareResponse | null>(null);

  const toggleId = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? (prev.length > 1 ? prev.filter((x) => x !== id) : prev) : [...prev, id]
    );
  };

  const runComparison = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.compareModels({
        model_ids: selectedIds,
        include_members_for: includeMembersFor || null,
        initial_theta: initTheta,
        initial_omega: initOmega,
        action_type: actionType,
        torque_amplitude: torqueAmp,
        dt: 0.02,
        horizon_steps: horizon,
        seed,
      });
      setResult(res);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  const chartData =
    result?.times.map((t, i) => {
      const row: Record<string, number> = {
        time: t,
        gt_theta: result.ground_truth.theta[i],
        gt_omega: result.ground_truth.omega[i],
        torque: result.torque[i],
      };
      result.models.forEach((m) => {
        row[`${m.model_id}_theta`] = m.theta[i];
        row[`${m.model_id}_omega`] = m.omega[i];
        row[`${m.model_id}_err`] = m.omega[i] - result.ground_truth.omega[i];
      });
      return row;
    }) || [];

  const memberModel = result?.models.find((m) => m.members && m.members.length > 0);
  const memberChartData =
    result && memberModel?.members
      ? result.times.map((t, i) => {
          const row: Record<string, number> = { time: t, gt_omega: result.ground_truth.omega[i] };
          memberModel.members!.forEach((mem) => {
            row[`m_${mem.member_index}`] = mem.omega[i];
          });
          return row;
        })
      : [];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Predictions & Model Comparison Workbench</h1>
          <p className="page-subtitle">
            Strict open-loop rollouts comparing real Milestone 1 & 2 checkpoints and individual ensemble members on identical ground-truth trajectories.
          </p>
        </div>
        <button type="button" className="btn primary" onClick={runComparison} disabled={loading || !selectedIds.length}>
          <Play size={13} /> {loading ? "Running Rollouts..." : "Run Comparison"}
        </button>
      </div>

      {error && <div className="alert red">{error}</div>}

      <div className="grid-2" style={{ marginBottom: 14 }}>
        <div className="panel">
          <div className="panel-title">Select Checkpoints to Compare</div>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {models.map((m) => {
              const checked = selectedIds.includes(m.model_id);
              return (
                <label
                  key={m.model_id}
                  style={{
                    display: "flex",
                    alignItems: "flex-start",
                    gap: 8,
                    padding: "8px 10px",
                    borderRadius: 6,
                    border: `1px solid ${checked ? "rgba(34,211,238,0.45)" : "var(--border)"}`,
                    background: checked ? "rgba(34,211,238,0.06)" : "var(--bg-input)",
                    cursor: m.compatible ? "pointer" : "not-allowed",
                    opacity: m.compatible ? 1 : 0.55,
                  }}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={!m.compatible}
                    onChange={() => toggleId(m.model_id)}
                    style={{ marginTop: 3 }}
                  />
                  <div style={{ flex: 1 }}>
                    <div style={{ fontWeight: 600, fontSize: 12.5 }}>
                      {m.name}{" "}
                      <span className={`badge ${m.feature_mode === "periodic" ? "cyan" : "amber"}`} style={{ marginLeft: 6 }}>
                        {m.feature_mode || "incompatible"}
                      </span>
                    </div>
                    <div style={{ fontSize: 11, color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>
                      {m.compatible ? `${m.checkpoint_path} · ${m.ensemble_size} members · ${m.params_per_member} p/m` : m.incompatibility_reason}
                    </div>
                  </div>
                </label>
              );
            })}
          </div>
        </div>

        <div className="panel">
          <div className="panel-title">Shared Test Trajectory Configuration</div>
          <div className="grid-2" style={{ gap: 8 }}>
            <div className="field">
              <label>Initial θ₀ (rad) — try ±6.28 to test wrap!</label>
              <input type="number" step={0.2} value={initTheta} onChange={(e) => setInitTheta(parseFloat(e.target.value) || 0)} />
            </div>
            <div className="field">
              <label>Initial ω₀ (rad/s)</label>
              <input type="number" step={0.2} value={initOmega} onChange={(e) => setInitOmega(parseFloat(e.target.value) || 0)} />
            </div>
            <div className="field">
              <label>Action Profile</label>
              <select value={actionType} onChange={(e) => setActionType(e.target.value)}>
                <option value="chirp">Chirp (unseen sweep)</option>
                <option value="square">Square wave (unseen)</option>
                <option value="impulse_pulse">Impulse pulse (unseen)</option>
                <option value="multisine">Multisine</option>
                <option value="sine">Sine</option>
                <option value="step">Step</option>
                <option value="zero">Free decay (u = 0)</option>
                <option value="constant">Constant torque</option>
              </select>
            </div>
            <div className="field">
              <label>Torque Amplitude (N·m)</label>
              <input type="number" step={0.2} min={0} max={6} value={torqueAmp} onChange={(e) => setTorqueAmp(parseFloat(e.target.value) || 0)} />
            </div>
            <div className="field">
              <label>Horizon (steps @ dt=0.02s)</label>
              <input type="number" step={20} min={20} max={500} value={horizon} onChange={(e) => setHorizon(parseInt(e.target.value, 10) || 200)} />
            </div>
            <div className="field">
              <label>Show Individual Members For</label>
              <select value={includeMembersFor} onChange={(e) => setIncludeMembersFor(e.target.value)}>
                <option value="">None</option>
                {selectedIds.map((id) => (
                  <option key={id} value={id}>{id}</option>
                ))}
              </select>
            </div>
          </div>
          <div className="field">
            <label>Random Seed</label>
            <input type="number" value={seed} onChange={(e) => setSeed(parseInt(e.target.value, 10) || 42)} />
          </div>
        </div>
      </div>

      {result && (
        <>
          <div className="panel" style={{ marginBottom: 14 }}>
            <div className="panel-title">
              <span><GitCompareArrows size={13} style={{ verticalAlign: "middle", marginRight: 6 }} />Open-Loop Comparison Summary (No Future Ground Truth Passed to Models)</span>
              <span className="badge green">OPEN-LOOP</span>
            </div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model ID</th>
                  <th>Features</th>
                  <th>Device</th>
                  <th>θ RMSE (rad)</th>
                  <th>θ MAE (rad)</th>
                  <th>ω RMSE (rad/s)</th>
                  <th>ω MAE (rad/s)</th>
                  <th>Mean <span className="keep-case">ω σ</span></th>
                </tr>
              </thead>
              <tbody>
                {result.models.map((m, i) => (
                  <tr key={m.model_id}>
                    <td className="mono" style={{ color: COLORS[i % COLORS.length], fontWeight: 600 }}>{m.model_id}</td>
                    <td><span className={`badge ${m.feature_mode === "periodic" ? "cyan" : "amber"}`}>{m.feature_mode}</span></td>
                    <td className="mono">{m.device}</td>
                    <td className="mono">{m.theta_rmse.toFixed(5)}</td>
                    <td className="mono">{m.theta_mae.toFixed(5)}</td>
                    <td className="mono" style={{ fontWeight: 600 }}>{m.omega_rmse.toFixed(5)}</td>
                    <td className="mono">{m.omega_mae.toFixed(5)}</td>
                    <td className="mono" style={{ color: "var(--warn-amber)" }}>{m.mean_omega_std.toFixed(5)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid-2" style={{ marginBottom: 14 }}>
            <div className="panel panel-tight">
              <div className="panel-title">Angular Velocity ω (rad/s) — Actual vs Models</div>
              <ResponsiveContainer width="100%" height={250}>
                <LineChart data={chartData}>
                  <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                  <XAxis dataKey="time" stroke="#64748b" fontSize={10} unit="s" />
                  <YAxis stroke="#64748b" fontSize={10} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend wrapperStyle={{ fontSize: 10.5 }} />
                  <Line type="monotone" dataKey="gt_omega" name="Actual Simulator (GT)" stroke="#22d3ee" dot={false} strokeWidth={2.2} isAnimationActive={false} />
                  {result.models.map((m, i) => (
                    <Line key={m.model_id} type="monotone" dataKey={`${m.model_id}_omega`} name={m.model_id} stroke={COLORS[i % COLORS.length]} dot={false} strokeWidth={1.7} strokeDasharray="4 3" isAnimationActive={false} />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div className="panel panel-tight">
              <div className="panel-title">Velocity Error Over Time (Δω rad/s)</div>
              <ResponsiveContainer width="100%" height={250}>
                <LineChart data={chartData}>
                  <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                  <XAxis dataKey="time" stroke="#64748b" fontSize={10} unit="s" />
                  <YAxis stroke="#64748b" fontSize={10} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend wrapperStyle={{ fontSize: 10.5 }} />
                  {result.models.map((m, i) => (
                    <Line key={m.model_id} type="monotone" dataKey={`${m.model_id}_err`} name={`${m.model_id} Δω`} stroke={COLORS[i % COLORS.length]} dot={false} strokeWidth={1.7} isAnimationActive={false} />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {memberModel && memberChartData.length > 0 && (
            <div className="panel panel-tight">
              <div className="panel-title">Individual Ensemble Members — {memberModel.model_id}</div>
              <ResponsiveContainer width="100%" height={230}>
                <LineChart data={memberChartData}>
                  <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                  <XAxis dataKey="time" stroke="#64748b" fontSize={10} unit="s" />
                  <YAxis stroke="#64748b" fontSize={10} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend wrapperStyle={{ fontSize: 10.5 }} />
                  <Line type="monotone" dataKey="gt_omega" name="Actual GT" stroke="#22d3ee" dot={false} strokeWidth={2.2} isAnimationActive={false} />
                  {memberModel.members!.map((mem, i) => (
                    <Line key={mem.member_index} type="monotone" dataKey={`m_${mem.member_index}`} name={`Member ${mem.member_index} (${mem.omega_rmse.toFixed(4)})`} stroke={COLORS[i % COLORS.length]} dot={false} strokeWidth={1.2} strokeOpacity={0.8} isAnimationActive={false} />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </>
      )}
    </div>
  );
}
