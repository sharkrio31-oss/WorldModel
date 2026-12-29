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
import { Download, Play, Trash2 } from "lucide-react";
import { api, downloadCsv } from "../api";
import type { ModelEntry, SavedExperiment } from "../types";

interface ExperimentsPageProps {
  models: ModelEntry[];
  initialSelectedId: string | null;
  onExperimentsChanged: () => void;
}

const TOOLTIP_STYLE = {
  backgroundColor: "#0c111b",
  border: "1px solid #2b3b5b",
  borderRadius: "6px",
  fontSize: "11px",
  fontFamily: "var(--font-mono)",
};

export function ExperimentsPage({ models, initialSelectedId, onExperimentsChanged }: ExperimentsPageProps) {
  const compatible = models.filter((m) => m.compatible);
  const [list, setList] = useState<SavedExperiment[]>([]);
  const [selected, setSelected] = useState<SavedExperiment | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [name, setName] = useState("pendulum_chirp_run");
  const [desc, setDesc] = useState("");
  const [modelId, setModelId] = useState(compatible[0]?.model_id || "milestone2_periodic");
  const [initTheta, setInitTheta] = useState(1.4);
  const [initOmega, setInitOmega] = useState(0.5);
  const [actionType, setActionType] = useState("chirp");
  const [torqueAmp, setTorqueAmp] = useState(3.5);
  const [horizon, setHorizon] = useState(200);
  const [seed, setSeed] = useState(42);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = async () => {
    try {
      const res = await api.listExperiments();
      setList(res.experiments);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  useEffect(() => {
    refresh();
  }, []);

  useEffect(() => {
    if (initialSelectedId) {
      api.getExperiment(initialSelectedId).then(setSelected).catch(() => {});
    }
  }, [initialSelectedId]);

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    try {
      const saved = await api.createExperiment({
        name: name.trim() || "experiment",
        description: desc.trim(),
        model_id: modelId,
        initial_theta: initTheta,
        initial_omega: initOmega,
        action_type: actionType,
        torque_amplitude: torqueAmp,
        dt: 0.02,
        horizon_steps: horizon,
        seed,
      });
      setSelected(saved);
      await refresh();
      onExperimentsChanged();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setRunning(false);
    }
  };

  const handleOpen = async (id: string) => {
    try {
      const full = await api.getExperiment(id);
      setSelected(full);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteExperiment(id);
      if (selected?.id === id) setSelected(null);
      setCompareIds((p) => p.filter((x) => x !== id));
      await refresh();
      onExperimentsChanged();
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleExport = () => {
    if (!selected?.data) return;
    const rows = selected.data.times.map((t, i) => ({
      time: t,
      torque: selected.data!.torque[i],
      gt_theta: selected.data!.gt_theta[i],
      gt_omega: selected.data!.gt_omega[i],
      pred_theta: selected.data!.pred_theta[i],
      pred_omega: selected.data!.pred_omega[i],
      pred_omega_std: selected.data!.pred_omega_std[i],
      one_step_omega: selected.data!.one_step_omega[i],
    }));
    downloadCsv(`${selected.name}_${selected.id}.csv`, rows);
  };

  const chartData =
    selected?.data?.times.map((t, i) => ({
      time: t,
      gt_omega: selected.data!.gt_omega[i],
      pred_omega: selected.data!.pred_omega[i],
      one_step_omega: selected.data!.one_step_omega[i],
      gt_theta: selected.data!.gt_theta[i],
      pred_theta: selected.data!.pred_theta[i],
      torque: selected.data!.torque[i],
    })) || [];

  const comparedRuns = list.filter((e) => compareIds.includes(e.id));

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Experiment Manager</h1>
          <p className="page-subtitle">
            Reproducible SQLite-backed experiment runs storing config, seed, checkpoint reference, and full telemetry.
          </p>
        </div>
      </div>

      {error && <div className="alert red">{error}</div>}

      <div className="grid-2" style={{ marginBottom: 14 }}>
        <div className="panel">
          <div className="panel-title">Create & Run Reproducible Experiment</div>
          <div className="grid-2" style={{ gap: 8 }}>
            <div className="field">
              <label>Experiment Name</label>
              <input type="text" value={name} onChange={(e) => setName(e.target.value)} />
            </div>
            <div className="field">
              <label>Model Checkpoint</label>
              <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
                {compatible.map((m) => (
                  <option key={m.model_id} value={m.model_id}>{m.model_id} ({m.feature_mode})</option>
                ))}
              </select>
            </div>
            <div className="field">
              <label>Initial θ₀ (rad)</label>
              <input type="number" step={0.1} value={initTheta} onChange={(e) => setInitTheta(parseFloat(e.target.value) || 0)} />
            </div>
            <div className="field">
              <label>Initial ω₀ (rad/s)</label>
              <input type="number" step={0.1} value={initOmega} onChange={(e) => setInitOmega(parseFloat(e.target.value) || 0)} />
            </div>
            <div className="field">
              <label>Action Profile</label>
              <select value={actionType} onChange={(e) => setActionType(e.target.value)}>
                <option value="chirp">Chirp</option>
                <option value="square">Square</option>
                <option value="impulse_pulse">Impulse Pulse</option>
                <option value="multisine">Multisine</option>
                <option value="sine">Sine</option>
                <option value="step">Step</option>
                <option value="zero">Free Decay</option>
              </select>
            </div>
            <div className="field">
              <label>Torque Amp (N·m)</label>
              <input type="number" step={0.2} min={0} max={6} value={torqueAmp} onChange={(e) => setTorqueAmp(parseFloat(e.target.value) || 0)} />
            </div>
            <div className="field">
              <label>Horizon (steps)</label>
              <input type="number" step={20} min={10} max={500} value={horizon} onChange={(e) => setHorizon(parseInt(e.target.value, 10) || 200)} />
            </div>
            <div className="field">
              <label>Seed</label>
              <input type="number" value={seed} onChange={(e) => setSeed(parseInt(e.target.value, 10) || 42)} />
            </div>
          </div>
          <div className="field">
            <label>Notes / Description</label>
            <input type="text" placeholder="Optional research note..." value={desc} onChange={(e) => setDesc(e.target.value)} />
          </div>
          <button type="button" className="btn primary" style={{ width: "100%" }} onClick={handleRun} disabled={running}>
            <Play size={13} /> {running ? "Executing..." : "Run & Save Experiment"}
          </button>
        </div>

        <div className="panel">
          <div className="panel-title">
            <span>Saved Experiments ({list.length})</span>
            {compareIds.length >= 2 && <span className="badge cyan">Comparing {compareIds.length}</span>}
          </div>
          {list.length === 0 ? (
            <div style={{ color: "var(--text-muted)", padding: "26px 0", textAlign: "center" }}>
              No saved experiments yet. Run one on the left to persist it to SQLite.
            </div>
          ) : (
            <div style={{ maxHeight: 310, overflowY: "auto" }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th />
                    <th>Name</th>
                    <th>Model</th>
                    <th>OL ω RMSE</th>
                    <th>Seed</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {list.map((exp) => (
                    <tr key={exp.id} style={{ background: selected?.id === exp.id ? "rgba(34,211,238,0.06)" : undefined }}>
                      <td>
                        <input
                          type="checkbox"
                          checked={compareIds.includes(exp.id)}
                          onChange={() =>
                            setCompareIds((p) => (p.includes(exp.id) ? p.filter((x) => x !== exp.id) : [...p, exp.id]))
                          }
                        />
                      </td>
                      <td style={{ color: "var(--gt-cyan)", cursor: "pointer", fontWeight: 550 }} onClick={() => handleOpen(exp.id)}>
                        {exp.name}
                      </td>
                      <td className="mono" style={{ fontSize: 11 }}>{exp.model_id}</td>
                      <td className="mono">{Number(exp.metrics.open_loop_omega_rmse ?? 0).toFixed(4)}</td>
                      <td className="mono">{exp.seed}</td>
                      <td>
                        <button type="button" className="btn sm danger" onClick={() => handleDelete(exp.id)} title="Delete">
                          <Trash2 size={11} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {comparedRuns.length >= 2 && (
        <div className="panel" style={{ marginBottom: 14 }}>
          <div className="panel-title">Side-by-Side Run Comparison</div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Name</th>
                <th>Model</th>
                <th>Action</th>
                <th>Open-Loop θ RMSE</th>
                <th>Open-Loop ω RMSE</th>
                <th>1-Step ω RMSE</th>
                <th>Mean <span className="keep-case">ω σ</span></th>
              </tr>
            </thead>
            <tbody>
              {comparedRuns.map((r) => (
                <tr key={r.id}>
                  <td style={{ fontWeight: 600 }}>{r.name}</td>
                  <td className="mono">{r.model_id}</td>
                  <td className="mono">{String(r.config.action_type || "")}</td>
                  <td className="mono">{Number(r.metrics.open_loop_theta_rmse ?? 0).toFixed(5)}</td>
                  <td className="mono" style={{ color: "var(--ai-magenta)" }}>{Number(r.metrics.open_loop_omega_rmse ?? 0).toFixed(5)}</td>
                  <td className="mono" style={{ color: "var(--gt-cyan)" }}>{Number(r.metrics.one_step_omega_rmse ?? 0).toFixed(5)}</td>
                  <td className="mono">{Number(r.metrics.mean_omega_std ?? 0).toFixed(5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {selected && selected.data && (
        <div className="panel">
          <div className="panel-title">
            <span>Selected Run: {selected.name} ({selected.id})</span>
            <button type="button" className="btn sm primary" onClick={handleExport}>
              <Download size={12} /> Export CSV
            </button>
          </div>
          <div className="grid-4" style={{ marginBottom: 12 }}>
            <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
              <div className="kpi-label">Open-Loop ω RMSE</div>
              <div className="kpi-value" style={{ fontSize: 16, color: "var(--ai-magenta)" }}>
                {Number(selected.metrics.open_loop_omega_rmse ?? 0).toFixed(5)}
              </div>
            </div>
            <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
              <div className="kpi-label">1-Step ω RMSE</div>
              <div className="kpi-value" style={{ fontSize: 16, color: "var(--gt-cyan)" }}>
                {Number(selected.metrics.one_step_omega_rmse ?? 0).toFixed(5)}
              </div>
            </div>
            <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
              <div className="kpi-label">Open-Loop θ RMSE</div>
              <div className="kpi-value" style={{ fontSize: 16 }}>
                {Number(selected.metrics.open_loop_theta_rmse ?? 0).toFixed(5)}
              </div>
            </div>
            <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
              <div className="kpi-label">Seed / Model</div>
              <div className="kpi-value" style={{ fontSize: 13.5 }}>{selected.seed} · {selected.model_id}</div>
            </div>
          </div>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={chartData}>
              <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
              <XAxis dataKey="time" stroke="#64748b" fontSize={10} unit="s" />
              <YAxis stroke="#64748b" fontSize={10} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend wrapperStyle={{ fontSize: 10.5 }} />
              <Line type="monotone" dataKey="gt_omega" name="Actual ω" stroke="#22d3ee" dot={false} strokeWidth={2} isAnimationActive={false} />
              <Line type="monotone" dataKey="pred_omega" name="Open-Loop AI ω" stroke="#e879f9" dot={false} strokeWidth={1.8} strokeDasharray="4 3" isAnimationActive={false} />
              <Line type="monotone" dataKey="one_step_omega" name="1-Step Teacher-Forced ω" stroke="#10b981" dot={false} strokeWidth={1.2} strokeOpacity={0.75} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
