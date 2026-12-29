import { useCallback, useEffect, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Compass, GitCompareArrows, Pause, Play, RotateCcw, Sparkles, StepForward } from "lucide-react";
import { CartPole3D } from "../components/CartPole3D";
import { Pendulum3D } from "../components/Pendulum3D";
import { SpringMass3D } from "../components/SpringMass3D";

const TOOLTIP_STYLE = {
  backgroundColor: "#0c111b",
  border: "1px solid #2b3b5b",
  borderRadius: "6px",
  fontSize: "11px",
  fontFamily: "var(--font-mono)",
};

interface EnvMeta {
  env_id: "pendulum" | "spring_mass" | "cart_pole";
  name: string;
  description: string;
  state_dim: number;
  action_dim: number;
  state_names: string[];
  state_units: string[];
  action_names: string[];
  action_units: string[];
  action_bounds: number[][];
  default_initial_state: number[];
  presets: string[];
}

interface MultiSimSnap {
  session_id: string;
  env_id: "pendulum" | "spring_mass" | "cart_pole";
  preset: string;
  spec: EnvMeta;
  model_id: string | null;
  step: number;
  time: number;
  dt: number;
  action: number;
  actual: number[];
  ai_open_loop: number[];
  ai_std: number[];
  error: number[];
  history?: Array<Record<string, number>>;
}

export function MultiEnvLabPage() {
  const [envId, setEnvId] = useState<"spring_mass" | "cart_pole" | "pendulum">("spring_mass");
  const [preset, setPreset] = useState("nominal");
  const [envs, setEnvs] = useState<EnvMeta[]>([]);
  const [snap, setSnap] = useState<MultiSimSnap | null>(null);
  const [history, setHistory] = useState<Array<Record<string, number>>>([]);
  const [running, setRunning] = useState(false);
  const [actionVal, setActionVal] = useState(0);
  const [showActual, setShowActual] = useState(true);
  const [showPrediction, setShowPrediction] = useState(true);
  const [recResult, setRecResult] = useState<Record<string, unknown> | null>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const [cmpResult, setCmpResult] = useState<any>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const [m5Results, setM5Results] = useState<any>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    fetch("/api/environments").then((r) => r.json()).then((d) => setEnvs(d.environments || [])).catch(() => {});
    fetch("/api/m5/results").then((r) => r.json()).then(setM5Results).catch(() => {});
  }, []);

  const createSession = useCallback(async (targetEnv: string, targetPreset: string) => {
    setErr(null);
    setRunning(false);
    setRecResult(null);
    try {
      const r = await fetch("/api/multi-sim", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ env_id: targetEnv, preset: targetPreset, dt: 0.02 }),
      });
      if (!r.ok) throw new Error((await r.json()).detail || "Failed to create session");
      const data: MultiSimSnap = await r.json();
      setSnap(data);
      setHistory(data.history || []);
      setActionVal(0);
    } catch (e) {
      setErr((e as Error).message);
    }
  }, []);

  useEffect(() => {
    createSession(envId, preset);
  }, [envId, preset, createSession]);

  const stepOnce = useCallback(async () => {
    if (!snap) return;
    try {
      const r = await fetch(`/api/multi-sim/${snap.session_id}/control`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "step" }),
      });
      if (!r.ok) return;
      const nxt: MultiSimSnap = await r.json();
      setSnap(nxt);
      const pt: Record<string, number> = { step: nxt.step, time: nxt.time, action: nxt.action };
      nxt.spec.state_names.forEach((nm, i) => {
        pt[`gt_${nm}`] = nxt.actual[i];
        pt[`ai_${nm}`] = nxt.ai_open_loop[i];
        pt[`err_${nm}`] = nxt.error[i];
      });
      setHistory((prev) => [...prev.slice(-240), pt]);
    } catch {
      /* ignore transient */
    }
  }, [snap]);

  useEffect(() => {
    if (!running) {
      if (timerRef.current) window.clearInterval(timerRef.current);
      timerRef.current = null;
      return;
    }
    timerRef.current = window.setInterval(stepOnce, 45);
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
    };
  }, [running, stepOnce]);

  const applyAction = async (val: number) => {
    setActionVal(val);
    if (!snap) return;
    await fetch(`/api/multi-sim/${snap.session_id}/action`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ value: val }),
    }).catch(() => {});
  };

  const resetSim = async () => {
    setRunning(false);
    if (!snap) return;
    const r = await fetch(`/api/multi-sim/${snap.session_id}/control`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "reset" }),
    });
    if (r.ok) {
      const nxt: MultiSimSnap = await r.json();
      setSnap(nxt);
      setHistory(nxt.history || []);
      setActionVal(0);
      setRecResult(null);
    }
  };

  const runRecognize = async () => {
    if (!snap) return;
    setErr(null);
    const r = await fetch(`/api/m5/recognize-session/${snap.session_id}`, { method: "POST" });
    const body = await r.json();
    if (!r.ok) {
      setErr(body.detail || "Recognition failed");
      return;
    }
    setRecResult(body);
  };

  const runCompare = async () => {
    setErr(null);
    setMsg(null);
    const r = await fetch("/api/m5/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ env_id: envId, preset, action_type: "chirp", horizon_steps: 120 }),
    });
    const body = await r.json();
    if (!r.ok) {
      setErr(body.detail || "Comparison failed");
      return;
    }
    setCmpResult(body);
    setMsg(`Compared ${body.models.length} models on identical '${envId}' (${preset}) chirp trajectory.`);
  };

  const curMeta = envs.find((e) => e.env_id === envId);
  const bounds = curMeta?.action_bounds[0] || [-10, 10];
  const primaryPosName = envId === "cart_pole" ? "theta" : curMeta?.state_names[0] || "position";
  const primaryVelName = envId === "cart_pole" ? "theta_dot" : curMeta?.state_names[1] || "velocity";

  // Build comparison bar chart from M5 research JSON if available.
  const researchBars = m5Results?.available
    ? ["pendulum", "spring_mass", "cart_pole"].map((eid) => ({
        env: eid,
        specialist: m5Results.metrics.approach_a_specialists[eid]?.eval?.overall_rollout_rmse ?? 0,
        shared: m5Results.metrics.approach_b_shared?.eval_by_env?.[eid]?.overall_rollout_rmse ?? 0,
      }))
    : [];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Multi-Environment World Lab (Milestone 5)</h1>
          <p className="page-subtitle">
            Switch between Pendulum, Spring-Mass-Damper, and Cart-Pole — comparing Specialist, Shared Conditioned, and Few-Shot models.
          </p>
        </div>
        <div className="btn-row">
          {(["spring_mass", "cart_pole", "pendulum"] as const).map((eid) => (
            <button
              key={eid}
              type="button"
              className={`btn sm ${envId === eid ? "primary" : ""}`}
              onClick={() => {
                setEnvId(eid);
                setPreset("nominal");
              }}
            >
              {eid === "spring_mass" ? "Spring-Mass" : eid === "cart_pole" ? "Cart-Pole" : "Pendulum"}
            </button>
          ))}
        </div>
      </div>

      {msg && <div className="alert cyan">{msg}</div>}
      {err && <div className="alert red">{err}</div>}

      <div className="sim-layout">
        <div>
          {envId === "spring_mass" && snap && (
            <SpringMass3D
              gtX={snap.actual[0] ?? 0}
              aiX={snap.ai_open_loop[0] ?? 0}
              aiStd={snap.ai_std[0] ?? 0}
              force={actionVal}
              showActual={showActual}
              showPrediction={showPrediction}
            />
          )}
          {envId === "cart_pole" && snap && (
            <CartPole3D
              gtX={snap.actual[0] ?? 0}
              gtTheta={snap.actual[2] ?? 0}
              aiX={snap.ai_open_loop[0] ?? 0}
              aiTheta={snap.ai_open_loop[2] ?? 0}
              force={actionVal}
              showActual={showActual}
              showPrediction={showPrediction}
            />
          )}
          {envId === "pendulum" && snap && (
            <Pendulum3D
              gtTheta={snap.actual[0] ?? 0}
              aiTheta={snap.ai_open_loop[0] ?? 0}
              aiOmegaStd={snap.ai_std[1] ?? 0}
              torque={actionVal}
              showActual={showActual}
              showPrediction={showPrediction}
              history={history.map((p) => ({
                step: p.step,
                time: p.time,
                gt_theta: p.gt_theta ?? 0,
                gt_omega: p.gt_omega ?? 0,
                ai_ol_theta: p.ai_theta ?? 0,
                ai_ol_omega: p.ai_omega ?? 0,
                ai_ol_theta_std: 0,
                ai_ol_omega_std: 0,
                ai_os_theta: p.gt_theta ?? 0,
                ai_os_omega: p.gt_omega ?? 0,
                ai_os_omega_std: 0,
                ol_theta_error: p.err_theta ?? 0,
                ol_omega_error: p.err_omega ?? 0,
                os_theta_error: 0,
                os_omega_error: 0,
                torque: p.action ?? 0,
              }))}
              onToggleActual={() => setShowActual((v) => !v)}
              onTogglePrediction={() => setShowPrediction((v) => !v)}
              openLoopErrorTheta={snap.error[0] ?? 0}
              openLoopErrorOmega={snap.error[1] ?? 0}
            />
          )}
        </div>

        <div className="panel">
          <div className="panel-title">
            <span>Controls</span>
            <span className="badge magenta">{snap?.model_id || "NO MODEL"}</span>
          </div>
          <div className="btn-row" style={{ marginBottom: 10 }}>
            <button type="button" className="btn primary" style={{ flex: 1 }} onClick={() => setRunning((r) => !r)}>
              {running ? <Pause size={13} /> : <Play size={13} />}
              {running ? "Pause" : "Play"}
            </button>
            <button type="button" className="btn" onClick={stepOnce}><StepForward size={13} /> Step</button>
            <button type="button" className="btn" onClick={resetSim}><RotateCcw size={13} /> Reset</button>
          </div>

          <div className="field">
            <label>Hidden Parameter Preset (Evaluation Sandbox)</label>
            <select value={preset} onChange={(e) => setPreset(e.target.value)}>
              {(curMeta?.presets || ["nominal", "unseen"]).map((p) => (
                <option key={p} value={p}>{p}</option>
              ))}
            </select>
          </div>

          <div className="field">
            <label>
              <span>Applied {curMeta?.action_names[0] || "Action"} ({curMeta?.action_units[0] || ""})</span>
              <span className="mono" style={{ color: "var(--warn-amber)" }}>{actionVal.toFixed(1)}</span>
            </label>
            <input
              type="range"
              className="torque-slider"
              min={bounds[0]}
              max={bounds[1]}
              step={0.2}
              value={actionVal}
              onChange={(e) => applyAction(parseFloat(e.target.value))}
            />
          </div>

          <div className="btn-row" style={{ marginBottom: 10 }}>
            <button type="button" className={`btn sm ${showActual ? "primary" : ""}`} onClick={() => setShowActual((v) => !v)}>Actual</button>
            <button type="button" className={`btn sm ${showPrediction ? "magenta" : ""}`} onClick={() => setShowPrediction((v) => !v)}>AI Model</button>
          </div>

          <hr className="divider" />

          <div className="btn-row" style={{ marginBottom: 10 }}>
            <button type="button" className="btn sm" style={{ flex: 1 }} onClick={runRecognize}>
              <Compass size={12} /> Recognize Env
            </button>
            <button type="button" className="btn sm magenta" style={{ flex: 1 }} onClick={runCompare}>
              <GitCompareArrows size={12} /> Compare A/B/C
            </button>
          </div>

          {recResult && (
            <div className="alert cyan" style={{ marginBottom: 0, fontSize: 11.5 }}>
              <strong>Recognized:</strong> <span className="mono">{String(recResult.predicted_env)}</span> (conf {(Number(recResult.confidence) * 100).toFixed(1)}%)
              <div style={{ marginTop: 3, color: "var(--text-secondary)" }}>{String(recResult.reason)}</div>
            </div>
          )}
        </div>
      </div>

      {/* Live state plots */}
      <div className="grid-2" style={{ marginBottom: 14 }}>
        <div className="panel panel-tight">
          <div className="panel-title"><span>Live <span className="keep-case">{primaryPosName}</span> — Actual vs AI Open-Loop</span></div>
          <ResponsiveContainer width="100%" height={190}>
            <LineChart data={history}>
              <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
              <XAxis dataKey="time" stroke="#64748b" fontSize={10} unit="s" />
              <YAxis stroke="#64748b" fontSize={10} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend wrapperStyle={{ fontSize: 10 }} />
              <Line type="monotone" dataKey={`gt_${primaryPosName}`} name={`Actual ${primaryPosName}`} stroke="#22d3ee" dot={false} strokeWidth={2} isAnimationActive={false} />
              <Line type="monotone" dataKey={`ai_${primaryPosName}`} name={`AI ${primaryPosName}`} stroke="#e879f9" dot={false} strokeWidth={1.8} strokeDasharray="4 3" isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="panel panel-tight">
          <div className="panel-title"><span>Live <span className="keep-case">{primaryVelName}</span> — Actual vs AI Open-Loop</span></div>
          <ResponsiveContainer width="100%" height={190}>
            <LineChart data={history}>
              <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
              <XAxis dataKey="time" stroke="#64748b" fontSize={10} unit="s" />
              <YAxis stroke="#64748b" fontSize={10} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend wrapperStyle={{ fontSize: 10 }} />
              <Line type="monotone" dataKey={`gt_${primaryVelName}`} name={`Actual ${primaryVelName}`} stroke="#22d3ee" dot={false} strokeWidth={2} isAnimationActive={false} />
              <Line type="monotone" dataKey={`ai_${primaryVelName}`} name={`AI ${primaryVelName}`} stroke="#e879f9" dot={false} strokeWidth={1.8} strokeDasharray="4 3" isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Live A/B/C Model Comparison Table */}
      {cmpResult && (
        <div className="panel" style={{ marginBottom: 14 }}>
          <div className="panel-title">
            <span><Sparkles size={13} style={{ verticalAlign: "middle", marginRight: 6 }} />Live Comparison — {cmpResult.env_id} ({cmpResult.preset})</span>
            <span className="badge green">OPEN-LOOP</span>
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Role</th>
                <th>Overall RMSE</th>
                <th>Mean Ensemble <span className="keep-case">σ</span></th>
              </tr>
            </thead>
            <tbody>
              {cmpResult.models.map((m: Record<string, unknown>) => (
                <tr key={String(m.model_id)}>
                  <td className="mono" style={{ fontWeight: 600 }}>{String(m.model_id)}</td>
                  <td><span className="badge">{String(m.role)}</span></td>
                  <td className="mono" style={{ color: "var(--gt-cyan)" }}>{Number(m.overall_rmse).toFixed(5)}</td>
                  <td className="mono" style={{ color: "var(--warn-amber)" }}>{Number(m.mean_std).toFixed(5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Historical M5 Benchmark Summary */}
      {m5Results?.available && (
        <div className="grid-2">
          <div className="panel panel-tight">
            <div className="panel-title">Specialist (A) vs Shared Conditioned (B) — Open-Loop RMSE</div>
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={researchBars}>
                <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                <XAxis dataKey="env" stroke="#64748b" fontSize={10} />
                <YAxis stroke="#64748b" fontSize={10} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend wrapperStyle={{ fontSize: 10 }} />
                <Bar dataKey="specialist" name="Specialist (A)" fill="#22d3ee" />
                <Bar dataKey="shared" name="Shared Conditioned (B)" fill="#e879f9" />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="panel">
            <div className="panel-title">Milestone 5 Benchmark Report</div>
            <pre className="report-pre" style={{ maxHeight: 220 }}>{m5Results.report_md}</pre>
          </div>
        </div>
      )}
    </div>
  );
}
