import { useState } from "react";
import { Database, Pause, Play, RotateCcw, Sparkles, StepForward } from "lucide-react";
import { api } from "../api";
import { LiveCharts } from "../components/LiveCharts";
import { Pendulum3D } from "../components/Pendulum3D";
import type { ForecastResult, HealthResponse, HistoryPoint, SimulationSnapshot } from "../types";

interface LiveSimulationPageProps {
  sessionId: string | null;
  snapshot: SimulationSnapshot | null;
  history: HistoryPoint[];
  health: HealthResponse | null;
  wsConnected: boolean;
  wsError: string | null;
  chartPaused: boolean;
  onToggleChartPause: () => void;
  onSetSnapshot: (s: SimulationSnapshot) => void;
  onSetHistory: (h: HistoryPoint[]) => void;
  onSendWs: (data: Record<string, unknown>) => boolean;
  onEnsureSession: (opts?: Record<string, unknown>) => Promise<string>;
  onRefreshHealth: () => void;
}

export function LiveSimulationPage({
  sessionId,
  snapshot,
  history,
  health,
  wsConnected,
  wsError,
  chartPaused,
  onToggleChartPause,
  onSetSnapshot,
  onSetHistory,
  onSendWs,
  onEnsureSession,
  onRefreshHealth,
}: LiveSimulationPageProps) {
  const [initTheta, setInitTheta] = useState(1.35);
  const [initOmega, setInitOmega] = useState(0.4);
  const [torque, setTorque] = useState(0.0);
  const [torqueDuration, setTorqueDuration] = useState<string>("");
  const [dt, setDt] = useState(0.02);
  const [speed, setSpeed] = useState(1.0);
  const [horizon, setHorizon] = useState(100);
  const [showActual, setShowActual] = useState(true);
  const [showPrediction, setShowPrediction] = useState(true);
  const [actionMsg, setActionMsg] = useState<string | null>(null);
  const [forecast, setForecast] = useState<ForecastResult | null>(null);

  const runControl = async (action: "start" | "pause" | "resume" | "reset" | "step") => {
    try {
      setActionMsg(null);
      const sid = sessionId || (await onEnsureSession({ initial_theta: initTheta, initial_omega: initOmega, dt, speed, prediction_horizon_steps: horizon }));
      const body: Record<string, unknown> = {
        action,
        dt,
        speed,
        prediction_horizon_steps: horizon,
      };
      if (action === "reset" || action === "start") {
        body.initial_theta = initTheta;
        body.initial_omega = initOmega;
      }
      const next = await api.controlSim(sid, body);
      onSetSnapshot(next);
      if (action === "reset" && next.history) {
        onSetHistory(next.history);
        setForecast(null);
        setTorque(0.0);
        setTorqueDuration("");
      } else if (action === "step") {
        const pt: HistoryPoint = {
          step: next.step,
          time: next.time,
          gt_theta: next.actual.theta,
          gt_omega: next.actual.omega,
          ai_ol_theta: next.ai_open_loop.theta,
          ai_ol_omega: next.ai_open_loop.omega,
          ai_ol_theta_std: next.ai_open_loop.theta_std,
          ai_ol_omega_std: next.ai_open_loop.omega_std,
          ai_os_theta: next.ai_one_step.theta,
          ai_os_omega: next.ai_one_step.omega,
          ai_os_omega_std: next.ai_one_step.omega_std,
          ol_theta_error: next.error.open_loop_theta,
          ol_omega_error: next.error.open_loop_omega,
          os_theta_error: next.error.one_step_theta,
          os_omega_error: next.error.one_step_omega,
          torque: next.torque,
        };
        onSetHistory([...history.slice(-399), pt]);
      }
    } catch (err) {
      setActionMsg((err as Error).message);
    }
  };

  const applyTorque = async (val: number, dur?: number | null) => {
    setTorque(val);
    const sid = sessionId;
    if (!sid) return;
    const sent = dur == null && onSendWs({ type: "torque", torque: val, duration_sec: null });
    if (!sent) {
      try {
        const next = await api.setTorque(sid, val, dur ?? null);
        onSetSnapshot(next);
      } catch (err) {
        setActionMsg((err as Error).message);
      }
    }
  };

  const handleForecast = async () => {
    try {
      setActionMsg(null);
      const sid = sessionId || (await onEnsureSession({ initial_theta: initTheta, initial_omega: initOmega, dt, speed, prediction_horizon_steps: horizon }));
      const fc = await api.predictSim(sid, {
        mode: "both",
        horizon_steps: horizon,
        future_torque: torque,
        action_type: "constant",
      });
      setForecast(fc);
      const snap = await api.getSim(sid);
      onSetSnapshot(snap);
    } catch (err) {
      setActionMsg((err as Error).message);
    }
  };

  const handleClear = async () => {
    if (!sessionId) return;
    try {
      const snap = await api.clearSimHistory(sessionId);
      onSetHistory(snap.history || []);
    } catch (err) {
      setActionMsg((err as Error).message);
    }
  };

  const isRunning = snapshot?.status === "running";
  const isCollecting = health?.cl_collection_state === "collecting";

  const toggleCollection = async () => {
    try {
      await api.clCollectionControl(isCollecting ? "stop" : "start");
      onRefreshHealth();
    } catch (err) {
      setActionMsg((err as Error).message);
    }
  };

  const sendSessionToCL = async () => {
    if (!sessionId) return;
    try {
      setActionMsg(null);
      const res = await api.clIngestSimulation(sessionId);
      setActionMsg(
        res.stored
          ? `Saved ${res.sample_count} real transitions to Continuous Learning buffer.`
          : res.reason || "Session already in buffer."
      );
      onRefreshHealth();
    } catch (err) {
      setActionMsg((err as Error).message);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Interactive 3D Physics Laboratory</h1>
          <p className="page-subtitle">
            Real-time ground-truth pendulum (Cyan) alongside open-loop PyTorch hybrid prediction (Magenta).
          </p>
        </div>
        <div className="btn-row">
          <span className="badge magenta">MODEL: {snapshot?.model_id || health?.loaded_model_id || "—"}</span>
          <button type="button" className={`btn sm ${isCollecting ? "primary" : ""}`} onClick={toggleCollection}>
            <Database size={12} />
            {isCollecting ? `REC (${health?.cl_total_transitions ?? 0})` : "Collect Data"}
          </button>
          <button type="button" className="btn sm" onClick={sendSessionToCL} disabled={!sessionId || history.length < 2}>
            Send to Replay
          </button>
          <span className={`badge ${wsConnected ? "cyan" : "amber"}`}>
            {wsConnected ? "WS LIVE" : "WS CONNECTING"}
          </span>
          <span className="badge mono">t = {(snapshot?.time ?? 0).toFixed(2)} s · step {snapshot?.step ?? 0}</span>
        </div>
      </div>

      {wsError && <div className="alert amber">{wsError}</div>}
      {actionMsg && <div className="alert red">{actionMsg}</div>}

      <div className="sim-layout">
        <Pendulum3D
          gtTheta={snapshot?.actual.theta ?? initTheta}
          aiTheta={snapshot?.ai_open_loop.theta ?? initTheta}
          aiOmegaStd={snapshot?.ai_open_loop.omega_std ?? 0}
          torque={snapshot?.torque ?? torque}
          showActual={showActual}
          showPrediction={showPrediction}
          history={history}
          onToggleActual={() => setShowActual((v) => !v)}
          onTogglePrediction={() => setShowPrediction((v) => !v)}
          openLoopErrorTheta={snapshot?.error.open_loop_theta ?? 0}
          openLoopErrorOmega={snapshot?.error.open_loop_omega ?? 0}
        />

        {/* Control Panel */}
        <div className="panel" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
          <div>
            <div className="panel-title">Simulation Controls</div>
            <div className="btn-row" style={{ marginBottom: 12 }}>
              <button
                type="button"
                className="btn primary"
                style={{ flex: 1 }}
                onClick={() => runControl(isRunning ? "pause" : snapshot?.status === "paused" ? "resume" : "start")}
              >
                {isRunning ? <Pause size={13} /> : <Play size={13} />}
                {isRunning ? "Pause" : snapshot?.status === "paused" ? "Resume" : "Start"}
              </button>
              <button type="button" className="btn" onClick={() => runControl("step")} title="Single RK4 step">
                <StepForward size={13} /> Step
              </button>
              <button type="button" className="btn" onClick={() => runControl("reset")} title="Reset state">
                <RotateCcw size={13} /> Reset
              </button>
            </div>

            <div className="field">
              <label>
                <span>Live Torque u (N·m)</span>
                <span className="mono" style={{ color: "var(--warn-amber)" }}>{torque.toFixed(2)} N·m</span>
              </label>
              <input
                type="range"
                className="torque-slider"
                min={-6}
                max={6}
                step={0.1}
                value={torque}
                onChange={(e) => applyTorque(parseFloat(e.target.value))}
              />
              <div className="btn-row" style={{ marginTop: 4 }}>
                <button type="button" className="btn sm" onClick={() => applyTorque(-4, torqueDuration ? parseFloat(torqueDuration) : null)}>
                  Pulse −4
                </button>
                <button type="button" className="btn sm" onClick={() => applyTorque(0, null)}>
                  Zero u
                </button>
                <button type="button" className="btn sm" onClick={() => applyTorque(4, torqueDuration ? parseFloat(torqueDuration) : null)}>
                  Pulse +4
                </button>
              </div>
            </div>

            <div className="field">
              <label>
                <span>Torque Duration (s, optional)</span>
                <span className="mono" style={{ color: "var(--text-muted)" }}>
                  {snapshot?.torque_remaining_sec != null ? `${snapshot.torque_remaining_sec.toFixed(2)}s left` : "continuous"}
                </span>
              </label>
              <input
                type="number"
                min={0}
                max={30}
                step={0.2}
                placeholder="blank = continuous"
                value={torqueDuration}
                onChange={(e) => setTorqueDuration(e.target.value)}
              />
            </div>

            <hr className="divider" />

            <div className="grid-2" style={{ gap: 8 }}>
              <div className="field">
                <label>Initial θ₀ (rad)</label>
                <input type="number" step={0.1} min={-18} max={18} value={initTheta} onChange={(e) => setInitTheta(parseFloat(e.target.value) || 0)} />
              </div>
              <div className="field">
                <label>Initial ω₀ (rad/s)</label>
                <input type="number" step={0.1} min={-10} max={10} value={initOmega} onChange={(e) => setInitOmega(parseFloat(e.target.value) || 0)} />
              </div>
            </div>

            <div className="grid-2" style={{ gap: 8 }}>
              <div className="field">
                <label>Time step dt (s)</label>
                <input type="number" step={0.005} min={0.005} max={0.05} value={dt} onChange={(e) => setDt(parseFloat(e.target.value) || 0.02)} />
              </div>
              <div className="field">
                <label>Horizon (steps)</label>
                <input type="number" step={10} min={5} max={400} value={horizon} onChange={(e) => setHorizon(parseInt(e.target.value, 10) || 100)} />
              </div>
            </div>

            <div className="field">
              <label>
                <span>Simulation Speed</span>
                <span className="mono">{speed.toFixed(1)}×</span>
              </label>
              <input type="range" min={0.2} max={3.0} step={0.1} value={speed} onChange={(e) => setSpeed(parseFloat(e.target.value))} />
            </div>
          </div>

          <div>
            <button type="button" className="btn magenta" style={{ width: "100%" }} onClick={handleForecast}>
              <Sparkles size={13} /> Forecast From Current State
            </button>
            {forecast && (
              <div style={{ marginTop: 9, fontSize: 11, fontFamily: "var(--font-mono)", color: "var(--text-secondary)" }}>
                <div className="row-kv">
                  <span>Open-Loop ω RMSE ({forecast.horizon_steps} steps)</span>
                  <span style={{ color: "var(--ai-magenta)" }}>{forecast.open_loop?.omega_rmse.toFixed(5)}</span>
                </div>
                <div className="row-kv">
                  <span>1-Step Teacher-Forced ω RMSE</span>
                  <span style={{ color: "var(--gt-cyan)" }}>{forecast.one_step?.omega_rmse.toFixed(5)}</span>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Live Telemetry Summary Strip */}
      <div className="grid-4" style={{ marginBottom: 14 }}>
        <div className="panel panel-tight">
          <div className="kpi-label">Actual State (GT)</div>
          <div className="kpi-value" style={{ fontSize: 15.5, color: "var(--gt-cyan)" }}>
            θ={((snapshot?.actual.theta ?? initTheta)).toFixed(3)} · ω={((snapshot?.actual.omega ?? initOmega)).toFixed(3)}
          </div>
        </div>
        <div className="panel panel-tight">
          <div className="kpi-label">AI Open-Loop (No Future GT)</div>
          <div className="kpi-value" style={{ fontSize: 15.5, color: "var(--ai-magenta)" }}>
            θ={((snapshot?.ai_open_loop.theta ?? initTheta)).toFixed(3)} · ω={((snapshot?.ai_open_loop.omega ?? initOmega)).toFixed(3)}
          </div>
        </div>
        <div className="panel panel-tight">
          <div className="kpi-label">Teacher-Forced 1-Step Err</div>
          <div className="kpi-value" style={{ fontSize: 15.5 }}>
            Δω={(snapshot?.error.one_step_omega ?? 0).toFixed(5)}
          </div>
        </div>
        <div className="panel panel-tight">
          <div className="kpi-label">Ensemble Uncertainty</div>
          <div className="kpi-value" style={{ fontSize: 15.5, color: "var(--warn-amber)" }}>
            σ_ω={(snapshot?.ai_open_loop.omega_std ?? 0).toFixed(5)}
          </div>
        </div>
      </div>

      <LiveCharts
        history={history}
        paused={chartPaused}
        onTogglePause={onToggleChartPause}
        onClear={handleClear}
      />
    </div>
  );
}
