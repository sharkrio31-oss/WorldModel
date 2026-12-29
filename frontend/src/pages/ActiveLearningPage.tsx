import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { Pause, Play, Sparkles, Square } from "lucide-react";
import { api } from "../api";
import type { ALJob } from "../types";

const TOOLTIP_STYLE = {
  backgroundColor: "#0c111b",
  border: "1px solid #2b3b5b",
  borderRadius: "6px",
  fontSize: "11px",
  fontFamily: "var(--font-mono)",
};

export function ActiveLearningPage() {
  const [strategy, setStrategy] = useState<"active" | "random">("active");
  const [numRounds, setNumRounds] = useState(4);
  const [numCandidates, setNumCandidates] = useState(20);
  const [maxEpochs, setMaxEpochs] = useState(50);
  const [seed, setSeed] = useState(42);
  const [jobs, setJobs] = useState<ALJob[]>([]);
  const [activeJob, setActiveJob] = useState<ALJob | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadJobs = async () => {
    try {
      const res = await api.listAL();
      setJobs(res.jobs);
      if (activeJob) {
        const updated = await api.getAL(activeJob.job_id);
        setActiveJob(updated);
      } else if (res.jobs.length > 0) {
        const detailed = await api.getAL(res.jobs[0].job_id);
        setActiveJob(detailed);
      }
    } catch {
      /* ignore transient poll */
    }
  };

  useEffect(() => {
    loadJobs();
    const id = window.setInterval(loadJobs, 2000);
    return () => window.clearInterval(id);
  }, [activeJob?.job_id]);

  const startJob = async () => {
    setError(null);
    try {
      const job = await api.startAL({
        strategy,
        num_initial_trajectories: 4,
        num_rounds: numRounds,
        num_candidates: numCandidates,
        episode_duration_sec: 3.0,
        max_torque: 5.0,
        max_epochs: maxEpochs,
        patience: 10,
        seed,
      });
      setActiveJob(job);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const control = async (action: "pause" | "resume" | "stop") => {
    if (!activeJob) return;
    try {
      const updated = await api.controlAL(activeJob.job_id, action);
      setActiveJob(updated);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const isRunning = activeJob?.status === "running";
  const isPaused = activeJob?.status === "paused";
  const sel = activeJob?.latest_selection;
  const candPool = sel?.candidates.filter((c) => !c.is_selected) || [];
  const candSelected = sel?.candidates.filter((c) => c.is_selected) || [];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Active Learning Workbench</h1>
          <p className="page-subtitle">
            Runs the real Milestone 2 RandomExperimentSelector and UncertaintyGuidedSelector with a 5-member periodic PyTorch ensemble (test data strictly isolated).
          </p>
        </div>
        <div className="btn-row">
          {!isRunning && !isPaused ? (
            <button type="button" className="btn magenta" onClick={startJob}>
              <Sparkles size={14} /> Start Experiment Session
            </button>
          ) : (
            <>
              <button type="button" className="btn primary" onClick={() => control(isPaused ? "resume" : "pause")}>
                {isPaused ? <Play size={13} /> : <Pause size={13} />}
                {isPaused ? "Resume" : "Pause"}
              </button>
              <button type="button" className="btn danger" onClick={() => control("stop")}>
                <Square size={13} /> Stop Safely
              </button>
            </>
          )}
        </div>
      </div>

      {error && <div className="alert red">{error}</div>}

      <div className="grid-2" style={{ marginBottom: 14 }}>
        <div className="panel">
          <div className="panel-title">Session Configuration</div>
          <div className="grid-2" style={{ gap: 8 }}>
            <div className="field">
              <label>Exploration Strategy</label>
              <select value={strategy} onChange={(e) => setStrategy(e.target.value as "active" | "random")} disabled={isRunning || isPaused}>
                <option value="active">Uncertainty-Guided (Active)</option>
                <option value="random">Random Exploration</option>
              </select>
            </div>
            <div className="field">
              <label>Interaction Budget (Rounds)</label>
              <input type="number" min={1} max={12} value={numRounds} onChange={(e) => setNumRounds(parseInt(e.target.value, 10) || 4)} disabled={isRunning || isPaused} />
            </div>
            <div className="field">
              <label>Candidate Pool Count</label>
              <input type="number" min={4} max={64} value={numCandidates} onChange={(e) => setNumCandidates(parseInt(e.target.value, 10) || 20)} disabled={isRunning || isPaused} />
            </div>
            <div className="field">
              <label>Max Epochs / Round</label>
              <input type="number" min={10} max={200} value={maxEpochs} onChange={(e) => setMaxEpochs(parseInt(e.target.value, 10) || 50)} disabled={isRunning || isPaused} />
            </div>
          </div>
          <div className="field">
            <label>Random Seed</label>
            <input type="number" value={seed} onChange={(e) => setSeed(parseInt(e.target.value, 10) || 42)} disabled={isRunning || isPaused} />
          </div>
          <div className="alert cyan" style={{ marginBottom: 0 }}>
            Selection uses <span className="mono">score = ensemble_disagreement − (RMS + peak + jerk penalties)</span> within hard torque bounds <span className="mono">[−5, +5] N·m</span>.
          </div>
        </div>

        <div className="panel">
          <div className="panel-title">
            <span>Live Session Status</span>
            <span className={`badge ${isRunning ? "magenta" : activeJob?.status === "completed" ? "green" : activeJob?.status === "error" ? "red" : "amber"}`}>
              {(activeJob?.status || "idle").toUpperCase()}
            </span>
          </div>
          {activeJob ? (
            <div>
              <div className="row-kv"><span>Job ID</span><span className="mono">{activeJob.job_id}</span></div>
              <div className="row-kv"><span>Strategy</span><span className="mono">{activeJob.strategy}</span></div>
              <div className="row-kv"><span>Progress</span><span className="mono">Round {activeJob.current_round} / {activeJob.total_rounds}</span></div>
              <div className="row-kv"><span>Status</span><span style={{ fontSize: 11.5 }}>{activeJob.message}</span></div>
              {activeJob.rounds.length > 0 && (
                <div className="row-kv">
                  <span>Latest Eval ω RMSE</span>
                  <span className="mono" style={{ color: "var(--gt-cyan)", fontWeight: 600 }}>
                    {activeJob.rounds[activeJob.rounds.length - 1].rollout_omega_rmse.toFixed(5)} rad/s
                  </span>
                </div>
              )}
              {jobs.length > 1 && (
                <div className="field" style={{ marginTop: 10, marginBottom: 0 }}>
                  <label>Inspect Previous Session</label>
                  <select
                    value={activeJob.job_id}
                    onChange={async (e) => {
                      const d = await api.getAL(e.target.value);
                      setActiveJob(d);
                    }}
                  >
                    {jobs.map((j) => (
                      <option key={j.job_id} value={j.job_id}>
                        {j.job_id} · {j.strategy} · {j.status} ({j.rounds.length} pts)
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>
          ) : (
            <div style={{ color: "var(--text-muted)", padding: "22px 0", textAlign: "center" }}>
              No active learning session started yet. Configure parameters and click Start Experiment Session.
            </div>
          )}
        </div>
      </div>

      {activeJob && activeJob.rounds.length > 0 && (
        <div className="grid-2" style={{ marginBottom: 14 }}>
          <div className="panel panel-tight">
            <div className="panel-title">Learning Curve — Isolated Eval ω RMSE</div>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={activeJob.rounds}>
                <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                <XAxis dataKey="num_train_steps" stroke="#64748b" fontSize={10} />
                <YAxis stroke="#64748b" fontSize={10} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend wrapperStyle={{ fontSize: 10.5 }} />
                <Line type="monotone" dataKey="rollout_omega_rmse" name="Rollout ω RMSE" stroke="#e879f9" strokeWidth={2} isAnimationActive={false} />
                <Line type="monotone" dataKey="rollout_theta_rmse" name="Rollout θ RMSE" stroke="#22d3ee" strokeWidth={1.8} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="panel panel-tight">
            <div className="panel-title">Mean Ensemble Disagreement (ω σ)</div>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={activeJob.rounds}>
                <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                <XAxis dataKey="num_train_steps" stroke="#64748b" fontSize={10} />
                <YAxis stroke="#64748b" fontSize={10} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Line type="monotone" dataKey="mean_ensemble_omega_std" name="Mean ω σ" stroke="#f59e0b" strokeWidth={2} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {sel && (
        <div className="grid-2">
          <div className="panel panel-tight">
            <div className="panel-title">
              <span>Candidate Pool Diagnostics (Round {sel.round_idx})</span>
              <span className="badge amber">Selected: {sel.action_type}</span>
            </div>
            <ResponsiveContainer width="100%" height={220}>
              <ScatterChart>
                <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                <XAxis type="number" dataKey="action_penalty" name="Penalty" stroke="#64748b" fontSize={10} />
                <YAxis type="number" dataKey="predicted_uncertainty" name="Uncertainty" stroke="#64748b" fontSize={10} />
                <ZAxis range={[45, 110]} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend wrapperStyle={{ fontSize: 10 }} />
                <Scatter name="Candidates" data={candPool} fill="#38bdf8" />
                <Scatter name="Selected" data={candSelected} fill="#e879f9" />
              </ScatterChart>
            </ResponsiveContainer>
            <div style={{ fontSize: 11, fontFamily: "var(--font-mono)", color: "var(--text-secondary)", marginTop: 6 }}>
              Score={sel.score.toFixed(4)} · Uncertainty={sel.predicted_uncertainty.toFixed(4)} · Penalty={sel.action_penalty.toFixed(4)} · Torque RMS={sel.torque_rms.toFixed(2)} N·m
            </div>
          </div>

          <div className="panel panel-tight">
            <div className="panel-title">Selected Torque Sequence & Observed ω</div>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={sel.torque_sequence.map((p, i) => ({ time: p.time, torque: p.torque, omega: sel.actual_omega_sequence[i]?.omega ?? 0 }))}>
                <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                <XAxis dataKey="time" stroke="#64748b" fontSize={10} unit="s" />
                <YAxis stroke="#64748b" fontSize={10} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend wrapperStyle={{ fontSize: 10 }} />
                <Line type="stepAfter" dataKey="torque" name="Selected u (N·m)" stroke="#f59e0b" dot={false} strokeWidth={1.9} isAnimationActive={false} />
                <Line type="monotone" dataKey="omega" name="Executed ω (rad/s)" stroke="#22d3ee" dot={false} strokeWidth={1.8} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}
