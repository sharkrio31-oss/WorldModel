import { useCallback, useEffect, useState } from "react";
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
import {
  CheckCircle2,
  Database,
  Download,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  Square,
  Trash2,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import type {
  CLEvalResult,
  CLModelVersion,
  CLSessionEntry,
  CLStatusResponse,
  CLTrainingJob,
} from "../types";

interface ContinuousLearningPageProps {
  onModelPromoted: () => void;
  activeSimSessionId: string | null;
}

const TOOLTIP_STYLE = {
  backgroundColor: "#0c111b",
  border: "1px solid #2b3b5b",
  borderRadius: "6px",
  fontSize: "11px",
  fontFamily: "var(--font-mono)",
};

function isEvalResult(ev: unknown): ev is CLEvalResult {
  return Boolean(ev && typeof ev === "object" && "approved" in ev && "candidate" in ev && "verdict" in ev);
}

export function ContinuousLearningPage({
  onModelPromoted,
  activeSimSessionId,
}: ContinuousLearningPageProps) {
  const [status, setStatus] = useState<CLStatusResponse | null>(null);
  const [sessions, setSessions] = useState<CLSessionEntry[]>([]);
  const [versions, setVersions] = useState<CLModelVersion[]>([]);
  const [jobs, setJobs] = useState<CLTrainingJob[]>([]);
  const [selectedSessionIds, setSelectedSessionIds] = useState<string[]>([]);
  const [selectedVersionId, setSelectedVersionId] = useState<string>("");

  // Training workbench controls
  const [trainingMode, setTrainingMode] = useState<"fine_tune" | "from_scratch">("fine_tune");
  const [maxEpochs, setMaxEpochs] = useState(30);
  const [batchSize, setBatchSize] = useState(128);
  const [lr, setLr] = useState(0.0004);
  const [replayAnchors, setReplayAnchors] = useState(10);
  const [minImprove, setMinImprove] = useState(1.0);
  const [seed, setSeed] = useState(42);
  const [allowOverrideGate, setAllowOverrideGate] = useState(false);

  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [st, exp, ver, jb] = await Promise.all([
        api.clStatus(),
        api.clExperiences(),
        api.clVersions(),
        api.clJobs(),
      ]);
      setStatus(st);
      setSessions(exp.sessions);
      setVersions(ver.versions);
      setJobs(jb.jobs);
      if (!selectedVersionId && st.latest_candidate) {
        setSelectedVersionId(st.latest_candidate.version_id);
      }
    } catch (e) {
      setErr((e as Error).message);
    }
  }, [selectedVersionId]);

  useEffect(() => {
    refresh();
    const id = window.setInterval(refresh, 2500);
    return () => window.clearInterval(id);
  }, [refresh]);

  const colAction = async (action: "start" | "pause" | "resume" | "stop") => {
    setErr(null);
    try {
      await api.clCollectionControl(action);
      await refresh();
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const ingestCurrentSim = async () => {
    if (!activeSimSessionId) return;
    setErr(null);
    setMsg(null);
    try {
      const res = await api.clIngestSimulation(activeSimSessionId);
      setMsg(res.stored ? `Ingested ${res.sample_count} real transitions from ${activeSimSessionId}.` : res.reason || "Skipped duplicate.");
      await refresh();
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const deleteSelected = async () => {
    if (!selectedSessionIds.length) return;
    setErr(null);
    try {
      const res = await api.clDeleteExperiences(selectedSessionIds);
      setMsg(`Deleted ${res.deleted_sessions} experience session(s).`);
      setSelectedSessionIds([]);
      await refresh();
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const startTraining = async () => {
    setErr(null);
    setMsg(null);
    try {
      const job = await api.clStartTraining({
        training_mode: trainingMode,
        session_ids: selectedSessionIds.length ? selectedSessionIds : null,
        max_epochs: maxEpochs,
        patience: 8,
        batch_size: batchSize,
        learning_rate: lr,
        replay_anchor_count: replayAnchors,
        min_improvement_pct: minImprove,
        seed,
      });
      setSelectedVersionId(job.version_id);
      setMsg(`Started candidate training job ${job.job_id} (${job.version_id}).`);
      await refresh();
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const cancelJob = async (jobId: string) => {
    try {
      await api.clCancelJob(jobId);
      await refresh();
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const handlePromote = async (vid: string) => {
    setErr(null);
    setMsg(null);
    try {
      await api.clPromote(vid, !allowOverrideGate, `Approved via Continuous Learning Center`);
      setMsg(`Promoted ${vid} as the active approved model checkpoint.`);
      onModelPromoted();
      await refresh();
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const handleReject = async (vid: string) => {
    setErr(null);
    try {
      await api.clReject(vid, "Rejected via Continuous Learning Center.");
      setMsg(`Rejected candidate ${vid}. Approved model remains unchanged.`);
      await refresh();
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const handleRollback = async (vid: string) => {
    setErr(null);
    setMsg(null);
    try {
      await api.clRollback(vid);
      setMsg(`Rolled back approved model to ${vid}.`);
      onModelPromoted();
      await refresh();
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const activeJob = jobs.find((j) => j.status === "queued" || j.status === "training" || j.status === "evaluating") || jobs[0] || null;
  const colState = status?.collection.state || "idle";
  const approved = status?.approved_version;
  const inspectedVersion = versions.find((v) => v.version_id === selectedVersionId) || status?.latest_candidate || null;
  const evalData = inspectedVersion && isEvalResult(inspectedVersion.eval) ? inspectedVersion.eval : null;

  // Timeline data strictly from actual evaluated versions.
  const timelineData = versions
    .filter((v) => isEvalResult(v.eval))
    .map((v) => {
      const ev = v.eval as CLEvalResult;
      return {
        version: v.version_id,
        open_loop_omega_rmse: ev.candidate.open_loop.omega_rmse,
        approved_ref: ev.approved.open_loop.omega_rmse,
        one_step_omega_rmse: ev.candidate.one_step.omega_rmse,
      };
    });

  // Side-by-side horizon curve & rollout trace.
  const horizonChartData = evalData
    ? evalData.approved.horizon_curve.map((p, i) => ({
        horizon_sec: p.horizon_sec,
        approved: p.omega_rmse,
        candidate: evalData.candidate.horizon_curve[i]?.omega_rmse ?? 0,
      }))
    : [];

  const traceChartData = evalData
    ? evalData.approved.sample_trace.map((p, i) => ({
        time: p.time,
        gt: p.gt_omega,
        approved: p.pred_omega,
        candidate: evalData.candidate.sample_trace[i]?.pred_omega ?? 0,
      }))
    : [];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Continuous Learning Center</h1>
          <p className="page-subtitle">
            Persistent experience collection, replay-anchored candidate training, shadow evaluation, safe promotion gates, and rollback.
          </p>
        </div>
        <div className="btn-row">
          <span className={`badge ${colState === "collecting" ? "green" : colState === "paused" ? "amber" : ""}`}>
            COLLECTOR: {colState.toUpperCase()}
          </span>
          <span className="badge cyan">APPROVED: {approved?.version_id || "—"}</span>
        </div>
      </div>

      {msg && <div className="alert cyan">{msg}</div>}
      {err && <div className="alert red">{err}</div>}

      {/* A. Learning Status Strip */}
      <div className="grid-4" style={{ marginBottom: 14 }}>
        <div className="panel panel-tight">
          <div className="kpi-label">Collected Transitions</div>
          <div className="kpi-value" style={{ color: "var(--gt-cyan)" }}>
            {status?.collection.total_transitions.toLocaleString() ?? 0}
          </div>
          <div className="kpi-sub">
            {status?.collection.total_sessions ?? 0} sessions · cap {status?.collection.max_transitions.toLocaleString() ?? "—"}
          </div>
        </div>
        <div className="panel panel-tight">
          <div className="kpi-label">Approved Model Version</div>
          <div className="kpi-value" style={{ fontSize: 13.5, color: "var(--ok-green)" }}>
            {approved?.version_id || "—"}
          </div>
          <div className="kpi-sub">{approved?.feature_mode || "—"} · immutable origins preserved</div>
        </div>
        <div className="panel panel-tight">
          <div className="kpi-label">Latest Candidate</div>
          <div className="kpi-value" style={{ fontSize: 13.5, color: "var(--ai-magenta)" }}>
            {status?.latest_candidate?.version_id || "None yet"}
          </div>
          <div className="kpi-sub">
            {status?.latest_candidate ? status.latest_candidate.status.toUpperCase() : "Train a candidate below"}
          </div>
        </div>
        <div className="panel panel-tight">
          <div className="kpi-label">Training Task Status</div>
          <div className="kpi-value" style={{ fontSize: 14.5 }}>
            {(activeJob?.status || "idle").toUpperCase()}
          </div>
          <div className="kpi-sub">{activeJob ? `${activeJob.progress_pct.toFixed(0)}% complete` : "Explicit user trigger required"}</div>
        </div>
      </div>

      {/* B. Experience Collector & C. Training Workbench */}
      <div className="grid-2" style={{ marginBottom: 14 }}>
        <div className="panel">
          <div className="panel-title">
            <span><Database size={13} style={{ verticalAlign: "middle", marginRight: 6 }} />Experience Collector</span>
            <a
              href="/api/continuous-learning/experiences/export/csv"
              className="btn sm"
              style={{ textDecoration: "none" }}
            >
              <Download size={12} /> Export CSV
            </a>
          </div>
          <div className="btn-row" style={{ marginBottom: 10 }}>
            {colState === "idle" && (
              <button type="button" className="btn primary sm" onClick={() => colAction("start")}>
                <Play size={12} /> Enable Collection
              </button>
            )}
            {colState === "collecting" && (
              <button type="button" className="btn sm" onClick={() => colAction("pause")}>
                <Pause size={12} /> Pause
              </button>
            )}
            {colState === "paused" && (
              <button type="button" className="btn primary sm" onClick={() => colAction("resume")}>
                <Play size={12} /> Resume
              </button>
            )}
            {colState !== "idle" && (
              <button type="button" className="btn danger sm" onClick={() => colAction("stop")}>
                <Square size={12} /> Stop
              </button>
            )}
            <button
              type="button"
              className="btn magenta sm"
              disabled={!activeSimSessionId}
              onClick={ingestCurrentSim}
            >
              Send Current Sim Session
            </button>
            {selectedSessionIds.length > 0 && (
              <button type="button" className="btn danger sm" onClick={deleteSelected}>
                <Trash2 size={12} /> Delete ({selectedSessionIds.length})
              </button>
            )}
          </div>

          <div style={{ maxHeight: 240, overflowY: "auto" }}>
            {sessions.length === 0 ? (
              <div style={{ padding: "22px 8px", textAlign: "center", color: "var(--text-muted)", fontSize: 12 }}>
                No experiences persisted yet. Enable collection while running the 3D simulation, or click Send Current Sim Session.
              </div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th />
                    <th>Session ID</th>
                    <th>Source</th>
                    <th>Steps</th>
                    <th>Model</th>
                  </tr>
                </thead>
                <tbody>
                  {sessions.map((s) => (
                    <tr key={s.session_id}>
                      <td>
                        <input
                          type="checkbox"
                          checked={selectedSessionIds.includes(s.session_id)}
                          onChange={() =>
                            setSelectedSessionIds((p) =>
                              p.includes(s.session_id) ? p.filter((x) => x !== s.session_id) : [...p, s.session_id]
                            )
                          }
                        />
                      </td>
                      <td className="mono" style={{ fontSize: 11 }}>{s.session_id}</td>
                      <td><span className="badge">{s.source}</span></td>
                      <td className="mono">{s.sample_count}</td>
                      <td className="mono" style={{ fontSize: 10.5 }}>{s.model_version}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>

        <div className="panel">
          <div className="panel-title">Candidate Training Workbench</div>
          <div className="grid-2" style={{ gap: 8 }}>
            <div className="field">
              <label>Training Mode</label>
              <select value={trainingMode} onChange={(e) => setTrainingMode(e.target.value as "fine_tune" | "from_scratch")}>
                <option value="fine_tune">Fine-Tune Approved Ensemble</option>
                <option value="from_scratch">Retrain From Scratch</option>
              </select>
            </div>
            <div className="field">
              <label>Replay Anchor Trajectories</label>
              <input type="number" min={0} max={40} value={replayAnchors} onChange={(e) => setReplayAnchors(parseInt(e.target.value, 10) || 0)} />
            </div>
            <div className="field">
              <label>Max Epochs</label>
              <input type="number" min={5} max={200} value={maxEpochs} onChange={(e) => setMaxEpochs(parseInt(e.target.value, 10) || 30)} />
            </div>
            <div className="field">
              <label>Batch Size</label>
              <input type="number" min={16} max={1024} step={16} value={batchSize} onChange={(e) => setBatchSize(parseInt(e.target.value, 10) || 128)} />
            </div>
            <div className="field">
              <label>Learning Rate</label>
              <input type="number" step={0.0001} value={lr} onChange={(e) => setLr(parseFloat(e.target.value) || 0.0004)} />
            </div>
            <div className="field">
              <label>Min Promotion Gain (%)</label>
              <input type="number" step={0.5} min={0} max={50} value={minImprove} onChange={(e) => setMinImprove(parseFloat(e.target.value) || 1.0)} />
            </div>
          </div>
          <div className="field">
            <label>Random Seed</label>
            <input type="number" value={seed} onChange={(e) => setSeed(parseInt(e.target.value, 10) || 42)} />
          </div>
          <div className="btn-row">
            <button
              type="button"
              className="btn magenta"
              style={{ flex: 1 }}
              onClick={startTraining}
              disabled={activeJob?.status === "queued" || activeJob?.status === "training" || activeJob?.status === "evaluating"}
            >
              <Play size={13} /> Train Shadow Candidate
            </button>
            {activeJob && (activeJob.status === "queued" || activeJob.status === "training") && (
              <button type="button" className="btn danger" onClick={() => cancelJob(activeJob.job_id)}>
                <Square size={13} /> Cancel
              </button>
            )}
          </div>
          {activeJob && (
            <div style={{ marginTop: 10, fontSize: 11.5, fontFamily: "var(--font-mono)", color: "var(--text-secondary)" }}>
              {activeJob.message}
            </div>
          )}
        </div>
      </div>

      {/* Live Loss Curve */}
      {activeJob && activeJob.live_losses.length > 0 && (
        <div className="panel panel-tight" style={{ marginBottom: 14 }}>
          <div className="panel-title">Live Training & Validation Loss ({activeJob.version_id})</div>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={activeJob.live_losses}>
              <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
              <XAxis dataKey="step" stroke="#64748b" fontSize={10} />
              <YAxis stroke="#64748b" fontSize={10} scale="log" domain={["auto", "auto"]} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend wrapperStyle={{ fontSize: 10.5 }} />
              <Line type="monotone" dataKey="train_loss" name="Train MSE" stroke="#38bdf8" dot={false} strokeWidth={1.7} isAnimationActive={false} />
              <Line type="monotone" dataKey="val_loss" name="Validation MSE" stroke="#e879f9" dot={false} strokeWidth={1.7} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* D. Shadow Candidate Comparison & E. Promotion Gate */}
      <div className="panel" style={{ marginBottom: 14 }}>
        <div className="panel-title">
          <span>Shadow Evaluation & Safe Promotion Gate</span>
          <select
            value={selectedVersionId}
            onChange={(e) => setSelectedVersionId(e.target.value)}
            style={{ background: "var(--bg-input)", border: "1px solid var(--border)", color: "var(--text-primary)", padding: "4px 8px", borderRadius: 4, fontFamily: "var(--font-mono)", fontSize: 11 }}
          >
            <option value="">Select version...</option>
            {versions.map((v) => (
              <option key={v.version_id} value={v.version_id}>
                {v.version_id} ({v.status})
              </option>
            ))}
          </select>
        </div>

        {evalData && inspectedVersion ? (
          <>
            <div className={`alert ${evalData.verdict.eligible_for_promotion ? "cyan" : "amber"}`}>
              {evalData.verdict.eligible_for_promotion ? (
                <span>
                  <CheckCircle2 size={13} style={{ verticalAlign: "middle", marginRight: 6 }} />
                  <strong>Eligible for promotion:</strong> open-loop <span className="keep-case">ω RMSE</span> improved by{" "}
                  <strong>{evalData.verdict.open_loop_omega_improvement_pct.toFixed(2)}%</strong> (threshold +{evalData.verdict.min_improvement_pct.toFixed(1)}%).
                </span>
              ) : (
                <span>
                  <ShieldAlert size={13} style={{ verticalAlign: "middle", marginRight: 6 }} />
                  <strong>Safety gate blocked promotion:</strong> {evalData.verdict.reasons.join(" ")}
                </span>
              )}
              {evalData.verdict.warnings.length > 0 && (
                <div style={{ marginTop: 4, fontSize: 11 }}>{evalData.verdict.warnings.join(" · ")}</div>
              )}
            </div>

            <table className="data-table" style={{ marginBottom: 12 }}>
              <thead>
                <tr>
                  <th>Metric (Identical Held-Out Suite)</th>
                  <th>Approved</th>
                  <th>Candidate ({inspectedVersion.version_id})</th>
                  <th>Improvement</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Open-Loop <span className="keep-case">ω RMSE (rad/s)</span></td>
                  <td className="mono">{evalData.approved.open_loop.omega_rmse.toFixed(5)}</td>
                  <td className="mono">{evalData.candidate.open_loop.omega_rmse.toFixed(5)}</td>
                  <td className="mono" style={{ color: evalData.deltas_pct.open_loop_omega_improvement_pct >= 0 ? "var(--ok-green)" : "var(--err-red)" }}>
                    {evalData.deltas_pct.open_loop_omega_improvement_pct >= 0 ? "+" : ""}{evalData.deltas_pct.open_loop_omega_improvement_pct.toFixed(2)}%
                  </td>
                </tr>
                <tr>
                  <td>Open-Loop <span className="keep-case">θ RMSE (rad)</span></td>
                  <td className="mono">{evalData.approved.open_loop.theta_rmse.toFixed(5)}</td>
                  <td className="mono">{evalData.candidate.open_loop.theta_rmse.toFixed(5)}</td>
                  <td className="mono">{evalData.deltas_pct.open_loop_theta_improvement_pct.toFixed(2)}%</td>
                </tr>
                <tr>
                  <td>One-Step <span className="keep-case">ω RMSE (rad/s)</span></td>
                  <td className="mono">{evalData.approved.one_step.omega_rmse.toFixed(5)}</td>
                  <td className="mono">{evalData.candidate.one_step.omega_rmse.toFixed(5)}</td>
                  <td className="mono">{evalData.deltas_pct.one_step_omega_improvement_pct.toFixed(2)}%</td>
                </tr>
                <tr>
                  <td>Shifted <span className="keep-case">±2π ω RMSE</span></td>
                  <td className="mono">{evalData.approved.shifted_2pi_omega_rmse.toFixed(5)}</td>
                  <td className="mono">{evalData.candidate.shifted_2pi_omega_rmse.toFixed(5)}</td>
                  <td className="mono">{evalData.deltas_pct.shifted_2pi_improvement_pct.toFixed(2)}%</td>
                </tr>
                <tr>
                  <td>Noisy Observation <span className="keep-case">ω RMSE</span></td>
                  <td className="mono">{evalData.approved.noisy_omega_rmse.toFixed(5)}</td>
                  <td className="mono">{evalData.candidate.noisy_omega_rmse.toFixed(5)}</td>
                  <td className="mono">{evalData.deltas_pct.noisy_improvement_pct.toFixed(2)}%</td>
                </tr>
                <tr>
                  <td>Ensemble <span className="keep-case">±2σ Coverage (ω)</span></td>
                  <td className="mono">{evalData.approved.uncertainty.omega_within_2sigma_pct.toFixed(1)}% (σ={evalData.approved.uncertainty.mean_omega_std.toFixed(5)})</td>
                  <td className="mono">{evalData.candidate.uncertainty.omega_within_2sigma_pct.toFixed(1)}% (σ={evalData.candidate.uncertainty.mean_omega_std.toFixed(5)})</td>
                  <td className="mono">—</td>
                </tr>
              </tbody>
            </table>

            {inspectedVersion.status === "awaiting_approval" && (
              <div className="btn-row" style={{ marginBottom: 14 }}>
                <button type="button" className="btn primary" onClick={() => handlePromote(inspectedVersion.version_id)}>
                  <CheckCircle2 size={13} /> Approve & Promote Candidate
                </button>
                <button type="button" className="btn danger" onClick={() => handleReject(inspectedVersion.version_id)}>
                  <XCircle size={13} /> Reject Candidate
                </button>
                <label style={{ fontSize: 11.5, color: "var(--text-secondary)", display: "flex", alignItems: "center", gap: 5 }}>
                  <input type="checkbox" checked={allowOverrideGate} onChange={(e) => setAllowOverrideGate(e.target.checked)} />
                  Allow manual gate override
                </label>
              </div>
            )}

            <div className="grid-2">
              <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
                <div className="panel-title">Rollout Error by Horizon</div>
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={horizonChartData}>
                    <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                    <XAxis dataKey="horizon_sec" stroke="#64748b" fontSize={10} unit="s" />
                    <YAxis stroke="#64748b" fontSize={10} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend wrapperStyle={{ fontSize: 10 }} />
                    <Line type="monotone" dataKey="approved" name="Approved ω RMSE" stroke="#22d3ee" strokeWidth={2} isAnimationActive={false} />
                    <Line type="monotone" dataKey="candidate" name="Candidate ω RMSE" stroke="#e879f9" strokeWidth={2} strokeDasharray="4 3" isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div className="panel panel-tight" style={{ background: "var(--bg-input)" }}>
                <div className="panel-title">Side-by-Side Forecast ({evalData.approved.sample_trajectory_id})</div>
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={traceChartData}>
                    <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                    <XAxis dataKey="time" stroke="#64748b" fontSize={10} unit="s" />
                    <YAxis stroke="#64748b" fontSize={10} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend wrapperStyle={{ fontSize: 10 }} />
                    <Line type="monotone" dataKey="gt" name="Actual GT" stroke="#10b981" dot={false} strokeWidth={2} isAnimationActive={false} />
                    <Line type="monotone" dataKey="approved" name="Approved" stroke="#22d3ee" dot={false} strokeWidth={1.6} isAnimationActive={false} />
                    <Line type="monotone" dataKey="candidate" name="Candidate" stroke="#e879f9" dot={false} strokeWidth={1.6} strokeDasharray="4 3" isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </>
        ) : (
          <div style={{ color: "var(--text-muted)", padding: "18px 0", textAlign: "center", fontSize: 12.5 }}>
            Train a candidate model to inspect side-by-side shadow evaluation against the approved checkpoint.
          </div>
        )}
      </div>

      {/* F. Model Version Lineage & Evolution Timeline */}
      <div className="grid-2">
        <div className="panel">
          <div className="panel-title">Model Version History & Rollback</div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Version</th>
                <th>Parent</th>
                <th>Status</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {versions.map((v) => (
                <tr key={v.version_id} style={{ background: v.is_approved ? "rgba(16,185,129,0.06)" : undefined }}>
                  <td className="mono" style={{ fontSize: 11, fontWeight: v.is_approved ? 700 : 400 }}>{v.version_id}</td>
                  <td className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>{v.parent_version_id || "—"}</td>
                  <td>
                    <span className={`badge ${v.is_approved ? "green" : v.status === "awaiting_approval" ? "amber" : v.status === "rejected" || v.status === "failed" ? "red" : ""}`}>
                      {v.is_approved ? "APPROVED" : v.status}
                    </span>
                  </td>
                  <td>
                    {!v.is_approved && (v.status === "superseded" || v.status === "historical") && (
                      <button type="button" className="btn sm" onClick={() => handleRollback(v.version_id)}>
                        <RotateCcw size={11} /> Restore
                      </button>
                    )}
                    {isEvalResult(v.eval) && (
                      <button type="button" className="btn sm" style={{ marginLeft: 4 }} onClick={() => setSelectedVersionId(v.version_id)}>
                        Inspect
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="panel panel-tight">
          <div className="panel-title"><span>Model Evolution Timeline (Measured <span className="keep-case">ω RMSE</span>)</span></div>
          {timelineData.length === 0 ? (
            <div style={{ color: "var(--text-muted)", padding: "30px 8px", textAlign: "center", fontSize: 12 }}>
              Evaluated candidate versions will appear here automatically — no fabricated history.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={timelineData}>
                <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                <XAxis dataKey="version" stroke="#64748b" fontSize={10} />
                <YAxis stroke="#64748b" fontSize={10} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend wrapperStyle={{ fontSize: 10 }} />
                <Line type="monotone" dataKey="open_loop_omega_rmse" name="Candidate OL ω RMSE" stroke="#e879f9" strokeWidth={2} isAnimationActive={false} />
                <Line type="monotone" dataKey="approved_ref" name="Parent Ref ω RMSE" stroke="#22d3ee" strokeWidth={1.6} strokeDasharray="4 3" isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>
    </div>
  );
}
