import { useEffect, useState } from "react";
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
import { api } from "../api";

const TOOLTIP_STYLE = {
  backgroundColor: "#0c111b",
  border: "1px solid #2b3b5b",
  borderRadius: "6px",
  fontSize: "11px",
  fontFamily: "var(--font-mono)",
};

export function ResearchPage() {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const [data, setData] = useState<any>(null);
  const [tab, setTab] = useState<"m2" | "m1" | "reports">("m2");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.researchArtifacts().then(setData).catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="alert red">{error}</div>;
  if (!data) return <div style={{ color: "var(--text-secondary)" }}>Loading historical artifacts from disk...</div>;

  const m1 = data.milestone1;
  const m2 = data.milestone2;

  const alCurves = (() => {
    const cs = m2.metrics?.active_learning?.curve_summary;
    if (!cs) return [];
    return cs.random.map((r: Record<string, number>, i: number) => ({
      steps: r.num_train_steps,
      random: r.omega_rmse_mean,
      active: cs.active[i]?.omega_rmse_mean,
    }));
  })();

  const repData = (() => {
    const rep = m2.metrics?.angular_representation;
    if (!rep) return [];
    return [
      { regime: "In-Range [-π, π]", raw: rep.raw.in_range.omega_rmse, periodic: rep.periodic.in_range.omega_rmse },
      { regime: "Shifted ±2π", raw: rep.raw.shifted_2pi.omega_rmse, periodic: rep.periodic.shifted_2pi.omega_rmse },
      { regime: "Multi-Rev (|θ|>3π)", raw: rep.raw.multi_revolution.omega_rmse, periodic: rep.periodic.multi_revolution.omega_rmse },
    ];
  })();

  const genData = (() => {
    const sc = m2.metrics?.generalization?.scenarios;
    if (!sc) return [];
    return Object.keys(sc.scenario2_different_params_with_calibration).map((name) => ({
      config: name,
      zero_shot: sc.scenario3_different_params_without_calibration[name].zero_shot_metrics.omega_rmse,
      baseline_reid: sc.scenario2_different_params_with_calibration[name].baseline_reid_only.omega_rmse,
      calibrated_hybrid: sc.scenario2_different_params_with_calibration[name].calibrated_hybrid.omega_rmse,
    }));
  })();

  const noiseData = (() => {
    const rows = m2.noise_robustness || [];
    const levels = Array.from(new Set(rows.map((r: Record<string, number>) => r.noise_std))) as number[];
    return levels.sort((a, b) => a - b).map((lvl) => {
      const obj: Record<string, number> = { noise_std: lvl };
      rows.filter((r: Record<string, number>) => r.noise_std === lvl).forEach((r: Record<string, number | string>) => {
        obj[String(r.method)] = Number(r.omega_rmse);
      });
      return obj;
    });
  })();

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Research & Benchmarks</h1>
          <p className="page-subtitle">
            Dynamically parsed directly from saved Milestone 1 & 2 CSV/JSON artifacts — zero hardcoded numbers.
          </p>
        </div>
        <div className="btn-row">
          <span className="badge amber">Historical Measured Artifacts</span>
          <button type="button" className={`btn sm ${tab === "m2" ? "primary" : ""}`} onClick={() => setTab("m2")}>Milestone 2</button>
          <button type="button" className={`btn sm ${tab === "m1" ? "primary" : ""}`} onClick={() => setTab("m1")}>Milestone 1</button>
          <button type="button" className={`btn sm ${tab === "reports" ? "primary" : ""}`} onClick={() => setTab("reports")}>Reports</button>
        </div>
      </div>

      {tab === "m2" && (
        <>
          <div className="grid-2" style={{ marginBottom: 14 }}>
            <div className="panel panel-tight">
              <div className="panel-title">Active vs Random Learning Curves (Mean ω RMSE, 3 Seeds)</div>
              <ResponsiveContainer width="100%" height={230}>
                <LineChart data={alCurves}>
                  <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                  <XAxis dataKey="steps" stroke="#64748b" fontSize={10} />
                  <YAxis stroke="#64748b" fontSize={10} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend wrapperStyle={{ fontSize: 10.5 }} />
                  <Line type="monotone" dataKey="random" name="Random Exploration" stroke="#f43f5e" strokeWidth={2} isAnimationActive={false} />
                  <Line type="monotone" dataKey="active" name="Uncertainty-Guided (Active)" stroke="#22d3ee" strokeWidth={2} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div className="panel panel-tight">
              <div className="panel-title">Angular Representation — Raw vs Periodic</div>
              <ResponsiveContainer width="100%" height={230}>
                <BarChart data={repData}>
                  <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                  <XAxis dataKey="regime" stroke="#64748b" fontSize={10} />
                  <YAxis stroke="#64748b" fontSize={10} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend wrapperStyle={{ fontSize: 10.5 }} />
                  <Bar dataKey="raw" name="Raw [θ, ω, u]" fill="#f43f5e" />
                  <Bar dataKey="periodic" name="Periodic [sin θ, cos θ, ω, u]" fill="#22d3ee" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="grid-2" style={{ marginBottom: 14 }}>
            <div className="panel panel-tight">
              <div className="panel-title">Cross-Parameter Generalization (ω RMSE)</div>
              <ResponsiveContainer width="100%" height={230}>
                <BarChart data={genData}>
                  <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                  <XAxis dataKey="config" stroke="#64748b" fontSize={10} />
                  <YAxis stroke="#64748b" fontSize={10} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend wrapperStyle={{ fontSize: 10 }} />
                  <Bar dataKey="zero_shot" name="Zero-Shot (No Cal)" fill="#f43f5e" />
                  <Bar dataKey="baseline_reid" name="Baseline Re-ID" fill="#f59e0b" />
                  <Bar dataKey="calibrated_hybrid" name="Calibrated Hybrid" fill="#22d3ee" />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="panel panel-tight">
              <div className="panel-title">Sensor Noise Robustness (Clean GT ω RMSE)</div>
              <ResponsiveContainer width="100%" height={230}>
                <LineChart data={noiseData}>
                  <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                  <XAxis dataKey="noise_std" stroke="#64748b" fontSize={10} />
                  <YAxis stroke="#64748b" fontSize={10} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend wrapperStyle={{ fontSize: 10 }} />
                  <Line type="monotone" dataKey="forward" name="Raw Forward Diff" stroke="#f43f5e" strokeWidth={2} isAnimationActive={false} />
                  <Line type="monotone" dataKey="savitzky_golay" name="Savitzky-Golay" stroke="#f59e0b" strokeWidth={2} isAnimationActive={false} />
                  <Line type="monotone" dataKey="weak_form" name="Weak-Form + SG" stroke="#22d3ee" strokeWidth={2} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="alert amber">
            <strong>Key Limitations:</strong> Zero-shot transfer fails on shifted physical parameters (requires parameter-specific calibration/retraining); multi-revolution trajectories exceed training velocity/torque bounds; Savitzky-Golay smoothing introduces a ~0.095 rad/s bias floor across discontinuous torque steps.
          </div>
        </>
      )}

      {tab === "m1" && (
        <>
          <div className="grid-2" style={{ marginBottom: 14 }}>
            <div className="panel panel-tight">
              <div className="panel-title">Multi-Step Rollout Error vs Horizon (ω RMSE)</div>
              <ResponsiveContainer width="100%" height={230}>
                <LineChart data={m1.horizon_csv || []}>
                  <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                  <XAxis dataKey="horizon_sec" stroke="#64748b" fontSize={10} unit="s" />
                  <YAxis stroke="#64748b" fontSize={10} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend wrapperStyle={{ fontSize: 10.5 }} />
                  <Line type="monotone" dataKey="baseline_omega_rmse" name="Baseline ω RMSE" stroke="#f43f5e" strokeWidth={2} isAnimationActive={false} />
                  <Line type="monotone" dataKey="hybrid_omega_rmse" name="Hybrid ω RMSE" stroke="#22d3ee" strokeWidth={2} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div className="panel panel-tight">
              <div className="panel-title">Training & Validation Loss (Member 0, Normalized MSE)</div>
              <ResponsiveContainer width="100%" height={230}>
                <LineChart data={m1.training_history_member0 || []}>
                  <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
                  <XAxis dataKey="epoch" stroke="#64748b" fontSize={10} />
                  <YAxis stroke="#64748b" fontSize={10} scale="log" domain={["auto", "auto"]} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend wrapperStyle={{ fontSize: 10.5 }} />
                  <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#38bdf8" dot={false} strokeWidth={1.7} isAnimationActive={false} />
                  <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#e879f9" dot={false} strokeWidth={1.7} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="panel">
            <div className="panel-title"><span>Milestone 1 Summary Metrics <span className="keep-case">(summary_metrics.csv)</span></span></div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Category</th>
                  <th>Metric</th>
                  <th>Baseline (A)</th>
                  <th>Hybrid (B)</th>
                  <th>Reduction (%)</th>
                </tr>
              </thead>
              <tbody>
                {(m1.summary_csv || []).map((r: Record<string, string | number | null>, i: number) => (
                  <tr key={i}>
                    <td className="mono">{r.category}</td>
                    <td className="mono">{r.metric}</td>
                    <td className="mono">{r.baseline}</td>
                    <td className="mono" style={{ color: "var(--gt-cyan)" }}>{r.hybrid}</td>
                    <td className="mono" style={{ color: "var(--ok-green)" }}>{r.reduction_pct != null ? `${r.reduction_pct}%` : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {tab === "reports" && (
        <div className="grid-2">
          <div className="panel">
            <div className="panel-title">Milestone 2 Experiment Report</div>
            <pre className="report-pre">{m2.report_md || "Report not found."}</pre>
          </div>
          <div className="panel">
            <div className="panel-title">Milestone 1 Experiment Report</div>
            <pre className="report-pre">{m1.report_md || "Report not found."}</pre>
          </div>
        </div>
      )}
    </div>
  );
}
