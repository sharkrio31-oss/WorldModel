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
import { Download, Pause, Play, Trash2 } from "lucide-react";
import { downloadCsv } from "../api";
import type { HistoryPoint } from "../types";

interface LiveChartsProps {
  history: HistoryPoint[];
  paused: boolean;
  onTogglePause: () => void;
  onClear: () => void;
}

const TOOLTIP_STYLE = {
  backgroundColor: "#0c111b",
  border: "1px solid #2b3b5b",
  borderRadius: "6px",
  fontSize: "11px",
  fontFamily: "var(--font-mono)",
};

export function LiveCharts({ history, paused, onTogglePause, onClear }: LiveChartsProps) {
  const handleExport = () => {
    downloadCsv(
      `worldmodel_live_${Date.now()}.csv`,
      history.map((h) => ({ ...h }))
    );
  };

  return (
    <div>
      <div className="panel-title" style={{ marginBottom: 10 }}>
        <span>Real-Time Telemetry & Error Streams ({history.length} pts)</span>
        <div className="btn-row">
          <button type="button" className="btn sm" onClick={onTogglePause}>
            {paused ? <Play size={12} /> : <Pause size={12} />}
            {paused ? "Resume Charts" : "Pause Charts"}
          </button>
          <button type="button" className="btn sm" onClick={onClear}>
            <Trash2 size={12} /> Clear
          </button>
          <button type="button" className="btn sm primary" onClick={handleExport} disabled={!history.length}>
            <Download size={12} /> Export CSV
          </button>
        </div>
      </div>

      <div className="grid-2" style={{ marginBottom: 14 }}>
        <div className="panel panel-tight">
          <div className="panel-title"><span>Angular Position <span className="keep-case">θ (rad)</span></span></div>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={history}>
              <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
              <XAxis dataKey="time" stroke="#64748b" fontSize={10} unit="s" />
              <YAxis stroke="#64748b" fontSize={10} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend wrapperStyle={{ fontSize: 10.5 }} />
              <Line type="monotone" dataKey="gt_theta" name="Actual θ" stroke="#22d3ee" dot={false} strokeWidth={2} isAnimationActive={false} />
              <Line type="monotone" dataKey="ai_ol_theta" name="AI Open-Loop θ" stroke="#e879f9" dot={false} strokeWidth={1.8} strokeDasharray="4 3" isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="panel panel-tight">
          <div className="panel-title"><span>Angular Velocity <span className="keep-case">ω (rad/s)</span></span></div>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={history}>
              <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
              <XAxis dataKey="time" stroke="#64748b" fontSize={10} unit="s" />
              <YAxis stroke="#64748b" fontSize={10} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend wrapperStyle={{ fontSize: 10.5 }} />
              <Line type="monotone" dataKey="gt_omega" name="Actual ω" stroke="#22d3ee" dot={false} strokeWidth={2} isAnimationActive={false} />
              <Line type="monotone" dataKey="ai_ol_omega" name="AI Open-Loop ω" stroke="#e879f9" dot={false} strokeWidth={1.8} strokeDasharray="4 3" isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="grid-3">
        <div className="panel panel-tight">
          <div className="panel-title">Open-Loop Prediction Error</div>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={history}>
              <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
              <XAxis dataKey="time" stroke="#64748b" fontSize={10} unit="s" />
              <YAxis stroke="#64748b" fontSize={10} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend wrapperStyle={{ fontSize: 10 }} />
              <Line type="monotone" dataKey="ol_theta_error" name="Δθ (rad)" stroke="#38bdf8" dot={false} strokeWidth={1.6} isAnimationActive={false} />
              <Line type="monotone" dataKey="ol_omega_error" name="Δω (rad/s)" stroke="#f43f5e" dot={false} strokeWidth={1.6} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="panel panel-tight">
          <div className="panel-title"><span>Applied Torque <span className="keep-case">u (N·m)</span></span></div>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={history}>
              <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
              <XAxis dataKey="time" stroke="#64748b" fontSize={10} unit="s" />
              <YAxis stroke="#64748b" fontSize={10} domain={[-6.2, 6.2]} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Line type="stepAfter" dataKey="torque" name="Torque u" stroke="#f59e0b" dot={false} strokeWidth={1.9} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="panel panel-tight">
          <div className="panel-title"><span>Ensemble Uncertainty <span className="keep-case">(σ)</span></span></div>
          <ResponsiveContainer width="100%" height={180}>
            <LineChart data={history}>
              <CartesianGrid stroke="#1d273c" strokeDasharray="3 3" />
              <XAxis dataKey="time" stroke="#64748b" fontSize={10} unit="s" />
              <YAxis stroke="#64748b" fontSize={10} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend wrapperStyle={{ fontSize: 10 }} />
              <Line type="monotone" dataKey="ai_ol_omega_std" name="Open-Loop ω σ" stroke="#f59e0b" dot={false} strokeWidth={1.7} isAnimationActive={false} />
              <Line type="monotone" dataKey="ai_os_omega_std" name="1-Step ω σ" stroke="#a855f7" dot={false} strokeWidth={1.4} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
