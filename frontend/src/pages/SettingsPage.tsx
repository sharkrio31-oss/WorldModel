import { useEffect, useState } from "react";
import { api } from "../api";
import type { HardwareInfo, ModelEntry } from "../types";

interface SettingsPageProps {
  models: ModelEntry[];
  onModelLoaded: () => void;
}

export function SettingsPage({ models, onModelLoaded }: SettingsPageProps) {
  const [hw, setHw] = useState<HardwareInfo | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.hardware().then(setHw).catch((e) => setErr(e.message));
  }, []);

  const load = async (id: string, preferCuda: boolean) => {
    setErr(null);
    setMsg(null);
    try {
      const res = await api.loadModel(id, preferCuda);
      setMsg(`Loaded ${res.model_id} (${res.feature_mode}) on ${res.device.toUpperCase()}`);
      onModelLoaded();
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Settings & System Diagnostics</h1>
          <p className="page-subtitle">Hardware telemetry, checkpoint management, and local startup commands.</p>
        </div>
      </div>

      {msg && <div className="alert cyan">{msg}</div>}
      {err && <div className="alert red">{err}</div>}

      <div className="grid-2" style={{ marginBottom: 14 }}>
        <div className="panel">
          <div className="panel-title">Hardware & Runtime Environment</div>
          {hw ? (
            <div>
              <div className="row-kv"><span>Platform</span><span className="mono">{hw.platform}</span></div>
              <div className="row-kv"><span>Python</span><span className="mono">{hw.python_version}</span></div>
              <div className="row-kv"><span>PyTorch</span><span className="mono">{hw.torch_version}</span></div>
              <div className="row-kv"><span>NumPy</span><span className="mono">{hw.numpy_version}</span></div>
              <div className="row-kv"><span>CPU Threads</span><span className="mono">{hw.cpu_count}</span></div>
              <div className="row-kv"><span>CUDA Available</span><span className="mono" style={{ color: hw.cuda_available ? "#10b981" : "#f59e0b" }}>{hw.cuda_available ? "YES" : "NO (CPU fallback)"}</span></div>
              {hw.gpu_name && (
                <>
                  <div className="row-kv"><span>GPU</span><span className="mono">{hw.gpu_name}</span></div>
                  <div className="row-kv"><span>VRAM Total</span><span className="mono">{hw.gpu_memory_mb} MB</span></div>
                  <div className="row-kv"><span>PyTorch Allocated</span><span className="mono">{hw.gpu_memory_used_mb ?? 0} MB</span></div>
                </>
              )}
            </div>
          ) : (
            <div style={{ color: "var(--text-muted)" }}>Querying backend hardware...</div>
          )}
        </div>

        <div className="panel">
          <div className="panel-title">Local Launch Reference</div>
          <pre className="report-pre" style={{ maxHeight: 240 }}>
{`# One-command launcher (Windows PowerShell)
.\\start_worldmodel.ps1

# Manual backend (FastAPI + Uvicorn)
.\\.venv\\Scripts\\python.exe -m uvicorn backend.api.server:app --host 127.0.0.1 --port 8000

# Manual frontend (Vite)
cd frontend && npm run dev

# Run full test suite
.\\.venv\\Scripts\\python.exe -m pytest -v`}
          </pre>
        </div>
      </div>

      <div className="panel">
        <div className="panel-title">Checkpoint Registry</div>
        <table className="data-table">
          <thead>
            <tr>
              <th>Model ID</th>
              <th>Name</th>
              <th>Representation</th>
              <th>Path</th>
              <th>Status</th>
              <th>Load</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.model_id}>
                <td className="mono">{m.model_id}</td>
                <td>{m.name}</td>
                <td><span className={`badge ${m.feature_mode === "periodic" ? "cyan" : "amber"}`}>{m.feature_mode || "—"}</span></td>
                <td className="mono" style={{ fontSize: 11 }}>{m.checkpoint_path}</td>
                <td>
                  {m.loaded ? (
                    <span className="badge green">ACTIVE ({m.device})</span>
                  ) : m.compatible ? (
                    <span className="badge">COMPATIBLE</span>
                  ) : (
                    <span className="badge red">{m.incompatibility_reason || "MISSING"}</span>
                  )}
                </td>
                <td>
                  <div className="btn-row">
                    <button type="button" className="btn sm primary" disabled={!m.compatible} onClick={() => load(m.model_id, true)}>CUDA</button>
                    <button type="button" className="btn sm" disabled={!m.compatible} onClick={() => load(m.model_id, false)}>CPU</button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
