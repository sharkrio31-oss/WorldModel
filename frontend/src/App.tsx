import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { Sidebar } from "./components/Sidebar";
import { StatusBar } from "./components/StatusBar";
import { ActiveLearningPage } from "./pages/ActiveLearningPage";
import { ContinuousLearningPage } from "./pages/ContinuousLearningPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { LaboratoryPage } from "./pages/LaboratoryPage";
import { LiveSimulationPage } from "./pages/LiveSimulationPage";
import { ModelInspectorPage } from "./pages/ModelInspectorPage";
import { MultiEnvLabPage } from "./pages/MultiEnvLabPage";
import { PredictionsPage } from "./pages/PredictionsPage";
import { ResearchPage } from "./pages/ResearchPage";
import { SettingsPage } from "./pages/SettingsPage";
import type { HealthResponse, ModelEntry, PageKey, ResearchSummary, SavedExperiment } from "./types";
import { useSimulationSocket } from "./utils/useSimulationSocket";

export default function App() {
  const [page, setPage] = useState<PageKey>("laboratory");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendOnline, setBackendOnline] = useState(false);
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [summary, setSummary] = useState<ResearchSummary | null>(null);
  const [experiments, setExperiments] = useState<SavedExperiment[]>([]);
  const [selectedExpId, setSelectedExpId] = useState<string | null>(null);

  const [sessionId, setSessionId] = useState<string | null>(null);
  const [chartPaused, setChartPaused] = useState(false);

  const { snapshot, setSnapshot, history, setHistory, wsConnected, wsError, sendWs } =
    useSimulationSocket(sessionId, chartPaused);

  const refreshHealth = useCallback(async () => {
    try {
      const h = await api.health();
      setHealth(h);
      setBackendOnline(true);
    } catch {
      setBackendOnline(false);
    }
  }, []);

  const refreshGlobal = useCallback(async () => {
    try {
      const [h, m, s, ex] = await Promise.all([
        api.health(),
        api.models(),
        api.researchSummary(),
        api.listExperiments(),
      ]);
      setHealth(h);
      setBackendOnline(true);
      setModels(m.models);
      setSummary(s);
      setExperiments(ex.experiments);
    } catch {
      setBackendOnline(false);
    }
  }, []);

  useEffect(() => {
    refreshGlobal();
    // Poll only lightweight /api/health every 4s instead of reloading checkpoints/artifacts.
    const id = window.setInterval(refreshHealth, 4000);
    return () => window.clearInterval(id);
  }, [refreshGlobal, refreshHealth]);

  const ensureSession = useCallback(
    async (opts?: Record<string, unknown>): Promise<string> => {
      if (sessionId) return sessionId;
      const snap = await api.createSim({
        initial_theta: 1.35,
        initial_omega: 0.4,
        dt: 0.02,
        speed: 1.0,
        prediction_horizon_steps: 100,
        ...(opts || {}),
      });
      setSessionId(snap.session_id);
      setSnapshot(snap);
      if (snap.history) setHistory(snap.history);
      return snap.session_id;
    },
    [sessionId, setHistory, setSnapshot]
  );

  // Create default simulation session automatically once backend comes online.
  useEffect(() => {
    if (backendOnline && !sessionId) {
      ensureSession().catch(() => {});
    }
  }, [backendOnline, sessionId, ensureSession]);

  return (
    <div className="app-shell">
      <Sidebar active={page} onNavigate={setPage} />
      <div className="main-column">
        <StatusBar
          health={health}
          backendOnline={backendOnline}
          wsConnected={wsConnected}
          liveSimStatus={snapshot?.status ?? null}
        />
        <main className="page-scroll">
          {!backendOnline && (
            <div className="alert red">
              Backend API is offline at <span className="mono">http://127.0.0.1:8000</span>. Launch via <span className="mono">.\start_worldmodel.ps1</span>.
            </div>
          )}

          {page === "laboratory" && (
            <LaboratoryPage
              health={health}
              models={models}
              summary={summary}
              experiments={experiments}
              onNavigate={setPage}
              onSelectExperiment={(id) => {
                setSelectedExpId(id);
                setPage("experiments");
              }}
            />
          )}

          {page === "simulation" && (
            <LiveSimulationPage
              sessionId={sessionId}
              snapshot={snapshot}
              history={history}
              health={health}
              wsConnected={wsConnected}
              wsError={wsError}
              chartPaused={chartPaused}
              onToggleChartPause={() => setChartPaused((v) => !v)}
              onSetSnapshot={setSnapshot}
              onSetHistory={setHistory}
              onSendWs={sendWs}
              onEnsureSession={ensureSession}
              onRefreshHealth={refreshHealth}
            />
          )}

          {page === "multi-env" && <MultiEnvLabPage />}

          {page === "predictions" && <PredictionsPage models={models} />}

          {page === "active-learning" && <ActiveLearningPage />}

          {page === "continuous-learning" && (
            <ContinuousLearningPage
              onModelPromoted={refreshGlobal}
              activeSimSessionId={sessionId}
            />
          )}

          {page === "experiments" && (
            <ExperimentsPage
              models={models}
              initialSelectedId={selectedExpId}
              onExperimentsChanged={refreshGlobal}
            />
          )}

          {page === "inspector" && (
            <ModelInspectorPage models={models} onModelLoaded={refreshGlobal} />
          )}

          {page === "research" && <ResearchPage />}

          {page === "settings" && (
            <SettingsPage models={models} onModelLoaded={refreshGlobal} />
          )}
        </main>
      </div>
    </div>
  );
}
