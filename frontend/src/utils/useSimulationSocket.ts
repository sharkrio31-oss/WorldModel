import { useCallback, useEffect, useRef, useState } from "react";
import type { HistoryPoint, SimulationSnapshot } from "../types";

export function useSimulationSocket(
  sessionId: string | null,
  chartPaused: boolean
) {
  const [snapshot, setSnapshot] = useState<SimulationSnapshot | null>(null);
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [wsConnected, setWsConnected] = useState(false);
  const [wsError, setWsError] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const chartPausedRef = useRef(chartPaused);
  chartPausedRef.current = chartPaused;

  useEffect(() => {
    if (!sessionId) return;
    let cancelled = false;
    let retryTimer: number | null = null;

    const connect = () => {
      if (cancelled) return;
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${protocol}//${window.location.host}/ws/simulation/${sessionId}`;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        if (cancelled) return;
        setWsConnected(true);
        setWsError(null);
      };

      ws.onmessage = (ev) => {
        if (cancelled) return;
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "error") {
            setWsError(msg.detail || "WebSocket stream error");
            return;
          }
          const payload: SimulationSnapshot = msg.payload;
          setSnapshot(payload);
          if (msg.type === "snapshot" && payload.history) {
            if (!chartPausedRef.current) {
              setHistory(payload.history.slice(-400));
            }
          } else if (msg.type === "tick" && !chartPausedRef.current) {
            const pt: HistoryPoint = {
              step: payload.step,
              time: payload.time,
              gt_theta: payload.actual.theta,
              gt_omega: payload.actual.omega,
              ai_ol_theta: payload.ai_open_loop.theta,
              ai_ol_omega: payload.ai_open_loop.omega,
              ai_ol_theta_std: payload.ai_open_loop.theta_std,
              ai_ol_omega_std: payload.ai_open_loop.omega_std,
              ai_os_theta: payload.ai_one_step.theta,
              ai_os_omega: payload.ai_one_step.omega,
              ai_os_omega_std: payload.ai_one_step.omega_std,
              ol_theta_error: payload.error.open_loop_theta,
              ol_omega_error: payload.error.open_loop_omega,
              os_theta_error: payload.error.one_step_theta,
              os_omega_error: payload.error.one_step_omega,
              torque: payload.torque,
            };
            setHistory((prev) => {
              if (prev.length && prev[prev.length - 1].step === pt.step) return prev;
              const next = [...prev, pt];
              return next.length > 400 ? next.slice(-400) : next;
            });
          }
        } catch {
          /* ignore malformed frame */
        }
      };

      ws.onerror = () => {
        if (!cancelled) setWsError("WebSocket connection error — retrying...");
      };

      ws.onclose = () => {
        if (cancelled) return;
        setWsConnected(false);
        retryTimer = window.setTimeout(connect, 1800);
      };
    };

    connect();
    return () => {
      cancelled = true;
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      wsRef.current?.close();
    };
  }, [sessionId]);

  const sendWs = useCallback((data: Record<string, unknown>) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(data));
      return true;
    }
    return false;
  }, []);

  return {
    snapshot,
    setSnapshot,
    history,
    setHistory,
    wsConnected,
    wsError,
    sendWs,
  };
}
