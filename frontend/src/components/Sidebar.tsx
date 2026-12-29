import {
  Activity,
  Atom,
  BookOpen,
  Cpu,
  FlaskConical,
  FolderKanban,
  GitCompareArrows,
  Layers,
  RefreshCw,
  Settings,
  Sparkles,
} from "lucide-react";
import type { PageKey } from "../types";

interface SidebarProps {
  active: PageKey;
  onNavigate: (page: PageKey) => void;
}

const NAV_ITEMS: Array<{ key: PageKey; label: string; icon: typeof FlaskConical }> = [
  { key: "laboratory", label: "Laboratory", icon: FlaskConical },
  { key: "simulation", label: "Live Simulation", icon: Activity },
  { key: "multi-env", label: "Multi-Env Lab", icon: Layers },
  { key: "predictions", label: "Predictions", icon: GitCompareArrows },
  { key: "active-learning", label: "Active Learning", icon: Sparkles },
  { key: "continuous-learning", label: "Continuous Learning", icon: RefreshCw },
  { key: "experiments", label: "Experiments", icon: FolderKanban },
  { key: "inspector", label: "Model Inspector", icon: Cpu },
  { key: "research", label: "Research & Benchmarks", icon: BookOpen },
  { key: "settings", label: "Settings", icon: Settings },
];

export function Sidebar({ active, onNavigate }: SidebarProps) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark">
          <Atom size={17} />
        </div>
        <div className="brand-text">
          <div className="brand-title">WORLDMODEL</div>
          <div className="brand-sub">3D Scientific Laboratory</div>
        </div>
      </div>

      <nav className="nav-list">
        {NAV_ITEMS.map(({ key, label, icon: Icon }) => (
          <button
            key={key}
            type="button"
            className={`nav-btn ${active === key ? "active" : ""}`}
            onClick={() => onNavigate(key)}
          >
            <Icon size={16} strokeWidth={1.9} />
            <span className="nav-label">{label}</span>
          </button>
        ))}
      </nav>

      <div className="sidebar-footer">
        <div>MILESTONE 3.0</div>
        <div style={{ color: "#475569", marginTop: 2 }}>LOCAL PYTHON ENGINE</div>
      </div>
    </aside>
  );
}
