import { useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { Grid, Line, OrbitControls, Text } from "@react-three/drei";
import type { HistoryPoint } from "../types";

interface Pendulum3DProps {
  gtTheta: number;
  aiTheta: number;
  aiOmegaStd: number;
  torque: number;
  showActual: boolean;
  showPrediction: boolean;
  history: HistoryPoint[];
  onToggleActual: () => void;
  onTogglePrediction: () => void;
  openLoopErrorTheta: number;
  openLoopErrorOmega: number;
}

const ROD_LEN = 2.05;
const PIVOT_Y = 2.55;

function bobPos(theta: number, zOffset: number): [number, number, number] {
  return [ROD_LEN * Math.sin(theta), PIVOT_Y - ROD_LEN * Math.cos(theta), zOffset];
}

function PendulumRig({
  theta,
  zOffset,
  color,
  emissive,
  opacity,
  wireframe,
  uncertaintyRadius,
}: {
  theta: number;
  zOffset: number;
  color: string;
  emissive: string;
  opacity: number;
  wireframe?: boolean;
  uncertaintyRadius?: number;
}) {
  const [bx, by] = bobPos(theta, zOffset);
  return (
    <group position={[0, PIVOT_Y, zOffset]} rotation={[0, 0, theta]}>
      {/* Rod */}
      <mesh position={[0, -ROD_LEN / 2, 0]} castShadow>
        <cylinderGeometry args={[0.032, 0.032, ROD_LEN, 16]} />
        <meshStandardMaterial
          color={color}
          emissive={emissive}
          emissiveIntensity={opacity < 1 ? 0.35 : 0.25}
          metalness={0.65}
          roughness={0.28}
          transparent={opacity < 1}
          opacity={opacity}
          wireframe={wireframe}
        />
      </mesh>

      {/* Spherical bob */}
      <mesh position={[0, -ROD_LEN, 0]} castShadow>
        <sphereGeometry args={[0.21, 32, 32]} />
        <meshStandardMaterial
          color={color}
          emissive={emissive}
          emissiveIntensity={opacity < 1 ? 0.55 : 0.4}
          metalness={0.45}
          roughness={0.2}
          transparent={opacity < 1}
          opacity={opacity}
        />
      </mesh>

      {/* Subtle uncertainty halo for AI prediction bob */}
      {uncertaintyRadius && uncertaintyRadius > 0.01 ? (
        <mesh position={[0, -ROD_LEN, 0]}>
          <sphereGeometry args={[Math.min(0.65, 0.22 + uncertaintyRadius), 24, 24]} />
          <meshBasicMaterial color="#f59e0b" transparent opacity={0.14} wireframe />
        </mesh>
      ) : null}

      {/* Keep bx/by referenced cleanly for clarity */}
      <group visible={false} position={[bx, by, 0]} />
    </group>
  );
}

function TorqueArc({ torque }: { torque: number }) {
  if (Math.abs(torque) < 0.08) return null;
  const dir = Math.sign(torque);
  const mag = Math.min(1, Math.abs(torque) / 6.0);
  const sweep = dir * (0.4 + mag * 1.4);
  const points: [number, number, number][] = [];
  const r = 0.56;
  const start = -Math.PI / 2;
  for (let i = 0; i <= 20; i++) {
    const a = start + (sweep * i) / 20;
    points.push([r * Math.cos(a), PIVOT_Y + r * Math.sin(a), 0.22]);
  }
  return (
    <Line
      points={points}
      color="#f59e0b"
      lineWidth={2.5}
      transparent
      opacity={0.85}
    />
  );
}

function Scene({
  gtTheta,
  aiTheta,
  aiOmegaStd,
  torque,
  showActual,
  showPrediction,
  history,
}: Omit<
  Pendulum3DProps,
  "onToggleActual" | "onTogglePrediction" | "openLoopErrorTheta" | "openLoopErrorOmega"
>) {
  const gtTrail = useMemo(() => {
    const slice = history.slice(-110);
    if (slice.length < 2) return null;
    return slice.map((p) => bobPos(p.gt_theta, 0.06));
  }, [history]);

  const aiTrail = useMemo(() => {
    const slice = history.slice(-110);
    if (slice.length < 2) return null;
    return slice.map((p) => bobPos(p.ai_ol_theta, -0.06));
  }, [history]);

  return (
    <>
      <color attach="background" args={["#0a101b"]} />
      <fog attach="fog" args={["#0a101b", 10, 24]} />

      {/* Studio scientific lighting */}
      <ambientLight intensity={0.58} />
      <directionalLight position={[4.5, 7, 5]} intensity={1.35} color="#e0f2fe" castShadow />
      <directionalLight position={[-3, 4, 6]} intensity={0.65} color="#cbd5e1" />
      <pointLight position={[-4, 3, 3]} intensity={0.85} color="#22d3ee" distance={15} />
      <pointLight position={[4, 2, -2]} intensity={0.65} color="#e879f9" distance={13} />

      {/* Floor grid & reference axes */}
      <Grid
        position={[0, 0, 0]}
        args={[16, 16]}
        cellSize={0.5}
        cellThickness={0.5}
        cellColor="#1c273d"
        sectionSize={2}
        sectionThickness={1}
        sectionColor="#2b3b5b"
        fadeDistance={16}
        fadeStrength={1.2}
      />
      <Line points={[[-3.5, 0.01, 0], [3.5, 0.01, 0]]} color="#334155" lineWidth={1.2} />
      <Line points={[[0, 0.01, -3.5], [0, 0.01, 3.5]]} color="#334155" lineWidth={1.2} />
      <Line points={[[0, 0, 0], [0, PIVOT_Y + 0.5, 0]]} color="#1e293b" lineWidth={1} dashed dashSize={0.1} gapSize={0.08} />
      <Text position={[3.7, 0.12, 0]} fontSize={0.18} color="#64748b">
        +X
      </Text>
      <Text position={[0, PIVOT_Y + 0.72, 0]} fontSize={0.18} color="#64748b">
        +Y
      </Text>

      {/* Support gantry & suspension housing */}
      <group>
        {/* Rear stanchion */}
        <mesh position={[0, PIVOT_Y / 2, -0.52]}>
          <boxGeometry args={[0.16, PIVOT_Y + 0.16, 0.14]} />
          <meshStandardMaterial color="#334155" metalness={0.65} roughness={0.38} />
        </mesh>
        {/* Cross arm */}
        <mesh position={[0, PIVOT_Y, -0.26]}>
          <boxGeometry args={[0.38, 0.18, 0.62]} />
          <meshStandardMaterial color="#475569" metalness={0.72} roughness={0.32} />
        </mesh>
        {/* Base plate */}
        <mesh position={[0, 0.05, -0.52]}>
          <boxGeometry args={[1.5, 0.1, 0.85]} />
          <meshStandardMaterial color="#273449" metalness={0.6} roughness={0.42} />
        </mesh>
        {/* Pivot shaft */}
        <mesh rotation={[Math.PI / 2, 0, 0]} position={[0, PIVOT_Y, 0]}>
          <cylinderGeometry args={[0.11, 0.11, 0.34, 24]} />
          <meshStandardMaterial color="#64748b" metalness={0.85} roughness={0.22} />
        </mesh>
        {/* Inner bearing ring */}
        <mesh rotation={[Math.PI / 2, 0, 0]} position={[0, PIVOT_Y, 0.18]}>
          <ringGeometry args={[0.05, 0.09, 24]} />
          <meshBasicMaterial color="#cbd5e1" />
        </mesh>
      </group>

      {/* Dynamic trajectory trails */}
      {showActual && gtTrail && (
        <Line points={gtTrail} color="#22d3ee" lineWidth={1.8} transparent opacity={0.65} />
      )}
      {showPrediction && aiTrail && (
        <Line points={aiTrail} color="#e879f9" lineWidth={1.8} transparent opacity={0.62} />
      )}

      {/* Ground-truth pendulum (solid cyan) */}
      {showActual && (
        <PendulumRig
          theta={gtTheta}
          zOffset={0.06}
          color="#22d3ee"
          emissive="#0891b2"
          opacity={1}
        />
      )}

      {/* AI open-loop prediction pendulum (translucent magenta/violet) */}
      {showPrediction && (
        <PendulumRig
          theta={aiTheta}
          zOffset={-0.06}
          color="#e879f9"
          emissive="#a21caf"
          opacity={0.58}
          uncertaintyRadius={aiOmegaStd * 1.8}
        />
      )}

      <TorqueArc torque={torque} />

      <OrbitControls
        makeDefault
        target={[0, 1.5, 0]}
        enableDamping
        dampingFactor={0.06}
        minDistance={2.8}
        maxDistance={11}
      />
    </>
  );
}

export function Pendulum3D(props: Pendulum3DProps) {
  return (
    <div className="canvas-wrapper">
      <div className="canvas-hud">
        <div className="canvas-hud-chip">
          <span className="dot cyan" />
          <span>ACTUAL: θ={props.gtTheta.toFixed(3)} rad</span>
        </div>
        <div className="canvas-hud-chip">
          <span className="dot magenta" />
          <span>AI OPEN-LOOP: θ={props.aiTheta.toFixed(3)} rad</span>
        </div>
        <div className="canvas-hud-chip">
          <span className="dot amber" />
          <span>
            ERR: Δθ={props.openLoopErrorTheta.toFixed(4)} | Δω={props.openLoopErrorOmega.toFixed(4)}
          </span>
        </div>
      </div>

      <div className="canvas-toggles">
        <button
          type="button"
          className={`btn sm ${props.showActual ? "primary" : ""}`}
          onClick={props.onToggleActual}
        >
          Actual (Cyan)
        </button>
        <button
          type="button"
          className={`btn sm ${props.showPrediction ? "magenta" : ""}`}
          onClick={props.onTogglePrediction}
        >
          AI Model (Magenta)
        </button>
      </div>

      <Canvas shadows camera={{ position: [0, 2.35, 6.4], fov: 42 }} dpr={[1, 1.5]}>
        <Scene {...props} />
      </Canvas>

      <div className="canvas-bottom-hint">
        Drag to orbit · Scroll to zoom · Driven strictly by Python RK4 simulator & PyTorch ensemble
      </div>
    </div>
  );
}
