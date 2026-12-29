import { useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { Grid, Line, OrbitControls, Text } from "@react-three/drei";

interface SpringMass3DProps {
  gtX: number;
  aiX: number;
  aiStd: number;
  force: number;
  showActual: boolean;
  showPrediction: boolean;
}

const WALL_X = -3.2;
const EQ_X = 0.2;
const SCALE_X = 0.95;

function buildCoilPoints(xStart: number, xEnd: number, y: number, z: number, coils = 12, radius = 0.22): [number, number, number][] {
  const pts: [number, number, number][] = [];
  const lead = 0.25;
  pts.push([xStart, y, z]);
  pts.push([xStart + lead, y, z]);
  const span = Math.max(0.25, xEnd - xStart - 2 * lead);
  const segs = coils * 10;
  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    const angle = t * coils * Math.PI * 2;
    pts.push([xStart + lead + t * span, y + Math.sin(angle) * radius, z + Math.cos(angle) * radius]);
  }
  pts.push([xEnd - lead, y, z]);
  pts.push([xEnd, y, z]);
  return pts;
}

function Scene({ gtX, aiX, aiStd, force, showActual, showPrediction }: SpringMass3DProps) {
  const gtMassX = EQ_X + gtX * SCALE_X;
  const aiMassX = EQ_X + aiX * SCALE_X;
  const gtSpring = useMemo(() => buildCoilPoints(WALL_X + 0.14, gtMassX - 0.36, 0.72, 0.16), [gtMassX]);
  const aiSpring = useMemo(() => buildCoilPoints(WALL_X + 0.14, aiMassX - 0.36, 0.72, -0.16), [aiMassX]);

  return (
    <>
      <color attach="background" args={["#0a101b"]} />
      <fog attach="fog" args={["#0a101b", 11, 24]} />

      <ambientLight intensity={0.6} />
      <directionalLight position={[4, 7, 5]} intensity={1.3} color="#e0f2fe" castShadow />
      <directionalLight position={[-3, 4, 5]} intensity={0.6} color="#cbd5e1" />
      <pointLight position={[0, 2.5, 3]} intensity={0.8} color="#22d3ee" distance={14} />
      <pointLight position={[2, 2.0, -2]} intensity={0.6} color="#e879f9" distance={12} />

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
      />

      {/* Anchor wall */}
      <mesh position={[WALL_X, 0.85, 0]} castShadow>
        <boxGeometry args={[0.28, 1.7, 1.5]} />
        <meshStandardMaterial color="#334155" metalness={0.65} roughness={0.38} />
      </mesh>
      {/* Guide rail */}
      <mesh position={[0.2, 0.18, 0]}>
        <boxGeometry args={[7.2, 0.12, 1.1]} />
        <meshStandardMaterial color="#1f2a3f" metalness={0.7} roughness={0.42} />
      </mesh>
      {/* Equilibrium marker x=0 */}
      <Line points={[[EQ_X, 0.25, -0.75], [EQ_X, 0.25, 0.75]]} color="#475569" lineWidth={1.6} dashed dashSize={0.1} gapSize={0.06} />
      <Text position={[EQ_X, 0.08, 0.92]} fontSize={0.18} color="#64748b">x = 0</Text>

      {/* Actual GT spring + mass (Cyan) */}
      {showActual && (
        <group>
          <Line points={gtSpring} color="#22d3ee" lineWidth={2.2} />
          <mesh position={[gtMassX, 0.72, 0.16]} castShadow>
            <boxGeometry args={[0.72, 0.72, 0.42]} />
            <meshStandardMaterial color="#22d3ee" emissive="#0891b2" emissiveIntensity={0.38} metalness={0.45} roughness={0.22} />
          </mesh>
        </group>
      )}

      {/* AI Open-Loop spring + mass (Magenta) */}
      {showPrediction && (
        <group>
          <Line points={aiSpring} color="#e879f9" lineWidth={2.0} transparent opacity={0.7} />
          <mesh position={[aiMassX, 0.72, -0.16]}>
            <boxGeometry args={[0.72, 0.72, 0.42]} />
            <meshStandardMaterial color="#e879f9" emissive="#a21caf" emissiveIntensity={0.45} transparent opacity={0.55} metalness={0.4} roughness={0.25} />
          </mesh>
          {aiStd > 0.005 && (
            <mesh position={[aiMassX, 0.72, -0.16]}>
              <boxGeometry args={[0.78 + aiStd * 2.2, 0.78 + aiStd * 1.4, 0.48]} />
              <meshBasicMaterial color="#f59e0b" wireframe transparent opacity={0.28} />
            </mesh>
          )}
        </group>
      )}

      {/* Force vector arrow */}
      {Math.abs(force) > 0.15 && (
        <Line
          points={[
            [gtMassX + Math.sign(force) * 0.4, 1.32, 0.16],
            [gtMassX + Math.sign(force) * (0.4 + Math.min(1.5, Math.abs(force) / 8)), 1.32, 0.16],
          ]}
          color="#f59e0b"
          lineWidth={3.2}
        />
      )}

      <OrbitControls makeDefault target={[0.1, 0.75, 0]} enableDamping minDistance={3.2} maxDistance={12} />
    </>
  );
}

export function SpringMass3D(props: SpringMass3DProps) {
  return (
    <div className="canvas-wrapper" style={{ height: 390 }}>
      <div className="canvas-hud">
        <div className="canvas-hud-chip">
          <span className="dot cyan" />
          <span>ACTUAL: x={props.gtX.toFixed(3)} m</span>
        </div>
        <div className="canvas-hud-chip">
          <span className="dot magenta" />
          <span>AI OPEN-LOOP: x={props.aiX.toFixed(3)} m</span>
        </div>
        <div className="canvas-hud-chip">
          <span className="dot amber" />
          <span>ERR: Δx={(props.aiX - props.gtX).toFixed(4)} m · F={props.force.toFixed(1)} N</span>
        </div>
      </div>
      <Canvas shadows camera={{ position: [0.3, 2.5, 6.2], fov: 42 }} dpr={[1, 1.5]}>
        <Scene {...props} />
      </Canvas>
      <div className="canvas-bottom-hint">
        Spring-Mass-Damper (m·x'' + c·x' + k·x = F) · Drag to orbit · Driven by Python RK4
      </div>
    </div>
  );
}
