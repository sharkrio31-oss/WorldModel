import { Canvas } from "@react-three/fiber";
import { Grid, Line, OrbitControls, Text } from "@react-three/drei";

interface CartPole3DProps {
  gtX: number;
  gtTheta: number;
  aiX: number;
  aiTheta: number;
  force: number;
  showActual: boolean;
  showPrediction: boolean;
}

const POLE_LEN = 1.65;
const TRACK_Y = 0.42;

function CartRig({
  x,
  theta,
  zOffset,
  color,
  emissive,
  opacity,
}: {
  x: number;
  theta: number;
  zOffset: number;
  color: string;
  emissive: string;
  opacity: number;
}) {
  // Upright convention: theta=0 is straight UP (+Y), +theta tilts clockwise (+X).
  return (
    <group position={[x, TRACK_Y, zOffset]}>
      {/* Cart body */}
      <mesh position={[0, 0.16, 0]} castShadow>
        <boxGeometry args={[0.76, 0.34, 0.38]} />
        <meshStandardMaterial
          color={color}
          emissive={emissive}
          emissiveIntensity={0.35}
          transparent={opacity < 1}
          opacity={opacity}
          metalness={0.5}
          roughness={0.25}
        />
      </mesh>
      {/* Wheels */}
      {[-0.26, 0.26].map((wx) => (
        <mesh key={wx} position={[wx, -0.02, 0]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.1, 0.1, 0.42, 16]} />
          <meshStandardMaterial color="#475569" transparent={opacity < 1} opacity={opacity} metalness={0.8} roughness={0.25} />
        </mesh>
      ))}
      {/* Rotating pole (clockwise for +theta => rotation z = -theta) */}
      <group position={[0, 0.33, 0]} rotation={[0, 0, -theta]}>
        <mesh position={[0, POLE_LEN / 2, 0]} castShadow>
          <cylinderGeometry args={[0.042, 0.042, POLE_LEN, 16]} />
          <meshStandardMaterial
            color={color}
            emissive={emissive}
            emissiveIntensity={0.42}
            transparent={opacity < 1}
            opacity={opacity}
            metalness={0.55}
            roughness={0.25}
          />
        </mesh>
        <mesh position={[0, POLE_LEN, 0]}>
          <sphereGeometry args={[0.11, 20, 20]} />
          <meshStandardMaterial color={color} emissive={emissive} emissiveIntensity={0.55} transparent={opacity < 1} opacity={opacity} />
        </mesh>
      </group>
    </group>
  );
}

function Scene({ gtX, gtTheta, aiX, aiTheta, force, showActual, showPrediction }: CartPole3DProps) {
  const clampX = (v: number) => Math.max(-3.6, Math.min(3.6, v));
  const gx = clampX(gtX);
  const ax = clampX(aiX);

  return (
    <>
      <color attach="background" args={["#0a101b"]} />
      <fog attach="fog" args={["#0a101b", 12, 26]} />

      <ambientLight intensity={0.6} />
      <directionalLight position={[4, 7, 5]} intensity={1.3} color="#e0f2fe" castShadow />
      <directionalLight position={[-3, 4, 5]} intensity={0.6} color="#cbd5e1" />
      <pointLight position={[-3, 3, 3]} intensity={0.8} color="#22d3ee" distance={15} />
      <pointLight position={[3, 2, -2]} intensity={0.65} color="#e879f9" distance={13} />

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

      {/* Horizontal track */}
      <mesh position={[0, 0.25, 0]}>
        <boxGeometry args={[8.4, 0.14, 0.92]} />
        <meshStandardMaterial color="#334155" metalness={0.65} roughness={0.38} />
      </mesh>
      <Line points={[[0, 0.34, -0.55], [0, 0.34, 0.55]]} color="#64748b" lineWidth={1.6} dashed dashSize={0.08} gapSize={0.06} />
      <Text position={[0, 0.08, 0.65]} fontSize={0.18} color="#64748b">x = 0</Text>

      {showActual && <CartRig x={gx} theta={gtTheta} zOffset={0.16} color="#22d3ee" emissive="#0891b2" opacity={1} />}
      {showPrediction && <CartRig x={ax} theta={aiTheta} zOffset={-0.16} color="#e879f9" emissive="#a21caf" opacity={0.55} />}

      {Math.abs(force) > 0.2 && (
        <Line
          points={[
            [gx + Math.sign(force) * 0.45, TRACK_Y + 0.16, 0.16],
            [gx + Math.sign(force) * (0.45 + Math.min(1.6, Math.abs(force) / 10)), TRACK_Y + 0.16, 0.16],
          ]}
          color="#f59e0b"
          lineWidth={3.2}
        />
      )}

      <OrbitControls makeDefault target={[0, 1.15, 0]} enableDamping minDistance={3.2} maxDistance={12} />
    </>
  );
}

export function CartPole3D(props: CartPole3DProps) {
  return (
    <div className="canvas-wrapper" style={{ height: 390 }}>
      <div className="canvas-hud">
        <div className="canvas-hud-chip">
          <span className="dot cyan" />
          <span>ACTUAL: x={props.gtX.toFixed(2)} m · θ={props.gtTheta.toFixed(3)} rad</span>
        </div>
        <div className="canvas-hud-chip">
          <span className="dot magenta" />
          <span>AI OPEN-LOOP: x={props.aiX.toFixed(2)} m · θ={props.aiTheta.toFixed(3)} rad</span>
        </div>
        <div className="canvas-hud-chip">
          <span className="dot amber" />
          <span>ERR: Δx={(props.aiX - props.gtX).toFixed(4)} | Δθ={(props.aiTheta - props.gtTheta).toFixed(4)}</span>
        </div>
      </div>
      <Canvas shadows camera={{ position: [0, 2.3, 6.8], fov: 42 }} dpr={[1, 1.5]}>
        <Scene {...props} />
      </Canvas>
      <div className="canvas-bottom-hint">
        Coupled Cart-Pole (θ=0 upright, +clockwise) · Drag to orbit · Driven by Python RK4
      </div>
    </div>
  );
}
