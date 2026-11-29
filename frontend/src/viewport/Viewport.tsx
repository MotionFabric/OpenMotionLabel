import { GizmoHelper, GizmoViewport, OrbitControls } from "@react-three/drei";
import { Canvas } from "@react-three/fiber";
import { useMemo } from "react";
import { GridHelper } from "three";

import type { Vec3 } from "../api/types";
import { COLORS } from "../colors";
import { useStore } from "../store";
import { Fills, Markers, Plates, Sticks, Trail } from "./layers";
import { AutoLabelPanel, HoverTag, RestoreBanner, SelectionPanel } from "./Overlays";
import { Picker } from "./Picker";

interface Framing {
  target: Vec3;
  camera: Vec3;
  floor: number;
}

/** Camera target and position from the trial's data bounds (lab frame, Z up, mm). */
function frameBounds(bounds: { min: Vec3; max: Vec3 }): Framing {
  const [x0, y0, z0] = bounds.min;
  const [x1, y1, z1] = bounds.max;
  const target: Vec3 = [(x0 + x1) / 2, (y0 + y1) / 2, Math.max(0, (z0 + z1) / 2)];
  // Far enough to see the whole body height (static trials) and most of a walkway.
  const distance = Math.max(1.6 * Math.max(z1 - z0, 1800), 0.95 * Math.max(x1 - x0, y1 - y0), 2500);
  // Look from the side of the walkway: perpendicular to the longer horizontal extent.
  const walksAlongY = y1 - y0 > x1 - x0;
  const camera: Vec3 = walksAlongY
    ? [target[0] - distance, target[1] - distance * 0.35, target[2] + distance * 0.35]
    : [target[0] + distance * 0.35, target[1] - distance, target[2] + distance * 0.35];
  return {
    target,
    camera,
    floor: Math.ceil((Math.max(x1 - x0, y1 - y0) + 3000) / 1000) * 1000,
  };
}

function Floor({ x, y, size }: { x: number; y: number; size: number }) {
  const grid = useMemo(() => {
    const divisions = Math.max(4, Math.round(size / 500));
    const g = new GridHelper(divisions * 500, divisions, "#3b4452", "#20262e");
    g.rotation.x = Math.PI / 2; // GridHelper lies in XZ; the lab floor is XY
    g.position.set(x, y, 0);
    return g;
  }, [x, y, size]);
  return <primitive object={grid} />;
}

export function Viewport() {
  const trial = useStore((s) => s.trial);
  const view = useStore((s) => s.view);
  const framing = useMemo(() => (trial ? frameBounds(trial.meta.bounds) : null), [trial]);

  if (!trial || !framing) {
    return (
      <div className="viewport-empty">
        <p>Open a C3D file from the list on the left.</p>
      </div>
    );
  }
  return (
    <>
      <Canvas
        key={trial.meta.id}
        dpr={[1, 2]}
        camera={{ up: [0, 0, 1], position: framing.camera, fov: 40, near: 10, far: 1_000_000 }}
      >
        <color attach="background" args={["#0e1217"]} />
        <hemisphereLight args={["#ffffff", "#2a2f36", 1.1]} />
        <directionalLight position={[framing.target[0] + 3000, framing.target[1] - 4000, 6000]} intensity={1.4} />
        <Floor x={framing.target[0]} y={framing.target[1]} size={framing.floor} />
        <Markers />
        <Fills />
        <Picker />
        {view.sticks && <Sticks />}
        {view.trails && <Trail />}
        {view.plates && <Plates />}
        <OrbitControls makeDefault target={framing.target} />
        <GizmoHelper alignment="bottom-right" margin={[64, 64]}>
          <GizmoViewport axisColors={[COLORS.axis[0], COLORS.axis[1], COLORS.axis[2]]} labelColor="#0e1217" />
        </GizmoHelper>
      </Canvas>
      <HoverTag />
      <RestoreBanner />
      <AutoLabelPanel />
      <SelectionPanel />
    </>
  );
}
