import { useFrame } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import {
  BufferAttribute,
  BufferGeometry,
  Color,
  ConeGeometry,
  CylinderGeometry,
  type Group,
  type InstancedMesh,
  type Mesh,
  type MeshBasicMaterial,
  Object3D,
  Vector3,
} from "three";

import type { PlateMeta } from "../api/types";
import { COLORS } from "../colors";
import { fillAt, HIDDEN, isDrawn, labelAt, labelPosition, stickPairs, type TrialData } from "../data";
import { FILL_COLORS } from "../panels/GapsPanel";
import { highlightedChannel, useStore } from "../store";

const MARKER_RADIUS = 9; // mm
const TRAIL_FRAMES = 60;
const GRF_SCALE = 1; // mm of arrow per newton

function useLineGeometry(segments: number): BufferGeometry {
  const geometry = useMemo(() => {
    const g = new BufferGeometry();
    g.setAttribute("position", new BufferAttribute(new Float32Array(Math.max(1, segments) * 6), 3));
    return g;
  }, [segments]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  return geometry;
}

/** All labeling channels at the current frame, coloured by label (clicks: see Picker). */
export function Markers() {
  const trial = useStore((s) => s.trial);
  const colors = useStore((s) => s.colors);
  const showUnlabeled = useStore((s) => s.view.unlabeled);
  const mesh = useRef<InstancedMesh>(null);
  const palette = useMemo(() => colors.map((c) => new Color(c)), [colors]);
  const scratch = useMemo(
    () => ({ object: new Object3D(), unlabeled: new Color(COLORS.unlabeled), selected: new Color(COLORS.selected) }),
    [],
  );
  const last = useRef<{ key: string; palette: Color[] | null; trial: TrialData | null }>({
    key: "",
    palette: null,
    trial: null,
  });

  useLayoutEffect(() => {
    const m = mesh.current;
    if (!m || !trial) return;
    for (let c = 0; c < trial.nChannels; c++) m.setColorAt(c, scratch.unlabeled);
    last.current.key = "";
  }, [trial, scratch]);

  useFrame(() => {
    const m = mesh.current;
    if (!m || !trial) return;
    const state = useStore.getState();
    const frame = state.frame;
    const highlight = highlightedChannel(state, frame);
    const hover = state.hover?.channel ?? -1;
    const key = `${frame}|${highlight}|${hover}|${showUnlabeled}`;
    if (key === last.current.key && palette === last.current.palette && trial === last.current.trial) return;
    last.current = { key, palette, trial };
    const { object, unlabeled, selected } = scratch;
    const { points, nChannels } = trial;
    for (let c = 0; c < nChannels; c++) {
      const i = (frame * nChannels + c) * 3;
      const label = labelAt(trial, frame, c);
      if (isDrawn(trial, frame, c, showUnlabeled)) {
        object.position.set(points[i], points[i + 1], points[i + 2]);
        object.scale.setScalar(c === highlight ? 1.6 : c === hover ? 1.45 : 1);
      } else {
        object.position.set(0, 0, 0);
        object.scale.setScalar(0);
      }
      object.updateMatrix();
      m.setMatrixAt(c, object.matrix);
      m.setColorAt(c, c === highlight ? selected : label >= 0 ? (palette[label] ?? unlabeled) : unlabeled);
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    m.computeBoundingSphere();
  });

  if (!trial) return null;
  return (
    <instancedMesh ref={mesh} args={[undefined, undefined, trial.nChannels]} frustumCulled={false}>
      <sphereGeometry args={[MARKER_RADIUS, 20, 14]} />
      <meshStandardMaterial roughness={0.45} metalness={0.05} />
    </instancedMesh>
  );
}

/**
 * Labels whose missing sample a gap fill stands in for, drawn see-through in the label's colour;
 * and, while a gap is open in the Gaps tab, where the highlighted method would put the marker.
 */
export function Fills() {
  const trial = useStore((s) => s.trial);
  const colors = useStore((s) => s.colors);
  const mesh = useRef<InstancedMesh>(null);
  const preview = useRef<Mesh>(null);
  const palette = useMemo(() => colors.map((c) => new Color(c)), [colors]);
  const scratch = useMemo(() => ({ object: new Object3D(), grey: new Color(COLORS.unlabeled) }), []);
  const last = useRef<{ key: string; palette: Color[] | null; trial: TrialData | null }>({
    key: "",
    palette: null,
    trial: null,
  });

  useFrame(() => {
    const m = mesh.current;
    if (!m || !trial) return;
    const { frame, selectedLabel, selectedGap, gapPreview, previewMethod } = useStore.getState();
    const key = `${frame}|${selectedLabel}|${selectedGap?.f0}|${previewMethod}|${gapPreview?.f0}`;
    if (key === last.current.key && palette === last.current.palette && trial === last.current.trial) return;
    last.current = { key, palette, trial };
    const { object } = scratch;
    const xyz = [0, 0, 0];
    for (let label = 0; label < trial.nLabels; label++) {
      if (fillAt(trial, frame, label) && labelPosition(trial, frame, label, xyz) === "fill") {
        object.position.set(xyz[0], xyz[1], xyz[2]);
        object.scale.setScalar(label === selectedLabel ? 1.5 : 1);
      } else {
        object.position.set(0, 0, 0);
        object.scale.setScalar(0);
      }
      object.updateMatrix();
      m.setMatrixAt(label, object.matrix);
      m.setColorAt(label, palette[label] ?? scratch.grey);
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    m.computeBoundingSphere();

    const p = preview.current;
    if (!p) return;
    const option = gapPreview?.options.find((o) => o.method === previewMethod);
    const inside = selectedGap && gapPreview && frame >= gapPreview.f0 && frame < gapPreview.f1;
    if (!option?.xyz || !inside || selectedGap.f0 !== gapPreview.f0) {
      p.visible = false;
      return;
    }
    const i = 3 * (frame - gapPreview.f0);
    p.visible = true;
    p.position.set(option.xyz[i], option.xyz[i + 1], option.xyz[i + 2]);
    (p.material as MeshBasicMaterial).color.set(FILL_COLORS[option.method]);
  });

  if (!trial) return null;
  return (
    <>
      <instancedMesh ref={mesh} args={[undefined, undefined, Math.max(1, trial.nLabels)]} frustumCulled={false}>
        <sphereGeometry args={[MARKER_RADIUS, 16, 12]} />
        <meshStandardMaterial transparent opacity={0.45} roughness={0.6} depthWrite={false} />
      </instancedMesh>
      <mesh ref={preview} visible={false}>
        <sphereGeometry args={[MARKER_RADIUS * 1.25, 16, 12]} />
        <meshBasicMaterial wireframe color="#ffffff" />
      </mesh>
    </>
  );
}

/** Lines between labeled markers, as defined by the marker set (fills stand in for gaps). */
export function Sticks() {
  const trial = useStore((s) => s.trial);
  const markerset = useStore((s) => s.markerset);
  const pairs = useMemo(() => (trial ? stickPairs(trial.meta.labels, markerset) : new Int32Array(0)), [trial, markerset]);
  const geometry = useLineGeometry(pairs.length / 2);
  const last = useRef<{ frame: number; geometry: BufferGeometry | null; trial: TrialData | null }>({
    frame: -1,
    geometry: null,
    trial: null,
  });

  useFrame(() => {
    if (!trial) return;
    const frame = useStore.getState().frame;
    if (frame === last.current.frame && geometry === last.current.geometry && trial === last.current.trial) return;
    last.current = { frame, geometry, trial };
    const attribute = geometry.getAttribute("position") as BufferAttribute;
    const out = attribute.array as Float32Array;
    for (let s = 0; s < pairs.length / 2; s++) {
      const ok =
        labelPosition(trial, frame, pairs[2 * s], out, s * 6) !== null &&
        labelPosition(trial, frame, pairs[2 * s + 1], out, s * 6 + 3) !== null;
      if (!ok) out.fill(0, s * 6, s * 6 + 6);
    }
    attribute.needsUpdate = true;
  });

  return (
    <lineSegments geometry={geometry} frustumCulled={false}>
      <lineBasicMaterial color={COLORS.stick} />
    </lineSegments>
  );
}

/** The path of the selected marker over the surrounding frames. */
export function Trail() {
  const trial = useStore((s) => s.trial);
  const geometry = useLineGeometry(2 * TRAIL_FRAMES);
  const last = useRef<{ key: string; trial: TrialData | null }>({ key: "", trial: null });

  useFrame(() => {
    if (!trial) return;
    const { frame, selectedLabel, selectedChannel } = useStore.getState();
    const key = `${frame}|${selectedLabel}|${selectedChannel}`;
    if (key === last.current.key && trial === last.current.trial) return;
    last.current = { key, trial };
    const attribute = geometry.getAttribute("position") as BufferAttribute;
    const out = attribute.array as Float32Array;
    out.fill(0);
    if (selectedLabel !== null || selectedChannel !== null) {
      const { points, nChannels, labelMatrix, nFrames } = trial;
      // The selected label (with its fills), or the selected unlabeled channel.
      const at = (f: number, offset: number): boolean => {
        if (selectedLabel !== null) return labelPosition(trial, f, selectedLabel, out, offset) !== null;
        const c = selectedChannel as number;
        const i = (f * nChannels + c) * 3;
        if (labelMatrix[f * nChannels + c] === HIDDEN || Number.isNaN(points[i])) return false;
        out.set(points.subarray(i, i + 3), offset);
        return true;
      };
      let s = 0;
      for (let f = Math.max(0, frame - TRAIL_FRAMES); f < Math.min(nFrames - 1, frame + TRAIL_FRAMES); f++) {
        if (!(at(f, s * 6) && at(f + 1, s * 6 + 3))) out.fill(0, s * 6, s * 6 + 6);
        s++;
      }
    }
    attribute.needsUpdate = true;
  });

  return (
    <lineSegments geometry={geometry} frustumCulled={false}>
      <lineBasicMaterial color={COLORS.trail} transparent opacity={0.75} />
    </lineSegments>
  );
}

// Unit-height shapes standing on the origin along +Y; scaled per frame.
const SHAFT = new CylinderGeometry(7, 7, 1, 12).translate(0, 0.5, 0);
const HEAD = new ConeGeometry(20, 1, 16).translate(0, 0.5, 0);
const UP = new Vector3(0, 1, 0);

function Plate({ plate, data, nFrames, threshold }: { plate: PlateMeta; data: Float32Array; nFrames: number; threshold: number }) {
  const outline = useMemo(() => {
    const g = new BufferGeometry();
    g.setAttribute("position", new BufferAttribute(new Float32Array(plate.corners.flat()), 3));
    return g;
  }, [plate]);
  useEffect(() => () => outline.dispose(), [outline]);
  const arrow = useRef<Group>(null);
  const shaft = useRef<Mesh>(null);
  const head = useRef<Mesh>(null);
  const direction = useMemo(() => new Vector3(), []);

  useFrame(() => {
    const group = arrow.current;
    if (!group || !shaft.current || !head.current) return;
    if (!plate.has_data || data.length === 0) {
      group.visible = false;
      return;
    }
    const base = (plate.index * nFrames + useStore.getState().frame) * 10;
    const sign = plate.display_sign;
    const fx = data[base] * sign;
    const fy = data[base + 1] * sign;
    const fz = data[base + 2] * sign;
    const magnitude = Math.hypot(fx, fy, fz);
    if (!Number.isFinite(data[base + 6]) || !(magnitude >= threshold)) {
      group.visible = false;
      return;
    }
    const length = magnitude * GRF_SCALE;
    const headLength = Math.min(70, length * 0.3);
    group.visible = true;
    group.position.set(data[base + 6], data[base + 7], data[base + 8]);
    group.quaternion.setFromUnitVectors(UP, direction.set(fx, fy, fz).divideScalar(magnitude));
    shaft.current.scale.set(1, length - headLength, 1);
    head.current.position.y = length - headLength;
    head.current.scale.set(1, headLength, 1);
  });

  return (
    <group>
      <lineLoop geometry={outline}>
        <lineBasicMaterial color={COLORS.plate} />
      </lineLoop>
      <group ref={arrow} visible={false}>
        <mesh ref={shaft} geometry={SHAFT}>
          <meshStandardMaterial color={COLORS.grf} />
        </mesh>
        <mesh ref={head} geometry={HEAD}>
          <meshStandardMaterial color={COLORS.grf} />
        </mesh>
      </group>
    </group>
  );
}

/** Force plate outlines, with the ground reaction force drawn at the centre of pressure. */
export function Plates() {
  const plates = useStore((s) => s.plates);
  if (!plates) return null;
  return (
    <>
      {plates.meta.plates.map((plate) => (
        <Plate key={plate.index} plate={plate} data={plates.data} nFrames={plates.nFrames} threshold={plates.meta.threshold} />
      ))}
    </>
  );
}
