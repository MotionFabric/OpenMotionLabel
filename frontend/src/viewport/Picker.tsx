import { useThree } from "@react-three/fiber";
import { useEffect } from "react";
import { Vector3 } from "three";

import { nearestChannel } from "../data";
import { useStore } from "../store";

/** How far (CSS pixels) from a marker a click still picks it. */
const PICK_RADIUS = 14;
/** Pointer travel (CSS pixels) beyond which a press is a drag that turns the view, not a click. */
const CLICK_SLOP = 5;
/** The axes gizmo (bottom-right, see Viewport) handles its own clicks. */
const GIZMO_MARGIN = 64;
const GIZMO_RADIUS = 60;

/**
 * Picks markers in screen space. A click selects, or with a label armed labels, the marker
 * drawn nearest to the pointer, so small and distant markers are easy to hit; hovering shows
 * which marker a click would take.
 */
export function Picker() {
  const camera = useThree((s) => s.camera);
  const element = useThree((s) => s.gl.domElement);

  useEffect(() => {
    const scratch = new Vector3();
    const pick = (event: PointerEvent) => {
      const rect = element.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      const { trial, frame, view } = useStore.getState();
      const onGizmo = Math.hypot(x - (rect.width - GIZMO_MARGIN), y - (rect.height - GIZMO_MARGIN)) < GIZMO_RADIUS;
      if (!trial || onGizmo) return { channel: -1, x, y };
      const project = (px: number, py: number, pz: number): [number, number] | null => {
        scratch.set(px, py, pz).project(camera);
        if (scratch.z < -1 || scratch.z > 1) return null;
        return [((scratch.x + 1) / 2) * rect.width, ((1 - scratch.y) / 2) * rect.height];
      };
      return { channel: nearestChannel(trial, frame, view.unlabeled, project, x, y, PICK_RADIUS), x, y };
    };

    let pressed: { x: number; y: number } | null = null;
    let lastMove: PointerEvent | null = null;
    let scheduled = 0;

    const showHover = () => {
      scheduled = 0;
      if (!lastMove) return;
      const { channel, x, y } = pick(lastMove);
      const state = useStore.getState();
      state.setHover(channel >= 0 ? { channel, x, y } : null);
      element.style.cursor = channel < 0 ? "" : state.armedLabel !== null ? "crosshair" : "pointer";
    };
    const refreshHover = () => {
      if (lastMove && !scheduled) scheduled = requestAnimationFrame(showHover);
    };
    const onDown = (event: PointerEvent) => {
      pressed = event.button === 0 ? { x: event.clientX, y: event.clientY } : null;
      lastMove = event;
    };
    const onUp = (event: PointerEvent) => {
      if (!pressed || event.button !== 0) return;
      const moved = Math.hypot(event.clientX - pressed.x, event.clientY - pressed.y);
      pressed = null;
      if (moved > CLICK_SLOP) return;
      const { channel } = pick(event);
      const state = useStore.getState();
      if (channel >= 0) void state.clickChannel(channel);
      else if (state.armedLabel === null) state.selectChannel(null);
    };
    const onMove = (event: PointerEvent) => {
      if (event.buttons) return; // turning or panning the view
      lastMove = event;
      refreshHover();
    };
    // What is under a still pointer changes with the frame (playback, stepping) and the data.
    const unsubscribe = useStore.subscribe((state, previous) => {
      if (
        state.frame !== previous.frame ||
        state.trial !== previous.trial ||
        state.view.unlabeled !== previous.view.unlabeled
      ) {
        refreshHover();
      }
    });
    const onLeave = () => {
      lastMove = null;
      useStore.getState().setHover(null);
      element.style.cursor = "";
    };

    element.addEventListener("pointerdown", onDown);
    element.addEventListener("pointerup", onUp);
    element.addEventListener("pointermove", onMove);
    element.addEventListener("pointerleave", onLeave);
    return () => {
      unsubscribe();
      element.removeEventListener("pointerdown", onDown);
      element.removeEventListener("pointerup", onUp);
      element.removeEventListener("pointermove", onMove);
      element.removeEventListener("pointerleave", onLeave);
      if (scheduled) cancelAnimationFrame(scheduled);
      useStore.getState().setHover(null);
      element.style.cursor = "";
    };
  }, [camera, element]);

  return null;
}
