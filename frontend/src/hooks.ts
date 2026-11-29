import { useEffect } from "react";

import { EXTENTS } from "./commands";
import { useStore } from "./store";

/** Advance the frame in real time while playing (time-based, so slow rendering skips frames). */
export function usePlayback(): void {
  useEffect(() => {
    let raf = 0;
    let last = performance.now();
    let carry = 0;
    const tick = (now: number) => {
      const state = useStore.getState();
      if (state.playing && state.trial) {
        carry += ((now - last) / 1000) * state.trial.meta.point_rate * state.speed;
        const whole = Math.floor(carry);
        if (whole > 0) {
          carry -= whole;
          const next = state.frame + whole;
          state.setFrame(next >= state.trial.nFrames ? 0 : next);
        }
      } else {
        carry = 0;
      }
      last = now;
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);
}

const TEXT_INPUTS = new Set(["text", "search", "number", "email", "password", "url", "tel"]);

/** Whether keys typed into `target` are text (or list navigation) rather than shortcuts. */
function takesTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable || target.tagName === "TEXTAREA" || target.tagName === "SELECT") return true;
  return target instanceof HTMLInputElement && TEXT_INPUTS.has(target.type);
}

export const SHORTCUTS: [string, string][] = [
  ["Space", "Play / pause"],
  ["← →  (Shift: ×10)", "Previous / next frame"],
  ["Home / End", "First / last frame"],
  ["Click a label, then a marker", "Label it (moves on to the next missing marker)"],
  ["L", "Lock label: keep the armed label after each click"],
  ["Tab", "Skip to the next missing marker"],
  ["Esc", "Stop labeling / clear range / clear selection"],
  ["1 – 6", "Apply edits to: piece, trajectory, from here, up to here, range, this frame"],
  ["[  ]", "Mark the start / end of a frame range"],
  ["U", "Unlabel the selected marker"],
  ["S", "Split the selected trajectory at this frame"],
  ["Delete", "Delete the selected marker's samples"],
  ["N / Shift+N", "Next / previous start of an unlabeled piece"],
  ["G / Shift+G", "Next / previous open gap (of the selected marker, else of any), in the Gaps tab"],
  ["Ctrl/⌘ Z", "Undo"],
  ["Ctrl/⌘ Shift Z, Ctrl Y", "Redo"],
  ["Ctrl/⌘ S", "Save"],
];

export function useKeyboard(): void {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (takesTyping(event.target)) return; // checkboxes, switches and sliders keep the shortcuts
      const state = useStore.getState();
      if (event.metaKey || event.ctrlKey) {
        const key = event.key.toLowerCase();
        if (key === "z" && !event.shiftKey) void state.undo();
        else if ((key === "z" && event.shiftKey) || key === "y") void state.redo();
        else if (key === "s") state.openSave(Boolean(state.trial));
        else return;
        event.preventDefault();
        return;
      }
      if (!state.trial || state.saveOpen) return;
      const big = event.shiftKey ? 10 : 1;
      const extent = EXTENTS.find((e) => e.key === event.key);
      if (extent) {
        state.setExtent(extent.id);
        event.preventDefault();
        return;
      }
      switch (event.key) {
        case " ":
          state.togglePlay();
          break;
        case "ArrowRight":
          state.step(big);
          break;
        case "ArrowLeft":
          state.step(-big);
          break;
        case "Home":
          state.step(-state.frame);
          break;
        case "End":
          state.step(state.trial.nFrames - 1 - state.frame);
          break;
        case "Escape":
          if (state.armedLabel !== null) state.armLabel(null);
          else if (state.range) state.clearRange();
          else state.selectChannel(null);
          break;
        case "Tab":
          if (state.armedLabel === null) return;
          state.skipArmed();
          break;
        case "l":
        case "L":
          state.setLockLabel(!state.lockLabel);
          break;
        case "n":
        case "N": // some keyboards and tools report Shift+N as "n" with shiftKey
          state.nextProblem(event.shiftKey ? -1 : 1);
          break;
        case "g":
        case "G":
          state.nextGap(event.shiftKey ? -1 : 1);
          break;
        case "[":
          state.markRange("start");
          break;
        case "]":
          state.markRange("end");
          break;
        case "u":
        case "U":
          void state.unlabelSelection();
          break;
        case "s":
        case "S":
          void state.splitSelection();
          break;
        case "Delete":
        case "Backspace":
          void state.deleteSelection();
          break;
        default:
          return;
      }
      event.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
}
