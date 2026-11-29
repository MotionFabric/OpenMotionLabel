// Builders for the server's edit commands (src/openmotionlabel/core/commands.py).
import type { CommandJson } from "./api/types";

/** How much of a trajectory an edit applies to. */
export type Extent = "piece" | "trajectory" | "forward" | "backward" | "range" | "frame";

/** The choices of "Apply to", in menu order; the first is the default. */
export const EXTENTS: { id: Extent; title: string; key: string }[] = [
  { id: "piece", title: "Piece between gaps", key: "1" },
  { id: "trajectory", title: "Whole trajectory", key: "2" },
  { id: "forward", title: "From this frame on", key: "3" },
  { id: "backward", title: "Up to this frame", key: "4" },
  { id: "range", title: "Marked range", key: "5" },
  { id: "frame", title: "This frame only", key: "6" },
];

export const DEFAULT_EXTENT: Extent = EXTENTS[0].id;

export interface TargetJson {
  channel: number;
  frame?: number;
  f0?: number;
  f1?: number;
  extent: "whole" | "forward" | "backward" | "range";
}

/**
 * The samples of `channel` an edit covers. "Piece" is the stretch between two gaps;
 * "trajectory" is the whole `*N` channel, as in Nexus; "forward"/"backward" run to the
 * trial's end/start; "range" uses the marked frame range (inclusive); "frame" is the
 * current frame only.
 */
export function targetFor(
  extent: Extent,
  channel: number,
  frame: number,
  nFrames: number,
  range: [number, number] | null,
): TargetJson {
  switch (extent) {
    case "trajectory":
      return { channel, f0: 0, f1: nFrames, extent: "range" };
    case "piece":
      return { channel, frame, extent: "whole" };
    case "forward":
      return { channel, f0: frame, f1: nFrames, extent: "range" };
    case "backward":
      return { channel, f0: 0, f1: frame + 1, extent: "range" };
    case "range": {
      if (!range) throw new Error("mark a frame range first ([ and ] on the timeline)");
      const [a, b] = range;
      return { channel, f0: Math.min(a, b), f1: Math.max(a, b) + 1, extent: "range" };
    }
    case "frame":
      return { channel, f0: frame, f1: frame + 1, extent: "range" };
  }
}

export const MANUAL = 1; // Source.MANUAL

export const commands = {
  assign: (label: string, target: TargetJson, onConflict: "steal" | "swap" | "reject" = "steal"): CommandJson => ({
    type: "Assign",
    label,
    target,
    on_conflict: onConflict,
    source: MANUAL,
  }),
  unassign: (target: TargetJson): CommandJson => ({ type: "Unassign", target }),
  /** Remove a label from every sample in the trial. */
  clearLabel: (label: string): CommandJson => ({ type: "ClearLabel", label }),
  remove: (target: TargetJson): CommandJson => ({ type: "Delete", target }),
  split: (channel: number, frame: number): CommandJson => ({ type: "Split", channel, frame }),
  swap: (a: string, b: string, f0: number, f1: number | null = null): CommandJson => ({
    type: "SwapLabels",
    a,
    b,
    f0,
    f1,
  }),
  deleteUnlabeled: (maxLength: number | null = null): CommandJson => ({
    type: "DeleteUnlabeled",
    max_length: maxLength,
  }),
};
