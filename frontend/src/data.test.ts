import { describe, expect, it } from "vitest";

import type { FillsPayload, MarkerSetDef, StatePayload, TrialMeta, Tracklets } from "./api/types";
import { COLORS, labelColors } from "./colors";
import { commands, DEFAULT_EXTENT, EXTENTS, targetFor } from "./commands";
import {
  HIDDEN,
  allGaps,
  buildLabelChannel,
  buildLabelMatrix,
  channelOfLabel,
  channelSeries,
  coverageOf,
  displayOrder,
  eventAbbreviation,
  eventJson,
  eventsByTime,
  fillAt,
  filledSeries,
  isDrawn,
  labelGaps,
  labelPosition,
  labelConfidence,
  labelSeries,
  looksStatic,
  makeFillData,
  makeTrialData,
  nearestChannel,
  newEvent,
  nextFrameWith,
  nextMissingLabel,
  nextOpenGap,
  stickPairs,
  unlabeledTrajectories,
  withFills,
  withState,
} from "./data";

// 4 frames, 2 channels. Channel 0: label 0 in frames 0-1, unlabeled in 2-3.
// Channel 1: label 1 in frames 0-3 except a gap at frame 2.
const tracklets: Tracklets = {
  channel: [0, 0, 1, 1],
  f0: [0, 2, 0, 3],
  f1: [2, 4, 2, 4],
  label: [0, -1, 1, 1],
  source: [3, 0, 3, 3],
  deleted: [false, false, false, false],
};

function meta(): TrialMeta {
  return {
    id: "t",
    name: "t.c3d",
    path: "t.c3d",
    frames: 4,
    first_frame: 1,
    point_rate: 100,
    duration: 0.03,
    units: "mm",
    channels: [
      { index: 0, source: 0, label: "LASI", kind: 0 },
      { index: 1, source: 1, label: "RASI", kind: 0 },
    ],
    labels: ["LASI", "RASI", "SACR"],
    events: [],
    subjects: [],
    marker_sets_declared: [],
    analog: { channels: 0, rate: 0 },
    force_plates: { used: 0 },
    markerset: "pig_lower",
    bounds: { min: [0, 0, 0], max: [1, 1, 1] },
    can_undo: false,
    project: { log: "t.oml.jsonl", pending: 0 },
  };
}

function points(): Float32Array {
  const p = new Float32Array(4 * 2 * 3);
  for (let f = 0; f < 4; f++) {
    for (let c = 0; c < 2; c++) p.set([f, c, 10 * f + c], (f * 2 + c) * 3);
  }
  p.fill(Number.NaN, (2 * 2 + 1) * 3, (2 * 2 + 1) * 3 + 3); // channel 1, frame 2 is missing
  return p;
}

describe("label lookups", () => {
  it("builds the frame × channel label matrix", () => {
    expect(Array.from(buildLabelMatrix(4, 2, tracklets))).toEqual([0, 1, 0, 1, -1, -1, -1, 1]);
  });

  it("marks deleted tracklets as hidden", () => {
    const deleted = { ...tracklets, deleted: [true, false, false, false] };
    expect(Array.from(buildLabelMatrix(4, 2, deleted)).slice(0, 4)).toEqual([HIDDEN, 1, HIDDEN, 1]);
    const channels = buildLabelChannel(buildLabelMatrix(4, 2, deleted), 4, 2, 3);
    expect(channels[0]).toBe(-1); // a deleted LASI sample is not LASI any more
  });

  it("finds the channel of each label and its coverage", () => {
    const matrix = buildLabelMatrix(4, 2, tracklets);
    const channels = buildLabelChannel(matrix, 4, 2, 3);
    expect(Array.from(channels)).toEqual([0, 1, -1, 0, 1, -1, -1, -1, -1, -1, 1, -1]);
    expect(Array.from(coverageOf(channels, 4, 3))).toEqual([0.5, 0.75, 0]);
  });

  it("makes trial data and label series with gaps", () => {
    const d = makeTrialData(meta(), points(), tracklets);
    expect(channelOfLabel(d, 3, 1)).toBe(1);
    const s = labelSeries(d, 1);
    expect(s.z).toEqual([1, 11, null, 31]);
    expect(labelSeries(d, 2).x).toEqual([null, null, null, null]);
  });

  it("counts unlabeled points per frame, ignoring gaps and deleted samples", () => {
    expect(Array.from(makeTrialData(meta(), points(), tracklets).unlabeledPerFrame)).toEqual([0, 0, 1, 1]);
    // "Next problem" stops where an unlabeled piece starts, not on every frame that has one.
    expect(Array.from(makeTrialData(meta(), points(), tracklets).unlabeledStarts)).toEqual([0, 0, 1, 0]);
    const deleted = { ...tracklets, deleted: [false, true, false, false] };
    const d = makeTrialData(meta(), points(), deleted);
    expect(Array.from(d.unlabeledPerFrame)).toEqual([0, 0, 0, 0]);
    expect(channelSeries(d, 0).x).toEqual([0, 1, null, null]);
    expect(unlabeledTrajectories(makeTrialData(meta(), points(), tracklets))).toBe(1);
    expect(unlabeledTrajectories(d)).toBe(0);
  });

  it("applies a server state to the trial", () => {
    const d = makeTrialData(meta(), points(), tracklets);
    const payload: StatePayload = {
      version: 1,
      labels: ["LASI", "RASI", "SACR", "LPSI"],
      tracklets: { ...tracklets, label: [0, 2, 1, 1] },
      history: { can_undo: true, can_redo: false, undo: "Assign SACR", redo: null, edits: 1, dirty: true },
      project: { log: "t.oml.jsonl", base: "t.c3d", pending: 0, autosave_error: null },
      fills: { version: 0, samples: 0 },
      filter: { method: "none", cutoff: 6, order: 2 },
      events: [{ label: "Foot Off", context: "Right", time: 0.02, frame: 3, index: 2 }],
    };
    const next = withState(d, payload);
    expect(next.meta.events).toEqual(payload.events);
    expect(next.points).toBe(d.points);
    expect(next.nLabels).toBe(4);
    expect(next.meta.can_undo).toBe(true);
    expect(channelOfLabel(next, 3, 2)).toBe(0);
    expect(Array.from(next.unlabeledPerFrame)).toEqual([0, 0, 0, 0]);
  });

  it("takes each label's lowest auto-labeler confidence", () => {
    const auto = { ...tracklets, source: [0, 0, 0, 1], conf: [0.9, null, 0.3, 0.1] };
    const conf = labelConfidence(auto, 3);
    expect(conf[0]).toBeCloseTo(0.9);
    expect(conf[1]).toBeCloseTo(0.3); // the hand-set piece (source 1) does not count
    expect(Number.isNaN(conf[2])).toBe(true);
    expect(Number.isNaN(labelConfidence(tracklets, 3)[0])).toBe(true); // no confidences at all
  });

  it("rejects point arrays of the wrong size", () => {
    expect(() => makeTrialData(meta(), new Float32Array(5), tracklets)).toThrow(/expected 4×2×3/);
  });
});

describe("labeling helpers", () => {
  const d = makeTrialData(meta(), points(), tracklets);

  it("advances to the next label without a sample in this frame", () => {
    // Frame 0: LASI and RASI present, SACR missing.
    expect(nextMissingLabel(d, 0, [0, 1, 2], 0)).toBe(2);
    // Frame 2: LASI's channel is unlabeled there and RASI has a gap.
    expect(nextMissingLabel(d, 2, [0, 1, 2], null)).toBe(0);
    expect(nextMissingLabel(d, 2, [0, 1, 2], 0)).toBe(1);
    expect(nextMissingLabel(d, 2, [0, 1, 2], 0, new Set([1]))).toBe(2);
    // Wraps around, and gives up when every other label is present.
    expect(nextMissingLabel(d, 2, [0, 1, 2], 2)).toBe(0);
    expect(nextMissingLabel(d, 0, [0, 1], 0)).toBeNull();
    expect(nextMissingLabel(d, 0, [], null)).toBeNull();
  });

  it("picks the drawn marker nearest to the pointer", () => {
    // Screen = lab x, z (pixels); frame 2: channel 0 (unlabeled) at (2, 20), channel 1 missing.
    const project = (x: number, _y: number, z: number): [number, number] => [x, z];
    expect(isDrawn(d, 2, 0, true)).toBe(true);
    expect(isDrawn(d, 2, 0, false)).toBe(false); // unlabeled points hidden
    expect(isDrawn(d, 2, 1, true)).toBe(false); // gap
    expect(nearestChannel(d, 2, true, project, 5, 22, 14)).toBe(0);
    expect(nearestChannel(d, 2, false, project, 5, 22, 14)).toBe(-1);
    expect(nearestChannel(d, 2, true, project, 40, 60, 14)).toBe(-1); // too far
    // Frame 0: channel 0 at (0, 0), channel 1 at (0, 1): the nearer one wins.
    expect(nearestChannel(d, 0, true, project, 0, 0.9, 14)).toBe(1);
    expect(nearestChannel(d, 0, true, () => null, 0, 0, 14)).toBe(-1); // off screen
  });

  it("finds the next and previous frame with unlabeled points", () => {
    const counts = [0, 0, 1, 1];
    expect(nextFrameWith(counts, 0, 1)).toBe(2);
    expect(nextFrameWith(counts, 3, 1)).toBe(-1);
    expect(nextFrameWith(counts, 3, -1)).toBe(2);
    expect(nextFrameWith(counts, 2, -1)).toBe(-1);
  });

  it("tells static trials from walking ones by how fast markers typically move", () => {
    const moving = (step: number) => {
      const p = new Float32Array(4 * 2 * 3);
      for (let f = 0; f < 4; f++) for (let c = 0; c < 2; c++) p.set([step * f, 100 * c, 900], (f * 2 + c) * 3);
      return makeTrialData(meta(), p, tracklets);
    };
    expect(looksStatic(moving(0.1))).toBe(true); // 0.1 mm per frame: 10 mm/s at 100 Hz
    expect(looksStatic(moving(12))).toBe(false); // 12 mm per frame: walking at 1.2 m/s
  });

  it("turns an extent into a command target", () => {
    expect(targetFor("trajectory", 1, 2, 4, null)).toEqual({ channel: 1, f0: 0, f1: 4, extent: "range" });
    expect(targetFor("piece", 1, 2, 4, null)).toEqual({ channel: 1, frame: 2, extent: "whole" });
    expect(targetFor("forward", 1, 2, 4, null)).toEqual({ channel: 1, f0: 2, f1: 4, extent: "range" });
    expect(targetFor("backward", 1, 2, 4, null)).toEqual({ channel: 1, f0: 0, f1: 3, extent: "range" });
    expect(targetFor("range", 1, 2, 4, [3, 1])).toEqual({ channel: 1, f0: 1, f1: 4, extent: "range" });
    expect(() => targetFor("range", 1, 2, 4, null)).toThrow(/mark a frame range/);
    expect(targetFor("frame", 1, 2, 4, null)).toEqual({ channel: 1, f0: 2, f1: 3, extent: "range" });
  });

  it("lists the Apply to choices in menu order, the piece between gaps first", () => {
    expect(EXTENTS.map((e) => [e.key, e.id])).toEqual([
      ["1", "piece"],
      ["2", "trajectory"],
      ["3", "forward"],
      ["4", "backward"],
      ["5", "range"],
      ["6", "frame"],
    ]);
    expect(DEFAULT_EXTENT).toBe("piece");
  });

  it("builds commands in the server's JSON shape", () => {
    const target = targetFor("piece", 0, 1, 4, null);
    expect(commands.assign("LASI", target)).toEqual({
      type: "Assign",
      label: "LASI",
      target,
      on_conflict: "steal",
      source: 1,
    });
    expect(commands.swap("LASI", "RASI", 5)).toEqual({ type: "SwapLabels", a: "LASI", b: "RASI", f0: 5, f1: null });
    expect(commands.deleteUnlabeled()).toEqual({ type: "DeleteUnlabeled", max_length: null });
  });
});

describe("marker-set helpers", () => {
  const markerset = {
    name: "test",
    description: "",
    segments: [],
    clusters: [],
    markers: [
      { name: "LASI", segment: "Pelvis", side: "L", mirror: "RASI", asym: false, static_only: false, optional: false, aliases: [], description: "" },
      { name: "RASI", segment: "Pelvis", side: "R", mirror: "LASI", asym: false, static_only: false, optional: false, aliases: [], description: "" },
    ],
    sticks: [
      ["LASI", "RASI"],
      ["LASI", "LTHI"],
    ],
  } satisfies MarkerSetDef;

  it("turns sticks into label-id pairs, skipping unknown labels", () => {
    expect(Array.from(stickPairs(["LASI", "RASI"], markerset))).toEqual([0, 1]);
  });

  it("colours left red, right green, centre blue", () => {
    expect(labelColors(["LASI", "RASI", "RTOE", "C7"], markerset)).toEqual([
      COLORS.left,
      COLORS.right,
      COLORS.right,
      COLORS.other,
    ]);
  });

  it("orders labels by segment, unknown labels last", () => {
    const withSegments = { ...markerset, segments: [{ name: "Pelvis", parent: null }] };
    expect(displayOrder(["C7", "RASI", "LASI"], withSegments)).toEqual([2, 1, 0]);
    expect(displayOrder(["C7", "RASI"], null)).toEqual([0, 1]);
  });

  it("abbreviates events", () => {
    expect(eventAbbreviation("Foot Strike")).toBe("FS");
    expect(eventAbbreviation("Foot Off")).toBe("FO");
  });
});

describe("gaps and fills", () => {
  // RASI (label 1) has a gap at frame 2; LASI (label 0) has no sample after frame 1.
  const fills: FillsPayload = {
    version: 3,
    runs: [{ label: 1, f0: 2, f1: 3, method: "rigid", error: 0.7, xyz: [7, 8, 9] }],
  };

  it("lists each label's gaps, with where they are and how they are filled", () => {
    const d = makeTrialData(meta(), points(), tracklets);
    expect(labelGaps(d, 0)).toEqual([{ label: 0, f0: 2, f1: 4, kind: "end", filled: 0, method: null, error: null }]);
    expect(labelGaps(d, 1)).toEqual([{ label: 1, f0: 2, f1: 3, kind: "inside", filled: 0, method: null, error: null }]);
    expect(labelGaps(d, 2)).toEqual([]); // no sample at all: nothing to fill from
    const filled = withFills(d, makeFillData(4, fills));
    const gap = labelGaps(filled, 1)[0];
    expect(gap.filled).toBe(1);
    expect(gap.method).toBe("rigid");
    expect(gap.error).toBeCloseTo(0.7);
    expect(allGaps(filled, [1, 0]).map((g) => g.label)).toEqual([1, 0]);
  });

  it("uses a fill where the label has no sample", () => {
    const d = withFills(makeTrialData(meta(), points(), tracklets), makeFillData(4, fills));
    expect(d.fills.version).toBe(3);
    const out = [0, 0, 0];
    expect(labelPosition(d, 2, 1, out)).toBe("fill");
    expect(out).toEqual([7, 8, 9]);
    expect(labelPosition(d, 3, 1, out)).toBe("sample");
    expect(out).toEqual([3, 1, 31]);
    expect(labelPosition(d, 2, 0, out)).toBeNull();
    expect(fillAt(d, 2, 1)).not.toBeNull();
    expect(fillAt(d, 1, 1)).toBeNull();
    expect(d.fillCoverage[1]).toBeCloseTo(0.25);
    // the dashed fill curve meets the samples on both sides
    expect(filledSeries(d, 1)?.z).toEqual([null, 11, 9, 31]);
    expect(filledSeries(d, 0)).toBeNull();
  });

  it("keeps the fills when the labels change", () => {
    const d = withFills(makeTrialData(meta(), points(), tracklets), makeFillData(4, fills));
    const payload: StatePayload = {
      version: 2,
      labels: ["LASI", "RASI", "SACR"],
      tracklets,
      history: { can_undo: true, can_redo: false, undo: null, redo: null, edits: 1, dirty: true },
      project: { log: "t.oml.jsonl", base: "t.c3d", pending: 0, autosave_error: null },
      fills: { version: 3, samples: 1 },
      filter: { method: "none", cutoff: 6, order: 2 },
      events: [],
    };
    expect(withState(d, payload).fills).toBe(d.fills);
  });

  it("finds the next open gap, wrapping around", () => {
    const d = makeTrialData(meta(), points(), tracklets);
    const gaps = allGaps(d, [0, 1]);
    expect(nextOpenGap(gaps, 0, 1)).toMatchObject({ label: 0, f0: 2 });
    expect(nextOpenGap(gaps, 2, 1)).toMatchObject({ label: 0, f0: 2 }); // wraps
    expect(nextOpenGap(gaps, 3, -1)).toMatchObject({ label: 1, f0: 2 });
    const filled = withFills(d, makeFillData(4, fills));
    expect(nextOpenGap(labelGaps(filled, 1), 0, 1)).toBeNull();
  });
});

describe("events", () => {
  it("makes new events the way Vicon writes them", () => {
    const m = { ...meta(), first_frame: 101, subjects: ["S01"] };
    expect(newEvent(m, "Foot Off", "Left", 9)).toEqual({
      label: "Foot Off",
      context: "Left",
      time: 1.09, // (frame 110 - 1) / 100 Hz
      subject: "S01",
      description: "The instant the toe leaves the ground",
      icon_id: 2,
      generic_flag: 0,
    });
    expect(newEvent(m, "General", "General", 0).icon_id).toBe(0);
  });

  it("orders events by time and keeps their fields", () => {
    const events = [
      { label: "Foot Off", context: "Left", time: 0.5, frame: 51, index: 50 },
      { label: "Foot Strike", context: "Left", time: 0.1, frame: 11, index: 10, subject: "S", icon_id: 1 },
    ];
    expect(eventsByTime(events).map((e) => e.i)).toEqual([1, 0]);
    expect(eventJson(events[1])).toEqual({
      label: "Foot Strike",
      context: "Left",
      time: 0.1,
      subject: "S",
      description: "",
      icon_id: 1,
      generic_flag: 0,
    });
  });
});
