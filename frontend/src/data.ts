// Trial data held in the browser, and the lookups the viewer and editor need every frame.
import type {
  EventJson,
  EventMeta,
  FillsPayload,
  MarkerSetDef,
  StatePayload,
  TrialMeta,
  Tracklets,
} from "./api/types";

/** Label value of a sample that was deleted (not drawn, not exported). */
export const HIDDEN = -2;

/** Fill methods by the code a fill track stores (0: not filled), as the server's FILL_CODES. */
export const FILL_METHODS = ["", "spline", "woltring", "pattern", "rigid", "regression", "kalman", "pca", "other"] as const;

/** A label's gap fills over the whole trial. */
export interface FillTrack {
  /** frames × 3, NaN where the frame is not filled. */
  xyz: Float32Array;
  /** frames: index into FILL_METHODS (0 where not filled). */
  method: Uint8Array;
  /** frames: expected error of the fill (mm), NaN when unknown. */
  error: Float32Array;
}

export interface FillData {
  /** The server's fill version these fills come from. */
  version: number;
  tracks: Map<number, FillTrack>;
}

export const NO_FILLS: FillData = { version: 0, tracks: new Map() };

/** Fill tracks from the server's runs (GET /fills). */
export function makeFillData(nFrames: number, payload: FillsPayload): FillData {
  const tracks = new Map<number, FillTrack>();
  for (const run of payload.runs) {
    let track = tracks.get(run.label);
    if (!track) {
      track = {
        xyz: new Float32Array(nFrames * 3).fill(Number.NaN),
        method: new Uint8Array(nFrames),
        error: new Float32Array(nFrames).fill(Number.NaN),
      };
      tracks.set(run.label, track);
    }
    const code = Math.max(0, FILL_METHODS.indexOf(run.method));
    for (let f = run.f0; f < run.f1 && f < nFrames; f++) {
      const i = f - run.f0;
      track.xyz.set(run.xyz.slice(3 * i, 3 * i + 3), 3 * f);
      track.method[f] = code;
      track.error[f] = run.error ?? Number.NaN;
    }
  }
  return { version: payload.version, tracks };
}

export interface TrialData {
  meta: TrialMeta;
  /** frames × channels × 3, NaN where a sample is missing. */
  points: Float32Array;
  nFrames: number;
  nChannels: number;
  nLabels: number;
  /** frames × channels: label id of each sample; -1 unlabeled or missing, -2 deleted. */
  labelMatrix: Int16Array;
  /** frames × labels: channel holding each label, -1 when the label has no sample. */
  labelChannel: Int32Array;
  /** labels: fraction of frames in which the label has a sample. */
  coverage: Float32Array;
  /** frames: unlabeled samples that are present and not deleted. */
  unlabeledPerFrame: Uint16Array;
  /** frames: unlabeled pieces that start there (where "next problem" stops). */
  unlabeledStarts: Uint16Array;
  /** labels: lowest auto-labeler confidence of the label's automatic pieces (NaN if none). */
  labelConfidence: Float32Array;
  /** Gap fills, per label. */
  fills: FillData;
  /** labels: fraction of frames in which a fill stands in for a missing sample. */
  fillCoverage: Float32Array;
}

export function buildLabelMatrix(nFrames: number, nChannels: number, t: Tracklets): Int16Array {
  const matrix = new Int16Array(nFrames * nChannels).fill(-1);
  for (let k = 0; k < t.channel.length; k++) {
    const value = t.deleted[k] ? HIDDEN : t.label[k];
    if (value === -1) continue;
    const c = t.channel[k];
    for (let f = t.f0[k]; f < t.f1[k]; f++) matrix[f * nChannels + c] = value;
  }
  return matrix;
}

export function buildLabelChannel(
  labelMatrix: Int16Array,
  nFrames: number,
  nChannels: number,
  nLabels: number,
): Int32Array {
  const out = new Int32Array(nFrames * nLabels).fill(-1);
  for (let f = 0; f < nFrames; f++) {
    const row = f * nChannels;
    for (let c = 0; c < nChannels; c++) {
      const label = labelMatrix[row + c];
      if (label >= 0 && label < nLabels) out[f * nLabels + label] = c;
    }
  }
  return out;
}

export function coverageOf(labelChannel: Int32Array, nFrames: number, nLabels: number): Float32Array {
  const coverage = new Float32Array(nLabels);
  for (let i = 0; i < labelChannel.length; i++) {
    if (labelChannel[i] >= 0) coverage[i % nLabels] += 1;
  }
  for (let l = 0; l < nLabels; l++) coverage[l] /= Math.max(1, nFrames);
  return coverage;
}

export function unlabeledCounts(
  points: Float32Array,
  labelMatrix: Int16Array,
  nFrames: number,
  nChannels: number,
): Uint16Array {
  const counts = new Uint16Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    let n = 0;
    for (let c = 0; c < nChannels; c++) {
      const i = f * nChannels + c;
      if (labelMatrix[i] === -1 && !Number.isNaN(points[i * 3])) n++;
    }
    counts[f] = n;
  }
  return counts;
}

/** Channels with at least one unlabeled sample that is present and not deleted. */
export function unlabeledTrajectories(d: TrialData): number {
  let n = 0;
  for (let c = 0; c < d.nChannels; c++) {
    for (let f = 0; f < d.nFrames; f++) {
      const i = f * d.nChannels + c;
      if (d.labelMatrix[i] === -1 && !Number.isNaN(d.points[i * 3])) {
        n++;
        break;
      }
    }
  }
  return n;
}

/** Per frame, how many runs of unlabeled (present, not deleted) samples start there. */
export function unlabeledStarts(
  points: Float32Array,
  labelMatrix: Int16Array,
  nFrames: number,
  nChannels: number,
): Uint16Array {
  const starts = new Uint16Array(nFrames);
  const open = new Uint8Array(nChannels);
  for (let f = 0; f < nFrames; f++) {
    for (let c = 0; c < nChannels; c++) {
      const i = f * nChannels + c;
      const unlabeled = labelMatrix[i] === -1 && !Number.isNaN(points[i * 3]);
      if (unlabeled && !open[c]) starts[f]++;
      open[c] = unlabeled ? 1 : 0;
    }
  }
  return starts;
}

/** Per label, the lowest confidence among its pieces the auto-labeler set (NaN if none). */
export function labelConfidence(t: Tracklets, nLabels: number): Float32Array {
  const out = new Float32Array(nLabels).fill(Number.NaN);
  if (!t.conf) return out;
  for (let k = 0; k < t.label.length; k++) {
    const label = t.label[k];
    const conf = t.conf[k];
    if (label < 0 || label >= nLabels || t.deleted[k] || t.source[k] !== 0 || conf === null) continue;
    if (Number.isNaN(out[label]) || conf < out[label]) out[label] = conf;
  }
  return out;
}

/** Per label, the fraction of frames where a fill stands in for a missing sample. */
export function fillCoverageOf(labelChannel: Int32Array, nFrames: number, nLabels: number, fills: FillData): Float32Array {
  const out = new Float32Array(nLabels);
  for (const [label, track] of fills.tracks) {
    if (label >= nLabels) continue;
    let n = 0;
    for (let f = 0; f < nFrames; f++) if (track.method[f] && labelChannel[f * nLabels + label] < 0) n++;
    out[label] = n / Math.max(1, nFrames);
  }
  return out;
}

export function makeTrialData(
  meta: TrialMeta,
  points: Float32Array,
  tracklets: Tracklets,
  fills: FillData = NO_FILLS,
): TrialData {
  const nFrames = meta.frames;
  const nChannels = meta.channels.length;
  const nLabels = meta.labels.length;
  if (points.length !== nFrames * nChannels * 3) {
    throw new Error(`expected ${nFrames}×${nChannels}×3 points, got ${points.length} values`);
  }
  const labelMatrix = buildLabelMatrix(nFrames, nChannels, tracklets);
  const labelChannel = buildLabelChannel(labelMatrix, nFrames, nChannels, nLabels);
  return {
    meta,
    points,
    nFrames,
    nChannels,
    nLabels,
    labelMatrix,
    labelChannel,
    coverage: coverageOf(labelChannel, nFrames, nLabels),
    unlabeledPerFrame: unlabeledCounts(points, labelMatrix, nFrames, nChannels),
    unlabeledStarts: unlabeledStarts(points, labelMatrix, nFrames, nChannels),
    labelConfidence: labelConfidence(tracklets, nLabels),
    fills,
    fillCoverage: fillCoverageOf(labelChannel, nFrames, nLabels, fills),
  };
}

/** The same trial with the labels and tracklets from a server response (its fills kept). */
export function withState(d: TrialData, payload: StatePayload): TrialData {
  return makeTrialData(
    {
      ...d.meta,
      labels: payload.labels,
      can_undo: payload.history.can_undo,
      events: payload.events ?? d.meta.events,
    },
    d.points,
    payload.tracklets,
    d.fills,
  );
}

/** The same trial with other fills. */
export function withFills(d: TrialData, fills: FillData): TrialData {
  return { ...d, fills, fillCoverage: fillCoverageOf(d.labelChannel, d.nFrames, d.nLabels, fills) };
}

/** The fill track of `label` when a fill stands in for its missing sample at `frame`. */
export function fillAt(d: TrialData, frame: number, label: number): FillTrack | null {
  const track = d.fills.tracks.get(label);
  if (!track || !track.method[frame] || d.labelChannel[frame * d.nLabels + label] >= 0) return null;
  return track;
}

/**
 * Write `label`'s position at `frame` into `out` (at `offset`): its sample, else its fill.
 * Returns where it came from, or null (nothing written) when the label has neither.
 */
export function labelPosition(
  d: TrialData,
  frame: number,
  label: number,
  out: Float32Array | number[],
  offset = 0,
): "sample" | "fill" | null {
  const c = d.labelChannel[frame * d.nLabels + label];
  if (c >= 0) {
    const i = (frame * d.nChannels + c) * 3;
    if (!Number.isNaN(d.points[i])) {
      for (let k = 0; k < 3; k++) out[offset + k] = d.points[i + k];
      return "sample";
    }
  }
  const track = d.fills.tracks.get(label);
  if (!track || !track.method[frame]) return null;
  for (let k = 0; k < 3; k++) out[offset + k] = track.xyz[frame * 3 + k];
  return "fill";
}

export interface GapInfo {
  label: number;
  /** Frames [f0, f1) where the label has no sample. */
  f0: number;
  f1: number;
  /** "start"/"end": the gap runs to the trial's first/last frame and can only be extrapolated. */
  kind: "inside" | "start" | "end";
  /** Frames of the gap a fill stands in for. */
  filled: number;
  /** How the gap is filled (where it is), and the fill's expected error (mm). */
  method: string | null;
  error: number | null;
}

/** The gaps of one label: stretches without a sample (none when it has no sample at all). */
export function labelGaps(d: TrialData, label: number): GapInfo[] {
  const gaps: GapInfo[] = [];
  const track = d.fills.tracks.get(label);
  let start = -1;
  let any = false;
  for (let f = 0; f <= d.nFrames; f++) {
    const present = f < d.nFrames && d.labelChannel[f * d.nLabels + label] >= 0;
    if (present) any = true;
    if (f < d.nFrames && !present) {
      if (start < 0) start = f;
      continue;
    }
    if (start >= 0) {
      let filled = 0;
      let method: string | null = null;
      let error: number | null = null;
      for (let g = start; g < f && track; g++) {
        if (!track.method[g]) continue;
        filled++;
        if (method === null) {
          method = FILL_METHODS[track.method[g]] ?? "other";
          error = Number.isNaN(track.error[g]) ? null : track.error[g];
        }
      }
      const kind = start === 0 ? "start" : f === d.nFrames ? "end" : "inside";
      gaps.push({ label, f0: start, f1: f, kind, filled, method, error });
      start = -1;
    }
  }
  return any ? gaps : [];
}

/** Every gap, labels in `order`. */
export function allGaps(d: TrialData, order: number[]): GapInfo[] {
  return order.flatMap((label) => labelGaps(d, label));
}

/**
 * The next (or previous) gap after `frame` that is not filled, from `gaps` (by start frame);
 * wraps around. Null when every gap is filled.
 */
export function nextOpenGap(gaps: GapInfo[], frame: number, direction: 1 | -1): GapInfo | null {
  const open = gaps.filter((g) => g.filled < g.f1 - g.f0).sort((a, b) => a.f0 - b.f0 || a.label - b.label);
  if (!open.length) return null;
  if (direction > 0) return open.find((g) => g.f0 > frame) ?? open[0];
  return [...open].reverse().find((g) => g.f0 < frame) ?? open[open.length - 1];
}

/** Whether the viewer draws `channel` at `frame` (present, not deleted, unlabeled ones only when shown). */
export function isDrawn(d: TrialData, frame: number, channel: number, showUnlabeled: boolean): boolean {
  const i = frame * d.nChannels + channel;
  const label = d.labelMatrix[i];
  return !Number.isNaN(d.points[i * 3]) && label !== HIDDEN && (label >= 0 || showUnlabeled);
}

/**
 * The channel drawn nearest to screen position (x, y), if it is within `radius` pixels; -1
 * otherwise. `project` maps a lab position to screen pixels (null when it is off screen).
 */
export function nearestChannel(
  d: TrialData,
  frame: number,
  showUnlabeled: boolean,
  project: (x: number, y: number, z: number) => [number, number] | null,
  x: number,
  y: number,
  radius: number,
): number {
  let best = -1;
  let bestDistance = radius;
  for (let c = 0; c < d.nChannels; c++) {
    if (!isDrawn(d, frame, c, showUnlabeled)) continue;
    const i = (frame * d.nChannels + c) * 3;
    const screen = project(d.points[i], d.points[i + 1], d.points[i + 2]);
    if (!screen) continue;
    const distance = Math.hypot(screen[0] - x, screen[1] - y);
    if (distance <= bestDistance) {
      best = c;
      bestDistance = distance;
    }
  }
  return best;
}

export function isPresent(d: TrialData, frame: number, channel: number): boolean {
  return !Number.isNaN(d.points[(frame * d.nChannels + channel) * 3]);
}

export function labelAt(d: TrialData, frame: number, channel: number): number {
  return d.labelMatrix[frame * d.nChannels + channel];
}

export function channelOfLabel(d: TrialData, frame: number, label: number): number {
  return d.labelChannel[frame * d.nLabels + label];
}

export interface Series {
  x: (number | null)[];
  y: (number | null)[];
  z: (number | null)[];
}

/** Positions of one label over the whole trial, with null in its gaps (for uPlot). */
export function labelSeries(d: TrialData, label: number): Series {
  const x: (number | null)[] = new Array(d.nFrames);
  const y: (number | null)[] = new Array(d.nFrames);
  const z: (number | null)[] = new Array(d.nFrames);
  for (let f = 0; f < d.nFrames; f++) {
    const c = d.labelChannel[f * d.nLabels + label];
    const i = (f * d.nChannels + c) * 3;
    const present = c >= 0 && !Number.isNaN(d.points[i]);
    x[f] = present ? d.points[i] : null;
    y[f] = present ? d.points[i + 1] : null;
    z[f] = present ? d.points[i + 2] : null;
  }
  return { x, y, z };
}

/**
 * A label's fills, with null elsewhere; each filled stretch is joined to the samples just
 * before and after it, so a dashed line meets the solid one.
 */
export function filledSeries(d: TrialData, label: number): Series | null {
  const track = d.fills.tracks.get(label);
  if (!track) return null;
  const x: (number | null)[] = new Array(d.nFrames).fill(null);
  const y: (number | null)[] = new Array(d.nFrames).fill(null);
  const z: (number | null)[] = new Array(d.nFrames).fill(null);
  const xyz = [0, 0, 0];
  const put = (f: number) => {
    if (f < 0 || f >= d.nFrames || !labelPosition(d, f, label, xyz)) return;
    x[f] = xyz[0];
    y[f] = xyz[1];
    z[f] = xyz[2];
  };
  let any = false;
  for (let f = 0; f < d.nFrames; f++) {
    if (!fillAt(d, f, label)) continue;
    any = true;
    put(f - 1);
    put(f);
    put(f + 1);
  }
  return any ? { x, y, z } : null;
}

/** Positions of one channel (e.g. an unlabeled trajectory), with null in gaps and deleted parts. */
export function channelSeries(d: TrialData, channel: number): Series {
  const x: (number | null)[] = new Array(d.nFrames);
  const y: (number | null)[] = new Array(d.nFrames);
  const z: (number | null)[] = new Array(d.nFrames);
  for (let f = 0; f < d.nFrames; f++) {
    const i = (f * d.nChannels + channel) * 3;
    const present = !Number.isNaN(d.points[i]) && d.labelMatrix[f * d.nChannels + channel] !== HIDDEN;
    x[f] = present ? d.points[i] : null;
    y[f] = present ? d.points[i + 1] : null;
    z[f] = present ? d.points[i + 2] : null;
  }
  return { x, y, z };
}

export function frameAxis(n: number): number[] {
  return Array.from({ length: n }, (_, i) => i);
}

/** Pairs of label ids joined by a stick in the marker set (labels missing from the trial are skipped). */
export function stickPairs(labels: string[], markerset: MarkerSetDef | null): Int32Array {
  if (!markerset) return new Int32Array(0);
  const index = new Map(labels.map((name, i) => [name, i]));
  const pairs: number[] = [];
  for (const [a, b] of markerset.sticks) {
    const ia = index.get(a);
    const ib = index.get(b);
    if (ia !== undefined && ib !== undefined) pairs.push(ia, ib);
  }
  return Int32Array.from(pairs);
}

export interface LabelGroup {
  title: string;
  ids: number[];
}

/** Labels grouped by the marker set's segments; labels the marker set lacks go last. */
export function groupLabels(labels: string[], markerset: MarkerSetDef | null): LabelGroup[] {
  const index = new Map(labels.map((name, i) => [name, i]));
  const used = new Set<number>();
  const groups: LabelGroup[] = [];
  for (const segment of markerset?.segments ?? []) {
    const ids = (markerset?.markers ?? [])
      .filter((m) => m.segment === segment.name)
      .map((m) => index.get(m.name))
      .filter((id): id is number => id !== undefined);
    ids.forEach((id) => used.add(id));
    if (ids.length) groups.push({ title: segment.name, ids });
  }
  const rest = labels.map((_, i) => i).filter((i) => !used.has(i));
  if (rest.length) groups.push({ title: markerset ? "Not in the marker set" : "Labels", ids: rest });
  return groups;
}

/** Label ids in the order the marker list shows them. */
export function displayOrder(labels: string[], markerset: MarkerSetDef | null): number[] {
  return groupLabels(labels, markerset).flatMap((g) => g.ids);
}

/**
 * The next label after `current` in `order` (wrapping around) that has no sample at `frame`,
 * skipping labels in `skip`. Null when every other label is present.
 */
export function nextMissingLabel(
  d: TrialData,
  frame: number,
  order: number[],
  current: number | null,
  skip: ReadonlySet<number> = new Set(),
): number | null {
  if (!order.length) return null;
  const start = current === null ? -1 : order.indexOf(current);
  for (let step = 1; step <= order.length; step++) {
    const label = order[(start + step + order.length) % order.length];
    if (label === current || skip.has(label)) continue;
    if (channelOfLabel(d, frame, label) < 0) return label;
  }
  return null;
}

/** Index of the next (or previous) frame after `from` where `counts` is non-zero; -1 if none. */
export function nextFrameWith(counts: ArrayLike<number>, from: number, direction: 1 | -1): number {
  for (let f = from + direction; f >= 0 && f < counts.length; f += direction) {
    if (counts[f] > 0) return f;
  }
  return -1;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

/**
 * True when markers typically move slower than ``threshold`` mm/s: the median over channels of
 * each channel's median step between frames (as the server's ``typical_speed``). Rare jumps
 * between markers in scrambled channels do not count; walking reads as about 1000 mm/s.
 */
export function looksStatic(d: TrialData, threshold = 40): boolean {
  const speeds: number[] = [];
  for (let c = 0; c < d.nChannels; c++) {
    const steps: number[] = [];
    for (let f = 1; f < d.nFrames; f++) {
      const i = (f * d.nChannels + c) * 3;
      const j = ((f - 1) * d.nChannels + c) * 3;
      if (Number.isNaN(d.points[i]) || Number.isNaN(d.points[j])) continue;
      steps.push(Math.hypot(d.points[i] - d.points[j], d.points[i + 1] - d.points[j + 1], d.points[i + 2] - d.points[j + 2]));
    }
    if (steps.length >= 3) speeds.push(median(steps));
  }
  return speeds.length > 0 && median(speeds) * d.meta.point_rate < threshold;
}

export const FOOT_STRIKE = "Foot Strike";
export const FOOT_OFF = "Foot Off";

/** Icon id and description Nexus gives gait events. */
export const EVENT_INFO: Record<string, { icon: number; description: string }> = {
  [FOOT_STRIKE]: { icon: 1, description: "The instant the heel strikes the ground" },
  [FOOT_OFF]: { icon: 2, description: "The instant the toe leaves the ground" },
};

/** An event as the SetEvents command takes it. */
export function eventJson(e: EventMeta): EventJson {
  return {
    label: e.label,
    context: e.context,
    time: e.time,
    subject: e.subject ?? "",
    description: e.description ?? "",
    icon_id: e.icon_id ?? 0,
    generic_flag: e.generic_flag ?? 0,
  };
}

/** A new event at frame index `index` (time = (frame number - 1) / rate, as Vicon writes it). */
export function newEvent(meta: TrialMeta, label: string, context: string, index: number): EventJson {
  const info = EVENT_INFO[label];
  return {
    label,
    context,
    time: (index + meta.first_frame - 1) / meta.point_rate,
    subject: meta.subjects[0] ?? "",
    description: info?.description ?? "",
    icon_id: info?.icon ?? 0,
    generic_flag: 0,
  };
}

/** Events in time order, each with its position in `events`. */
export function eventsByTime(events: EventMeta[]): { event: EventMeta; i: number }[] {
  return events.map((event, i) => ({ event, i })).sort((a, b) => a.event.time - b.event.time || a.i - b.i);
}

/** "Foot Strike" -> "FS"; other labels -> their initials. */
export function eventAbbreviation(label: string): string {
  return label
    .split(/\s+/)
    .filter(Boolean)
    .map((word) => word[0].toUpperCase())
    .join("")
    .slice(0, 3);
}
