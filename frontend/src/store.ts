import { create } from "zustand";

import { ApiError, api, authenticate } from "./api/client";
import type {
  AutoLabelReport,
  CGMModel,
  CGMReport,
  CommandJson,
  EventJson,
  EventReport,
  FillMethod,
  FillPlanJson,
  FillReport,
  FilterRecipe,
  FolderListing,
  ForcePlatesMeta,
  HistoryInfo,
  Info,
  MarkerSetDef,
  ProjectInfo,
  PyCGM2Status,
  SaveOptions,
  StatePayload,
  TrialMeta,
} from "./api/types";
import { labelColors } from "./colors";
import { DEFAULT_EXTENT, type Extent, commands, type TargetJson, targetFor } from "./commands";
import { folderOf, labelIndex, readLink, type TrialLink, withOpen } from "./link";
import {
  allGaps,
  channelOfLabel,
  displayOrder,
  eventJson,
  type FillData,
  labelAt,
  labelGaps,
  looksStatic,
  makeFillData,
  makeTrialData,
  NO_FILLS,
  nextFrameWith,
  nextMissingLabel,
  newEvent,
  nextOpenGap,
  type TrialData,
  unlabeledTrajectories,
  withFills,
  withState,
} from "./data";

export interface PlatesData {
  meta: ForcePlatesMeta;
  /** plates × frames × 10 (Fx Fy Fz Mx My Mz COPx COPy COPz Tz); empty when no plate has data. */
  data: Float32Array;
  nFrames: number;
}

export type RightTab = "graphs" | "gaps" | "events" | "cgm" | "force" | "info";

/** A gap of a label: frames [f0, f1). */
export interface GapKey {
  label: number;
  f0: number;
  f1: number;
}

export interface FillOptions {
  /** "Fill all": gaps up to this many frames. */
  maxLength: number;
  method: FillMethod | "auto";
  /** "Fill all" leaves gaps whose fill is expected to be off by more (mm). */
  maxError: number;
  /** Also extrapolate gaps at the start and end of the trial. */
  edges: boolean;
}

export const NO_FILTER: FilterRecipe = { method: "none", cutoff: 6, order: 2 };

export interface ViewOptions {
  sticks: boolean;
  trails: boolean;
  plates: boolean;
  unlabeled: boolean;
}

export interface Notice {
  kind: "error" | "info";
  text: string;
}

interface State {
  authFailed: boolean;
  notice: Notice | null;
  info: Info | null;
  folder: FolderListing | null;
  folderLoading: boolean;
  trial: TrialData | null;
  trialLoading: boolean;
  markerset: MarkerSetDef | null;
  colors: string[];
  plates: PlatesData | null;
  frame: number;
  playing: boolean;
  speed: number;
  /** Selected label (follows its marker from frame to frame). */
  selectedLabel: number | null;
  /** Selected channel, used when the selected point has no label. */
  selectedChannel: number | null;
  /** Marker under the pointer in the 3D view, and the pointer position (viewport pixels). */
  hover: { channel: number; x: number; y: number } | null;
  view: ViewOptions;
  rightTab: RightTab;

  // ---- editing
  history: HistoryInfo | null;
  project: ProjectInfo | null;
  /** Label given to the next point clicked in the 3D view. */
  armedLabel: number | null;
  /** Keep the armed label after a click instead of moving on to the next missing marker. */
  lockLabel: boolean;
  /**
   * Click-to-label steps (label, and the edit count right after it), newest last, so undo can
   * re-arm the label it took back and redo can move on again.
   */
  labelTrail: LabelStep[];
  redoTrail: LabelStep[];
  extent: Extent;
  range: [number, number] | null;
  /** Label ids in marker-list order (auto-advance follows it). */
  labelOrder: number[];
  /** Labels auto-advance passes over: optional markers, and static-only ones in dynamic trials. */
  autoSkip: ReadonlySet<number>;
  isStatic: boolean;
  editing: boolean;
  saveOpen: boolean;
  /** The upload dialog is open. */
  uploadOpen: boolean;
  /** Report of the last auto-labeling run (shown until dismissed). */
  autoReport: AutoLabelReport | null;

  // ---- gap filling and filtering
  /** How the trial's markers are filtered when it is saved. */
  filter: FilterRecipe;
  /** Draw the filtered curve over the raw one in Graphs. */
  showFiltered: boolean;
  /** The gap shown in the Gaps tab, with every way to fill it. */
  selectedGap: GapKey | null;
  gapPreview: FillPlanJson | null;
  previewLoading: boolean;
  /** The preview option drawn most prominently. */
  previewMethod: FillMethod | null;
  fillOptions: FillOptions;
  /** Report of the last fill (shown until dismissed). */
  fillReport: FillReport | null;
  /** "Fill gaps" is running (a long trial takes seconds). */
  filling: boolean;

  // ---- events
  /** The selected event: its position in `trial.meta.events`. */
  selectedEvent: number | null;
  /** Report of the last event detection (shown until dismissed). */
  eventReport: EventReport | null;
  /** Force (N) above which a foot is on a plate. */
  eventThreshold: number;

  // ---- pyCGM2 (optional)
  /** Whether pyCGM2 can be used; null until asked. */
  pycgm2: PyCGM2Status | null;
  pycgm2Loading: boolean;
  /** A pyCGM2 call is running (they take seconds). */
  cgmBusy: string | null;
  cgmReport: CGMReport | null;
  /** The subject's measurements of the open trial. */
  subject: Record<string, number>;

  init: () => Promise<void>;
  openFolder: (path: string) => Promise<void>;
  /** Open a trial of the data folder; whether it opened. */
  openTrial: (path: string) => Promise<boolean>;
  /** Open a link's trial (`?open=`): its folder, its marker set, its frame and its marker. */
  openLink: (link: TrialLink) => Promise<void>;
  setMarkerset: (name: string) => Promise<void>;
  setFrame: (frame: number) => void;
  step: (delta: number) => void;
  togglePlay: () => void;
  setSpeed: (speed: number) => void;
  selectLabel: (label: number | null) => void;
  selectChannel: (channel: number | null) => void;
  setHover: (hover: { channel: number; x: number; y: number } | null) => void;
  toggleView: (key: keyof ViewOptions) => void;
  setRightTab: (tab: RightTab) => void;
  notify: (notice: Notice | null) => void;

  applyPayload: (payload: StatePayload) => void;
  runCommand: (command: CommandJson) => Promise<boolean>;
  undo: () => Promise<void>;
  redo: () => Promise<void>;
  armLabel: (label: number | null) => void;
  setLockLabel: (lock: boolean) => void;
  skipArmed: () => void;
  clickChannel: (channel: number) => Promise<void>;
  labelSelectionAs: (name: string) => Promise<void>;
  unlabelSelection: () => Promise<void>;
  clearLabel: (label: number) => Promise<void>;
  deleteSelection: () => Promise<void>;
  splitSelection: () => Promise<void>;
  swapSelectionWith: (name: string) => Promise<void>;
  deleteAllUnlabeled: () => Promise<void>;
  setExtent: (extent: Extent) => void;
  markRange: (end: "start" | "end") => void;
  clearRange: () => void;
  nextProblem: (direction: 1 | -1) => void;
  openSave: (open: boolean) => void;
  openUpload: (open: boolean) => void;
  save: (options: SaveOptions) => Promise<string | null>;
  restorePending: () => Promise<void>;
  discardPending: () => Promise<void>;
  autolabel: (mode?: "keep" | "relabel", avoidHeading?: number | null) => Promise<void>;
  mirrorLeftRight: () => Promise<void>;
  dismissReport: () => void;

  selectGap: (gap: GapKey | null) => Promise<void>;
  setPreviewMethod: (method: FillMethod | null) => void;
  fillGap: (method: FillMethod | "auto") => Promise<void>;
  fillAll: () => Promise<void>;
  removeFill: (gap: GapKey) => Promise<void>;
  setFillOptions: (options: Partial<FillOptions>) => void;
  setFilter: (recipe: FilterRecipe) => Promise<void>;
  toggleShowFiltered: () => void;
  nextGap: (direction: 1 | -1) => void;
  dismissFillReport: () => void;

  detectEvents: () => Promise<void>;
  addEvent: (label: string, context: string) => Promise<void>;
  moveEvent: (i: number, index: number) => Promise<void>;
  deleteEvent: (i: number) => Promise<void>;
  selectEvent: (i: number | null) => void;
  setEventThreshold: (threshold: number) => void;
  dismissEventReport: () => void;

  loadPycgm2: (refresh?: boolean) => Promise<void>;
  cgmCheck: (model: CGMModel) => Promise<void>;
  cgmFill: (method: "kalman" | "pca") => Promise<void>;
  cgmEvents: (method: "oconnor" | "intellevent") => Promise<void>;
  setSubject: (values: Record<string, number>, description: string) => Promise<boolean>;
}

interface LabelStep {
  edits: number;
  label: string;
}

const LOCK_KEY = "oml.lockLabel";

/** The viewer's lock-label preference (browser storage may be missing or blocked). */
function storedLock(): boolean {
  try {
    return typeof localStorage !== "undefined" && localStorage.getItem(LOCK_KEY) === "1";
  } catch {
    return false;
  }
}

function storeLock(lock: boolean): void {
  try {
    if (typeof localStorage !== "undefined") localStorage.setItem(LOCK_KEY, lock ? "1" : "0");
  } catch {
    // a preference only
  }
}

function message(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  return error instanceof Error ? error.message : String(error);
}

function skipSet(labels: string[], markerset: MarkerSetDef | null, isStatic: boolean): Set<number> {
  const index = new Map(labels.map((name, i) => [name, i]));
  const skip = new Set<number>();
  for (const marker of markerset?.markers ?? []) {
    const id = index.get(marker.name);
    if (id !== undefined && (marker.optional || (marker.static_only && !isStatic))) skip.add(id);
  }
  return skip;
}

function labelDerived(labels: string[], markerset: MarkerSetDef | null, isStatic: boolean) {
  return {
    colors: labelColors(labels, markerset),
    labelOrder: displayOrder(labels, markerset),
    autoSkip: skipSet(labels, markerset, isStatic),
  };
}

/** The trial's fills at the server's `version` (nothing to fetch while there are none). */
async function loadFills(id: string, nFrames: number, version: number, samples: number): Promise<FillData> {
  if (samples === 0) return { version, tracks: new Map() };
  return makeFillData(nFrames, await api.fills(id));
}

/** The page's address names the open trial (`?open=`, see link.ts), so a reload comes back to it. */
function followInAddress(path: string) {
  if (typeof window === "undefined") return;
  const { pathname, search, hash } = window.location;
  const next = withOpen(search, path);
  if (next !== search) window.history.replaceState(window.history.state, "", `${pathname}${next}${hash}`);
}

async function loadTrial(meta: TrialMeta) {
  const [points, state, markerset, platesMeta] = await Promise.all([
    api.points(meta.id),
    api.state(meta.id),
    api.markerset(meta.markerset).catch(() => null),
    meta.force_plates.used > 0 ? api.forcePlates(meta.id) : Promise.resolve(null),
  ]);
  const fills = state.fills
    ? await loadFills(meta.id, meta.frames, state.fills.version, state.fills.samples)
    : NO_FILLS;
  let plates: PlatesData | null = null;
  if (platesMeta) {
    const withData = platesMeta.plates.some((p) => p.has_data);
    const data = withData ? (await api.forcePlateData(meta.id)).data : new Float32Array(0);
    plates = { meta: platesMeta, data, nFrames: meta.frames };
  }
  const trial = makeTrialData({ ...meta, labels: state.labels }, points.data, state.tracklets, fills);
  const isStatic = looksStatic(trial);
  return {
    trial,
    markerset,
    plates,
    isStatic,
    history: state.history,
    project: state.project,
    filter: state.filter ?? NO_FILTER,
    subject: state.subject ?? {},
    cgmReport: null,
    selectedEvent: null,
    eventReport: null,
    selectedGap: null,
    gapPreview: null,
    previewMethod: null,
    fillReport: null,
    ...labelDerived(state.labels, markerset, isStatic),
  };
}

export const useStore = create<State>()((set, get) => {
  /** Channel the selection refers to at the current frame (-1 if none). */
  const selectedChannelNow = (): number => {
    const { trial, frame, selectedLabel, selectedChannel } = get();
    if (!trial) return -1;
    if (selectedLabel !== null) return channelOfLabel(trial, frame, selectedLabel);
    return selectedChannel ?? -1;
  };

  const selectionTarget = (): TargetJson | null => {
    const { trial, frame, extent, range } = get();
    const channel = selectedChannelNow();
    if (!trial || channel < 0) {
      get().notify({ kind: "error", text: "Select a marker that is present at this frame first." });
      return null;
    }
    try {
      return targetFor(extent, channel, frame, trial.nFrames, range);
    } catch (error) {
      get().notify({ kind: "error", text: message(error) });
      return null;
    }
  };

  const request = async (call: (id: string) => Promise<StatePayload>): Promise<boolean> => {
    const { trial, editing } = get();
    if (!trial || editing) return false;
    set({ editing: true });
    try {
      get().applyPayload(await call(trial.meta.id));
      return true;
    } catch (error) {
      get().notify({ kind: "error", text: message(error) });
      return false;
    } finally {
      set({ editing: false });
    }
  };

  /** Restore or discard the unsaved edits of an earlier session. */
  const resolvePending = async (call: (id: string) => Promise<StatePayload>): Promise<void> => {
    const { trial, editing, project } = get();
    if (!trial || editing) return;
    set({ editing: true });
    try {
      const payload = await call(trial.meta.id);
      if (payload.project.base !== project?.base) {
        // The edits now start from the original a save wrote over: other channels and points.
        const loaded = await loadTrial(await api.openTrial(trial.meta.path));
        set({ ...loaded, selectedLabel: null, selectedChannel: null, hover: null, armedLabel: null });
      } else {
        get().applyPayload(payload);
      }
      set({ labelTrail: [], redoTrail: [] });
    } catch (error) {
      get().notify({ kind: "error", text: message(error) });
    } finally {
      set({ editing: false });
    }
  };

  return {
    authFailed: false,
    notice: null,
    info: null,
    folder: null,
    folderLoading: false,
    trial: null,
    trialLoading: false,
    markerset: null,
    colors: [],
    plates: null,
    frame: 0,
    playing: false,
    speed: 1,
    selectedLabel: null,
    selectedChannel: null,
    hover: null,
    view: { sticks: true, trails: true, plates: true, unlabeled: true },
    rightTab: "graphs",
    history: null,
    project: null,
    armedLabel: null,
    lockLabel: storedLock(),
    labelTrail: [],
    redoTrail: [],
    extent: DEFAULT_EXTENT,
    range: null,
    labelOrder: [],
    autoSkip: new Set(),
    isStatic: false,
    editing: false,
    saveOpen: false,
    uploadOpen: false,
    autoReport: null,
    filter: NO_FILTER,
    showFiltered: false,
    selectedGap: null,
    gapPreview: null,
    previewLoading: false,
    previewMethod: null,
    fillOptions: { maxLength: 50, method: "auto", maxError: 5, edges: false },
    fillReport: null,
    filling: false,
    selectedEvent: null,
    eventReport: null,
    eventThreshold: 20,
    pycgm2: null,
    pycgm2Loading: false,
    cgmBusy: null,
    cgmReport: null,
    subject: {},

    init: async () => {
      try {
        await authenticate();
        const info = await api.info();
        set({ info, authFailed: false });
        const link = typeof window === "undefined" ? null : readLink(window.location.search);
        if (link) {
          await get().openFolder(folderOf(link.open));
          if (!get().folder) await get().openFolder(""); // no such folder: the data folder
          await get().openLink(link);
        } else {
          await get().openFolder("");
        }
      } catch (error) {
        if (error instanceof ApiError && (error.status === 401 || error.status === 403)) {
          set({ authFailed: true });
        } else {
          get().notify({ kind: "error", text: message(error) });
        }
      }
    },

    openFolder: async (path) => {
      set({ folderLoading: true });
      try {
        set({ folder: await api.files(path) });
      } catch (error) {
        get().notify({ kind: "error", text: message(error) });
      } finally {
        set({ folderLoading: false });
      }
    },

    openTrial: async (path) => {
      set({ trialLoading: true, playing: false, notice: null });
      try {
        const loaded = await loadTrial(await api.openTrial(path));
        set({
          ...loaded,
          frame: 0,
          selectedLabel: null,
          selectedChannel: null,
          hover: null,
          armedLabel: null,
          labelTrail: [],
          redoTrail: [],
          range: null,
          autoReport: null,
        });
        followInAddress(loaded.trial.meta.path);
        return true;
      } catch (error) {
        get().notify({ kind: "error", text: message(error) });
        return false;
      } finally {
        set({ trialLoading: false });
      }
    },

    openLink: async (link) => {
      if (!(await get().openTrial(link.open))) return;
      let trial = get().trial;
      if (!trial) return;
      if (link.markerset && link.markerset !== trial.meta.markerset) {
        // as the Info tab's choice: only before any label is edited, since the label order changes
        if (trial.meta.can_undo || (get().project?.pending ?? 0) > 0) {
          get().notify({
            kind: "info",
            text: `${trial.meta.name} keeps its marker set: its labels were edited.`,
          });
        } else {
          await get().setMarkerset(link.markerset);
          trial = get().trial ?? trial;
        }
      }
      if (link.frame !== null) get().setFrame(link.frame - trial.meta.first_frame);
      if (link.marker) {
        const label = labelIndex(trial.meta.labels, link.marker);
        if (label >= 0) get().selectLabel(label);
        else get().notify({ kind: "info", text: `${trial.meta.name} has no marker labeled ${link.marker}.` });
      }
    },

    setMarkerset: async (name) => {
      const trial = get().trial;
      if (!trial || trial.meta.markerset === name) return;
      set({ trialLoading: true });
      try {
        const loaded = await loadTrial(await api.setMarkerset(trial.meta.id, name));
        set({
          ...loaded,
          selectedLabel: null,
          selectedChannel: null,
          armedLabel: null,
          labelTrail: [],
          redoTrail: [],
          autoReport: null,
        });
      } catch (error) {
        get().notify({ kind: "error", text: message(error) });
      } finally {
        set({ trialLoading: false });
      }
    },

    setFrame: (frame) => {
      const trial = get().trial;
      if (!trial) return;
      const clamped = Math.max(0, Math.min(trial.nFrames - 1, Math.round(frame)));
      if (clamped !== get().frame) set({ frame: clamped });
    },

    step: (delta) => {
      set({ playing: false });
      get().setFrame(get().frame + delta);
    },

    togglePlay: () => {
      if (get().trial) set({ playing: !get().playing });
    },

    setSpeed: (speed) => set({ speed }),

    selectLabel: (label) => {
      const { trial, frame } = get();
      if (label === null || !trial) {
        set({ selectedLabel: null, selectedChannel: null });
        return;
      }
      const channel = channelOfLabel(trial, frame, label);
      set({ selectedLabel: label, selectedChannel: channel >= 0 ? channel : null });
    },

    selectChannel: (channel) => {
      const { trial, frame } = get();
      if (channel === null || !trial) {
        set({ selectedLabel: null, selectedChannel: null });
        return;
      }
      const label = labelAt(trial, frame, channel);
      set({ selectedChannel: channel, selectedLabel: label >= 0 ? label : null });
    },

    setHover: (hover) => {
      const current = get().hover;
      if (hover?.channel === current?.channel && hover?.x === current?.x && hover?.y === current?.y) return;
      set({ hover });
    },

    toggleView: (key) => set({ view: { ...get().view, [key]: !get().view[key] } }),
    setRightTab: (rightTab) => set({ rightTab }),
    notify: (notice) => set({ notice }),

    // ------------------------------------------------------------------ editing

    applyPayload: (payload) => {
      const { trial, markerset, isStatic, selectedLabel, armedLabel, selectedGap } = get();
      if (!trial) return;
      const next = withState(trial, payload);
      const labelsChanged =
        payload.labels.length !== trial.meta.labels.length ||
        payload.labels.some((name, i) => name !== trial.meta.labels[i]);
      // A gap selected in the Gaps tab that an edit changed (a sample labeled into it, ...).
      const gapGone =
        selectedGap !== null &&
        !labelGaps(next, selectedGap.label).some((g) => g.f0 === selectedGap.f0 && g.f1 === selectedGap.f1);
      set({
        trial: next,
        history: payload.history,
        project: payload.project,
        ...(payload.filter ? { filter: payload.filter } : {}),
        ...(payload.subject ? { subject: payload.subject } : {}),
        ...(labelsChanged ? labelDerived(payload.labels, markerset, isStatic) : {}),
        ...(gapGone ? { selectedGap: null, gapPreview: null, previewMethod: null } : {}),
        selectedLabel: selectedLabel !== null && selectedLabel < next.nLabels ? selectedLabel : null,
        armedLabel: armedLabel !== null && armedLabel < next.nLabels ? armedLabel : null,
      });
      if (payload.project.autosave_error) get().notify({ kind: "error", text: payload.project.autosave_error });
      if (payload.fills && payload.fills.version !== trial.fills.version) {
        const { id } = trial.meta;
        const { version, samples } = payload.fills;
        void loadFills(id, trial.nFrames, version, samples)
          .then((fills) => {
            const current = get().trial;
            if (current?.meta.id === id && current.fills.version !== fills.version) {
              set({ trial: withFills(current, fills) });
            }
          })
          .catch((error) => get().notify({ kind: "error", text: message(error) }));
      }
    },

    runCommand: async (command) => {
      const done = await request((id) => api.command(id, command));
      if (done) set({ redoTrail: [] }); // the server forgets its redo steps too
      return done;
    },

    undo: async () => {
      const before = get().history?.edits ?? 0;
      if (!(await request(api.undo))) return;
      set({ autoReport: null }); // it may describe a run that was just undone
      // Undoing a click-to-label step goes back to labeling that marker.
      const { labelTrail, redoTrail, trial } = get();
      const step = labelTrail[labelTrail.length - 1];
      if (!trial || !step || step.edits !== before) return;
      set({ labelTrail: labelTrail.slice(0, -1), redoTrail: [...redoTrail, step] });
      const id = trial.meta.labels.indexOf(step.label);
      if (id >= 0) get().armLabel(id);
    },

    redo: async () => {
      const before = get().history?.edits ?? 0;
      if (!(await request(api.redo))) return;
      set({ autoReport: null });
      const { labelTrail, redoTrail, trial, frame, labelOrder, autoSkip } = get();
      const step = redoTrail[redoTrail.length - 1];
      if (!trial || !step || step.edits !== before + 1) return;
      set({ redoTrail: redoTrail.slice(0, -1), labelTrail: [...labelTrail, step] });
      const id = trial.meta.labels.indexOf(step.label);
      get().armLabel(get().lockLabel ? id : nextMissingLabel(trial, frame, labelOrder, id, autoSkip));
    },

    armLabel: (label) => {
      const { trial, frame } = get();
      if (label === null || !trial) {
        set({ armedLabel: null });
        return;
      }
      const channel = channelOfLabel(trial, frame, label);
      set({ armedLabel: label, selectedLabel: label, selectedChannel: channel >= 0 ? channel : null });
    },

    setLockLabel: (lockLabel) => {
      storeLock(lockLabel);
      set({ lockLabel });
    },

    skipArmed: () => {
      const { trial, frame, armedLabel, labelOrder, autoSkip } = get();
      if (!trial || armedLabel === null) return;
      get().armLabel(nextMissingLabel(trial, frame, labelOrder, armedLabel, autoSkip));
    },

    clickChannel: async (channel) => {
      const { trial, frame, armedLabel, extent, range } = get();
      if (!trial) return;
      if (armedLabel === null) {
        get().selectChannel(channel);
        return;
      }
      const name = trial.meta.labels[armedLabel];
      let target: TargetJson;
      try {
        target = targetFor(extent, channel, frame, trial.nFrames, range);
      } catch (error) {
        get().notify({ kind: "error", text: message(error) });
        return;
      }
      if (!(await get().runCommand(commands.assign(name, target)))) return;
      set({ labelTrail: [...get().labelTrail, { edits: get().history?.edits ?? 0, label: name }] });
      const updated = get();
      if (!updated.trial) return;
      const labelled = updated.trial.meta.labels.indexOf(name);
      if (updated.lockLabel) {
        get().armLabel(labelled); // keep labeling this marker (e.g. its other pieces)
        return;
      }
      const nextLabel = nextMissingLabel(updated.trial, updated.frame, updated.labelOrder, labelled, updated.autoSkip);
      if (nextLabel === null) {
        set({ armedLabel: null });
        get().selectLabel(labelled);
      } else {
        get().armLabel(nextLabel);
      }
    },

    labelSelectionAs: async (name) => {
      const target = selectionTarget();
      if (!target || !name.trim()) return;
      if (await get().runCommand(commands.assign(name.trim(), target))) {
        const trial = get().trial;
        if (trial) get().selectLabel(trial.meta.labels.indexOf(name.trim()));
      }
    },

    unlabelSelection: async () => {
      const channel = selectedChannelNow();
      const target = selectionTarget();
      if (!target) return;
      if (await get().runCommand(commands.unassign(target))) get().selectChannel(channel);
    },

    clearLabel: async (label) => {
      const trial = get().trial;
      if (!trial || label < 0 || label >= trial.nLabels) return;
      const name = trial.meta.labels[label];
      const frames = Math.round(trial.coverage[label] * trial.nFrames);
      if (await get().runCommand(commands.clearLabel(name))) {
        const where = frames === 1 ? "1 frame" : `${frames} frames`;
        get().notify({ kind: "info", text: `Removed ${name} from ${where}. Undo (Ctrl/⌘ Z) brings it back.` });
      }
    },

    deleteSelection: async () => {
      const target = selectionTarget();
      if (target && (await get().runCommand(commands.remove(target)))) get().selectChannel(null);
    },

    splitSelection: async () => {
      const channel = selectedChannelNow();
      if (channel < 0) {
        get().notify({ kind: "error", text: "Select a marker that is present at this frame first." });
        return;
      }
      await get().runCommand(commands.split(channel, get().frame));
    },

    swapSelectionWith: async (name) => {
      const { trial, selectedLabel, frame } = get();
      if (!trial || selectedLabel === null) {
        get().notify({ kind: "error", text: "Select a labeled marker to swap." });
        return;
      }
      await get().runCommand(commands.swap(trial.meta.labels[selectedLabel], name, frame));
    },

    deleteAllUnlabeled: async () => {
      const trial = get().trial;
      if (!trial) return;
      const count = unlabeledTrajectories(trial);
      if (count === 0) {
        get().notify({ kind: "info", text: "There are no unlabeled trajectories." });
        return;
      }
      if (await get().runCommand(commands.deleteUnlabeled())) {
        const what = count === 1 ? "trajectory" : "trajectories";
        get().notify({ kind: "info", text: `Deleted ${count} unlabeled ${what}. Undo (Ctrl/⌘ Z) brings them back.` });
      }
    },

    setExtent: (extent) => set({ extent }),

    markRange: (end) => {
      const { frame, range } = get();
      const [start, stop] = range ?? [frame, frame];
      const next: [number, number] = end === "start" ? [frame, Math.max(frame, stop)] : [Math.min(start, frame), frame];
      set({ range: next });
    },

    clearRange: () => set({ range: null }),

    nextProblem: (direction) => {
      const { trial, frame } = get();
      if (!trial) return;
      const target = nextFrameWith(trial.unlabeledStarts, frame, direction);
      if (target < 0) {
        const where = direction > 0 ? "after" : "before";
        get().notify({ kind: "info", text: `No unlabeled piece starts ${where} this frame.` });
        return;
      }
      set({ playing: false });
      get().setFrame(target);
    },

    openSave: (saveOpen) => set({ saveOpen }),

    openUpload: (uploadOpen) => set({ uploadOpen }),

    save: async (options) => {
      const trial = get().trial;
      if (!trial) return "No trial is open.";
      try {
        const result = await api.save(trial.meta.id, options);
        const kept = result.backup ? ` (original kept as ${result.backup})` : "";
        set({ saveOpen: false });
        get().notify({ kind: "info", text: `Saved ${result.path}${kept}.` });
        await get().openFolder(get().folder?.path ?? "");
        get().applyPayload(await api.state(trial.meta.id));
        return null;
      } catch (error) {
        return message(error);
      }
    },

    restorePending: () => resolvePending(api.restore),
    discardPending: () => resolvePending(api.discard),

    autolabel: async (mode = "keep", avoidHeading = null) => {
      const { trial, editing } = get();
      if (!trial || editing) return;
      set({ editing: true, armedLabel: null });
      try {
        const payload = await api.autolabel(trial.meta.id, { mode, avoid_heading: avoidHeading });
        get().applyPayload(payload);
        set({ autoReport: payload.report ?? null, redoTrail: [] });
      } catch (error) {
        get().notify({ kind: "error", text: message(error) });
      } finally {
        set({ editing: false });
      }
    },

    mirrorLeftRight: async () => {
      const { trial, markerset } = get();
      if (!trial) return;
      const names = trial.meta.labels;
      const present = (name: string) => {
        const id = names.indexOf(name);
        return id >= 0 && trial.coverage[id] > 0;
      };
      const pairs = (markerset?.markers ?? [])
        .filter((m) => m.side === "L" && m.mirror && (present(m.name) || present(m.mirror)))
        .map((m) => commands.swap(m.name, m.mirror as string, 0));
      if (!pairs.length) {
        get().notify({ kind: "info", text: "There are no left and right labels to swap." });
        return;
      }
      await get().runCommand({ type: "Macro", commands: pairs, description: "Mirror left and right" });
    },

    dismissReport: () => set({ autoReport: null }),

    // ------------------------------------------------------------------ gaps and filtering

    selectGap: async (gap) => {
      const trial = get().trial;
      if (!gap || !trial) {
        set({ selectedGap: null, gapPreview: null, previewMethod: null });
        return;
      }
      const middle = Math.min(trial.nFrames - 1, Math.floor((gap.f0 + gap.f1) / 2));
      set({ selectedGap: gap, gapPreview: null, previewMethod: null, previewLoading: true, playing: false });
      get().setFrame(middle);
      get().selectLabel(gap.label);
      try {
        const plan = await api.previewFill(trial.meta.id, {
          label: trial.meta.labels[gap.label],
          f0: gap.f0,
          f1: gap.f1,
        });
        const still = get().selectedGap;
        if (still && still.label === gap.label && still.f0 === gap.f0 && still.f1 === gap.f1) {
          set({ gapPreview: plan, previewMethod: plan.choice });
        }
      } catch (error) {
        get().notify({ kind: "error", text: message(error) });
      } finally {
        set({ previewLoading: false });
      }
    },

    setPreviewMethod: (previewMethod) => set({ previewMethod }),

    fillGap: async (method) => {
      const { trial, selectedGap, editing } = get();
      if (!trial || !selectedGap || editing) return;
      set({ editing: true });
      try {
        const payload = await api.fill(trial.meta.id, {
          label: trial.meta.labels[selectedGap.label],
          f0: selectedGap.f0,
          f1: selectedGap.f1,
          method,
        });
        get().applyPayload(payload);
        set({ redoTrail: [] });
        const report = payload.fill_report;
        if (report && report.filled === 0) {
          get().notify({ kind: "error", text: report.skipped[0]?.reason ?? "This gap could not be filled." });
        }
      } catch (error) {
        get().notify({ kind: "error", text: message(error) });
      } finally {
        set({ editing: false });
      }
    },

    fillAll: async () => {
      const { trial, editing, fillOptions } = get();
      if (!trial || editing) return;
      set({ editing: true, filling: true, fillReport: null });
      try {
        const payload = await api.fill(trial.meta.id, {
          method: fillOptions.method,
          max_length: fillOptions.maxLength,
          max_error: fillOptions.method === "auto" ? fillOptions.maxError : null,
          edges: fillOptions.edges,
        });
        get().applyPayload(payload);
        set({ redoTrail: [], fillReport: payload.fill_report ?? null });
      } catch (error) {
        get().notify({ kind: "error", text: message(error) });
      } finally {
        set({ editing: false, filling: false });
      }
    },

    removeFill: async (gap) => {
      const trial = get().trial;
      if (!trial) return;
      await get().runCommand({ type: "RemoveFills", label: trial.meta.labels[gap.label], f0: gap.f0, f1: gap.f1 });
    },

    setFillOptions: (options) => set({ fillOptions: { ...get().fillOptions, ...options } }),

    setFilter: async (recipe) => {
      const current = get().filter;
      if (current.method === recipe.method && current.cutoff === recipe.cutoff && current.order === recipe.order) return;
      await get().runCommand({ type: "SetFilter", method: recipe.method, cutoff: recipe.cutoff, order: recipe.order });
    },

    toggleShowFiltered: () => set({ showFiltered: !get().showFiltered }),

    nextGap: (direction) => {
      const { trial, frame, selectedLabel, labelOrder } = get();
      if (!trial) return;
      const gaps = selectedLabel !== null ? labelGaps(trial, selectedLabel) : allGaps(trial, labelOrder);
      const gap = nextOpenGap(gaps, frame, direction);
      if (!gap) {
        const whose = selectedLabel !== null ? `${trial.meta.labels[selectedLabel]} has` : "There are";
        get().notify({ kind: "info", text: `${whose} no open gaps.` });
        return;
      }
      set({ rightTab: "gaps" });
      void get().selectGap({ label: gap.label, f0: gap.f0, f1: gap.f1 });
    },

    dismissFillReport: () => set({ fillReport: null }),

    // ------------------------------------------------------------------ events

    detectEvents: async () => {
      const { trial, editing, eventThreshold } = get();
      if (!trial || editing) return;
      set({ editing: true, eventReport: null, selectedEvent: null });
      try {
        const payload = await api.detectEvents(trial.meta.id, { threshold: eventThreshold });
        get().applyPayload(payload);
        set({ redoTrail: [], eventReport: payload.event_report ?? null });
      } catch (error) {
        get().notify({ kind: "error", text: message(error) });
      } finally {
        set({ editing: false });
      }
    },

    addEvent: async (label, context) => {
      const { trial, frame } = get();
      if (!trial) return;
      const events = trial.meta.events;
      if (events.some((e) => e.index === frame && e.label === label && e.context === context)) {
        get().notify({ kind: "info", text: `There is a ${context.toLowerCase()} ${label.toLowerCase()} at this frame already.` });
        return;
      }
      const added = newEvent(trial.meta, label, context, frame);
      if (await setEvents([...events.map(eventJson), added], `Add ${context} ${label}`)) {
        selectEventAt(label, context, frame);
      }
    },

    moveEvent: async (i, index) => {
      const trial = get().trial;
      const event = trial?.meta.events[i];
      if (!trial || !event || event.index === index) return;
      const clamped = Math.max(0, Math.min(trial.nFrames - 1, index));
      const moved = { ...eventJson(event), time: (clamped + trial.meta.first_frame - 1) / trial.meta.point_rate };
      const events = trial.meta.events.map((e, k) => (k === i ? moved : eventJson(e)));
      if (await setEvents(events, `Move ${event.context} ${event.label}`)) {
        selectEventAt(event.label, event.context, clamped);
      }
    },

    deleteEvent: async (i) => {
      const trial = get().trial;
      const event = trial?.meta.events[i];
      if (!trial || !event) return;
      const events = trial.meta.events.filter((_, k) => k !== i).map(eventJson);
      if (await setEvents(events, `Delete ${event.context} ${event.label}`)) set({ selectedEvent: null });
    },

    // ------------------------------------------------------------------ pyCGM2

    loadPycgm2: async (refresh = false) => {
      if (get().pycgm2Loading) return;
      set({ pycgm2Loading: true });
      try {
        set({ pycgm2: await api.pycgm2Status(refresh) });
      } catch (error) {
        get().notify({ kind: "error", text: message(error) });
      } finally {
        set({ pycgm2Loading: false });
      }
    },

    cgmCheck: async (model) => {
      const { trial, cgmBusy } = get();
      if (!trial || cgmBusy) return;
      set({ cgmBusy: "check", cgmReport: null });
      try {
        set({ cgmReport: await api.cgmCheck(trial.meta.id, { model }) });
      } catch (error) {
        get().notify({ kind: "error", text: message(error) });
      } finally {
        set({ cgmBusy: null });
      }
    },

    cgmFill: async (method) => {
      const { trial, cgmBusy } = get();
      if (!trial || cgmBusy) return;
      set({ cgmBusy: "fill" });
      try {
        const payload = await api.cgmFill(trial.meta.id, method);
        get().applyPayload(payload);
        const report = payload.fill_report;
        const filled = report?.filled ?? 0;
        get().notify({
          kind: "info",
          text: filled ? `pyCGM2 (${method}) filled ${filled} ${filled === 1 ? "gap" : "gaps"} (${report?.frames} frames).` : "pyCGM2 found no gap to fill.",
        });
      } catch (error) {
        get().notify({ kind: "error", text: message(error) });
      } finally {
        set({ cgmBusy: null });
      }
    },

    cgmEvents: async (method) => {
      const { trial, cgmBusy } = get();
      if (!trial || cgmBusy) return;
      set({ cgmBusy: "events" });
      try {
        get().applyPayload(await api.cgmEvents(trial.meta.id, method));
        get().notify({ kind: "info", text: `Events detected by pyCGM2 (${method}).` });
      } catch (error) {
        get().notify({ kind: "error", text: message(error) });
      } finally {
        set({ cgmBusy: null });
      }
    },

    setSubject: (values, description) => get().runCommand({ type: "SetSubject", values, description }),

    selectEvent: (selectedEvent) => set({ selectedEvent }),
    setEventThreshold: (eventThreshold) => set({ eventThreshold }),
    dismissEventReport: () => set({ eventReport: null }),
  };

  /** Replace the trial's events as one edit. */
  async function setEvents(events: EventJson[], description: string): Promise<boolean> {
    return get().runCommand({ type: "SetEvents", events, description });
  }

  /** Select the event with this label and side at frame `index` (after an edit re-sorted them). */
  function selectEventAt(label: string, context: string, index: number): void {
    const events = get().trial?.meta.events ?? [];
    const i = events.findIndex((e) => e.label === label && e.context === context && e.index === index);
    set({ selectedEvent: i >= 0 ? i : null });
  }
});

declare global {
  interface Window {
    /** The editor's store, for end-to-end tests and the browser console (`__oml.getState()`). */
    __oml?: typeof useStore;
  }
}
if (typeof window !== "undefined") window.__oml = useStore;

/** Channel to highlight at ``frame``: the selected label's channel, or the selected unlabeled point. */
export function highlightedChannel(
  state: Pick<State, "trial" | "selectedLabel" | "selectedChannel">,
  frame: number,
): number {
  const { trial, selectedLabel, selectedChannel } = state;
  if (!trial) return -1;
  if (selectedLabel !== null) return channelOfLabel(trial, frame, selectedLabel);
  return selectedChannel ?? -1;
}
