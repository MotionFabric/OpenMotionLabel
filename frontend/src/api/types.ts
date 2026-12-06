// JSON shapes returned by the local server (src/openmotionlabel/server/app.py).

export interface MarkerSetSummary {
  name: string;
  title: string;
  markers: number;
}

export interface Info {
  version: string;
  root: string;
  root_name: string;
  markersets: MarkerSetSummary[];
  /** Whether uploads are allowed (the server.uploads setting), and the largest file one may send. */
  uploads: { enabled: boolean; max_bytes: number };
  /** Whether pyCGM2 may be used (the pycgm2.enabled setting); when not, the CGM tab is hidden. */
  pycgm2: { enabled: boolean };
}

/** What the server stored for one uploaded file. */
export interface UploadResult {
  path: string;
  folder: string;
  name: string;
  size: number;
  replaced: boolean;
  info: FileInfo;
}

export type FileStatus = "empty" | "unlabeled" | "partial" | "labeled";

export interface FileInfo {
  points: number;
  frames: number;
  first_frame: number;
  last_frame: number;
  point_rate: number;
  duration: number;
  analog_channels: number;
  analog_rate: number;
  markers: number;
  unlabeled: number;
  model_outputs: number;
  status: FileStatus;
  events: number;
  event_summary: Record<string, number>;
  subjects: string[];
  marker_sets: string[];
  force_plates: number;
  force_plate_types: number[];
}

export interface FileEntry {
  name: string;
  path: string;
  size: number;
  modified: number;
  has_log?: boolean;
  info?: FileInfo;
  error?: string;
}

export interface FolderListing {
  path: string;
  name: string;
  parent: string | null;
  folders: { name: string; path: string }[];
  files: FileEntry[];
}

export type ChannelKind = 0 | 1 | 2; // marker, unlabeled, model output

export interface ChannelMeta {
  index: number;
  source: number;
  label: string;
  kind: ChannelKind;
}

export interface EventMeta {
  label: string;
  context: string;
  /** Seconds, as in the C3D EVENT group. */
  time: number;
  /** 1-based C3D frame number. */
  frame: number;
  /** Frame index (0 = the trial's first frame). */
  index: number;
  subject?: string;
  description?: string;
  icon_id?: number;
  generic_flag?: number;
}

/** An event as the SetEvents command takes it. */
export interface EventJson {
  label: string;
  context: string;
  time: number;
  subject: string;
  description: string;
  icon_id: number;
  generic_flag: number;
}

/** Whether pyCGM2 can be used (GET /pycgm2), and if not, why and how to set it up. */
export interface PyCGM2Status {
  available: boolean;
  reason: string;
  source: string | null;
  command: string[] | null;
  tried: string[];
  info: {
    python: string;
    platform: string;
    pycgm2: string | null;
    pycgm2_path: string | null;
    error: string | null;
    path_fixes: string[];
    packages: Record<string, string | null>;
    /** What pyCGM2 uses as BTK: OpenMotionLabel's layer over ezc3d, or BTK itself. */
    btk?: { implementation: "ezc3d" | "btk"; version: string | null; ezc3d: string | null } | null;
  } | null;
  /** The pyCGM2 version is one the bridge was tested with. */
  tested: boolean;
  /** How to set pyCGM2 up on this system. */
  setup: string;
}

export type CGMModel = "CGM1.0" | "CGM1.1" | "CGM2.1" | "CGM2.2" | "CGM2.3" | "CGM2.4" | "CGM2.5";

/** What Check with CGM found (POST /cgm/check). */
export interface CGMReport {
  model: CGMModel;
  static: string;
  moving: boolean;
  /** pyCGM2's anomaly report, and the errors it logged and carried on after (an OpenSim
   * inverse kinematics that failed, for instance: the angles are then computed without it). */
  calibration: { anomalies: unknown; errors?: string[] };
  fit: { anomalies: unknown; errors?: string[] } | null;
  outputs: { name: string; min: number[]; max: number[]; frames: number }[];
}

export interface SubjectInfo {
  values: Record<string, number>;
  sources: { kind: "c3d" | "vsk" | "mp"; name: string; values: Record<string, number> }[];
}

/** What event detection found (POST /events/detect). */
export interface EventReport {
  plate: number;
  markers: number;
  /** Other events (not foot strikes or foot offs), kept as they were. */
  kept: number;
  contacts: {
    plate: number;
    side: "Left" | "Right" | null;
    start: number | null;
    stop: number | null;
    clean: boolean;
    reason: string;
  }[];
  warnings: string[];
}

export type Vec3 = [number, number, number];

export interface TrialMeta {
  id: string;
  name: string;
  path: string;
  frames: number;
  first_frame: number;
  point_rate: number;
  duration: number;
  units: string;
  channels: ChannelMeta[];
  labels: string[];
  events: EventMeta[];
  subjects: string[];
  marker_sets_declared: string[];
  analog: { channels: number; rate: number };
  force_plates: { used: number };
  markerset: string;
  bounds: { min: Vec3; max: Vec3 };
  can_undo: boolean;
  project: { log: string; pending: number };
}

export interface HistoryInfo {
  can_undo: boolean;
  can_redo: boolean;
  undo: string | null;
  redo: string | null;
  edits: number;
  /** The labels differ from the last save (or from the file as opened). */
  dirty: boolean;
}

export interface ProjectInfo {
  log: string;
  /** The file the edits start from: the trial, or the original a save wrote over (.orig). */
  base: string;
  pending: number;
  autosave_error: string | null;
}

/** What the server returns after every edit. */
export interface StatePayload {
  version: number;
  labels: string[];
  tracklets: Tracklets;
  history: HistoryInfo;
  project: ProjectInfo;
  /** Gap fills: a new version means they changed (GET /fills has them). */
  fills: { version: number; samples: number };
  filter: FilterRecipe;
  events: EventMeta[];
  /** The subject's measurements (canonical names: Bodymass in kg, lengths in mm). */
  subject?: Record<string, number>;
  report?: AutoLabelReport;
  fill_report?: FillReport;
  event_report?: EventReport;
}

export type FillMethod = "spline" | "woltring" | "pattern" | "rigid" | "regression";
export type FilterMethod = "none" | "butterworth" | "spline";

/** How the markers are filtered when the trial is saved. */
export interface FilterRecipe {
  method: FilterMethod;
  /** Butterworth cutoff (Hz). */
  cutoff: number;
  /** Butterworth design order (zero lag doubles it). */
  order: number;
}

/** Frames [f0, f1) of a label filled the same way; xyz holds 3 values per frame. */
export interface FillRun {
  label: number;
  f0: number;
  f1: number;
  method: FillMethod | "other";
  /** Expected error (mm), null when unknown. */
  error: number | null;
  xyz: number[];
}

export interface FillsPayload {
  version: number;
  runs: FillRun[];
}

/** One way to fill a gap (POST /fill/preview). */
export interface FillOptionJson {
  method: FillMethod;
  donors: string[];
  /** Expected error (mm, RMS), from the same fill tried near the gap; null if untested. */
  error: number | null;
  tests: number;
  /** Why the method cannot fill this gap. */
  reason: string;
  /** Filled positions, 3 values per frame of the gap; null if the method cannot fill it. */
  xyz: number[] | null;
}

export interface FillPlanJson {
  label: string;
  f0: number;
  f1: number;
  kind: "inside" | "start" | "end";
  options: FillOptionJson[];
  /** The method "auto" picks, null when none fits. */
  choice: FillMethod | null;
  reason: string;
}

export interface FillReport {
  gaps: number;
  filled: number;
  frames: number;
  methods: Partial<Record<FillMethod, number>>;
  mean_error?: number | null;
  skipped: { label: string; f0: number; f1: number; reason: string }[];
  seconds: number;
}

export interface FillRequest {
  label?: string;
  f0?: number;
  f1?: number;
  method?: FillMethod | "auto";
  donors?: string[] | null;
  labels?: string[] | null;
  max_length?: number | null;
  max_error?: number | null;
  edges?: boolean;
}

export interface SaveOptions {
  path?: string | null;
  overwrite?: boolean;
  prefixes?: "auto" | "none" | "subject";
  unlabeled?: "keep" | "drop";
  model_outputs?: "keep" | "drop";
  /** Filter the markers as the trial's filter recipe says (default true). */
  filter?: boolean;
}

export interface SaveResult {
  path: string;
  backup: string | null;
  log: string;
  channels: number;
}

export type CommandJson = Record<string, unknown>;

export interface Tracklets {
  channel: number[];
  f0: number[];
  f1: number[];
  label: number[];
  source: number[];
  deleted: boolean[];
  /** Auto-labeler confidence (0-1), null when not set. */
  conf?: (number | null)[];
  /** Why an unlabeled piece is thought not to be a marker (0 none, 1 background, ...). */
  ghost?: number[];
}

/** What the static auto-labeler did (POST /autolabel). */
export interface AutoLabelReport {
  /** "static": a still trial, fitted to the template; "dynamic": a moving one. */
  kind?: "static" | "dynamic";
  markers: number;
  expected: number;
  labeled: string[];
  missing: string[];
  uncertain: string[];
  mode: "keep" | "relabel";
  warnings: string[];
  seconds: number;
  ghosts: Record<string, number>;
  // static trials
  confidence?: Record<string, number>;
  heading?: number;
  height?: number;
  variant?: string;
  template?: "default" | "learned" | "subject";
  template_trials?: number;
  clusters?: number;
  pins?: number;
  margin?: number | null;
  // moving trials
  /** The subject's static the labels follow (file name), null when none was found. */
  static?: string | null;
  /** The same, relative to the data folder. */
  static_rel?: string;
  /** Edits of the static replayed from its log (labeled here, maybe not saved yet). */
  static_edits?: number;
  /** Share of frames each marker is labeled in. */
  coverage?: Record<string, number>;
  /** Samples of trajectories that stay unlabeled and look like markers. */
  unlabeled_samples?: number;
  frames?: number;
  pieces?: number;
}

export interface PlateMeta {
  index: number;
  type: number;
  corners: Vec3[];
  center: Vec3;
  normal: Vec3;
  display_sign: number;
  has_data: boolean;
}

export interface ForcePlatesMeta {
  threshold: number;
  warnings: string[];
  fields: string[];
  plates: PlateMeta[];
}

export interface MarkerDef {
  name: string;
  segment: string | null;
  side: "L" | "R" | "C";
  mirror: string | null;
  asym: boolean;
  static_only: boolean;
  optional: boolean;
  aliases: string[];
  description: string;
}

export interface MarkerSetDef {
  name: string;
  description: string;
  segments: { name: string; parent: string | null }[];
  clusters: { name: string; markers: string[] }[];
  markers: MarkerDef[];
  sticks: [string, string][];
}

export interface BinaryArray {
  data: Float32Array;
  shape: number[];
}
