import { beforeEach, describe, expect, it, vi } from "vitest";

import type { CommandJson, EventJson, EventMeta, StatePayload, TrialMeta, Tracklets } from "./api/types";
import { makeTrialData } from "./data";

// A tiny stand-in for the server: Assign gives a channel's samples a label; undo/redo replay.
const server = vi.hoisted(() => {
  const state = {
    labels: [] as string[],
    tracklets: null as unknown as Tracklets,
    applied: [] as Tracklets[],
    undone: [] as Tracklets[],
    commands: [] as CommandJson[],
    fillVersion: 0,
    fillSamples: 0,
    requests: [] as Record<string, unknown>[],
    events: [] as EventMeta[],
  };
  // Events as the server returns them: frame numbers from times (first frame 1, 100 Hz).
  const asMeta = (e: EventJson): EventMeta => ({ ...e, frame: Math.round(e.time * 100) + 1, index: Math.round(e.time * 100) });
  const payload = (): StatePayload => ({
    version: state.applied.length,
    labels: state.labels,
    tracklets: state.tracklets,
    history: {
      can_undo: state.applied.length > 0,
      can_redo: state.undone.length > 0,
      undo: null,
      redo: null,
      edits: state.applied.length,
      dirty: state.applied.length > 0,
    },
    project: { log: "t.oml.jsonl", base: "t.c3d", pending: 0, autosave_error: null },
    fills: { version: state.fillVersion, samples: state.fillSamples },
    filter: { method: "none", cutoff: 6, order: 2 },
    events: state.events,
  });
  return {
    state,
    command: async (_id: string, command: CommandJson) => {
      state.commands.push(command);
      const label = state.labels.indexOf(command.label as string);
      state.applied.push(state.tracklets);
      state.undone = [];
      if (command.type === "SetEvents") {
        state.events = (command.events as EventJson[]).map(asMeta).sort((a, b) => a.time - b.time);
        return payload();
      }
      if (command.type === "ClearLabel") {
        state.tracklets = { ...state.tracklets, label: state.tracklets.label.map((l) => (l === label ? -1 : l)) };
        return payload();
      }
      const target = command.target as { channel: number };
      state.tracklets = {
        ...state.tracklets,
        label: state.tracklets.label.map((l, k) => (state.tracklets.channel[k] === target.channel ? label : l)),
      };
      return payload();
    },
    undo: async () => {
      state.undone.push(state.tracklets);
      state.tracklets = state.applied.pop() as Tracklets;
      return payload();
    },
    redo: async () => {
      state.applied.push(state.tracklets);
      state.tracklets = state.undone.pop() as Tracklets;
      return payload();
    },
    // Gap filling: label 0 gets a rigid fill in frames 2-3.
    previewFill: async (_id: string, body: Record<string, unknown>) => {
      state.requests.push({ preview: body });
      return {
        label: body.label as string,
        f0: body.f0 as number,
        f1: body.f1 as number,
        kind: "inside" as const,
        options: [
          { method: "rigid" as const, donors: ["RASI", "LPSI"], error: 0.8, tests: 4, reason: "", xyz: [1, 2, 3, 4, 5, 6] },
          { method: "spline" as const, donors: [], error: 2.5, tests: 4, reason: "", xyz: [0, 0, 0, 0, 0, 0] },
        ],
        choice: "rigid" as const,
        reason: "",
      };
    },
    fill: async (_id: string, body: Record<string, unknown>) => {
      state.requests.push({ fill: body });
      state.fillVersion += 1;
      state.fillSamples = 2;
      return {
        ...payload(),
        fill_report: { gaps: 1, filled: 1, frames: 2, methods: { rigid: 1 }, skipped: [], seconds: 0.01 },
      };
    },
    detectEvents: async (_id: string, body: Record<string, unknown>) => {
      state.requests.push({ detect: body });
      state.events = [
        asMeta({ label: "Foot Strike", context: "Left", time: 0.01, subject: "S", description: "", icon_id: 1, generic_flag: 0 }),
      ];
      return {
        ...payload(),
        event_report: { plate: 1, markers: 0, kept: 0, contacts: [], warnings: [] },
      };
    },
    pycgm2Status: async () => ({
      available: false,
      reason: "pyCGM2 was not found.",
      source: null,
      command: null,
      tried: [],
      info: null,
      tested: false,
      setup: "pyCGM2 needs BTK…",
    }),
    cgmCheck: async (_id: string, body: Record<string, unknown>) => {
      state.requests.push({ cgm: body });
      return { model: body.model, static: "S01 Cal 01.c3d", moving: true, calibration: { anomalies: null }, fit: null, outputs: [] };
    },
    fills: async () => ({
      version: state.fillVersion,
      runs: [{ label: 0, f0: 2, f1: 4, method: "rigid" as const, error: 0.8, xyz: [1, 2, 3, 4, 5, 6] }],
    }),
  };
});

vi.mock("./api/client", () => ({
  ApiError: class ApiError extends Error {},
  authenticate: vi.fn(),
  api: {
    command: server.command,
    undo: server.undo,
    redo: server.redo,
    previewFill: server.previewFill,
    fill: server.fill,
    fills: server.fills,
    detectEvents: server.detectEvents,
    pycgm2Status: server.pycgm2Status,
    cgmCheck: server.cgmCheck,
  },
}));

// Browser storage, with the lock preference a viewer chose earlier.
const storage = new Map<string, string>([["oml.lockLabel", "1"]]);
vi.stubGlobal("localStorage", {
  getItem: (key: string) => storage.get(key) ?? null,
  setItem: (key: string, value: string) => void storage.set(key, value),
});

const { useStore } = await import("./store");
const lockedAtStart = useStore.getState().lockLabel;

// 2 frames, 3 unlabeled channels, labels LASI RASI LPSI.
const tracklets: Tracklets = {
  channel: [0, 1, 2],
  f0: [0, 0, 0],
  f1: [2, 2, 2],
  label: [-1, -1, -1],
  source: [0, 0, 0],
  deleted: [false, false, false],
};

const meta = {
  id: "t",
  name: "t.c3d",
  path: "t.c3d",
  frames: 2,
  first_frame: 1,
  point_rate: 100,
  duration: 0.01,
  units: "mm",
  channels: [0, 1, 2].map((index) => ({ index, source: index, label: `*${index}`, kind: 1 as const })),
  labels: ["LASI", "RASI", "LPSI"],
  events: [],
  subjects: [],
  marker_sets_declared: [],
  analog: { channels: 0, rate: 0 },
  force_plates: { used: 0 },
  markerset: "pig_lower",
  bounds: { min: [0, 0, 0], max: [1, 1, 1] },
  can_undo: false,
  project: { log: "t.oml.jsonl", pending: 0 },
} satisfies TrialMeta;

beforeEach(() => {
  Object.assign(server.state, {
    labels: meta.labels,
    tracklets,
    applied: [],
    undone: [],
    commands: [],
    fillVersion: 0,
    fillSamples: 0,
    requests: [],
    events: [],
  });
  useStore.setState({
    trial: makeTrialData(meta, new Float32Array(2 * 3 * 3).fill(1), tracklets),
    frame: 0,
    labelOrder: [0, 1, 2],
    autoSkip: new Set(),
    extent: "trajectory",
    range: null,
    editing: false,
    lockLabel: false,
    labelTrail: [],
    redoTrail: [],
    history: { can_undo: false, can_redo: false, undo: null, redo: null, edits: 0, dirty: false },
  });
  useStore.getState().armLabel(0);
});

const armed = () => {
  const { armedLabel, trial } = useStore.getState();
  return armedLabel === null ? null : trial?.meta.labels[armedLabel];
};

describe("click-to-label", () => {
  it("labels the clicked trajectory and moves on to the next missing label", async () => {
    await useStore.getState().clickChannel(2);
    expect(server.state.commands[0]).toEqual({
      type: "Assign",
      label: "LASI",
      target: { channel: 2, f0: 0, f1: 2, extent: "range" },
      on_conflict: "steal",
      source: 1,
    });
    expect(armed()).toBe("RASI");
    await useStore.getState().clickChannel(0);
    await useStore.getState().clickChannel(1);
    expect(armed()).toBeNull(); // every label has a marker now
    expect(useStore.getState().selectedLabel).toBe(2); // the last one labeled stays selected
  });

  it("goes back to the label an undo took back, and on again after redo", async () => {
    await useStore.getState().clickChannel(2); // LASI
    await useStore.getState().clickChannel(0); // RASI
    expect(armed()).toBe("LPSI");
    await useStore.getState().undo();
    expect(armed()).toBe("RASI");
    await useStore.getState().undo();
    expect(armed()).toBe("LASI");
    await useStore.getState().redo();
    expect(armed()).toBe("RASI");
    // A new edit drops the redo steps, here and on the server.
    await useStore.getState().clickChannel(1);
    expect(useStore.getState().redoTrail).toEqual([]);
    expect(armed()).toBe("LPSI");
  });

  it("keeps the armed label after each click when the label is locked", async () => {
    useStore.getState().setLockLabel(true);
    await useStore.getState().clickChannel(2);
    expect(armed()).toBe("LASI");
    expect(useStore.getState().selectedChannel).toBe(2);
    await useStore.getState().clickChannel(0); // another piece of the same marker
    expect(armed()).toBe("LASI");
    expect(server.state.commands.map((c) => [c.label, (c.target as { channel: number }).channel])).toEqual([
      ["LASI", 2],
      ["LASI", 0],
    ]);
    await useStore.getState().undo();
    expect(armed()).toBe("LASI");
    await useStore.getState().redo();
    expect(armed()).toBe("LASI"); // redo does not move on either
    useStore.getState().setLockLabel(false);
    await useStore.getState().clickChannel(1);
    expect(armed()).toBe("RASI");
  });

  it("remembers the lock in browser storage", () => {
    expect(lockedAtStart).toBe(true);
    useStore.getState().setLockLabel(false);
    expect(storage.get("oml.lockLabel")).toBe("0");
    useStore.getState().setLockLabel(true);
    expect(storage.get("oml.lockLabel")).toBe("1");
  });

  it("removes a label from the whole trial", async () => {
    await useStore.getState().clickChannel(2); // LASI on channel 2
    await useStore.getState().clearLabel(0);
    expect(server.state.commands.at(-1)).toEqual({ type: "ClearLabel", label: "LASI" });
    expect(useStore.getState().trial?.coverage[0]).toBe(0);
    expect(useStore.getState().notice?.text).toMatch(/^Removed LASI from 2 frames/);
  });

  it("starts with edits applying to the piece between gaps", () => {
    expect(useStore.getInitialState().extent).toBe("piece");
  });

  it("labels the current frame only", async () => {
    useStore.setState({ extent: "frame", frame: 1 });
    await useStore.getState().clickChannel(2);
    expect(server.state.commands[0].target).toEqual({ channel: 2, f0: 1, f1: 2, extent: "range" });
  });

  it("selects instead of labeling when no label is armed", async () => {
    useStore.getState().armLabel(null);
    await useStore.getState().clickChannel(1);
    expect(server.state.commands).toEqual([]);
    expect(useStore.getState().selectedChannel).toBe(1);
  });
});

describe("gap filling", () => {
  // 6 frames; channel 0 is LASI except in frames 2-3, where it is missing.
  const gapped: Tracklets = {
    channel: [0, 0],
    f0: [0, 4],
    f1: [2, 6],
    label: [0, 0],
    source: [3, 3],
    deleted: [false, false],
  };

  beforeEach(() => {
    const points = new Float32Array(6 * 3 * 3).fill(1);
    points.fill(Number.NaN, (2 * 3 + 0) * 3, (2 * 3 + 0) * 3 + 3);
    points.fill(Number.NaN, (3 * 3 + 0) * 3, (3 * 3 + 0) * 3 + 3);
    server.state.tracklets = gapped;
    useStore.setState({
      trial: makeTrialData({ ...meta, frames: 6 }, points, gapped),
      frame: 0,
      armedLabel: null,
      selectedLabel: null,
      selectedGap: null,
      gapPreview: null,
      rightTab: "graphs",
    });
  });

  it("previews a gap, fills it with the chosen method and loads the fill", async () => {
    await useStore.getState().selectGap({ label: 0, f0: 2, f1: 4 });
    expect(server.state.requests[0]).toEqual({ preview: { label: "LASI", f0: 2, f1: 4 } });
    const state = useStore.getState();
    expect(state.frame).toBe(3);
    expect(state.selectedLabel).toBe(0);
    expect(state.previewMethod).toBe("rigid");
    await useStore.getState().fillGap("rigid");
    expect(server.state.requests[1]).toEqual({ fill: { label: "LASI", f0: 2, f1: 4, method: "rigid" } });
    await vi.waitFor(() => expect(useStore.getState().trial?.fills.version).toBe(1));
    const trial = useStore.getState().trial;
    expect(trial?.fills.tracks.get(0)?.xyz.slice(6, 9)).toEqual(new Float32Array([1, 2, 3]));
    expect(trial?.fillCoverage[0]).toBeCloseTo(2 / 6);
    expect(useStore.getState().selectedGap).toEqual({ label: 0, f0: 2, f1: 4 }); // still the same gap
  });

  it("fills every gap with the chosen options and keeps the report", async () => {
    useStore.getState().setFillOptions({ maxLength: 20, maxError: 3 });
    await useStore.getState().fillAll();
    expect(server.state.requests[0]).toEqual({
      fill: { method: "auto", max_length: 20, max_error: 3, edges: false },
    });
    expect(useStore.getState().fillReport?.filled).toBe(1);
  });

  it("jumps to the next open gap", () => {
    useStore.getState().nextGap(1);
    expect(useStore.getState().rightTab).toBe("gaps");
    expect(useStore.getState().selectedGap).toEqual({ label: 0, f0: 2, f1: 4 });
  });

  it("sets the filter as an edit", async () => {
    await useStore.getState().setFilter({ method: "butterworth", cutoff: 8, order: 2 });
    expect(server.state.commands.at(-1)).toEqual({ type: "SetFilter", method: "butterworth", cutoff: 8, order: 2 });
  });
});

describe("events", () => {
  beforeEach(() => {
    useStore.setState({ frame: 1, selectedEvent: null, eventReport: null, trial: makeTrialData(meta, new Float32Array(2 * 3 * 3).fill(1), tracklets) });
  });

  const sent = () => server.state.commands.at(-1) as { type: string; events: EventJson[]; description: string };

  it("adds an event at the current frame, the way Nexus writes it", async () => {
    await useStore.getState().addEvent("Foot Strike", "Left");
    expect(sent().type).toBe("SetEvents");
    expect(sent().events).toEqual([
      {
        label: "Foot Strike",
        context: "Left",
        time: 0.01,
        subject: "",
        description: "The instant the heel strikes the ground",
        icon_id: 1,
        generic_flag: 0,
      },
    ]);
    expect(sent().description).toBe("Add Left Foot Strike");
    expect(useStore.getState().selectedEvent).toBe(0);
    // the same event twice at one frame is refused
    await useStore.getState().addEvent("Foot Strike", "Left");
    expect(server.state.commands).toHaveLength(1);
  });

  it("moves and deletes an event", async () => {
    await useStore.getState().addEvent("Foot Off", "Right");
    await useStore.getState().moveEvent(0, 0);
    expect(sent().events[0].time).toBe(0);
    expect(useStore.getState().trial?.meta.events[0].index).toBe(0);
    expect(useStore.getState().selectedEvent).toBe(0);
    await useStore.getState().deleteEvent(0);
    expect(sent().events).toEqual([]);
    expect(useStore.getState().selectedEvent).toBeNull();
  });

  it("detects events with the chosen plate threshold", async () => {
    useStore.getState().setEventThreshold(30);
    await useStore.getState().detectEvents();
    expect(server.state.requests.at(-1)).toEqual({ detect: { threshold: 30 } });
    expect(useStore.getState().trial?.meta.events).toHaveLength(1);
    expect(useStore.getState().eventReport?.plate).toBe(1);
  });
});

describe("pyCGM2", () => {
  it("loads the status, and works without pyCGM2", async () => {
    await useStore.getState().loadPycgm2();
    const status = useStore.getState().pycgm2;
    expect(status?.available).toBe(false);
    expect(status?.setup).toMatch(/BTK/);
  });

  it("checks with a CGM and keeps the report", async () => {
    await useStore.getState().cgmCheck("CGM2.4");
    expect(server.state.requests.at(-1)).toEqual({ cgm: { model: "CGM2.4" } });
    expect(useStore.getState().cgmReport?.static).toBe("S01 Cal 01.c3d");
    expect(useStore.getState().cgmBusy).toBeNull();
  });

  it("saves the subject's measurements as an edit", async () => {
    await useStore.getState().setSubject({ Bodymass: 72, Height: 1750 }, "Measured");
    expect(server.state.commands.at(-1)).toEqual({ type: "SetSubject", values: { Bodymass: 72, Height: 1750 }, description: "Measured" });
  });
});
