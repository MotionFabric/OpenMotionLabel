import { beforeEach, describe, expect, it, vi } from "vitest";

import type { StatePayload, TrialMeta, Tracklets } from "./api/types";
import { folderOf, labelIndex, readLink, withOpen } from "./link";

describe("links to a trial", () => {
  it("read the trial, its marker set, its frame and its marker", () => {
    expect(readLink("?open=S01/M0/walk01.c3d&markerset=pig_full&frame=120&marker=LKNE")).toEqual({
      open: "S01/M0/walk01.c3d",
      markerset: "pig_full",
      frame: 120,
      marker: "LKNE",
    });
    expect(readLink("?open=%2FS01%2FS01%20Cal%2001.c3d")).toEqual({
      open: "S01/S01 Cal 01.c3d",
      markerset: null,
      frame: null,
      marker: null,
    });
  });

  it("need a trial, and take a whole frame number only", () => {
    expect(readLink("")).toBeNull();
    expect(readLink("?open=&frame=3")).toBeNull();
    expect(readLink("?markerset=pig_full")).toBeNull();
    expect(readLink("?open=a.c3d&frame=12.5")?.frame).toBeNull();
    expect(readLink("?open=a.c3d&frame=x")?.frame).toBeNull();
    expect(readLink("?open=a.c3d&frame=-3")?.frame).toBe(-3);
  });

  it("name the folder a trial is in", () => {
    expect(folderOf("S01/M0/walk01.c3d")).toBe("S01/M0");
    expect(folderOf("walk01.c3d")).toBe("");
  });

  it("leave the address naming the open trial, with the page's other parameters", () => {
    expect(withOpen("?open=a.c3d&frame=3&marker=LKNE&markerset=pig_full", "S01/M0/walk 02.c3d")).toBe(
      "?open=S01/M0/walk%2002.c3d",
    );
    expect(withOpen("?lang=en&open=a.c3d", "b.c3d")).toBe("?open=b.c3d&lang=en");
    expect(withOpen("?open=a.c3d", null)).toBe("");
    expect(withOpen("", "S01/a&b.c3d")).toBe("?open=S01/a%26b.c3d");
  });

  it("find a marker by its label, with or without a subject prefix", () => {
    expect(labelIndex(["LASI", "LKNE", "RKNE"], "LKNE")).toBe(1);
    expect(labelIndex(["S01:LASI", "S01:LKNE"], "LKNE")).toBe(1);
    expect(labelIndex(["LASI", "LKNE"], "S01:LKNE")).toBe(1);
    expect(labelIndex(["A:LKNE", "B:LKNE"], "LKNE")).toBe(-1); // two subjects: which one?
    expect(labelIndex(["LASI"], "LKNE")).toBe(-1);
  });
});

// A stand-in for the server that opens one trial: 5 frames numbered from 101, two labels.
const server = vi.hoisted(() => ({ opened: [] as string[], sets: [] as string[], fail: false, edited: false }));

const meta: TrialMeta = {
  id: "w",
  name: "walk01.c3d",
  path: "S01/M0/walk01.c3d",
  frames: 5,
  first_frame: 101,
  point_rate: 100,
  duration: 0.04,
  units: "mm",
  channels: [0, 1].map((index) => ({ index, source: index, label: `*${index}`, kind: 1 as const })),
  labels: ["LKNE", "RKNE"],
  events: [],
  subjects: [],
  marker_sets_declared: [],
  analog: { channels: 0, rate: 0 },
  force_plates: { used: 0 },
  markerset: "pig_lower",
  bounds: { min: [0, 0, 0], max: [1, 1, 1] },
  can_undo: false,
  project: { log: "walk01.oml.jsonl", pending: 0 },
};

const tracklets: Tracklets = {
  channel: [0, 1],
  f0: [0, 0],
  f1: [5, 5],
  label: [0, 1],
  source: [0, 1],
  deleted: [false, false],
};

const state: StatePayload = {
  version: 0,
  labels: meta.labels,
  tracklets,
  history: { can_undo: false, can_redo: false, undo: null, redo: null, edits: 0, dirty: false },
  project: { log: "walk01.oml.jsonl", base: "walk01.c3d", pending: 0, autosave_error: null },
  fills: { version: 0, samples: 0 },
  filter: { method: "none", cutoff: 6, order: 2 },
  events: [],
};

vi.mock("./api/client", () => ({
  ApiError: class ApiError extends Error {},
  authenticate: vi.fn(),
  api: {
    openTrial: async (path: string) => {
      server.opened.push(path);
      if (server.fail) throw new Error(`'${path}' is not a C3D file`);
      return { ...meta, can_undo: server.edited };
    },
    setMarkerset: async (_id: string, name: string) => {
      server.sets.push(name);
      return { ...meta, markerset: name };
    },
    points: async () => ({ data: new Float32Array(5 * 2 * 3).fill(1), shape: [5, 2, 3] }),
    state: async () => state,
    markerset: async () => {
      throw new Error("no marker sets here");
    },
  },
}));

const { useStore } = await import("./store");

describe("opening a link", () => {
  beforeEach(() => {
    server.opened = [];
    server.sets = [];
    server.fail = false;
    server.edited = false;
    useStore.setState({ trial: null, frame: 0, selectedLabel: null, selectedChannel: null, notice: null });
  });

  it("opens the trial with its marker set, at its frame, with its marker selected", async () => {
    await useStore.getState().openLink({ open: meta.path, markerset: "pig_full", frame: 103, marker: "RKNE" });
    expect(server.opened).toEqual([meta.path]);
    expect(server.sets).toEqual(["pig_full"]); // as the Info tab's choice, once the trial is open
    const now = useStore.getState();
    expect(now.trial?.meta.markerset).toBe("pig_full");
    expect(now.frame).toBe(2); // frame 103 of a trial that starts at 101
    expect(now.selectedLabel).toBe(1);
    expect(now.selectedChannel).toBe(1);
  });

  it("keeps the first or last frame for a frame outside the trial, and says when a marker isn't there", async () => {
    await useStore.getState().openLink({ open: meta.path, markerset: "pig_lower", frame: 9999, marker: "LHEE" });
    expect(server.opened).toEqual([meta.path]);
    expect(server.sets).toEqual([]); // it has that set already
    expect(useStore.getState().frame).toBe(4);
    expect(useStore.getState().selectedLabel).toBeNull();
    expect(useStore.getState().notice?.text).toBe("walk01.c3d has no marker labeled LHEE.");
  });

  it("leaves the marker set of a trial whose labels were edited", async () => {
    server.edited = true;
    await useStore.getState().openLink({ open: meta.path, markerset: "cgm24_full", frame: null, marker: null });
    expect(server.sets).toEqual([]);
    expect(useStore.getState().trial?.meta.markerset).toBe("pig_lower");
    expect(useStore.getState().notice?.text).toBe("walk01.c3d keeps its marker set: its labels were edited.");
  });

  it("says why a trial didn't open, and goes no further", async () => {
    server.fail = true;
    await useStore.getState().openLink({ open: "S01/nope.c3d", markerset: null, frame: 3, marker: "LKNE" });
    expect(useStore.getState().trial).toBeNull();
    expect(useStore.getState().notice).toEqual({ kind: "error", text: "'S01/nope.c3d' is not a C3D file" });
  });
});
