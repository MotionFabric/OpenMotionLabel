import { describe, expect, it } from "vitest";

import { formatSize, nameProblem, sessionOf } from "./upload";

describe("nameProblem", () => {
  it("accepts ordinary subject and session names", () => {
    for (const name of ["S001", "M0", "Patiënt 3 (M6)", "  S01  ", "2026-11-26"]) {
      expect(nameProblem(name, "subject")).toBeNull();
    }
  });

  it("refuses what the server refuses", () => {
    for (const name of ["", "   ", "../x", "a/b", "a\\b", ".hidden", "..", "CON", "nul.txt", "x:y", "end.", "tab\there", "x".repeat(65)]) {
      expect(nameProblem(name, "subject")).not.toBeNull();
    }
  });
});

describe("sessionOf", () => {
  it("finds the subject and session of the folder being browsed", () => {
    expect(sessionOf("")).toEqual({ subject: "", session: "" });
    expect(sessionOf("S01")).toEqual({ subject: "S01", session: "" });
    expect(sessionOf("S01/M0")).toEqual({ subject: "S01", session: "M0" });
  });

  it("does not guess from deeper folders", () => {
    expect(sessionOf("S01/M0/gait")).toEqual({ subject: "", session: "" });
    expect(sessionOf("Patients/S047/M6/gait")).toEqual({ subject: "", session: "" });
  });
});

describe("formatSize", () => {
  it("shows bytes, kB and MB", () => {
    expect(formatSize(512)).toBe("512 B");
    expect(formatSize(1_700_000)).toBe("1.7 MB");
    expect(formatSize(26_700)).toBe("27 kB");
  });
});
