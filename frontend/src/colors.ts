import type { MarkerSetDef } from "./api/types";

// Vicon convention: left red, right green; centre markers blue.
export const COLORS = {
  left: "#ff6b6b",
  right: "#51cf66",
  center: "#4dabf7",
  other: "#22b8cf",
  unlabeled: "#c8ccd2",
  selected: "#ffd43b",
  stick: "#7d8796",
  trail: "#ffd43b",
  grf: "#fcc419",
  plate: "#5c6b80",
  filtered: "#ffd43b",
  axis: ["#ff6b6b", "#51cf66", "#4dabf7"] as const,
};

export function sideOf(name: string, markerset: MarkerSetDef | null): "L" | "R" | "C" | null {
  const marker = markerset?.markers.find((m) => m.name === name);
  if (marker) return marker.side;
  if (/^L[A-Z]/.test(name)) return "L";
  if (/^R[A-Z]/.test(name)) return "R";
  return null;
}

export function labelColors(labels: string[], markerset: MarkerSetDef | null): string[] {
  return labels.map((name) => {
    const side = sideOf(name, markerset);
    if (side === "L") return COLORS.left;
    if (side === "R") return COLORS.right;
    if (side === "C") return COLORS.center;
    return COLORS.other;
  });
}
