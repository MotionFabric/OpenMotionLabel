/**
 * Links to a trial. A page address with `?open=` opens that trial of the data folder when the
 * page loads, optionally with a marker set, at a frame and with a marker selected:
 *
 *     ?open=S01/M0/walk01.c3d&markerset=pig_full&frame=120&marker=LKNE
 *
 * - `open`: the trial's path in the data folder, folders separated by `/`, as the Data panel
 *   lists it.
 * - `markerset`: a marker set's name, as `oml markersets` lists them. It applies when the trial
 *   opens, before any label is edited.
 * - `frame`: a frame number as the timeline shows it (the C3D file's own numbering).
 * - `marker`: a marker's label, selected as a click in the marker list selects it.
 *
 * Once the trial is open the address keeps only `open`, and follows each trial opened after it,
 * so reloading the page or a bookmark comes back to the trial.
 */

export interface TrialLink {
  open: string;
  markerset: string | null;
  frame: number | null;
  marker: string | null;
}

const LINK_KEYS = ["open", "markerset", "frame", "marker"] as const;

/** The link in a page's query string (`location.search`), or null without `open`. */
export function readLink(search: string): TrialLink | null {
  const params = new URLSearchParams(search);
  const open = (params.get("open") ?? "").trim().replace(/^\/+/, "");
  if (!open) return null;
  const frame = (params.get("frame") ?? "").trim();
  return {
    open,
    markerset: params.get("markerset")?.trim() || null,
    frame: /^-?\d+$/.test(frame) ? Number(frame) : null,
    marker: params.get("marker")?.trim() || null,
  };
}

/** The folder a trial's path is in: "" for the data folder itself. */
export function folderOf(path: string): string {
  const cut = path.lastIndexOf("/");
  return cut < 0 ? "" : path.slice(0, cut);
}

/** Like `encodeURIComponent`, but a path's slashes stay readable (a query may hold them). */
function encodePart(text: string): string {
  return encodeURIComponent(text).replace(/%2F/gi, "/");
}

/**
 * The query string `search` with `open` naming `path` (or no trial, for null), the other parts
 * of a link dropped, and every other parameter kept. "" when nothing is left.
 */
export function withOpen(search: string, path: string | null): string {
  const params = new URLSearchParams(search);
  for (const key of LINK_KEYS) params.delete(key);
  const parts = [...params].map(([key, value]) => `${encodePart(key)}=${encodePart(value)}`);
  if (path) parts.unshift(`open=${encodePart(path)}`);
  return parts.length ? `?${parts.join("&")}` : "";
}

/**
 * The index of `marker` among a trial's labels: the label itself, else the one it names after a
 * subject prefix (`LKNE` for `S01:LKNE`, or the other way round). -1 when there is none.
 */
export function labelIndex(labels: string[], marker: string): number {
  const exact = labels.indexOf(marker);
  if (exact >= 0) return exact;
  const bare = (label: string) => label.slice(label.lastIndexOf(":") + 1);
  const wanted = bare(marker);
  const matches = labels.flatMap((label, index) => (bare(label) === wanted ? [index] : []));
  return matches.length === 1 ? matches[0] : -1;
}
