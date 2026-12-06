import type {
  BinaryArray,
  CGMModel,
  CGMReport,
  CommandJson,
  FillPlanJson,
  FillRequest,
  FillsPayload,
  FilterRecipe,
  FolderListing,
  ForcePlatesMeta,
  Info,
  MarkerSetDef,
  PyCGM2Status,
  SaveOptions,
  SaveResult,
  StatePayload,
  SubjectInfo,
  TrialMeta,
  Tracklets,
  UploadResult,
} from "./types";

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

// Every URL here is relative ("api/…", never "/api/…"): it resolves against the page, so the
// same build works at / and under any path prefix that a reverse proxy strips.

async function call(path: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(path, { credentials: "same-origin", ...init });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // not JSON: keep the status text
    }
    throw new ApiError(response.status, detail);
  }
  return response;
}

async function getJson<T>(path: string): Promise<T> {
  return (await call(path)).json() as Promise<T>;
}

async function sendJson<T>(method: string, path: string, body: unknown): Promise<T> {
  const response = await call(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return response.json() as Promise<T>;
}

async function getBinary(path: string): Promise<BinaryArray> {
  const response = await call(path);
  const shape = (response.headers.get("X-OML-Shape") ?? "")
    .split(",")
    .filter(Boolean)
    .map(Number);
  return { data: new Float32Array(await response.arrayBuffer()), shape };
}

/** Where an uploaded file goes: `<subject>/<session>/<file name>`. */
export interface UploadTarget {
  subject: string;
  session: string;
  /** Replace a file of the same name. */
  overwrite: boolean;
}

/** Send one C3D file to the server, reporting progress (0 to 1) as it goes. */
export function uploadFile(
  file: File,
  target: UploadTarget,
  onProgress?: (fraction: number) => void,
): Promise<UploadResult> {
  const query = new URLSearchParams({
    subject: target.subject,
    session: target.session,
    name: file.name,
    overwrite: target.overwrite ? "true" : "false",
  });
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", `api/uploads?${query.toString()}`);
    request.setRequestHeader("Content-Type", "application/octet-stream");
    request.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) onProgress(event.loaded / event.total);
    };
    request.onload = () => {
      let body: unknown = null;
      try {
        body = JSON.parse(request.responseText);
      } catch {
        // not JSON (a proxy's error page, for instance)
      }
      if (request.status >= 200 && request.status < 300) {
        resolve(body as UploadResult);
        return;
      }
      const detail = (body as { detail?: unknown } | null)?.detail;
      reject(new ApiError(request.status, typeof detail === "string" ? detail : request.statusText || "upload failed"));
    };
    request.onerror = () => reject(new ApiError(0, "the connection to the server failed"));
    request.send(file);
  });
}

/** Exchange the `?token=` from the launch URL for a session cookie, then drop it from the URL. */
export async function authenticate(): Promise<void> {
  const params = new URLSearchParams(window.location.search);
  const token = params.get("token");
  if (!token) return;
  await call("api/auth", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token }),
  });
  params.delete("token");
  const rest = params.toString();
  window.history.replaceState(null, "", `${window.location.pathname}${rest ? `?${rest}` : ""}${window.location.hash}`);
}

const trial = (id: string) => `api/trials/${encodeURIComponent(id)}`;

export const api = {
  info: () => getJson<Info>("api/info"),
  files: (dir: string) => getJson<FolderListing>(`api/files?dir=${encodeURIComponent(dir)}`),
  openTrial: (path: string, markerset?: string) =>
    sendJson<TrialMeta>("POST", "api/trials", { path, markerset: markerset ?? null }),
  setMarkerset: (id: string, name: string) => sendJson<TrialMeta>("PUT", `${trial(id)}/markerset`, { name }),
  points: (id: string) => getBinary(`${trial(id)}/points`),
  tracklets: (id: string) => getJson<Tracklets>(`${trial(id)}/tracklets`),
  forcePlates: (id: string) => getJson<ForcePlatesMeta>(`${trial(id)}/forceplates`),
  forcePlateData: (id: string) => getBinary(`${trial(id)}/forceplates/data`),
  markerset: (name: string) => getJson<MarkerSetDef>(`api/markersets/${encodeURIComponent(name)}`),
  state: (id: string) => getJson<StatePayload>(`${trial(id)}/state`),
  command: (id: string, command: CommandJson) => sendJson<StatePayload>("POST", `${trial(id)}/commands`, { command }),
  undo: (id: string) => sendJson<StatePayload>("POST", `${trial(id)}/undo`, {}),
  redo: (id: string) => sendJson<StatePayload>("POST", `${trial(id)}/redo`, {}),
  restore: (id: string) => sendJson<StatePayload>("POST", `${trial(id)}/project/restore`, {}),
  discard: (id: string) => sendJson<StatePayload>("POST", `${trial(id)}/project/discard`, {}),
  save: (id: string, options: SaveOptions) => sendJson<SaveResult>("POST", `${trial(id)}/save`, options),
  autolabel: (id: string, body: { mode: "keep" | "relabel"; avoid_heading?: number | null }) =>
    sendJson<StatePayload>("POST", `${trial(id)}/autolabel`, body),
  pycgm2Status: (refresh = false) => getJson<PyCGM2Status>(`api/pycgm2${refresh ? "?refresh=true" : ""}`),
  cgmCheck: (id: string, body: { model: CGMModel; static?: string | null }) =>
    sendJson<CGMReport>("POST", `${trial(id)}/cgm/check`, body),
  cgmFill: (id: string, method: "kalman" | "pca") => sendJson<StatePayload>("POST", `${trial(id)}/cgm/fill`, { method }),
  cgmEvents: (id: string, method: "oconnor" | "intellevent") =>
    sendJson<StatePayload>("POST", `${trial(id)}/cgm/events`, { method }),
  subject: (id: string) => getJson<SubjectInfo>(`${trial(id)}/subject`),
  detectEvents: (id: string, body: { threshold: number }) =>
    sendJson<StatePayload>("POST", `${trial(id)}/events/detect`, body),
  fills: (id: string) => getJson<FillsPayload>(`${trial(id)}/fills`),
  previewFill: (id: string, body: { label: string; f0: number; f1: number; method?: string; donors?: string[] | null }) =>
    sendJson<FillPlanJson>("POST", `${trial(id)}/fill/preview`, body),
  fill: (id: string, body: FillRequest) => sendJson<StatePayload>("POST", `${trial(id)}/fill`, body),
  /** A label's positions (with its fills), filtered by `recipe` (default: the trial's own). */
  filtered: (id: string, label: string, recipe?: FilterRecipe) => {
    const params = new URLSearchParams({ label });
    if (recipe) {
      params.set("method", recipe.method);
      params.set("cutoff", String(recipe.cutoff));
      params.set("order", String(recipe.order));
    }
    return getBinary(`${trial(id)}/filtered?${params}`);
  },
};
