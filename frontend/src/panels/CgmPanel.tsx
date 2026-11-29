import { useEffect, useMemo, useState } from "react";

import { api } from "../api/client";
import type { CGMModel, SubjectInfo } from "../api/types";
import { useStore } from "../store";

const MODELS: CGMModel[] = ["CGM1.0", "CGM1.1", "CGM2.1", "CGM2.2", "CGM2.3", "CGM2.4", "CGM2.5"];

/** The measurements pyCGM2 needs to calibrate a CGM, with their units. */
const MEASUREMENTS: [string, string][] = [
  ["Bodymass", "kg"],
  ["Height", "mm"],
  ["LeftLegLength", "mm"],
  ["RightLegLength", "mm"],
  ["LeftKneeWidth", "mm"],
  ["RightKneeWidth", "mm"],
  ["LeftAnkleWidth", "mm"],
  ["RightAnkleWidth", "mm"],
  ["LeftSoleDelta", "mm"],
  ["RightSoleDelta", "mm"],
  ["InterAsisDistance", "mm"],
  ["LeftShoulderOffset", "mm"],
  ["RightShoulderOffset", "mm"],
  ["LeftElbowWidth", "mm"],
  ["RightElbowWidth", "mm"],
  ["LeftWristWidth", "mm"],
  ["RightWristWidth", "mm"],
  ["LeftHandThickness", "mm"],
  ["RightHandThickness", "mm"],
];

function words(name: string): string {
  return name.replace(/([a-z])([A-Z])/g, "$1 $2").replace("Bodymass", "Body mass");
}

/** Whether pyCGM2 is there; if not, why and how to set it up. */
function Status() {
  const status = useStore((s) => s.pycgm2);
  const loading = useStore((s) => s.pycgm2Loading);
  const load = useStore((s) => s.loadPycgm2);
  if (!status) return <p className="hint">{loading ? "Looking for pyCGM2…" : "pyCGM2 has not been looked for yet."}</p>;
  const info = status.info;
  return (
    <section className="gap-tools">
      {status.available && info ? (
        <div>
          <strong>pyCGM2 {info.pycgm2}</strong>
          <span className="muted">
            {" "}
            · Python {info.python} · {info.platform}
            {info.btk?.implementation === "ezc3d" && ` · C3D through ezc3d ${info.btk.ezc3d ?? ""}`}
            {info.btk?.implementation === "btk" && " · C3D through BTK"}
          </span>
          {!status.tested && <div className="warn-text">This pyCGM2 version has not been tested with OpenMotionLabel.</div>}
        </div>
      ) : (
        <div className="cgm-unavailable">
          <div>
            <strong>pyCGM2 is not available</strong>
            <span className="muted"> · everything else in OpenMotionLabel works without it.</span>
          </div>
          <div className="warn-text">{status.reason}</div>
          <p className="setup">{status.setup}</p>
        </div>
      )}
      <div className="tool-row">
        <button onClick={() => void load(true)} disabled={loading} title="Look for pyCGM2 again (after installing it)">
          {loading ? "Looking…" : "Look again"}
        </button>
      </div>
    </section>
  );
}

/** The subject's measurements: as found in the trial, a VSK or an MP file, and editable. */
function Subject() {
  const trial = useStore((s) => s.trial);
  const subject = useStore((s) => s.subject);
  const setSubject = useStore((s) => s.setSubject);
  const editing = useStore((s) => s.editing);
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [sources, setSources] = useState<SubjectInfo["sources"]>([]);
  useEffect(() => {
    setDraft({});
    if (!trial) return;
    let live = true;
    api
      .subject(trial.meta.id)
      .then((info) => live && setSources(info.sources))
      .catch(() => live && setSources([]));
    return () => {
      live = false;
    };
  }, [trial?.meta.id]);
  const merged = useMemo(() => {
    const values: Record<string, number> = { ...subject };
    for (const [key, text] of Object.entries(draft)) {
      const number = Number(text);
      if (text.trim() !== "" && Number.isFinite(number)) values[key] = number;
      else if (text.trim() === "") delete values[key];
    }
    return values;
  }, [subject, draft]);
  const changed = Object.keys(draft).length > 0;
  if (!trial) return null;
  return (
    <section className="gap-tools">
      <div className="tool-row">
        <strong>Subject</strong>
        {sources.length > 0 && (
          <select
            value=""
            onChange={(event) => {
              const source = sources[Number(event.target.value)];
              if (source) setDraft(Object.fromEntries(Object.entries(source.values).map(([k, v]) => [k, String(v)])));
            }}
            aria-label="Fill the measurements from"
          >
            <option value="">Fill from…</option>
            {sources.map((s, i) => (
              <option key={`${s.kind}-${s.name}`} value={i}>
                {s.kind.toUpperCase()} {s.name}
              </option>
            ))}
          </select>
        )}
      </div>
      <div className="subject-grid">
        {MEASUREMENTS.map(([name, unit]) => (
          <label key={name} className="subject-row">
            <span>{words(name)}</span>
            <input
              type="number"
              step="any"
              value={draft[name] ?? (subject[name] !== undefined ? String(subject[name]) : "")}
              onChange={(event) => setDraft({ ...draft, [name]: event.target.value })}
              aria-label={`${words(name)} (${unit})`}
            />
            <span className="muted">{unit}</span>
          </label>
        ))}
      </div>
      <div className="tool-row">
        <button
          className="primary"
          disabled={!changed || editing}
          onClick={async () => {
            if (await setSubject(merged, "Edit the subject's measurements")) setDraft({});
          }}
          title="Keep these measurements with the trial's edits (Ctrl/⌘ Z undoes it)"
        >
          Save measurements
        </button>
        {changed && (
          <button onClick={() => setDraft({})} disabled={editing}>
            Cancel
          </button>
        )}
      </div>
    </section>
  );
}

/** Check with CGM, and pyCGM2's gap fills and event detectors. */
function Actions() {
  const status = useStore((s) => s.pycgm2);
  const busy = useStore((s) => s.cgmBusy);
  const editing = useStore((s) => s.editing);
  const check = useStore((s) => s.cgmCheck);
  const fill = useStore((s) => s.cgmFill);
  const events = useStore((s) => s.cgmEvents);
  const [model, setModel] = useState<CGMModel>("CGM1.1");
  const off = !status?.available || busy !== null || editing;
  const why = !status?.available ? "pyCGM2 is not available (see above)" : undefined;
  return (
    <section className="gap-tools">
      <div className="tool-row">
        <select value={model} onChange={(event) => setModel(event.target.value as CGMModel)} aria-label="CGM version">
          {MODELS.map((m) => (
            <option key={m}>{m}</option>
          ))}
        </select>
        <button
          className="primary"
          disabled={off}
          onClick={() => void check(model)}
          title={why ?? "Calibrate the CGM on the subject's static and fit it to this trial; nothing in the trial changes"}
        >
          {busy === "check" ? "Checking…" : "Check with CGM"}
        </button>
      </div>
      <div className="tool-row">
        <span>Fill gaps:</span>
        <button disabled={off} onClick={() => void fill("kalman")} title={why ?? "Burke 2016 low-dimensional Kalman smoother (pyCGM2)"}>
          Kalman
        </button>
        <button disabled={off} onClick={() => void fill("pca")} title={why ?? "Gløersen 2016 PCA (pyCGM2)"}>
          PCA
        </button>
      </div>
      <div className="tool-row">
        <span>Detect events:</span>
        <button disabled={off} onClick={() => void events("oconnor")} title={why ?? "O'Connor 2007 foot-velocity method (pyCGM2)"}>
          O'Connor
        </button>
        <button disabled={off} onClick={() => void events("intellevent")} title={why ?? "intellEvent, a trained network (pyCGM2)"}>
          intellEvent
        </button>
      </div>
      {busy && <p className="hint">pyCGM2 is working…</p>}
    </section>
  );
}

function Report() {
  const report = useStore((s) => s.cgmReport);
  if (!report) return null;
  const notes = [report.calibration.anomalies, report.fit?.anomalies].filter((a) => a !== null && a !== undefined);
  const errors = [...(report.calibration.errors ?? []), ...(report.fit?.errors ?? [])];
  const ikFailed = errors.some((e) => /IK solver fails/i.test(e));
  return (
    <section className="gap-tools">
      <div>
        <strong>{report.model}</strong>
        <span className="muted">
          {" "}
          · calibrated on {report.static}
          {report.moving ? ", fitted to this trial" : ""}
        </span>
      </div>
      {errors.length > 0 && (
        <div className="form-error" role="alert">
          {ikFailed && <p>OpenSim's inverse kinematics failed: these angles were computed without it.</p>}
          <p>pyCGM2 reported:</p>
          <ul className="cgm-errors">
            {errors.map((error) => (
              <li key={error}>{error}</li>
            ))}
          </ul>
        </div>
      )}
      {notes.length > 0 && <pre className="cgm-notes">{JSON.stringify(notes, null, 1)}</pre>}
      {report.outputs.length > 0 && (
        <table className="cgm-outputs">
          <tbody>
            {report.outputs.map((o) => (
              <tr key={o.name}>
                <td>{o.name}</td>
                <td className="muted">
                  {o.min.map((v, k) => `${v.toFixed(0)}…${o.max[k].toFixed(0)}`).join("  ")}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

/** The optional pyCGM2 bridge, and the subject's measurements it needs. */
export function CgmPanel() {
  const trial = useStore((s) => s.trial);
  const status = useStore((s) => s.pycgm2);
  const load = useStore((s) => s.loadPycgm2);
  useEffect(() => {
    if (status === null) void load();
  }, [status, load]);
  if (!trial) return <p className="hint">Open a trial.</p>;
  return (
    <div className="events-panel">
      <Status />
      <Actions />
      <Report />
      <Subject />
    </div>
  );
}
