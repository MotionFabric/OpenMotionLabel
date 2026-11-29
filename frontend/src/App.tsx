import { useEffect, useState } from "react";

import { EXTENTS, type Extent } from "./commands";
import { SHORTCUTS, useKeyboard, usePlayback } from "./hooks";
import { FilesPanel } from "./panels/FilesPanel";
import { MarkerList } from "./panels/MarkerList";
import { RightPanel } from "./panels/RightPanel";
import { SaveDialog } from "./panels/SaveDialog";
import { UploadDialog } from "./panels/UploadDialog";
import { type ViewOptions, useStore } from "./store";
import { Timeline } from "./Timeline";
import { Viewport } from "./viewport/Viewport";

const VIEW_LABELS: Record<keyof ViewOptions, string> = {
  sticks: "Sticks",
  trails: "Trail",
  plates: "Plates",
  unlabeled: "Unlabeled",
};

function EditTools() {
  const trial = useStore((s) => s.trial);
  const history = useStore((s) => s.history);
  const extent = useStore((s) => s.extent);
  const editing = useStore((s) => s.editing);
  const undo = useStore((s) => s.undo);
  const redo = useStore((s) => s.redo);
  const setExtent = useStore((s) => s.setExtent);
  const deleteAllUnlabeled = useStore((s) => s.deleteAllUnlabeled);
  const openSave = useStore((s) => s.openSave);
  const autolabel = useStore((s) => s.autolabel);
  const isStatic = useStore((s) => s.isStatic);
  const pending = useStore((s) => s.project?.pending ?? 0);
  if (!trial) return null;
  return (
    <span className="edit-tools">
      <button
        className="primary"
        onClick={() => void autolabel("keep")}
        disabled={editing || pending > 0}
        title={
          pending > 0
            ? "Restore or discard the unsaved edits from the earlier session first"
            : isStatic
              ? "Label the static trial automatically (labels you set by hand stay and guide it)"
              : "Label the moving trial automatically, following the subject's labeled static " +
                "(looked for next to the trial: label the static first). Labels you set by hand stay."
        }
      >
        Auto-label
      </button>
      <button onClick={() => void undo()} disabled={!history?.can_undo || editing} title={history?.undo ? `Undo: ${history.undo} (Ctrl/⌘ Z)` : "Undo"}>
        ↶ Undo
      </button>
      <button onClick={() => void redo()} disabled={!history?.can_redo || editing} title={history?.redo ? `Redo: ${history.redo} (Ctrl/⌘ Shift Z)` : "Redo"}>
        ↷ Redo
      </button>
      <label className="extent" title="How much of a trajectory a label or edit applies to (keys 1–6)">
        Apply to
        <select value={extent} onChange={(event) => setExtent(event.target.value as Extent)}>
          {EXTENTS.map((e) => (
            <option key={e.id} value={e.id}>
              {e.key} · {e.title}
            </option>
          ))}
        </select>
      </label>
      <button
        onClick={() => void deleteAllUnlabeled()}
        disabled={editing}
        title="Delete all unlabeled trajectories (Ctrl/⌘ Z undoes it)"
      >
        Delete unlabeled
      </button>
      <button
        className="primary"
        onClick={() => openSave(true)}
        title={history?.dirty ? "Save the labeled C3D (Ctrl/⌘ S): there are unsaved changes" : "Save the labeled C3D (Ctrl/⌘ S)"}
      >
        Save{history?.dirty ? " •" : ""}
      </button>
    </span>
  );
}

function Toolbar({ onHelp }: { onHelp: () => void }) {
  const trial = useStore((s) => s.trial);
  const info = useStore((s) => s.info);
  const view = useStore((s) => s.view);
  const toggleView = useStore((s) => s.toggleView);
  const loading = useStore((s) => s.trialLoading);
  return (
    <header className="toolbar">
      <span className="brand">OpenMotionLabel</span>
      <span className="trial-name">
        {trial ? trial.meta.name : "No trial open"}
        {loading && <span className="spinner" aria-label="Loading" />}
      </span>
      <EditTools />
      <span className="toggles">
        {(Object.keys(VIEW_LABELS) as (keyof ViewOptions)[]).map((key) => (
          <label key={key} className="toggle">
            <input type="checkbox" checked={view[key]} onChange={() => toggleView(key)} />
            {VIEW_LABELS[key]}
          </label>
        ))}
      </span>
      <button className="help-button" onClick={onHelp} title="Keyboard shortcuts">
        ?
      </button>
      {info && <span className="version">v{info.version}</span>}
    </header>
  );
}

function Shortcuts({ onClose }: { onClose: () => void }) {
  return (
    <div className="modal-backdrop" onMouseDown={onClose}>
      <div className="modal shortcuts" onMouseDown={(event) => event.stopPropagation()}>
        <h2>Keyboard shortcuts</h2>
        <dl>
          {SHORTCUTS.map(([keys, action]) => (
            <div key={keys} className="shortcut">
              <dt>{keys}</dt>
              <dd>{action}</dd>
            </div>
          ))}
        </dl>
        <div className="modal-buttons">
          <button className="primary" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
    </div>
  );
}

function AuthScreen() {
  return (
    <div className="auth">
      <h1>OpenMotionLabel</h1>
      <p>
        This page needs the access link printed by <code>oml serve</code> (it ends in <code>?token=…</code>). Open
        that link, or restart <code>oml serve</code> to get a new one.
      </p>
    </div>
  );
}

function Toast() {
  const notice = useStore((s) => s.notice);
  const notify = useStore((s) => s.notify);
  useEffect(() => {
    if (notice?.kind !== "info") return;
    const timer = window.setTimeout(() => notify(null), 4000);
    return () => window.clearTimeout(timer);
  }, [notice, notify]);
  if (!notice) return null;
  return (
    <div className={`toast ${notice.kind}`} role={notice.kind === "error" ? "alert" : "status"}>
      <span>{notice.text}</span>
      <button onClick={() => notify(null)} aria-label="Dismiss">
        ×
      </button>
    </div>
  );
}

export function App() {
  const init = useStore((s) => s.init);
  const authFailed = useStore((s) => s.authFailed);
  const [help, setHelp] = useState(false);
  usePlayback();
  useKeyboard();
  useEffect(() => {
    void init();
  }, [init]);

  if (authFailed) return <AuthScreen />;
  return (
    <div className="app">
      <Toolbar onHelp={() => setHelp(true)} />
      <aside className="sidebar">
        <FilesPanel />
        <MarkerList />
      </aside>
      <main className="viewport">
        <Viewport />
      </main>
      <aside className="panel">
        <RightPanel />
      </aside>
      <footer className="timeline-area">
        <Timeline />
      </footer>
      <Toast />
      <SaveDialog />
      <UploadDialog />
      {help && <Shortcuts onClose={() => setHelp(false)} />}
    </div>
  );
}
