import { useEffect, useRef, useState } from "react";

import { ApiError, api, uploadFile } from "../api/client";
import { useStore } from "../store";
import { formatSize, nameProblem, sessionOf } from "../upload";

type Status =
  | { state: "waiting" }
  | { state: "uploading"; progress: number }
  | { state: "done"; path: string; replaced: boolean }
  | { state: "error"; message: string; exists: boolean };

interface Item {
  id: number;
  file: File;
  status: Status;
}

function statusText(status: Status): string {
  switch (status.state) {
    case "waiting":
      return "";
    case "uploading":
      return `${Math.round(status.progress * 100)} %`;
    case "done":
      return status.replaced ? "replaced" : "stored";
    case "error":
      return status.exists ? "already there (tick Replace to overwrite it)" : status.message;
  }
}

/** Upload C3D files into `<subject>/<session>/` of the data folder. */
export function UploadDialog() {
  const open = useStore((s) => s.uploadOpen);
  const openUpload = useStore((s) => s.openUpload);
  const info = useStore((s) => s.info);
  const folder = useStore((s) => s.folder);
  const openFolder = useStore((s) => s.openFolder);
  const [subject, setSubject] = useState("");
  const [session, setSession] = useState("");
  const [items, setItems] = useState<Item[]>([]);
  const [replace, setReplace] = useState(false);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [skipped, setSkipped] = useState<string[]>([]);
  const [subjects, setSubjects] = useState<string[]>([]);
  const [sessions, setSessions] = useState<string[]>([]);
  const nextId = useRef(1);
  const picker = useRef<HTMLInputElement>(null);
  const maxBytes = info?.uploads?.max_bytes ?? 100e6;
  const browsing = folder?.path ?? "";

  useEffect(() => {
    if (!open) return;
    const here = sessionOf(browsing);
    setSubject(here.subject);
    setSession(here.session);
    setItems([]);
    setSkipped([]);
    setReplace(false);
    let live = true;
    api
      .files("")
      .then((listing) => live && setSubjects(listing.folders.map((f) => f.name)))
      .catch(() => live && setSubjects([]));
    return () => {
      live = false;
    };
    // the folder being browsed is read when the dialog opens, not followed afterwards
  }, [open]);

  const chosenSubject = subject.trim();
  useEffect(() => {
    if (!open || !subjects.includes(chosenSubject)) {
      setSessions([]);
      return;
    }
    let live = true;
    api
      .files(chosenSubject)
      .then((listing) => live && setSessions(listing.folders.map((f) => f.name)))
      .catch(() => live && setSessions([]));
    return () => {
      live = false;
    };
  }, [open, chosenSubject, subjects]);

  if (!open) return null;

  const add = (files: FileList | File[]) => {
    const all = Array.from(files);
    const c3d = all.filter((f) => f.name.toLowerCase().endsWith(".c3d"));
    setSkipped(all.filter((f) => !c3d.includes(f)).map((f) => f.name));
    // a file already listed and not uploaded yet is not listed twice; an uploaded one can be
    // sent again (to replace it)
    const listed = (current: Item[], f: File) =>
      current.some((i) => i.status.state !== "done" && i.file.name === f.name && i.file.size === f.size);
    setItems((current) => [
      ...current.filter((i) => !(i.status.state === "done" && c3d.some((f) => f.name === i.file.name))),
      ...c3d
        .filter((f) => !listed(current, f))
        .map((file) => ({
          id: nextId.current++,
          file,
          status:
            file.size > maxBytes
              ? ({ state: "error", message: `larger than the ${maxBytes / 1e6} MB limit`, exists: false } as Status)
              : ({ state: "waiting" } as Status),
        })),
    ]);
  };

  const setStatus = (id: number, status: Status) =>
    setItems((current) => current.map((item) => (item.id === id ? { ...item, status } : item)));
  const remove = (id: number) => setItems((current) => current.filter((item) => item.id !== id));

  const subjectProblem = nameProblem(subject, "subject");
  const sessionProblem = nameProblem(session, "session");
  const pending = items.filter(
    (item) => item.file.size <= maxBytes && (item.status.state === "waiting" || item.status.state === "error"),
  );
  const ready = !busy && !subjectProblem && !sessionProblem && pending.length > 0;

  const submit = async () => {
    setBusy(true);
    let sessionFolder = "";
    for (const item of pending) {
      setStatus(item.id, { state: "uploading", progress: 0 });
      try {
        const result = await uploadFile(
          item.file,
          { subject: chosenSubject, session: session.trim(), overwrite: replace },
          (progress) => setStatus(item.id, { state: "uploading", progress }),
        );
        setStatus(item.id, { state: "done", path: result.path, replaced: result.replaced });
        sessionFolder = result.folder;
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        const exists = error instanceof ApiError && error.status === 409 && /already exists/.test(message);
        setStatus(item.id, { state: "error", message, exists });
      }
    }
    setBusy(false);
    if (sessionFolder) await openFolder(sessionFolder);
  };

  const target = `${chosenSubject || "‹subject›"}/${session.trim() || "‹session›"}`;
  return (
    <div className="modal-backdrop" onMouseDown={() => !busy && openUpload(false)}>
      <form
        className="modal upload-dialog"
        onMouseDown={(event) => event.stopPropagation()}
        onSubmit={(event) => {
          event.preventDefault();
          if (ready) void submit();
        }}
      >
        <h2>Upload C3D files</h2>
        <p className="hint">
          Static and dynamic trials go to <code>{target}</code> in the data folder. Name statics as
          Nexus does (<code>… Cal 01.c3d</code>, <code>static.c3d</code>) so auto-labeling and the CGM
          check find them.
        </p>
        <label className="choice">
          Subject
          <input
            className="upload-input"
            list="upload-subjects"
            value={subject}
            onChange={(event) => setSubject(event.target.value)}
            disabled={busy}
            placeholder="e.g. S01"
            autoFocus
          />
        </label>
        <datalist id="upload-subjects">
          {subjects.map((name) => (
            <option key={name} value={name} />
          ))}
        </datalist>
        {subject.trim() !== "" && subjectProblem && <p className="form-error">{subjectProblem}</p>}
        <label className="choice">
          Session
          <input
            className="upload-input"
            list="upload-sessions"
            value={session}
            onChange={(event) => setSession(event.target.value)}
            disabled={busy}
            placeholder="e.g. M0"
          />
        </label>
        <datalist id="upload-sessions">
          {sessions.map((name) => (
            <option key={name} value={name} />
          ))}
        </datalist>
        {session.trim() !== "" && sessionProblem && <p className="form-error">{sessionProblem}</p>}
        <div
          className={`drop-zone${dragging ? " dragging" : ""}`}
          role="button"
          tabIndex={0}
          onClick={() => !busy && picker.current?.click()}
          onKeyDown={(event) => {
            if ((event.key === "Enter" || event.key === " ") && !busy) {
              event.preventDefault();
              picker.current?.click();
            }
          }}
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            if (!busy) add(event.dataTransfer.files);
          }}
        >
          Drop C3D files here, or click to choose them
          <input
            ref={picker}
            type="file"
            accept=".c3d,.C3D"
            multiple
            hidden
            onChange={(event) => {
              if (event.target.files) add(event.target.files);
              event.target.value = "";
            }}
          />
        </div>
        {skipped.length > 0 && <p className="form-error">Not C3D files, left out: {skipped.join(", ")}</p>}
        {items.length > 0 && (
          <ul className="upload-list">
            {items.map((item) => (
              <li key={item.id} className={`upload-row ${item.status.state}`}>
                <span className="upload-name" title={item.file.name}>
                  {item.file.name}
                </span>
                <span className="muted">{formatSize(item.file.size)}</span>
                <button
                  type="button"
                  className="upload-remove"
                  onClick={() => remove(item.id)}
                  disabled={busy}
                  aria-label={`Leave out ${item.file.name}`}
                  title="Leave it out"
                >
                  ×
                </button>
                {item.status.state === "uploading" && (
                  <progress className="upload-progress" value={item.status.progress} max={1} />
                )}
                {item.status.state !== "waiting" && item.status.state !== "uploading" && (
                  <span className={`upload-status ${item.status.state}`}>{statusText(item.status)}</span>
                )}
              </li>
            ))}
          </ul>
        )}
        <label className="choice">
          <input type="checkbox" checked={replace} onChange={(event) => setReplace(event.target.checked)} disabled={busy} />
          Replace files that already exist
        </label>
        <div className="modal-buttons">
          <button type="button" onClick={() => openUpload(false)} disabled={busy}>
            Close
          </button>
          <button type="submit" className="primary" disabled={!ready}>
            {busy ? "Uploading…" : `Upload ${pending.length || ""} ${pending.length === 1 ? "file" : "files"}`}
          </button>
        </div>
      </form>
    </div>
  );
}
