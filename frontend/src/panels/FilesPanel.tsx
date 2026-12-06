import type { FileInfo } from "../api/types";
import { useStore } from "../store";

function StatusChip({ info }: { info: FileInfo }) {
  const text =
    info.status === "unlabeled"
      ? `${info.unlabeled} unlabeled`
      : info.status === "partial"
        ? `${info.markers} labeled · ${info.unlabeled} *`
        : info.status;
  return (
    <span className={`chip ${info.status}`} title={`${info.markers} labeled markers, ${info.unlabeled} unlabeled trajectories`}>
      {text}
    </span>
  );
}

/** Folders and C3D files under the data folder given to `oml serve`. */
export function FilesPanel() {
  const info = useStore((s) => s.info);
  const folder = useStore((s) => s.folder);
  const openFolder = useStore((s) => s.openFolder);
  const openTrial = useStore((s) => s.openTrial);
  const current = useStore((s) => s.trial?.meta.path);
  const busy = useStore((s) => s.trialLoading);
  const openUpload = useStore((s) => s.openUpload);

  if (!folder) {
    return (
      <section className="files">
        <div className="panel-title">Data</div>
        <p className="hint">Loading…</p>
      </section>
    );
  }
  const parts = folder.path ? folder.path.split("/") : [];
  const crumbs = [
    { name: info?.root_name || "data", path: "" },
    ...parts.map((name, i) => ({ name, path: parts.slice(0, i + 1).join("/") })),
  ];
  return (
    <section className="files">
      <div className="panel-title files-title">
        <span className="crumbs">
          {crumbs.map((crumb, i) => (
            <span key={crumb.path}>
              {i > 0 && <span className="crumb-sep">/</span>}
              <button className="crumb" onClick={() => openFolder(crumb.path)} disabled={i === crumbs.length - 1}>
                {crumb.name}
              </button>
            </span>
          ))}
        </span>
        {info?.uploads.enabled !== false && (
          <button
            className="upload-button"
            onClick={() => openUpload(true)}
            title="Upload C3D files into <subject>/<session>/"
          >
            Upload
          </button>
        )}
      </div>
      <ul className="file-list">
        {folder.parent !== null && (
          <li>
            <button className="row folder" onClick={() => openFolder(folder.parent ?? "")}>
              ..
            </button>
          </li>
        )}
        {folder.folders.map((f) => (
          <li key={f.path}>
            <button className="row folder" onClick={() => openFolder(f.path)}>
              <span className="folder-icon">▸</span> {f.name}
            </button>
          </li>
        ))}
        {folder.files.map((f) => (
          <li key={f.path}>
            <button
              className={`row file${f.path === current ? " current" : ""}`}
              onClick={() => openTrial(f.path)}
              disabled={busy}
              title={f.error ?? f.path}
            >
              <span className="file-name">
                {f.name}
                {f.has_log && (
                  <span className="log-mark" title="Has an OpenMotionLabel edit log">
                    {" "}
                    ✎
                  </span>
                )}
              </span>
              {f.info ? <StatusChip info={f.info} /> : <span className="chip error">unreadable</span>}
              {f.info && (
                <span className="file-meta">
                  {f.info.frames} fr · {f.info.duration.toFixed(1)} s{f.info.events ? ` · ${f.info.events} events` : ""}
                </span>
              )}
            </button>
          </li>
        ))}
        {!folder.folders.length && !folder.files.length && <li className="hint">No folders or C3D files here.</li>}
      </ul>
    </section>
  );
}
