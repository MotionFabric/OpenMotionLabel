import { useEffect, useState } from "react";

import { useStore } from "../store";

type Mode = "overwrite" | "copy";

/** Write the labeled trial: over the original (kept as .orig) or as a copy. */
export function SaveDialog() {
  const open = useStore((s) => s.saveOpen);
  const trial = useStore((s) => s.trial);
  const save = useStore((s) => s.save);
  const openSave = useStore((s) => s.openSave);
  const [mode, setMode] = useState<Mode>("overwrite");
  const [name, setName] = useState("");
  const [dropUnlabeled, setDropUnlabeled] = useState(false);
  const [dropModel, setDropModel] = useState(false);
  const [applyFilter, setApplyFilter] = useState(true);
  const filter = useStore((s) => s.filter);
  const [prefixes, setPrefixes] = useState<"auto" | "none" | "subject">("auto");
  const [error, setError] = useState<string | null>(null);
  const [replace, setReplace] = useState(false);
  const [busy, setBusy] = useState(false);
  const trialPath = trial?.meta.path ?? "";

  useEffect(() => {
    if (!open) return;
    setName(trialPath.replace(/\.c3d$/i, "") + "_labeled.c3d");
    setError(null);
    setReplace(false);
  }, [open, trialPath]);

  if (!open || !trial) return null;
  const fileName = trial.meta.name;
  let filledSamples = 0;
  for (let l = 0; l < trial.nLabels; l++) filledSamples += Math.round((trial.fillCoverage[l] ?? 0) * trial.nFrames);
  const filterTitle =
    filter.method === "butterworth"
      ? `Butterworth ${filter.cutoff} Hz, order ${filter.order} (zero lag)`
      : "smoothing spline (GCV)";

  const submit = async () => {
    setBusy(true);
    const problem = await save({
      path: mode === "copy" ? name.trim() : null,
      overwrite: mode === "overwrite" || replace,
      prefixes,
      unlabeled: dropUnlabeled ? "drop" : "keep",
      model_outputs: dropModel ? "drop" : "keep",
      filter: applyFilter,
    });
    setBusy(false);
    setError(problem);
    if (problem && /exists/i.test(problem)) setReplace(true);
  };

  return (
    <div className="modal-backdrop" onMouseDown={() => openSave(false)}>
      <form
        className="modal"
        onMouseDown={(event) => event.stopPropagation()}
        onSubmit={(event) => {
          event.preventDefault();
          void submit();
        }}
      >
        <h2>Save labeled trial</h2>
        <label className="choice">
          <input type="radio" checked={mode === "overwrite"} onChange={() => setMode("overwrite")} />
          <span>
            Overwrite <code>{fileName}</code>
            <span className="muted"> (the first time, the original is kept as {fileName}.orig)</span>
          </span>
        </label>
        <label className="choice">
          <input type="radio" checked={mode === "copy"} onChange={() => setMode("copy")} />
          <span>Save a copy as</span>
        </label>
        <input
          className="path-input"
          value={name}
          onChange={(event) => {
            setName(event.target.value);
            setReplace(false);
          }}
          onFocus={() => setMode("copy")}
          aria-label="File name, relative to the data folder"
        />
        <fieldset>
          <label className="choice">
            <input type="checkbox" checked={dropUnlabeled} onChange={(e) => setDropUnlabeled(e.target.checked)} />
            Leave out unlabeled trajectories
          </label>
          <label className="choice">
            <input type="checkbox" checked={dropModel} onChange={(e) => setDropModel(e.target.checked)} />
            Leave out model outputs (angles, forces, …)
          </label>
          {filter.method !== "none" && (
            <label className="choice">
              <input type="checkbox" checked={applyFilter} onChange={(e) => setApplyFilter(e.target.checked)} />
              Filter the markers: {filterTitle}
            </label>
          )}
          {filledSamples > 0 && (
            <p className="muted save-note">
              {filledSamples} filled {filledSamples === 1 ? "sample is" : "samples are"} written with residual 0 (no
              camera saw them).
            </p>
          )}
          <label className="choice">
            Subject prefix on labels
            <select value={prefixes} onChange={(e) => setPrefixes(e.target.value as typeof prefixes)}>
              <option value="auto">as in the original file</option>
              <option value="none">none (LASI)</option>
              <option value="subject">add (Subject:LASI)</option>
            </select>
          </label>
        </fieldset>
        {error && <p className="form-error">{replace ? `${error}. Press Save again to replace it.` : error}</p>}
        <div className="modal-buttons">
          <button type="button" onClick={() => openSave(false)}>
            Cancel
          </button>
          <button type="submit" className="primary" disabled={busy || (mode === "copy" && !name.trim())}>
            {busy ? "Saving…" : replace ? "Replace" : "Save"}
          </button>
        </div>
      </form>
    </div>
  );
}
