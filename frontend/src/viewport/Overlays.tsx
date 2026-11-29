import { useMemo, useState } from "react";

import { EXTENTS } from "../commands";
import { FILL_METHODS, fillAt, HIDDEN, isDrawn, labelAt } from "../data";
import { highlightedChannel, useStore } from "../store";

/** Name of the marker under the pointer: the one a click would take. */
export function HoverTag() {
  const hover = useStore((s) => s.hover);
  const trial = useStore((s) => s.trial);
  const frame = useStore((s) => s.frame);
  const armed = useStore((s) => s.armedLabel);
  const showUnlabeled = useStore((s) => s.view.unlabeled);
  if (!hover || !trial || hover.channel >= trial.nChannels) return null;
  if (!isDrawn(trial, frame, hover.channel, showUnlabeled)) return null;
  const label = labelAt(trial, frame, hover.channel);
  const original = trial.meta.channels[hover.channel]?.label ?? "";
  const name = label >= 0 ? trial.meta.labels[label] : original.startsWith("*") ? `${original} (unlabeled)` : "unlabeled";
  return (
    <div className="hover-tag" style={{ left: hover.x + 14, top: hover.y + 12 }}>
      {armed !== null ? `${name} → ${trial.meta.labels[armed]}` : name}
    </div>
  );
}

/** What the last auto-labeling run did, with the usual fixes one click away. */
export function AutoLabelPanel() {
  const report = useStore((s) => s.autoReport);
  const trial = useStore((s) => s.trial);
  const editing = useStore((s) => s.editing);
  const autolabel = useStore((s) => s.autolabel);
  const mirror = useStore((s) => s.mirrorLeftRight);
  const dismiss = useStore((s) => s.dismissReport);
  if (!report || !trial) return null;
  const fileHasLabels = trial.meta.channels.some((c) => c.kind === 0);
  const moving = report.kind === "dynamic";
  const source = moving
    ? report.static
      ? `following ${report.static}${report.static_edits ? " (as labeled here)" : ""}`
      : "no labeled static found"
    : `${report.template === "learned" ? "learned" : "default"} template${report.pins ? ` · ${report.pins} pinned` : ""}`;
  const left = report.unlabeled_samples ?? 0;
  return (
    <div className="autolabel-panel" role="status">
      <div>
        <strong>
          Labeled {report.markers} of {report.expected} markers
        </strong>
        <span className="muted">
          {" "}
          in {report.seconds.toFixed(1)} s · {source}
        </span>
      </div>
      {moving && left > 0 && (
        <div className="muted">
          {left} {left === 1 ? "sample stays" : "samples stay"} unlabeled where no label fitted for sure: N goes
          to them.
        </div>
      )}
      {report.uncertain.length > 0 && (
        <div className="warn-text">Check: {report.uncertain.join(", ")}</div>
      )}
      {report.missing.length > 0 && <div className="muted">Not found: {report.missing.join(", ")}</div>}
      {report.warnings.map((w) => (
        <div key={w} className="warn-text">
          {w}
        </div>
      ))}
      <div className="muted hint-line">
        Wrong? Label a marker by hand and run Auto-label again: your labels stay and guide it.
      </div>
      <div className="selection-row">
        {!moving && (
          <button onClick={() => void mirror()} disabled={editing} title="Swap every left label with its right partner">
            Mirror left/right
          </button>
        )}
        {!moving && (
          <button
            onClick={() => void autolabel(report.mode, report.heading ?? null)}
            disabled={editing}
            title="Look for a solution with the subject facing another way"
          >
            Facing the other way
          </button>
        )}
        {fileHasLabels && report.mode === "keep" && (
          <button onClick={() => void autolabel("relabel")} disabled={editing} title="Replace the labels read from the file too">
            Relabel all
          </button>
        )}
        <button onClick={dismiss} aria-label="Close">
          ×
        </button>
      </div>
    </div>
  );
}

/** Offer to restore unsaved edits found in the trial's edit log. */
export function RestoreBanner() {
  const project = useStore((s) => s.project);
  const restore = useStore((s) => s.restorePending);
  const discard = useStore((s) => s.discardPending);
  const editing = useStore((s) => s.editing);
  if (!project || project.pending === 0) return null;
  return (
    <div className="banner" role="alert">
      <span>
        {project.pending} unsaved {project.pending === 1 ? "edit" : "edits"} from an earlier session are in{" "}
        <code>{project.log}</code>.
      </span>
      <button className="primary" onClick={() => void restore()} disabled={editing}>
        Restore
      </button>
      <button onClick={() => void discard()} disabled={editing}>
        Discard
      </button>
    </div>
  );
}

/** The selected point: where it is, and what can be done to it. */
export function SelectionPanel() {
  const trial = useStore((s) => s.trial);
  const markerset = useStore((s) => s.markerset);
  const frame = useStore((s) => s.frame);
  const selectedLabel = useStore((s) => s.selectedLabel);
  const selectedChannel = useStore((s) => s.selectedChannel);
  const armed = useStore((s) => s.armedLabel);
  const extent = useStore((s) => s.extent);
  const editing = useStore((s) => s.editing);
  const labelAs = useStore((s) => s.labelSelectionAs);
  const unlabel = useStore((s) => s.unlabelSelection);
  const remove = useStore((s) => s.deleteSelection);
  const split = useStore((s) => s.splitSelection);
  const swap = useStore((s) => s.swapSelectionWith);
  const [newLabel, setNewLabel] = useState("");
  const [swapWith, setSwapWith] = useState("");
  const suggestions = useMemo(() => {
    const names = new Set(trial?.meta.labels ?? []);
    for (const m of markerset?.markers ?? []) names.add(m.name);
    return [...names];
  }, [trial, markerset]);

  if (!trial || armed !== null || (selectedLabel === null && selectedChannel === null)) return null;
  const channel = highlightedChannel({ trial, selectedLabel, selectedChannel }, frame);
  const i = (frame * trial.nChannels + channel) * 3;
  const present = channel >= 0 && !Number.isNaN(trial.points[i]) && labelAt(trial, frame, channel) !== HIDDEN;
  const title = selectedLabel !== null ? trial.meta.labels[selectedLabel] : "Unlabeled point";
  const fill = !present && selectedLabel !== null ? fillAt(trial, frame, selectedLabel) : null;
  const extentTitle = EXTENTS.find((e) => e.id === extent)?.title.toLowerCase() ?? extent;
  const others = trial.meta.labels.filter((_, id) => id !== selectedLabel);

  return (
    <div className="selection">
      <div className="selection-title">
        <strong>{title}</strong>
        {channel >= 0 && <span className="muted"> · channel {trial.meta.channels[channel].label}</span>}
      </div>
      {present ? (
        <div className="selection-pos muted">
          {Array.from(trial.points.subarray(i, i + 3))
            .map((v, axis) => `${"XYZ"[axis]} ${v.toFixed(0)}`)
            .join(" · ")}{" "}
          {trial.meta.units}
        </div>
      ) : fill ? (
        <div className="selection-pos muted">
          Gap filled here ({FILL_METHODS[fill.method[frame]]}
          {Number.isNaN(fill.error[frame]) ? "" : `, ±${fill.error[frame].toFixed(1)} mm`}): see the Gaps tab
        </div>
      ) : (
        <div className="selection-pos muted">No sample at this frame</div>
      )}
      <div className="selection-scope muted">Edits apply to: {extentTitle}</div>
      <form
        className="selection-row"
        onSubmit={(event) => {
          event.preventDefault();
          void labelAs(newLabel);
          setNewLabel("");
        }}
      >
        <input
          list="label-suggestions"
          placeholder="Label as…"
          value={newLabel}
          onChange={(event) => setNewLabel(event.target.value)}
          disabled={!present || editing}
        />
        <datalist id="label-suggestions">
          {suggestions.map((name) => (
            <option key={name} value={name} />
          ))}
        </datalist>
        <button type="submit" disabled={!present || editing || !newLabel.trim()}>
          Label
        </button>
      </form>
      <div className="selection-row">
        <button onClick={() => void unlabel()} disabled={!present || editing || selectedLabel === null} title="U">
          Unlabel
        </button>
        <button onClick={() => void split()} disabled={!present || editing} title="Split this trajectory at this frame (S)">
          Split here
        </button>
        <button className="danger" onClick={() => void remove()} disabled={!present || editing} title="Delete">
          Delete
        </button>
      </div>
      {selectedLabel !== null && (
        <div className="selection-row">
          <select value={swapWith} onChange={(event) => setSwapWith(event.target.value)} disabled={editing}>
            <option value="">Swap with…</option>
            {others.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
          <button
            onClick={() => {
              void swap(swapWith);
              setSwapWith("");
            }}
            disabled={!swapWith || editing}
            title="Exchange the two labels from this frame on"
          >
            Swap from here
          </button>
        </div>
      )}
    </div>
  );
}
