import { useMemo } from "react";

import { channelOfLabel, fillAt, groupLabels, labelAt } from "../data";
import { useStore } from "../store";

/**
 * Labels grouped by segment. Click a label to arm it: the next marker clicked in the 3D view
 * gets that label, and the list moves on to the next marker missing at this frame, unless
 * "Lock label" keeps it on the same label. The × on a row removes that label from the whole
 * trial.
 */
export function MarkerList() {
  const trial = useStore((s) => s.trial);
  const markerset = useStore((s) => s.markerset);
  const colors = useStore((s) => s.colors);
  const frame = useStore((s) => s.frame);
  const selected = useStore((s) => s.selectedLabel);
  const armed = useStore((s) => s.armedLabel);
  const skip = useStore((s) => s.autoSkip);
  const armLabel = useStore((s) => s.armLabel);
  const lock = useStore((s) => s.lockLabel);
  const setLock = useStore((s) => s.setLockLabel);
  const clearLabel = useStore((s) => s.clearLabel);
  const editing = useStore((s) => s.editing);
  const groups = useMemo(() => (trial ? groupLabels(trial.meta.labels, markerset) : []), [trial, markerset]);

  if (!trial) return <section className="markers" />;
  let labeledHere = 0;
  let unlabeledHere = 0;
  for (let c = 0; c < trial.nChannels; c++) {
    if (Number.isNaN(trial.points[(frame * trial.nChannels + c) * 3])) continue;
    const label = labelAt(trial, frame, c);
    if (label >= 0) labeledHere++;
    else if (label === -1) unlabeledHere++;
  }
  return (
    <section className="markers">
      <div className="panel-title marker-title">
        <span className="marker-title-text">
          Markers <span className="muted">{trial.meta.markerset}</span>
        </span>
        <label className="switch" title="Keep the armed label after each click instead of moving on to the next marker (L)">
          <input type="checkbox" role="switch" checked={lock} onChange={(event) => setLock(event.target.checked)} />
          <span className="switch-track" aria-hidden="true" />
          Lock label
        </label>
      </div>
      <div className="frame-summary">
        {armed !== null ? (
          lock ? (
            <span className="armed-hint">
              Labeling <strong>{trial.meta.labels[armed]}</strong>: click its points (locked, Esc stops)
            </span>
          ) : (
            <span className="armed-hint">
              Click the marker for <strong>{trial.meta.labels[armed]}</strong> (Tab skips, Esc stops)
            </span>
          )
        ) : (
          <>
            {labeledHere} labeled · {unlabeledHere} unlabeled at this frame
          </>
        )}
      </div>
      <div className="marker-groups">
        {groups.map((group) => (
          <div key={group.title} className="marker-group">
            <div className="group-title">{group.title}</div>
            {group.ids.map((id) => {
              const present = channelOfLabel(trial, frame, id) >= 0;
              const filled = !present && fillAt(trial, frame, id) !== null;
              const coverage = trial.coverage[id];
              const fillCoverage = trial.fillCoverage[id] ?? 0;
              const classes = [
                "marker-row",
                armed === id ? "armed" : selected === id ? "selected" : "",
                coverage === 0 ? "absent" : "",
                skip.has(id) ? "skipped" : "",
              ];
              const name = trial.meta.labels[id];
              return (
                <div key={id} className={classes.filter(Boolean).join(" ")}>
                  <button
                    className="marker-main"
                    onClick={() => armLabel(armed === id ? null : id)}
                    title={`${name}: present in ${(coverage * 100).toFixed(1)}% of frames${
                      fillCoverage > 0 ? `, filled in ${(fillCoverage * 100).toFixed(1)}%` : ""
                    }. Click to label it.`}
                  >
                    <span className="dot" style={{ background: colors[id] }} />
                    <span className="marker-name">
                      {name}
                      {armed === id && lock && (
                        <span className="lock-mark" title="Locked: stays armed after each click">
                          {" "}
                          🔒
                        </span>
                      )}
                      {trial.labelConfidence[id] < 0.5 && (
                        <span
                          className="uncertain-mark"
                          title={`Auto-labeled with low confidence (${trial.labelConfidence[id].toFixed(2)}): check it`}
                        >
                          {" "}
                          ?
                        </span>
                      )}
                    </span>
                    <span className="coverage">
                      <span style={{ width: `${coverage * 100}%` }} />
                      {fillCoverage > 0 && <span className="filled" style={{ width: `${fillCoverage * 100}%` }} />}
                    </span>
                    <span className={present ? "here" : filled ? "fill" : "gone"} title={filled ? "Gap filled here" : undefined}>
                      {present ? "●" : filled ? "◍" : "○"}
                    </span>
                  </button>
                  {coverage > 0 && (
                    <button
                      className="marker-clear"
                      onClick={() => void clearLabel(id)}
                      disabled={editing}
                      title={`Unlabel ${name} in the whole trial`}
                      aria-label={`Unlabel ${name} in the whole trial`}
                    >
                      ×
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </section>
  );
}
