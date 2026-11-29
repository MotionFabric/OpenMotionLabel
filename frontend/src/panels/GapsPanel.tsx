import { useMemo, useState } from "react";

import type { FillMethod, FillOptionJson, FilterMethod } from "../api/types";
import { COLORS } from "../colors";
import { allGaps, type GapInfo, labelPosition, type TrialData } from "../data";
import { useStore } from "../store";
import { Chart, type ChartSeries } from "./Chart";

export const FILL_TITLES: Record<FillMethod, string> = {
  spline: "Spline",
  woltring: "Woltring",
  pattern: "Pattern",
  rigid: "Rigid body",
  regression: "Regression",
};

export const FILL_HINTS: Record<FillMethod, string> = {
  spline: "A cubic spline through the samples on both sides of the gap",
  woltring: "A quintic smoothing spline through the samples on both sides of the gap (as Woltring's)",
  pattern: "Follows the marker that moves most like this one",
  rigid: "Moves with markers on the same segment, as one rigid body",
  regression: "Predicted from the nearest markers, with a model learned from this trial's own frames",
};

export const FILL_COLORS: Record<FillMethod, string> = {
  spline: "#74c0fc",
  woltring: "#b197fc",
  pattern: "#ffa94d",
  rigid: "#63e6be",
  regression: "#f783ac",
};

const METHOD_ORDER: FillMethod[] = ["regression", "rigid", "woltring", "spline", "pattern"];

function frames(trial: TrialData, gap: { f0: number; f1: number }): string {
  const first = trial.meta.first_frame;
  return gap.f1 - gap.f0 === 1 ? `frame ${gap.f0 + first}` : `frames ${gap.f0 + first}–${gap.f1 - 1 + first}`;
}

function errorText(error: number | null): string {
  return error === null ? "untested" : `±${error < 10 ? error.toFixed(1) : error.toFixed(0)} mm`;
}

/** "Fill all" and its options. */
function FillAllTools() {
  const trial = useStore((s) => s.trial);
  const options = useStore((s) => s.fillOptions);
  const setOptions = useStore((s) => s.setFillOptions);
  const fillAll = useStore((s) => s.fillAll);
  const editing = useStore((s) => s.editing);
  const filling = useStore((s) => s.filling);
  const report = useStore((s) => s.fillReport);
  const dismiss = useStore((s) => s.dismissFillReport);
  const selectGap = useStore((s) => s.selectGap);
  const [showSkipped, setShowSkipped] = useState(false);
  if (!trial) return null;
  const methods = report
    ? Object.entries(report.methods)
        .map(([m, n]) => `${n} ${FILL_TITLES[m as FillMethod].toLowerCase()}`)
        .join(", ")
    : "";
  return (
    <section className="gap-tools">
      <div className="tool-row">
        <button
          className="primary"
          onClick={() => void fillAll()}
          disabled={editing}
          title="Fill every open gap, each the way expected to be most accurate (Ctrl/⌘ Z undoes it)"
        >
          {filling ? "Filling…" : "Fill gaps"}
        </button>
        <span>up to</span>
        <input
          type="number"
          min={1}
          max={100000}
          value={options.maxLength}
          onChange={(event) => setOptions({ maxLength: Math.max(1, Number(event.target.value) || 1) })}
          aria-label="Longest gap to fill (frames)"
        />
        <span>frames with</span>
        <select
          value={options.method}
          onChange={(event) => setOptions({ method: event.target.value as FillMethod | "auto" })}
          aria-label="Fill method"
        >
          <option value="auto">the best method</option>
          {METHOD_ORDER.map((m) => (
            <option key={m} value={m}>
              {FILL_TITLES[m].toLowerCase()}
            </option>
          ))}
        </select>
      </div>
      <div className="tool-row muted">
        {options.method === "auto" && (
          <>
            <span title="Each method is tried on stretches near the gap where the marker was seen; a gap whose best fill is expected to be off by more stays open">
              expected error up to
            </span>
            <input
              type="number"
              min={0.1}
              step={0.5}
              value={options.maxError}
              onChange={(event) => setOptions({ maxError: Math.max(0.1, Number(event.target.value) || 0.1) })}
              aria-label="Largest expected error (mm)"
            />
            <span>mm</span>
          </>
        )}
        <label className="choice-inline" title="Gaps at the start or end of the trial can only be extrapolated">
          <input type="checkbox" checked={options.edges} onChange={(event) => setOptions({ edges: event.target.checked })} />
          also at the start and end
        </label>
      </div>
      {report && (
        <div className="fill-report" role="status">
          <div>
            <strong>
              Filled {report.filled} of {report.gaps} {report.gaps === 1 ? "gap" : "gaps"}
            </strong>
            <span className="muted">
              {" "}
              ({report.frames} frames{methods ? `: ${methods}` : ""}
              {report.mean_error != null ? `, expected error ±${report.mean_error.toFixed(1)} mm on average` : ""})
            </span>
            <button className="close" onClick={dismiss} aria-label="Close">
              ×
            </button>
          </div>
          {report.skipped.length > 0 && (
            <button className="link" onClick={() => setShowSkipped(!showSkipped)}>
              {report.skipped.length} left open {showSkipped ? "▾" : "▸"}
            </button>
          )}
          {showSkipped && (
            <ul className="skipped">
              {report.skipped.map((s) => {
                const label = trial.meta.labels.indexOf(s.label);
                return (
                  <li key={`${s.label}-${s.f0}`}>
                    <button
                      className="link"
                      onClick={() => label >= 0 && void selectGap({ label, f0: s.f0, f1: s.f1 })}
                    >
                      {s.label} {frames(trial, s)}
                    </button>
                    <span className="muted">: {s.reason}</span>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}

const FILTER_TITLES: Record<FilterMethod, string> = {
  none: "none",
  butterworth: "Butterworth (zero lag)",
  spline: "smoothing spline (GCV)",
};

/** The filter applied when the trial is saved. */
function FilterTools() {
  const trial = useStore((s) => s.trial);
  const filter = useStore((s) => s.filter);
  const setFilter = useStore((s) => s.setFilter);
  const show = useStore((s) => s.showFiltered);
  const toggle = useStore((s) => s.toggleShowFiltered);
  const editing = useStore((s) => s.editing);
  const [cutoff, setCutoff] = useState<string | null>(null);
  if (!trial) return null;
  const nyquist = trial.meta.point_rate / 2;
  const commitCutoff = () => {
    if (cutoff === null) return;
    const value = Number(cutoff);
    setCutoff(null);
    if (Number.isFinite(value) && value > 0 && value < nyquist) void setFilter({ ...filter, cutoff: value });
  };
  return (
    <section className="gap-tools">
      <div className="tool-row">
        <span title="Applied to the labeled markers when the trial is saved; the data here stay raw">Filter on save</span>
        <select
          value={filter.method}
          disabled={editing}
          onChange={(event) => void setFilter({ ...filter, method: event.target.value as FilterMethod })}
          aria-label="Filter"
        >
          {(Object.keys(FILTER_TITLES) as FilterMethod[]).map((m) => (
            <option key={m} value={m}>
              {FILTER_TITLES[m]}
            </option>
          ))}
        </select>
        {filter.method === "butterworth" && (
          <>
            <input
              type="number"
              min={0.5}
              max={nyquist - 0.5}
              step={0.5}
              value={cutoff ?? filter.cutoff}
              onChange={(event) => setCutoff(event.target.value)}
              onBlur={commitCutoff}
              onKeyDown={(event) => event.key === "Enter" && commitCutoff()}
              aria-label="Cutoff frequency (Hz)"
            />
            <span>Hz, order</span>
            <select
              value={filter.order}
              disabled={editing}
              onChange={(event) => void setFilter({ ...filter, order: Number(event.target.value) })}
              aria-label="Filter order"
              title="The order of the design; running it forward and backward (zero lag) doubles it"
            >
              {[1, 2, 3, 4].map((n) => (
                <option key={n} value={n}>
                  {n} ({2 * n} zero lag)
                </option>
              ))}
            </select>
          </>
        )}
      </div>
      {filter.method !== "none" && (
        <label className="choice-inline muted">
          <input type="checkbox" checked={show} onChange={toggle} />
          show the filtered curve in Graphs
        </label>
      )}
    </section>
  );
}

const AXES = ["x", "y", "z"] as const;

/** The selected gap: its curves around the gap, and every way to fill it. */
function GapDetail({ gap }: { gap: GapInfo }) {
  const trial = useStore((s) => s.trial) as TrialData;
  const plan = useStore((s) => s.gapPreview);
  const loading = useStore((s) => s.previewLoading);
  const highlight = useStore((s) => s.previewMethod);
  const setHighlight = useStore((s) => s.setPreviewMethod);
  const fillGap = useStore((s) => s.fillGap);
  const removeFill = useStore((s) => s.removeFill);
  const selectGap = useStore((s) => s.selectGap);
  const editing = useStore((s) => s.editing);
  const name = trial.meta.labels[gap.label];
  const length = gap.f1 - gap.f0;
  const pad = Math.max(15, Math.min(length, 100));
  const w0 = Math.max(0, gap.f0 - pad);
  const w1 = Math.min(trial.nFrames, gap.f1 + pad);

  const charts = useMemo(() => {
    const n = w1 - w0;
    const x = Array.from({ length: n }, (_, i) => w0 + i);
    const xyz = [0, 0, 0];
    const data = AXES.map(() => new Array<number | null>(n).fill(null));
    const filled = AXES.map(() => new Array<number | null>(n).fill(null));
    let anyFill = false;
    for (let i = 0; i < n; i++) {
      const source = labelPosition(trial, w0 + i, gap.label, xyz);
      if (source === "sample") for (let k = 0; k < 3; k++) data[k][i] = xyz[k];
      if (source === "fill") {
        anyFill = true;
        for (let k = 0; k < 3; k++) filled[k][i] = xyz[k];
      }
    }
    const usable = (plan?.options ?? []).filter(
      (o): o is FillOptionJson & { xyz: number[] } => o.xyz !== null && plan?.f0 === gap.f0 && plan?.f1 === gap.f1,
    );
    return AXES.map((axis, k) => {
      const series: ChartSeries[] = [{ label: axis.toUpperCase(), color: COLORS.axis[k], values: data[k] }];
      if (anyFill) series.push({ label: "filled", color: "#e3e8ef", values: filled[k], dash: [4, 3] });
      for (const option of usable) {
        const values = new Array<number | null>(n).fill(null);
        for (let f = gap.f0; f < gap.f1; f++) values[f - w0] = option.xyz[3 * (f - gap.f0) + k];
        // join the preview to the samples next to the gap
        if (gap.f0 - 1 >= w0) values[gap.f0 - 1 - w0] = data[k][gap.f0 - 1 - w0];
        if (gap.f1 < w1) values[gap.f1 - w0] = data[k][gap.f1 - w0];
        const strong = option.method === highlight;
        series.push({
          label: FILL_TITLES[option.method],
          color: FILL_COLORS[option.method],
          values,
          width: strong ? 2.5 : 1,
          dash: strong ? undefined : [2, 2],
        });
      }
      return { key: axis, x, series };
    });
  }, [trial, gap, plan, highlight, w0, w1]);

  const options = plan && plan.f0 === gap.f0 && plan.f1 === gap.f1 ? plan.options : [];
  const sorted = [...options].sort(
    (a, b) =>
      Number(a.xyz === null) - Number(b.xyz === null) ||
      (a.error ?? Number.POSITIVE_INFINITY) - (b.error ?? Number.POSITIVE_INFINITY),
  );
  const where = gap.kind === "start" ? "at the start" : gap.kind === "end" ? "at the end" : "";
  return (
    <section className="gap-detail">
      <div className="gap-detail-title">
        <strong>{name}</strong>
        <span className="muted">
          {" "}
          · {frames(trial, gap)} ({length} {length === 1 ? "frame" : "frames"}
          {where ? `, ${where}` : ""})
        </span>
        <button className="close" onClick={() => void selectGap(null)} aria-label="Close">
          ×
        </button>
      </div>
      {gap.filled > 0 && (
        <div className="selection-row">
          <span className="muted">
            {gap.filled < length ? `${gap.filled} of ${length} frames filled` : "Filled"}
            {gap.method ? ` with ${gap.method}` : ""}
            {gap.method ? ` (${errorText(gap.error)})` : ""}
          </span>
          <button onClick={() => void removeFill(gap)} disabled={editing}>
            Remove fill
          </button>
        </div>
      )}
      {charts.map((c) => (
        <Chart key={c.key} x={c.x} series={c.series} unit={trial.meta.units} height={96} legend={c.key === "z"} />
      ))}
      {loading && <p className="hint">Trying every method on this trial…</p>}
      {!loading && plan && sorted.length > 0 && (
        <table className="fill-options">
          <tbody>
            {sorted.map((o) => (
              <tr
                key={o.method}
                className={[o.method === highlight ? "highlight" : "", o.xyz === null ? "unusable" : ""].join(" ")}
                onMouseEnter={() => o.xyz !== null && setHighlight(o.method)}
                title={o.xyz === null ? o.reason : FILL_HINTS[o.method]}
              >
                <td>
                  <span className="dot" style={{ background: FILL_COLORS[o.method] }} />
                </td>
                <td>
                  {FILL_TITLES[o.method]}
                  {o.method === plan.choice && <span className="best"> best</span>}
                  {o.donors.length > 0 && o.xyz !== null && (
                    <div className="donors muted">
                      {o.method === "regression" ? `from ${o.donors.length} markers` : `with ${o.donors.join(", ")}`}
                    </div>
                  )}
                </td>
                <td className="error">{o.xyz === null ? <span className="muted">—</span> : errorText(o.error)}</td>
                <td>
                  <button onClick={() => void fillGap(o.method)} disabled={editing || o.xyz === null}>
                    Fill
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {!loading && plan && !plan.choice && <p className="hint">{plan.reason || "No method can fill this gap."}</p>}
    </section>
  );
}

/** Gaps of every label, open ones first: click one to see how it would be filled. */
function GapList() {
  const trial = useStore((s) => s.trial) as TrialData;
  const order = useStore((s) => s.labelOrder);
  const selected = useStore((s) => s.selectedGap);
  const selectGap = useStore((s) => s.selectGap);
  const [showFilled, setShowFilled] = useState(false);
  const gaps = useMemo(() => allGaps(trial, order), [trial, order]);
  const open = gaps.filter((g) => g.filled < g.f1 - g.f0);
  const shown = showFilled ? gaps : open;
  const groups = useMemo(() => {
    const byLabel = new Map<number, GapInfo[]>();
    for (const g of shown) byLabel.set(g.label, [...(byLabel.get(g.label) ?? []), g]);
    return [...byLabel.entries()];
  }, [shown]);
  const openFrames = open.reduce((sum, g) => sum + g.f1 - g.f0 - g.filled, 0);
  const markers = new Set(open.map((g) => g.label)).size;
  return (
    <section className="gap-list">
      <div className="gap-summary">
        <span>
          {open.length === 0
            ? "No open gaps."
            : `${open.length} open ${open.length === 1 ? "gap" : "gaps"} (${openFrames} frames) in ${markers} ${markers === 1 ? "marker" : "markers"}`}
          {gaps.length > open.length && <span className="muted"> · {gaps.length - open.length} filled</span>}
        </span>
        <label className="choice-inline muted">
          <input type="checkbox" checked={showFilled} onChange={(event) => setShowFilled(event.target.checked)} />
          show filled
        </label>
      </div>
      {groups.map(([label, list]) => (
        <div key={label} className="gap-group">
          <div className="group-title">{trial.meta.labels[label]}</div>
          {list.map((g) => {
            const active = selected?.label === g.label && selected.f0 === g.f0 && selected.f1 === g.f1;
            const length = g.f1 - g.f0;
            const status =
              g.filled === length
                ? `${g.method ?? "filled"} ${errorText(g.error)}`
                : g.filled > 0
                  ? "partly filled"
                  : g.kind === "inside"
                    ? "open"
                    : `open, at the ${g.kind}`;
            return (
              <button
                key={g.f0}
                className={`gap-row ${active ? "active" : ""} ${g.filled === length ? "filled" : ""}`}
                onClick={() => void selectGap(active ? null : { label: g.label, f0: g.f0, f1: g.f1 })}
              >
                <span>{frames(trial, g)}</span>
                <span className="muted">{length}</span>
                <span className="gap-status">{status}</span>
              </button>
            );
          })}
        </div>
      ))}
    </section>
  );
}

export function GapsPanel() {
  const trial = useStore((s) => s.trial);
  const selected = useStore((s) => s.selectedGap);
  const order = useStore((s) => s.labelOrder);
  const gap = useMemo(() => {
    if (!trial || !selected) return null;
    return (
      allGaps(trial, order).find((g) => g.label === selected.label && g.f0 === selected.f0 && g.f1 === selected.f1) ??
      null
    );
  }, [trial, selected, order]);
  if (!trial) return <p className="hint">Open a trial.</p>;
  return (
    <div className="gaps">
      <FillAllTools />
      <FilterTools />
      {gap && <GapDetail gap={gap} />}
      <GapList />
    </div>
  );
}
