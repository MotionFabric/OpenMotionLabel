import { useEffect, useMemo, useState } from "react";

import { api } from "../api/client";
import { COLORS } from "../colors";
import { channelSeries, filledSeries, frameAxis, labelSeries, type Series } from "../data";
import { type RightTab, useStore } from "../store";
import { Chart, type ChartSeries } from "./Chart";
import { CgmPanel } from "./CgmPanel";
import { EventsPanel } from "./EventsPanel";
import { GapsPanel } from "./GapsPanel";

/** The selected label's curve as the trial's filter would save it (fetched from the server). */
function useFilteredSeries(label: number | null): Series | null {
  const trial = useStore((s) => s.trial);
  const filter = useStore((s) => s.filter);
  const show = useStore((s) => s.showFiltered);
  const [series, setSeries] = useState<Series | null>(null);
  useEffect(() => {
    setSeries(null);
    if (!trial || label === null || !show || filter.method === "none") return;
    let live = true;
    api
      .filtered(trial.meta.id, trial.meta.labels[label])
      .then(({ data }) => {
        if (!live) return;
        const pick = (k: number) =>
          Array.from({ length: trial.nFrames }, (_, f) => (Number.isNaN(data[3 * f + k]) ? null : data[3 * f + k]));
        setSeries({ x: pick(0), y: pick(1), z: pick(2) });
      })
      .catch(() => live && setSeries(null));
    return () => {
      live = false;
    };
  }, [trial, label, show, filter]);
  return series;
}

function GraphsTab() {
  const trial = useStore((s) => s.trial);
  const label = useStore((s) => s.selectedLabel);
  const channel = useStore((s) => s.selectedChannel);
  const x = useMemo(() => (trial ? frameAxis(trial.nFrames) : []), [trial]);
  const filtered = useFilteredSeries(label);
  const plot = useMemo(() => {
    if (!trial) return null;
    if (label !== null) {
      return { title: trial.meta.labels[label], series: labelSeries(trial, label), filled: filledSeries(trial, label) };
    }
    if (channel !== null) {
      return { title: `Unlabeled trajectory (channel ${channel})`, series: channelSeries(trial, channel), filled: null };
    }
    return null;
  }, [trial, label, channel]);
  const charts = useMemo<{ key: string; series: ChartSeries[] }[]>(
    () =>
      plot
        ? (["x", "y", "z"] as const).map((axis, i) => {
            const series: ChartSeries[] = [{ label: axis.toUpperCase(), color: COLORS.axis[i], values: plot.series[axis] }];
            if (plot.filled) series.push({ label: "filled", color: "#e3e8ef", values: plot.filled[axis], dash: [4, 3] });
            if (filtered) series.push({ label: "filtered", color: COLORS.filtered, values: filtered[axis], width: 1 });
            return { key: axis, series };
          })
        : [],
    [plot, filtered],
  );
  if (!trial) return <p className="hint">Open a trial.</p>;
  if (!plot) return <p className="hint">Select a marker in the 3D view or the marker list to plot its X, Y and Z.</p>;
  return (
    <div className="charts">
      <h3>{plot.title}</h3>
      {charts.map((c) => (
        <Chart key={c.key} x={x} series={c.series} unit={trial.meta.units} />
      ))}
    </div>
  );
}

function ForceTab() {
  const trial = useStore((s) => s.trial);
  const plates = useStore((s) => s.plates);
  const x = useMemo(() => (trial ? frameAxis(trial.nFrames) : []), [trial]);
  const charts = useMemo(() => {
    if (!plates || plates.data.length === 0) return [];
    const n = plates.nFrames;
    return plates.meta.plates
      .filter((p) => p.has_data)
      .map((p) => {
        const components = [0, 1, 2].map(() => new Array<number | null>(n));
        for (let f = 0; f < n; f++) {
          const base = (p.index * n + f) * 10;
          for (let k = 0; k < 3; k++) {
            const v = plates.data[base + k];
            components[k][f] = Number.isNaN(v) ? null : v * p.display_sign;
          }
        }
        return {
          key: p.index,
          title: `Plate ${p.index + 1} (type ${p.type})`,
          series: ["Fx", "Fy", "Fz"].map((label, k) => ({ label, color: COLORS.axis[k], values: components[k] })),
        };
      });
  }, [plates]);
  if (!plates) return <p className="hint">This trial has no force plates.</p>;
  return (
    <div className="charts">
      {plates.meta.warnings.map((w) => (
        <p key={w} className="warning">
          {w}
        </p>
      ))}
      {charts.map((c) => (
        <div key={c.key}>
          <h3>{c.title}</h3>
          <Chart x={x} series={c.series} unit="N" height={170} />
        </div>
      ))}
    </div>
  );
}

function InfoTab() {
  const trial = useStore((s) => s.trial);
  const info = useStore((s) => s.info);
  const plates = useStore((s) => s.plates);
  const setMarkerset = useStore((s) => s.setMarkerset);
  if (!trial) return <p className="hint">Open a trial.</p>;
  const { meta } = trial;
  const markers = meta.channels.filter((c) => c.kind === 0).length;
  const unlabeled = meta.channels.filter((c) => c.kind === 1).length;
  return (
    <div className="info">
      <dl>
        <dt>File</dt>
        <dd title={meta.path}>{meta.name}</dd>
        <dt>Frames</dt>
        <dd>
          {meta.frames} ({meta.first_frame}–{meta.first_frame + meta.frames - 1}) at {meta.point_rate} Hz,{" "}
          {meta.duration.toFixed(2)} s
        </dd>
        <dt>Channels</dt>
        <dd>
          {markers} labeled, {unlabeled} unlabeled
        </dd>
        {meta.subjects.length > 0 && (
          <>
            <dt>Subject</dt>
            <dd>{meta.subjects.join(", ")}</dd>
          </>
        )}
        {meta.marker_sets_declared.length > 0 && (
          <>
            <dt>Declared set</dt>
            <dd>{meta.marker_sets_declared.join(", ")}</dd>
          </>
        )}
        <dt>Marker set</dt>
        <dd>
          <select
            value={meta.markerset}
            disabled={meta.can_undo}
            onChange={(event) => void setMarkerset(event.target.value)}
            title={meta.can_undo ? "Fixed once labels have been edited" : "Template used for the marker list and sticks"}
          >
            {(info?.markersets ?? []).map((m) => (
              <option key={m.name} value={m.name}>
                {m.title}
              </option>
            ))}
          </select>
        </dd>
        <dt>Analogs</dt>
        <dd>
          {meta.analog.channels} at {meta.analog.rate} Hz
        </dd>
        <dt>Force plates</dt>
        <dd>{plates ? plates.meta.plates.map((p) => `type ${p.type}`).join(", ") || "none" : "none"}</dd>
      </dl>
      <p className="hint">
        {meta.events.length === 0 ? "No events" : `${meta.events.length} ${meta.events.length === 1 ? "event" : "events"}`}: see the
        Events tab, or the timeline.
      </p>
    </div>
  );
}

const TABS: { id: RightTab; title: string }[] = [
  { id: "graphs", title: "Graphs" },
  { id: "gaps", title: "Gaps" },
  { id: "events", title: "Events" },
  { id: "cgm", title: "CGM" },
  { id: "force", title: "Force plates" },
  { id: "info", title: "Info" },
];

export function RightPanel() {
  const chosen = useStore((s) => s.rightTab);
  const setTab = useStore((s) => s.setRightTab);
  const cgm = useStore((s) => s.info?.pycgm2.enabled !== false);
  const tabs = cgm ? TABS : TABS.filter((t) => t.id !== "cgm");
  const tab = tabs.some((t) => t.id === chosen) ? chosen : "graphs";
  return (
    <>
      <nav className="tabs">
        {tabs.map((t) => (
          <button key={t.id} className={t.id === tab ? "active" : ""} onClick={() => setTab(t.id)}>
            {t.title}
          </button>
        ))}
      </nav>
      <div className="tab-body">
        {tab === "graphs" && <GraphsTab />}
        {tab === "gaps" && <GapsPanel />}
        {tab === "events" && <EventsPanel />}
        {tab === "cgm" && <CgmPanel />}
        {tab === "force" && <ForceTab />}
        {tab === "info" && <InfoTab />}
      </div>
    </>
  );
}
