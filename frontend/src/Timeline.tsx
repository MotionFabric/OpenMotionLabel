import { useEffect, useRef, useState } from "react";

import type { EventMeta } from "./api/types";
import { eventAbbreviation } from "./data";
import { useStore } from "./store";

const SPEEDS = [0.1, 0.25, 0.5, 1, 2];

/** Orange where frames have unlabeled points: the darker, the more there are. */
function ProblemStrip({ counts }: { counts: Uint16Array }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const element = canvas.current;
    if (!element) return;
    const draw = () => {
      const dpr = window.devicePixelRatio || 1;
      element.width = Math.max(1, Math.round(element.clientWidth * dpr));
      element.height = Math.max(1, Math.round(element.clientHeight * dpr));
      const context = element.getContext("2d");
      if (!context) return;
      context.clearRect(0, 0, element.width, element.height);
      let max = 0;
      for (const c of counts) max = Math.max(max, c);
      if (!max || counts.length === 0) return;
      const columns = element.width;
      for (let x = 0; x < columns; x++) {
        const f0 = Math.floor((x / columns) * counts.length);
        const f1 = Math.max(f0 + 1, Math.floor(((x + 1) / columns) * counts.length));
        let peak = 0;
        for (let f = f0; f < f1; f++) peak = Math.max(peak, counts[f]);
        if (peak) {
          context.fillStyle = `rgba(255, 146, 43, ${0.35 + (0.65 * peak) / max})`;
          context.fillRect(x, 0, 1, element.height);
        }
      }
    };
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(element);
    return () => observer.disconnect();
  }, [counts]);
  return <canvas className="problem-strip" ref={canvas} title="Frames with unlabeled points (N: next, Shift+N: previous)" />;
}

/**
 * Gait events, left above right. Click one to go to it and select it; drag it to move it (one
 * undo step).
 */
function EventTrack({ events, last }: { events: EventMeta[]; last: number }) {
  const setFrame = useStore((s) => s.setFrame);
  const selectEvent = useStore((s) => s.selectEvent);
  const moveEvent = useStore((s) => s.moveEvent);
  const selected = useStore((s) => s.selectedEvent);
  const editing = useStore((s) => s.editing);
  const track = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<{ i: number; index: number; moved: boolean } | null>(null);
  const percent = (index: number) => `${(Math.max(0, Math.min(last, index)) / last) * 100}%`;
  const frameAt = (clientX: number) => {
    const box = track.current?.getBoundingClientRect();
    if (!box || box.width === 0) return 0;
    return Math.round(Math.max(0, Math.min(1, (clientX - box.left) / box.width)) * last);
  };
  return (
    <div className="event-track" ref={track}>
      {events.map((e, i) => {
        const index = drag?.i === i ? drag.index : e.index;
        const side = e.context.toLowerCase();
        return (
          <button
            key={i}
            className={`event ${side} ${selected === i ? "selected" : ""} ${drag?.i === i && drag.moved ? "dragging" : ""}`}
            style={{ left: percent(index) }}
            title={`${e.context} ${e.label}, frame ${e.frame} (drag to move)`}
            onPointerDown={(event) => {
              if (editing || event.button !== 0) return;
              event.currentTarget.setPointerCapture(event.pointerId);
              setDrag({ i, index: e.index, moved: false });
            }}
            onPointerMove={(event) => {
              if (drag?.i !== i) return;
              const next = frameAt(event.clientX);
              if (next !== drag.index || drag.moved) setDrag({ i, index: next, moved: drag.moved || next !== e.index });
            }}
            onPointerUp={() => {
              if (drag?.i !== i) return;
              setDrag(null);
              if (drag.moved && drag.index !== e.index) {
                void moveEvent(i, drag.index);
                setFrame(drag.index);
              } else {
                selectEvent(i);
                setFrame(e.index);
              }
            }}
            onPointerCancel={() => setDrag(null)}
          >
            {eventAbbreviation(e.label)}
          </button>
        );
      })}
    </div>
  );
}

/** Transport controls, frame scrubber, unlabeled-point strip, marked range and gait events. */
export function Timeline() {
  const trial = useStore((s) => s.trial);
  const frame = useStore((s) => s.frame);
  const playing = useStore((s) => s.playing);
  const speed = useStore((s) => s.speed);
  const range = useStore((s) => s.range);
  const setFrame = useStore((s) => s.setFrame);
  const step = useStore((s) => s.step);
  const togglePlay = useStore((s) => s.togglePlay);
  const setSpeed = useStore((s) => s.setSpeed);
  const nextProblem = useStore((s) => s.nextProblem);
  const markRange = useStore((s) => s.markRange);
  const clearRange = useStore((s) => s.clearRange);

  if (!trial) return <div className="timeline empty" />;
  const { meta, nFrames } = trial;
  const last = Math.max(1, nFrames - 1);
  const percent = (index: number) => `${(Math.max(0, Math.min(last, index)) / last) * 100}%`;
  const unlabeledHere = trial.unlabeledPerFrame[frame];
  return (
    <div className="timeline">
      <div className="transport">
        <button title="First frame (Home)" onClick={() => step(-frame)}>
          ⏮
        </button>
        <button title="Previous frame (←, Shift: 10)" onClick={() => step(-1)}>
          ◀
        </button>
        <button className="play" title="Play / pause (Space)" onClick={togglePlay}>
          {playing ? "❚❚" : "▶"}
        </button>
        <button title="Next frame (→, Shift: 10)" onClick={() => step(1)}>
          ▶
        </button>
        <button title="Last frame (End)" onClick={() => step(nFrames - 1 - frame)}>
          ⏭
        </button>
        <select value={speed} onChange={(event) => setSpeed(Number(event.target.value))} title="Playback speed">
          {SPEEDS.map((s) => (
            <option key={s} value={s}>
              {s}×
            </option>
          ))}
        </select>
        <span className="frame-readout">
          Frame <strong>{meta.first_frame + frame}</strong>
          <span className="muted">
            {" "}
            / {meta.first_frame + nFrames - 1} · {(frame / meta.point_rate).toFixed(2)} s
          </span>
        </span>
        <span className="transport-group">
          <span className={unlabeledHere ? "warn-text" : "muted"}>{unlabeledHere} unlabeled</span>
          <button className="wide" title="Back to where the previous unlabeled piece starts (Shift+N)" onClick={() => nextProblem(-1)}>
            ◀ N
          </button>
          <button className="wide" title="On to where the next unlabeled piece starts (N)" onClick={() => nextProblem(1)}>
            N ▶
          </button>
        </span>
        <span className="transport-group">
          <button className="wide" title="Mark range start ([)" onClick={() => markRange("start")}>
            [
          </button>
          <button className="wide" title="Mark range end (])" onClick={() => markRange("end")}>
            ]
          </button>
          {range && (
            <button className="wide" title="Clear range (Esc)" onClick={clearRange}>
              {meta.first_frame + range[0]}–{meta.first_frame + range[1]} ×
            </button>
          )}
        </span>
      </div>
      <div className="scrubber">
        <input
          type="range"
          min={0}
          max={last}
          value={frame}
          onChange={(event) => setFrame(Number(event.target.value))}
          aria-label="Frame"
        />
        <div className="track">
          <ProblemStrip counts={trial.unlabeledPerFrame} />
          {range && (
            <div
              className="range-mark"
              style={{ left: percent(range[0]), width: `calc(${percent(range[1])} - ${percent(range[0])} + 2px)` }}
            />
          )}
        </div>
        <EventTrack events={meta.events} last={last} />
      </div>
    </div>
  );
}
