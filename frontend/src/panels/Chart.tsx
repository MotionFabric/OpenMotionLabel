import { useEffect, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";

import { useStore } from "../store";

export interface ChartSeries {
  label: string;
  color: string;
  values: (number | null)[];
  /** Dash pattern (px), for fills and previews. */
  dash?: number[];
  width?: number;
}

interface Props {
  x: number[];
  series: ChartSeries[];
  unit?: string;
  height?: number;
  /** Show the legend (default true). */
  legend?: boolean;
}

const AXIS = { stroke: "#8a94a3", grid: { stroke: "#20262e" }, ticks: { stroke: "#2d3540" } };

/** A time-series chart over frames, with a line at the current frame; click to jump there. */
export function Chart({ x, series, unit, height = 140, legend = true }: Props) {
  const host = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const element = host.current;
    if (!element) return;
    const widthOf = () => Math.max(200, element.clientWidth);
    const chart = new uPlot(
      {
        width: widthOf(),
        height,
        cursor: { sync: { key: "frames" }, drag: { x: false, y: false }, points: { size: 5 } },
        legend: { live: true, show: legend },
        scales: { x: { time: false } },
        axes: [{ ...AXIS }, { ...AXIS, size: 60, label: unit }],
        series: [
          { label: "frame" },
          ...series.map((s) => ({ label: s.label, stroke: s.color, width: s.width ?? 1.5, dash: s.dash })),
        ],
      },
      [x, ...series.map((s) => s.values)] as uPlot.AlignedData,
      element,
    );
    const line = document.createElement("div");
    line.className = "frame-line";
    chart.over.appendChild(line);
    const place = (frame: number) => {
      line.style.transform = `translateX(${chart.valToPos(frame, "x")}px)`;
    };
    place(useStore.getState().frame);
    const unsubscribe = useStore.subscribe((state, previous) => {
      if (state.frame !== previous.frame) place(state.frame);
    });
    const onClick = (event: MouseEvent) => {
      // From the click position: uPlot's cursor index only updates on mouse moves.
      const value = chart.posToVal(event.offsetX, "x");
      if (Number.isFinite(value)) useStore.getState().setFrame(Math.round(value));
    };
    chart.over.addEventListener("click", onClick);
    const observer = new ResizeObserver(() => {
      chart.setSize({ width: widthOf(), height });
      place(useStore.getState().frame);
    });
    observer.observe(element);
    return () => {
      observer.disconnect();
      unsubscribe();
      chart.over.removeEventListener("click", onClick);
      chart.destroy();
    };
  }, [x, series, unit, height, legend]);

  return <div className="chart" ref={host} />;
}
