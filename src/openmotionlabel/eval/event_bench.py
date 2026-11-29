"""Benchmark of gait-event detection on labeled trials that already have events.

Events are detected from the trial's labeled markers and force plates, ignoring the events in
the file, and compared with them (matched by label and side within 0.15 s). Marker events are
also compared with the trial's own clean plate contacts, the reference for when a foot lands
and leaves.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from openmotionlabel.events import (
    FOOT_OFF,
    FOOT_STRIKE,
    EventOptions,
    GaitEvent,
    detect_events,
    marker_events,
)
from openmotionlabel.forceplates import compute_force_plates
from openmotionlabel.io.c3d_io import ChannelKind, Trial, read_c3d

__all__ = ["EventRow", "event_row_dict", "run_event_benchmark", "summarize_events"]

LABELS = (FOOT_STRIKE, FOOT_OFF)


@dataclass
class EventRow:
    file: str
    frames: int = 0
    rate: float = 0.0
    seconds: float = 0.0
    file_events: int = 0
    contacts: int = 0
    clean: int = 0
    plate_events: int = 0
    marker_events: int = 0
    sides_checked: int = 0
    sides_agree: int = 0
    """Clean contacts whose foot matches the side of the file's event at the strike."""
    vs_file: dict[str, list[float]] = field(default_factory=dict)
    """Frames, ours minus the file's, by ``<source> <label>``."""
    missed: dict[str, int] = field(default_factory=dict)
    """File events with none of ours within 0.15 s, by label."""
    extra: dict[str, int] = field(default_factory=dict)
    """Our events with none of the file's within 0.15 s, by label."""
    vs_plates: dict[str, list[float]] = field(default_factory=dict)
    """Marker events minus the clean plate events they stand for, by label."""
    error: str = ""


def _positions(trial: Trial) -> dict[str, np.ndarray]:
    return {
        trial.labels[c]: trial.points[:, c].astype(np.float64)
        for c in trial.channels_of(ChannelKind.MARKER).tolist()
    }


def _match(
    ours: Sequence[GaitEvent], label: str, side: str, frame: float, window: int
) -> GaitEvent | None:
    near = [
        e for e in ours if e.label == label and e.context == side and abs(e.frame - frame) <= window
    ]
    return min(near, key=lambda e: abs(e.frame - frame)) if near else None


def _one(task: tuple[str, float]) -> EventRow:
    path, threshold = task
    row = EventRow(path)
    try:
        trial = read_c3d(path)
        began = time.perf_counter()
        options = EventOptions(threshold=threshold)
        positions = _positions(trial)
        plates = compute_force_plates(trial, threshold=threshold)
        found = detect_events(
            positions, trial.point_rate, trial.n_frames, plates=plates, options=options
        )
        row.seconds = time.perf_counter() - began
        rate = trial.point_rate
        row.frames, row.rate = trial.n_frames, rate
        window = max(1, round(options.window * rate))
        row.contacts = len(found.contacts)
        row.clean = sum(c.clean for c in found.contacts)
        row.plate_events = sum(e.source == "plate" for e in found.events)
        row.marker_events = sum(e.source == "markers" for e in found.events)
        file_events = [
            (e.label, e.context, e.time * rate - (trial.first_frame - 1))
            for e in trial.events
            if e.label in LABELS and e.context in ("Left", "Right")
        ]
        row.file_events = len(file_events)
        for c in found.contacts:
            if c.clean and c.side is not None and not math.isnan(c.start):
                near = [
                    (abs(f - c.start), side)
                    for label, side, f in file_events
                    if label == FOOT_STRIKE and abs(f - c.start) <= window
                ]
                if near:
                    row.sides_checked += 1
                    row.sides_agree += int(min(near)[1] == c.side)
        matched: set[int] = set()
        for label, side, frame in file_events:
            mine = _match(found.events, label, side, frame, window)
            if mine is None:
                row.missed[label] = row.missed.get(label, 0) + 1
                continue
            matched.add(id(mine))
            row.vs_file.setdefault(f"{mine.source} {label}", []).append(mine.frame - frame)
        for e in found.events:
            if id(e) not in matched:
                row.extra[e.label] = row.extra.get(e.label, 0) + 1
        # marker events against the clean plate contacts they stand for
        raw, _ = marker_events(positions, rate, options)
        for p in (e for e in found.events if e.source == "plate"):
            m = _match(raw, p.label, p.context, p.frame, window)
            if m is not None:
                row.vs_plates.setdefault(p.label, []).append(m.frame - p.frame)
    except Exception as error:  # one bad file must not stop a long benchmark
        row.error = f"{type(error).__name__}: {error}"
    return row


def run_event_benchmark(
    paths: Iterable[Path],
    *,
    threshold: float = 20.0,
    jobs: int = 1,
    progress: Callable[[EventRow], None] | None = None,
) -> list[EventRow]:
    tasks = [(str(p), threshold) for p in paths]
    rows: list[EventRow] = []
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for row in pool.map(_one, tasks, chunksize=4):
                rows.append(row)
                if progress:
                    progress(row)
    else:
        for task in tasks:
            row = _one(task)
            rows.append(row)
            if progress:
                progress(row)
    return rows


def _share(values: list[float], frames: float) -> float:
    return float(np.mean(np.abs(np.asarray(values)) <= frames)) if values else math.nan


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "n": len(values),
        "median": float(np.median(values)),
        "within_1": _share(values, 1),
        "within_3": _share(values, 3),
    }


def summarize_events(rows: Sequence[EventRow]) -> dict[str, Any]:
    ok = [r for r in rows if not r.error]
    out: dict[str, Any] = {
        "trials": len(ok),
        "errors": sum(1 for r in rows if r.error),
        "contacts": sum(r.contacts for r in ok),
        "clean": sum(r.clean for r in ok),
        "sides_agree": sum(r.sides_agree for r in ok) / max(1, sum(r.sides_checked for r in ok)),
        "sides_checked": sum(r.sides_checked for r in ok),
        "file_events": sum(r.file_events for r in ok),
    }
    for key in ("vs_file", "vs_plates"):
        pooled: dict[str, list[float]] = {}
        for r in ok:
            for name, values in getattr(r, key).items():
                pooled.setdefault(name, []).extend(values)
        out[key] = {name: _stats(values) for name, values in sorted(pooled.items())}
    for key in ("missed", "extra"):
        totals: dict[str, int] = {}
        for r in ok:
            for name, n in getattr(r, key).items():
                totals[name] = totals.get(name, 0) + n
        out[key] = totals
    frames = sum(r.frames for r in ok)
    out["seconds_per_1000_frames"] = 1000 * sum(r.seconds for r in ok) / frames if frames else 0.0
    return out


def event_row_dict(row: EventRow) -> dict[str, Any]:
    return asdict(row)
