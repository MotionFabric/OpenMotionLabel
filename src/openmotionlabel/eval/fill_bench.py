"""Benchmark of gap filling on labeled trials.

Stretches of a labeled marker are hidden where it was seen, filled by every method (and by
``auto``, which picks one per gap) and compared with what was hidden. Stretches are taken
where the marker moves smoothly, so a label that jumps to another marker (archives have a few)
does not count as a fill error.
"""

from __future__ import annotations

import time
import zlib
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from openmotionlabel.gapfill import METHODS, Gap, plan_fill
from openmotionlabel.io.c3d_io import ChannelKind, Trial, read_c3d
from openmotionlabel.markerset.schema import load_markerset

__all__ = [
    "LENGTHS",
    "FillCase",
    "case_dict",
    "label_trajectories",
    "run_fill_benchmark",
    "summarize_fill",
]

LENGTHS = (5, 10, 20, 30, 50)
"""Gap lengths (frames) tried, in turn."""

_MARGIN = 10
"""Frames the marker must be seen on each side of a hidden stretch."""
_SMOOTH = 25.0
"""Largest second difference (mm per frame²) inside a hidden stretch: more is a label jump."""


@dataclass
class FillCase:
    file: str
    label: str
    segment: str
    length: int
    errors: dict[str, float | None] = field(default_factory=dict)
    """RMS error (mm) of each method; None where it could not fill the stretch."""
    estimates: dict[str, float | None] = field(default_factory=dict)
    """The error each method was expected to have (tested near the stretch)."""
    choice: str | None = None
    """The method ``auto`` picked."""
    seconds: float = 0.0
    error: str = ""


def label_trajectories(trial: Trial) -> tuple[list[str], NDArray[np.float64]]:
    """The labeled markers of ``trial`` and their positions (frames × markers × 3)."""
    channels = trial.channels_of(ChannelKind.MARKER)
    names = [trial.labels[c] for c in channels.tolist()]
    return names, np.asarray(trial.points[:, channels], dtype=np.float64)


def _pick(
    traj: NDArray[np.float64], label: int, length: int, rng: np.random.Generator
) -> int | None:
    """A start frame where the marker is seen around a smooth stretch of ``length`` frames."""
    present = ~np.isnan(traj[:, label, 0])
    n = len(present)
    cumulative = np.concatenate([[0], np.cumsum(present)])
    starts = np.arange(_MARGIN, n - length - _MARGIN + 1)
    if not len(starts):
        return None
    span = length + 2 * _MARGIN
    ok = cumulative[starts + length + _MARGIN] - cumulative[starts - _MARGIN] == span
    candidates = starts[ok]
    for start in rng.permutation(candidates)[:20].tolist():
        stretch = traj[start - 2 : start + length + 2, label]
        if np.linalg.norm(np.diff(stretch, 2, axis=0), axis=1).max() <= _SMOOTH:
            return int(start)
    return None


def _one(task: tuple[str, str, Sequence[int], int, int]) -> list[FillCase]:
    path, key, lengths, per_trial, seed = task
    markerset = load_markerset(key)
    segment_of = {m.name: m.segment or "" for m in markerset.markers}
    try:
        trial = read_c3d(path)
        names, traj = label_trajectories(trial)
    except Exception as error:  # one bad file must not stop a long benchmark
        return [FillCase(path, "", "", 0, error=f"{type(error).__name__}: {error}")]
    present = ~np.isnan(traj[..., 0])
    targets = [
        i for i, name in enumerate(names) if name in segment_of and present[:, i].mean() >= 0.5
    ]
    rng = np.random.default_rng([seed, zlib.crc32(Path(path).name.encode())])
    cases: list[FillCase] = []
    for k in range(per_trial if targets else 0):
        label = int(rng.choice(targets))
        length = int(lengths[k % len(lengths)])
        start = _pick(traj, label, length, rng)
        if start is None:
            continue
        truth = traj[start : start + length, label].copy()
        hidden = traj.copy()
        hidden[start : start + length, label] = np.nan
        case = FillCase(path, names[label], segment_of[names[label]], length)
        began = time.perf_counter()
        try:
            plan = plan_fill(hidden, Gap(label, start, start + length, "inside"))
        except Exception as error:
            case.error = f"{type(error).__name__}: {error}"
            cases.append(case)
            continue
        case.seconds = time.perf_counter() - began
        for option in plan.options:
            if option.xyz is None:
                case.errors[option.method] = None
            else:
                rms = float(np.sqrt(((option.xyz - truth) ** 2).sum(axis=1).mean()))
                case.errors[option.method] = rms
            case.estimates[option.method] = option.error
        if plan.choice is not None:
            case.choice = plan.choice.method
            case.errors["auto"] = case.errors[plan.choice.method]
            case.estimates["auto"] = plan.choice.error
        cases.append(case)
    return cases


def run_fill_benchmark(
    paths: Iterable[Path],
    key: str,
    *,
    lengths: Sequence[int] = LENGTHS,
    per_trial: int = 20,
    jobs: int = 1,
    seed: int = 0,
    progress: Callable[[list[FillCase]], None] | None = None,
) -> list[FillCase]:
    """Hide ``per_trial`` stretches in every trial (lengths taken in turn from ``lengths``)."""
    tasks = [(str(p), key, tuple(lengths), per_trial, seed) for p in paths]
    cases: list[FillCase] = []
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for result in pool.map(_one, tasks):
                cases.extend(result)
                if progress:
                    progress(result)
    else:
        for task in tasks:
            result = _one(task)
            cases.extend(result)
            if progress:
                progress(result)
    return cases


def _stats(values: list[float]) -> dict[str, float]:
    array = np.asarray(values)
    return {
        "n": len(array),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
    }


def summarize_fill(cases: Sequence[FillCase]) -> dict[str, Any]:
    """RMS errors per method and gap length; ``auto`` is the method picked per gap."""
    scored = [c for c in cases if not c.error]
    out: dict[str, Any] = {"cases": len(scored), "errors": sum(1 for c in cases if c.error)}
    lengths = sorted({c.length for c in scored})
    table: dict[str, dict[str, Any]] = {}
    for method in (*METHODS, "auto"):
        row: dict[str, Any] = {}
        for length in [*lengths, "all"]:
            values = [
                c.errors[method]
                for c in scored
                if c.errors.get(method) is not None and (length == "all" or c.length == length)
            ]
            row[str(length)] = _stats([v for v in values if v is not None]) if values else None
        table[method] = row
    out["methods"] = table
    picked: dict[str, int] = {}
    for c in scored:
        picked[c.choice or "none"] = picked.get(c.choice or "none", 0) + 1
    out["auto_choices"] = picked
    pairs = [
        (c.estimates["auto"], c.errors["auto"])
        for c in scored
        if c.estimates.get("auto") is not None and c.errors.get("auto") is not None
    ]
    if pairs:
        estimate, actual = (np.asarray(v, dtype=float) for v in zip(*pairs, strict=True))
        out["estimate"] = {
            "median_ratio": float(np.median(actual / np.maximum(estimate, 0.05))),
            "within_2x": float(np.mean(actual <= 2 * estimate + 0.5)),
        }
    segments: dict[str, list[float]] = {}
    for c in scored:
        value = c.errors.get("auto")
        if value is not None:
            segments.setdefault(c.segment, []).append(value)
    out["segments"] = {s: _stats(v) for s, v in sorted(segments.items())}
    out["seconds_per_gap"] = float(np.mean([c.seconds for c in scored])) if scored else 0.0
    return out


def case_dict(case: FillCase) -> dict[str, Any]:
    return asdict(case)
