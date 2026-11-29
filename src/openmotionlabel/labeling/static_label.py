"""Auto-label a static trial: consensus cloud, template fit, then a label for every sample.

The result is an :class:`~openmotionlabel.core.commands.ApplyLabels` command (one undo step)
plus a report. Labels that should not change act as *pins*: the cluster they sit on is fixed to
that marker during the fit. Labels set by a person always pin; labels read from the file pin in
``"keep"`` mode and are replaced in ``"relabel"`` mode.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from openmotionlabel.core.commands import ApplyLabels
from openmotionlabel.core.state import LabelingState
from openmotionlabel.core.tracklets import UNLABELED, Ghost, Source
from openmotionlabel.labeling.consensus import Consensus, build_consensus
from openmotionlabel.labeling.static_fit import FitOptions, StaticFit, fit_static
from openmotionlabel.labeling.template import StaticTemplate
from openmotionlabel.markerset.schema import MarkerSet

__all__ = ["ENGINE", "STATIC_SPEED", "Mode", "StaticResult", "autolabel_static", "typical_speed"]

ENGINE = "static-1"
Mode = Literal["keep", "relabel"]
UNCERTAIN = 0.5
"""Labels with a lower confidence are reported as uncertain."""
STATIC_SPEED = 40.0
"""mm/s: trials whose markers typically move slower than this count as static (statics
measure below 25 mm/s, walking trials mostly 400-1100, long recordings with pauses ~80)."""


def typical_speed(points: np.ndarray, rate: float) -> float:
    """How fast markers typically move (mm/s): the median over channels of each channel's
    median step between frames. Rare jumps (Nexus linking two markers) do not count, so a
    static trial with scrambled channels still reads as static; walking reads as ~1000 mm/s."""
    steps = np.linalg.norm(np.diff(np.asarray(points, dtype=np.float64), axis=0), axis=2)
    per_channel = [
        float(np.median(column[np.isfinite(column)]))
        for column in steps.T
        if np.isfinite(column).sum() >= 3
    ]
    return float(np.median(per_channel)) * rate if per_channel else 0.0


@dataclass
class StaticResult:
    command: ApplyLabels
    fit: StaticFit
    consensus: Consensus
    report: dict[str, Any]


def _pins(
    state: LabelingState, consensus: Consensus, template: StaticTemplate, mode: Mode
) -> dict[int, str]:
    """Clusters whose samples carry a label that must stay (cluster -> marker name)."""
    table = state.table
    present = state.tk_of >= 0
    ids = state.tk_of[present]
    label = table.label[ids]
    source = table.source[ids]
    keep = {int(Source.MANUAL), int(Source.LOCKED)} | (
        {int(Source.IMPORTED)} if mode == "keep" else set()
    )
    fixed = (label != UNLABELED) & ~table.deleted[ids] & np.isin(source, list(keep))
    cluster = consensus.member[present]
    votes: dict[int, Counter[int]] = {}
    for c, lab in zip(
        cluster[fixed & (cluster >= 0)].tolist(),
        label[fixed & (cluster >= 0)].tolist(),
        strict=True,
    ):
        votes.setdefault(c, Counter())[lab] += 1
    chosen: dict[str, tuple[int, int]] = {}
    for c, counter in votes.items():
        lab, count = counter.most_common(1)[0]
        name = state.labels.name(lab)
        if count < 3 or count < 0.8 * sum(counter.values()) or name not in template.markers:
            continue
        if name not in chosen or chosen[name][1] < count:
            chosen[name] = (c, count)
    return {c: name for name, (c, _) in chosen.items()}


def _sample_labels(
    state: LabelingState, consensus: Consensus, fit: StaticFit, max_step: float
) -> tuple[np.ndarray, np.ndarray]:
    """(F, C) marker index and ghost class of every sample.

    Samples in a cluster take its label. A sample that fits no cluster (the marker moved away
    from where it mostly stood: an arm raised, the head turned) takes the label of the samples
    before or after it in the same unbroken channel, while the motion is continuous (steps
    below ``max_step`` mm) and the label is free in that frame.
    """
    k = consensus.n_clusters
    label_of = np.full(k + 1, -1, dtype=np.int64)  # index k = no cluster
    label_of[:k] = fit.marker_of_point
    ghost_of = np.full(k + 1, int(Ghost.NOISE), dtype=np.int64)
    ghost_of[:k] = fit.point_class
    member = np.where(consensus.member >= 0, consensus.member, k)
    present = state.tk_of >= 0
    marker = label_of[member]
    marker[~present] = -1
    ghost = np.where(marker >= 0, 0, ghost_of[member])
    n_frames = state.n_frames
    used = np.zeros((n_frames, len(fit.markers)), dtype=bool)
    rows, cols = np.nonzero(marker >= 0)
    used[rows, marker[rows, cols]] = True
    loose = (consensus.member < 0) & present
    points = state.points
    for c in np.flatnonzero(loose.any(axis=0)).tolist():
        step = np.full(n_frames, np.inf)
        step[1:] = np.linalg.norm(points[1:, c] - points[:-1, c], axis=1)
        linked = present[:, c] & np.roll(present[:, c], 1) & (step < max_step)
        linked[0] = False  # frame f is linked to f - 1
        for direction in (1, -1):
            order = range(1, n_frames) if direction == 1 else range(n_frames - 2, -1, -1)
            for f in order:
                prev = f - direction
                if not loose[f, c] or marker[f, c] >= 0:
                    continue
                joined = linked[f] if direction == 1 else linked[prev]
                j = int(marker[prev, c])
                if joined and j >= 0 and not used[f, j]:
                    marker[f, c] = j
                    ghost[f, c] = 0
                    used[f, j] = True
    return marker, ghost


def _runs(
    state: LabelingState, consensus: Consensus, fit: StaticFit, max_step: float = 40.0
) -> tuple[list[int], list[int], list[int], list[str], list[float], list[int]]:
    names = fit.markers
    conf_of = np.zeros(len(names) + 1)
    conf_of[: len(names)] = np.nan_to_num(fit.confidence, nan=0.0)
    labels, ghosts = _sample_labels(state, consensus, fit, max_step)
    out: tuple[list[int], list[int], list[int], list[str], list[float], list[int]] = (
        [], [], [], [], [], [],
    )  # fmt: skip
    for c in range(state.n_channels):
        frames = np.flatnonzero(state.tk_of[:, c] >= 0)
        if not len(frames):
            continue
        marker = labels[frames, c]
        ghost = ghosts[frames, c]
        code = (marker + 2) * 16 + ghost
        cut = np.flatnonzero(np.diff(code) != 0) + 1
        starts = np.concatenate([[0], cut])
        stops = np.concatenate([cut, [len(frames)]])
        for a, b in zip(starts.tolist(), stops.tolist(), strict=True):
            j = int(marker[a])
            out[0].append(c)
            out[1].append(int(frames[a]))
            out[2].append(int(frames[b - 1]) + 1)
            out[3].append(names[j] if j >= 0 else "")
            out[4].append(round(float(conf_of[j]), 3) if j >= 0 else 0.0)
            out[5].append(int(ghost[a]))
    return out


def autolabel_static(
    state: LabelingState,
    markerset: MarkerSet,
    template: StaticTemplate,
    *,
    mode: Mode = "keep",
    height: float | None = None,
    options: FitOptions | None = None,
    extra_pins: dict[int, str] | None = None,
) -> StaticResult:
    """Label a static trial. Nothing changes until the returned command is executed.

    ``extra_pins`` adds pins by cluster index (the consensus is deterministic, so indices from
    an earlier run of the same trial stay valid); used to simulate a user's corrections.
    """
    started = time.perf_counter()
    points = state.points.astype(np.float64)
    deleted = state.table.deleted[np.maximum(state.tk_of, 0)] & (state.tk_of >= 0)
    points[deleted] = np.nan
    consensus = build_consensus(points)
    pins = {**_pins(state, consensus, template, mode), **(extra_pins or {})}
    fit = fit_static(
        consensus.points,
        template,
        height=height,
        pins=pins,
        alternatives=[a.options for a in markerset.alternatives],
        options=options,
    )
    channel, f0, f1, label, conf, ghost = _runs(state, consensus, fit)
    found = fit.found
    command = ApplyLabels(
        channel=tuple(channel),
        f0=tuple(f0),
        f1=tuple(f1),
        label=tuple(label),
        conf=tuple(conf),
        ghost=tuple(ghost),
        replace=mode == "relabel",
        description=f"Auto-label static ({len(found)} markers)",
        engine=f"{ENGINE}; {template.source} template for {template.markerset}",
    )
    required = [n for n in fit.markers if n not in template.optional]
    uncertain = [
        n
        for n, c in zip(fit.markers, fit.confidence.tolist(), strict=True)
        if np.isfinite(c) and c < UNCERTAIN
    ]
    ghosts = Counter(
        Ghost(int(g)).name.lower()
        for g, j in zip(fit.point_class, fit.marker_of_point, strict=True)
        if j < 0
    )
    warnings = list(fit.warnings)
    if found and len(uncertain) > 0.3 * len(found):
        warnings.append(
            "many labels are uncertain: check them, or label a few by hand and run again"
        )
    if consensus.moving:
        warnings.append("the subject moved during the trial; some samples may stay unlabeled")
    report = {
        "markers": len(found),
        "expected": len(required),
        "labeled": found,
        "missing": [n for n in required if n not in found],
        "uncertain": uncertain,
        "confidence": {
            n: round(float(c), 3)
            for n, c in zip(fit.markers, fit.confidence.tolist(), strict=True)
            if np.isfinite(c)
        },
        "heading": round(fit.heading, 1),
        "height": round(fit.height),
        "variant": fit.variant,
        "template": template.source,
        "template_trials": template.trials,
        "clusters": consensus.n_clusters,
        "ghosts": dict(ghosts),
        "pins": len(pins),
        "mode": mode,
        "margin": None if not np.isfinite(fit.margin) else round(fit.margin, 2),
        "warnings": warnings,
        "seconds": round(time.perf_counter() - started, 3),
    }
    return StaticResult(command, fit, consensus, report)
