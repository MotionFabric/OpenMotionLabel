"""Gap fills for a labeling state, as one edit command.

The fills are computed here (:mod:`openmotionlabel.gapfill.planner`) and stored in a
:class:`~openmotionlabel.core.commands.FillGaps` command, so undo, redo and replaying the edit
log give exactly the positions that were computed.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from openmotionlabel.core.commands import FillGaps
from openmotionlabel.core.state import LabelingState
from openmotionlabel.gapfill.gaps import Gap, GapKind, find_gaps
from openmotionlabel.gapfill.planner import FillPlan, plan_fill, plan_fills

__all__ = [
    "DEFAULT_MAX_ERROR",
    "DEFAULT_MAX_LENGTH",
    "FillResult",
    "fill_all",
    "fill_one",
    "gap_of",
    "open_gaps",
    "plan_dict",
]

DEFAULT_MAX_LENGTH = 50
"""Longest gap (frames) "fill all" fills by default."""
DEFAULT_MAX_ERROR = 5.0
"""Largest expected error (mm) "fill all" accepts by default."""


@dataclass
class FillResult:
    command: FillGaps | None
    """None when nothing could be filled."""
    report: dict[str, Any] = field(default_factory=dict)


def _traj(state: LabelingState) -> NDArray[np.float64]:
    return np.asarray(state.positions(fills=True), dtype=np.float64)


def open_gaps(
    state: LabelingState,
    *,
    labels: Sequence[int] | None = None,
    max_length: int | None = None,
    edges: bool = False,
    traj: NDArray[np.floating] | None = None,
) -> list[Gap]:
    """Gaps neither a sample nor a fill covers, by label; ``edges`` adds those at the start
    and end of the trial."""
    traj = _traj(state) if traj is None else traj
    present = ~np.isnan(traj[..., 0])
    gaps: list[Gap] = []
    for label_id in labels if labels is not None else range(traj.shape[1]):
        for gap in find_gaps(present[:, label_id], label_id):
            if (gap.kind == "inside" or edges) and (max_length is None or gap.length <= max_length):
                gaps.append(gap)
    return gaps


def gap_of(
    state: LabelingState, label_id: int, f0: int, f1: int
) -> tuple[Gap, NDArray[np.float64]]:
    """The gap ``[f0, f1)`` of a label, with the trajectories to fill it from: the label's own
    fills there are set aside, so the gap can be filled again."""
    if not 0 <= f0 < f1 <= state.n_frames:
        raise ValueError(f"frames {f0}-{f1 - 1} are outside the trial")
    traj = _traj(state)
    present = state.label_present()[:, label_id]
    if present[f0:f1].any():
        raise ValueError(f"{state.labels.name(label_id)} has samples in frames {f0}-{f1 - 1}")
    traj[f0:f1, label_id] = np.nan
    seen = ~np.isnan(traj[:, label_id, 0])
    if not seen.any():
        raise ValueError(f"{state.labels.name(label_id)} has no sample to fill from")
    kind: GapKind = "start" if not seen[:f0].any() else "end" if not seen[f1:].any() else "inside"
    return Gap(label_id, f0, f1, kind), traj


def _command(state: LabelingState, plans: Sequence[FillPlan], description: str) -> FillGaps | None:
    chosen = [
        (p.gap, p.choice, p.choice.xyz)
        for p in plans
        if p.choice is not None and p.choice.xyz is not None
    ]
    if not chosen:
        return None
    xyz = np.concatenate([np.round(values, 3) for _, _, values in chosen])
    return FillGaps(
        label=tuple(state.labels.name(gap.label) for gap, _, _ in chosen),
        f0=tuple(gap.f0 for gap, _, _ in chosen),
        f1=tuple(gap.f1 for gap, _, _ in chosen),
        xyz=tuple(float(v) for v in xyz.ravel()),
        method=tuple(option.method for _, option, _ in chosen),
        error=tuple(
            -1.0 if option.error is None else round(option.error, 2) for _, option, _ in chosen
        ),
        description=description,
    )


def plan_dict(state: LabelingState, plan: FillPlan) -> dict[str, Any]:
    """A plan as JSON-friendly data (positions rounded to 0.01 mm)."""

    def option(o: Any) -> dict[str, Any]:
        return {
            "method": o.method,
            "donors": [state.labels.name(d) for d in o.donors],
            "error": None if o.error is None else round(o.error, 2),
            "tests": o.tests,
            "reason": o.reason,
            "xyz": None if o.xyz is None else np.round(o.xyz, 2).ravel().tolist(),
        }

    return {
        "label": state.labels.name(plan.gap.label),
        "f0": plan.gap.f0,
        "f1": plan.gap.f1,
        "kind": plan.gap.kind,
        "options": [option(o) for o in plan.options],
        "choice": None if plan.choice is None else plan.choice.method,
        "reason": plan.reason,
    }


def fill_one(
    state: LabelingState,
    label_id: int,
    f0: int,
    f1: int,
    *,
    method: str = "auto",
    donors: Sequence[int] | None = None,
) -> tuple[FillResult, FillPlan]:
    """Fill one gap (again, if it is filled already) with ``method`` (``auto``: the method
    expected to be most accurate)."""
    began = time.perf_counter()
    gap, traj = gap_of(state, label_id, f0, f1)
    plan = plan_fill(traj, gap, method=method, donors=donors)
    name = state.labels.name(label_id)
    command = _command(state, [plan], "")
    report: dict[str, Any] = {
        "gaps": 1,
        "filled": int(command is not None),
        "frames": gap.length if command is not None else 0,
        "methods": {plan.choice.method: 1} if command is not None and plan.choice else {},
        "skipped": []
        if command is not None
        else [{"label": name, "f0": f0, "f1": f1, "reason": plan.reason or "no method applies"}],
        "seconds": round(time.perf_counter() - began, 3),
    }
    return FillResult(command, report), plan


def fill_all(
    state: LabelingState,
    *,
    labels: Sequence[int] | None = None,
    method: str = "auto",
    max_length: int | None = DEFAULT_MAX_LENGTH,
    max_error: float | None = DEFAULT_MAX_ERROR,
    edges: bool = False,
) -> FillResult:
    """Fill every open gap of up to ``max_length`` frames (of ``labels``, else of every label)
    whose fill is expected to be within ``max_error`` mm."""
    began = time.perf_counter()
    traj = _traj(state)
    gaps = open_gaps(state, labels=labels, max_length=max_length, edges=edges, traj=traj)
    plans = plan_fills(traj, gaps, method=method, max_error=max_error)
    filled = [p for p in plans if p.choice is not None]
    methods: dict[str, int] = {}
    for p in filled:
        assert p.choice is not None
        methods[p.choice.method] = methods.get(p.choice.method, 0) + 1
    errors = [p.choice.error for p in filled if p.choice is not None and p.choice.error is not None]
    command = _command(state, plans, f"Fill {len(filled)} gap{'s' if len(filled) != 1 else ''}")
    report: dict[str, Any] = {
        "gaps": len(gaps),
        "filled": len(filled),
        "frames": sum(p.gap.length for p in filled),
        "methods": methods,
        "mean_error": round(float(np.mean(errors)), 2) if errors else None,
        "skipped": [
            {
                "label": state.labels.name(p.gap.label),
                "f0": p.gap.f0,
                "f1": p.gap.f1,
                "reason": p.reason or "no method applies",
            }
            for p in plans
            if p.choice is None
        ],
        "seconds": round(time.perf_counter() - began, 3),
    }
    return FillResult(command, report)
