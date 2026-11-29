"""Choosing how to fill a gap, and how far to trust the result.

For every gap, each method that applies is run. Donors come from the markers around the gap:
the one that moved most like the gap's marker (pattern), the most rigid ones (rigid), or the
nearest ones (regression). Each method is then *tried on the trial itself*: stretches of the
same length near the gap, where the marker was seen, are hidden and filled the same way. The
error there estimates the error in the gap, and ``auto`` picks the method with the smallest
estimate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from openmotionlabel.gapfill.gaps import Gap, GapKind
from openmotionlabel.gapfill.methods import (
    METHODS,
    MIN_SPREAD,
    Side,
    fill_pattern,
    fill_rigid,
    fill_spline,
    fill_woltring,
    regression_fills,
)

__all__ = [
    "PREDICTORS",
    "SPLINE_MAX",
    "DonorScore",
    "FillOption",
    "FillPlan",
    "plan_fill",
    "plan_fills",
    "rank_donors",
]

SPLINE_MAX = 10
"""Longest gap (frames) ``auto`` fills with a spline when no estimate of the error exists."""

PREDICTORS = 10
"""Nearest markers a regression fill predicts from."""

FloatArray = NDArray[np.float64]

_SIDES: dict[GapKind, Side] = {"inside": "both", "start": "right", "end": "left"}


@dataclass(frozen=True)
class DonorScore:
    """How a candidate donor moved with the gap's marker around the gap."""

    label: int
    distance: float
    """Median distance between the two (mm)."""
    distance_sd: float
    """Spread of the distance between the two (mm): small for markers on one rigid segment."""
    offset_sd: float
    """Spread of the offset between the two (mm): small when they move alike."""


@dataclass(frozen=True)
class FillOption:
    """One way to fill a gap."""

    method: str
    donors: tuple[int, ...] = ()
    xyz: FloatArray | None = field(default=None, repr=False)
    """The filled positions (gap length × 3), or None if the method cannot fill this gap."""
    error: float | None = None
    """Estimated error (mm, RMS), from the same fill tried near the gap; None if untested."""
    tests: int = 0
    """Stretches the error was estimated on."""
    reason: str = ""
    """Why the method cannot fill the gap."""


@dataclass(frozen=True)
class FillPlan:
    gap: Gap
    options: tuple[FillOption, ...]
    choice: FillOption | None
    """The option to use (None: no method can fill the gap well enough)."""
    reason: str = ""


def rank_donors(
    traj: NDArray[np.floating], gap: Gap, *, reach: int | None = None, least: int = 10
) -> list[DonorScore]:
    """Markers usable as donors for ``gap``: present throughout the gap and seen together with
    its marker at least ``least`` times within ``reach`` frames of it. Most rigid first."""
    n_frames = traj.shape[0]
    reach = reach if reach is not None else max(100, 3 * gap.length)
    lo, hi = max(0, gap.f0 - reach), min(n_frames, gap.f1 + reach)
    present = ~np.isnan(traj[..., 0])
    window = np.asarray(traj[lo:hi], dtype=np.float64)
    together = present[lo:hi] & present[lo:hi, gap.label, None]
    candidate = present[gap.f0 : gap.f1].all(axis=0) & (together.sum(axis=0) >= least)
    candidate[gap.label] = False
    columns = np.flatnonzero(candidate)
    if not len(columns):
        return []
    offsets = window[:, gap.label, None, :] - window[:, columns]
    offsets[~together[:, columns]] = np.nan
    distances = np.linalg.norm(offsets, axis=2)
    middle = np.nanmedian(distances, axis=0)
    distance_sd = 1.4826 * np.nanmedian(np.abs(distances - middle), axis=0)
    centre = np.nanmedian(offsets, axis=0)
    spread = 1.4826 * np.nanmedian(np.abs(offsets - centre), axis=0)
    offset_sd = np.sqrt((spread**2).sum(axis=1))
    scores = [
        DonorScore(int(c), float(d), float(s), float(o))
        for c, d, s, o in zip(columns, middle, distance_sd, offset_sd, strict=True)
    ]
    scores.sort(key=lambda s: (s.distance_sd, s.label))
    return scores


def _frame_near(traj: NDArray[np.floating], gap: Gap) -> int:
    return gap.f0 if gap.f0 < traj.shape[0] else gap.f0 - 1


def _rigid_sets(
    traj: NDArray[np.floating], gap: Gap, ranked: Sequence[DonorScore]
) -> list[tuple[int, ...]]:
    """Donor sets for a rigid fill: the three most rigid donors that do not lie on one line
    (with a fourth one that is nearly as rigid), and the two most rigid ones far enough apart
    to define a line (for segments with only two other markers)."""
    frame = _frame_near(traj, gap)
    sets: list[tuple[int, ...]] = []
    chosen: list[DonorScore] = []
    for score in ranked:
        if len(chosen) == 3:
            if score.distance_sd <= 1.5 * chosen[-1].distance_sd + 0.5:
                chosen.append(score)
            break
        if len(chosen) == 2:
            points = np.asarray(traj[frame, [c.label for c in chosen] + [score.label]], float)
            if np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[1] < MIN_SPREAD:
                continue
        chosen.append(score)
    if len(chosen) >= 3:
        sets.append(tuple(c.label for c in chosen))
    if ranked:
        first = ranked[0].label
        for score in ranked[1:]:
            span = np.linalg.norm(np.asarray(traj[frame, score.label] - traj[frame, first], float))
            if span >= 2 * MIN_SPREAD:
                sets.append((first, score.label))
                break
    return sets


def _run(
    method: str, traj: NDArray[np.floating], x: FloatArray, donors: tuple[int, ...], gap: Gap
) -> FloatArray | None:
    if method == "spline":
        return fill_spline(x, gap.f0, gap.f1) if gap.kind == "inside" else None
    if method == "woltring":
        return fill_woltring(x, gap.f0, gap.f1) if gap.kind == "inside" else None
    if method == "pattern":
        return fill_pattern(x, traj[:, donors[0]], gap.f0, gap.f1) if donors else None
    if method == "rigid":
        return fill_rigid(x, traj[:, list(donors)], gap.f0, gap.f1) if len(donors) >= 2 else None
    raise ValueError(f"unknown fill method {method!r}")


_MARGIN = 3
"""Frames a test stretch needs on each side, like the samples a fill starts from."""


def _test_stretches(
    present: NDArray[np.bool_], gap: Gap, count: int, reach: int
) -> list[tuple[int, GapKind]]:
    """Up to ``count`` stretches of the gap's length near the gap, where its marker was seen,
    as (first frame, kind): non-overlapping, nearest first."""
    n_frames, length = len(present), gap.length
    before = _MARGIN if gap.kind != "end" else 0  # an "end" test has nothing after it
    after = _MARGIN if gap.kind != "start" else 0
    cumulative = np.concatenate([[0], np.cumsum(present)])
    starts = np.arange(
        max(before, gap.f0 - reach), min(n_frames - length - after + 1, gap.f1 + reach)
    )
    if not len(starts):
        return []
    seen = cumulative[starts + length + after] - cumulative[starts - before]
    starts = starts[seen == length + before + after]
    centre = (gap.f0 + gap.f1) / 2
    starts = starts[np.argsort(np.abs(starts + length / 2 - centre), kind="stable")]
    chosen: list[int] = []
    for s in starts.tolist():
        if all(abs(s - c) >= length + _MARGIN for c in chosen):
            chosen.append(s)
            if len(chosen) == count:
                break
    return [(s, gap.kind) for s in chosen]


def _rms(squared: list[FloatArray]) -> tuple[float | None, int]:
    if not squared:
        return None, 0
    return float(np.sqrt(np.concatenate(squared).mean())), len(squared)


def _test(
    method: str,
    traj: NDArray[np.floating],
    x: FloatArray,
    donors: tuple[int, ...],
    gap: Gap,
    stretches: list[tuple[int, GapKind]],
) -> tuple[float | None, int]:
    squared: list[FloatArray] = []
    for start, kind in stretches:
        stop = start + gap.length
        hidden = x.copy()
        if kind == "start":
            hidden[:stop] = np.nan
        elif kind == "end":
            hidden[start:] = np.nan
        else:
            hidden[start:stop] = np.nan
        estimate = _run(method, traj, hidden, donors, Gap(gap.label, start, stop, kind))
        if estimate is not None:
            squared.append(((estimate - x[start:stop]) ** 2).sum(axis=1))
    return _rms(squared)


def _regression(
    traj: NDArray[np.floating],
    x: FloatArray,
    donors: tuple[int, ...],
    gap: Gap,
    stretches: list[tuple[int, GapKind]],
) -> FillOption:
    """The gap filled by a model learned from every other frame; each test stretch by a model
    learned without that stretch."""
    gaps = [(gap.f0, gap.f1)] + [(s, s + gap.length) for s, _ in stretches]
    sides = [_SIDES[gap.kind]] + [_SIDES[kind] for _, kind in stretches]
    fills = regression_fills(x, traj[:, list(donors)], gaps, sides=sides)
    fill = fills[0]
    if fill is None:
        return FillOption("regression", donors, reason="too few frames to learn from")
    squared = [
        ((test - x[f0:f1]) ** 2).sum(axis=1)
        for test, (f0, f1) in zip(fills[1:], gaps[1:], strict=True)
        if test is not None
    ]
    error, count = _rms(squared)
    return FillOption("regression", donors, fill, error, count)


def _better(a: FillOption | None, b: FillOption) -> FillOption:
    """The option with the lower tested error (an untested one only beats nothing)."""
    if a is None or a.xyz is None:
        return b
    if b.xyz is None or b.error is None:
        return a
    return b if a.error is None or b.error < a.error else a


def _fallback(
    options: Sequence[FillOption], gap: Gap, ranked: Sequence[DonorScore]
) -> FillOption | None:
    """Without error estimates: rigid, else a pattern with a donor that moves alike, else a
    spline for a short gap."""
    usable = {o.method: o for o in options if o.xyz is not None}
    if "rigid" in usable and len(usable["rigid"].donors) >= 3:
        return usable["rigid"]
    if "pattern" in usable and ranked and min(r.offset_sd for r in ranked) < 5.0:
        return usable["pattern"]
    if "spline" in usable and gap.length <= SPLINE_MAX:
        return usable["spline"]
    return None


_WINDOW = 1100
"""Frames on each side of a gap that any method (or test of one) looks at."""


def plan_fill(
    traj: NDArray[np.floating],
    gap: Gap,
    *,
    method: str = "auto",
    donors: Sequence[int] | None = None,
    tests: int = 4,
) -> FillPlan:
    """How to fill ``gap`` of ``traj`` (frames × labels × 3, NaN where missing).

    ``method`` is ``auto`` or one of :data:`~openmotionlabel.gapfill.methods.METHODS`;
    ``donors`` replaces the automatic choice of donors (one for pattern, two or more for
    rigid, three or more for regression).
    """
    if method != "auto" and method not in METHODS:
        raise ValueError(f"unknown fill method {method!r} (use auto or {', '.join(METHODS)})")
    lo, hi = max(0, gap.f0 - _WINDOW), min(traj.shape[0], gap.f1 + _WINDOW)
    if lo == 0 and hi == traj.shape[0]:
        return _plan(traj, gap, method, donors, tests)
    local = Gap(gap.label, gap.f0 - lo, gap.f1 - lo, gap.kind)
    plan = _plan(traj[lo:hi], local, method, donors, tests)
    return FillPlan(gap, plan.options, plan.choice, plan.reason)


def _plan(
    traj: NDArray[np.floating],
    gap: Gap,
    method: str,
    donors: Sequence[int] | None,
    tests: int,
) -> FillPlan:
    x = np.asarray(traj[:, gap.label], dtype=np.float64)
    ranked = rank_donors(traj, gap)
    chosen = tuple(int(d) for d in donors) if donors else None
    stretches = (
        _test_stretches(~np.isnan(x[:, 0]), gap, tests, max(250, 6 * gap.length)) if tests else []
    )
    options = []
    for name in METHODS if method == "auto" else (method,):
        if name in ("spline", "woltring"):
            if gap.kind != "inside":
                options.append(FillOption(name, reason="needs samples on both sides of the gap"))
                continue
            sets: list[tuple[int, ...]] = [()]
        elif name == "pattern":
            by_offset = sorted(ranked, key=lambda s: (s.offset_sd, s.label))
            sets = [chosen[:1]] if chosen else [(s.label,) for s in by_offset[:2]]
        elif name == "rigid":
            sets = [chosen] if chosen and len(chosen) >= 2 else _rigid_sets(traj, gap, ranked)
        else:  # regression
            nearest = sorted(ranked, key=lambda s: (s.distance, s.label))[:PREDICTORS]
            sets = [chosen] if chosen else [tuple(s.label for s in nearest)]
        if name not in ("spline", "woltring") and not any(sets):
            options.append(FillOption(name, reason="no marker is present throughout the gap"))
            continue
        best: FillOption | None = None
        for used in sets:
            if name == "regression":
                if len(used) < 3:
                    continue
                option = _regression(traj, x, used, gap, stretches)
            else:
                xyz = _run(name, traj, x, used, gap)
                if xyz is None:
                    option = FillOption(
                        name, used, reason="the samples around the gap do not allow it"
                    )
                else:
                    error, count = _test(name, traj, x, used, gap, stretches)
                    option = FillOption(name, used, xyz, error, count)
            best = _better(best, option)
        options.append(best or FillOption(name, reason="too few donors around the gap"))
    usable = [o for o in options if o.xyz is not None]
    if method != "auto":
        choice = usable[0] if usable else None
        return FillPlan(gap, tuple(options), choice, "" if choice else options[0].reason)
    tested = [o for o in usable if o.error is not None]
    if tested:
        best_option = min(tested, key=lambda o: (o.error, METHODS.index(o.method)))
        return FillPlan(gap, tuple(options), best_option)
    fallback = _fallback(options, gap, ranked)
    return FillPlan(
        gap,
        tuple(options),
        fallback,
        "" if fallback else "no stretch near the gap to test a fill on, and no safe default",
    )


def plan_fills(
    traj: NDArray[np.floating],
    gaps: Sequence[Gap],
    *,
    method: str = "auto",
    max_error: float | None = None,
    tests: int = 4,
) -> list[FillPlan]:
    """Plans for several gaps. With ``max_error``, a choice whose estimated error is larger is
    dropped (the plan's ``choice`` is None and ``reason`` says why), and so is an untested
    choice for a gap longer than :data:`SPLINE_MAX`."""
    plans = []
    for gap in gaps:
        plan = plan_fill(traj, gap, method=method, tests=tests)
        choice = plan.choice
        if choice is not None and max_error is not None:
            if choice.error is not None and choice.error > max_error:
                plan = FillPlan(
                    gap,
                    plan.options,
                    None,
                    f"expected error {choice.error:.1f} mm with {choice.method} "
                    f"(more than {max_error:g} mm)",
                )
            elif choice.error is None and gap.length > SPLINE_MAX:
                plan = FillPlan(gap, plan.options, None, "the fill could not be tested")
        plans.append(plan)
    return plans
