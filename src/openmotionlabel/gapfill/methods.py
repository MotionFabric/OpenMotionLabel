"""Ways to estimate one marker's positions in a gap.

Every method takes the marker's trajectory ``x`` (frames × 3, NaN where it has no sample) and
the gap ``[f0, f1)``, and returns the estimated positions ((f1 - f0) × 3), or None when it
cannot fill that gap (too few samples next to it, a donor missing in the gap, ...).

* :func:`fill_spline`: a cubic spline through the samples on both sides of the gap.
* :func:`fill_woltring`: a quintic smoothing spline, the idea of Woltring's GCVSPL. It is
  computed as a discrete Whittaker smoother with third differences (Eilers 2003), whose
  smoothing is chosen by generalized cross-validation.
* :func:`fill_pattern`: follows one donor marker, blending the offset to it between the two
  ends of the gap (Nexus' "pattern fill").
* :func:`fill_rigid`: moves with three or more donors as a rigid body, blending the marker's
  place relative to them between the two ends of the gap (Nexus' "rigid body fill").

Spline methods only fill gaps with samples on both sides; pattern and rigid fills also
extrapolate gaps at the start or end of a trial, from one side.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

__all__ = [
    "METHODS",
    "fill_pattern",
    "fill_regression",
    "fill_rigid",
    "fill_spline",
    "fill_woltring",
    "kabsch",
    "regression_fills",
]

METHODS = ("spline", "woltring", "pattern", "rigid", "regression")
"""Fill methods, simplest first."""

FloatArray = NDArray[np.float64]
Side = Literal["both", "left", "right"]

_LAMBDAS = 10.0 ** np.arange(-1.0, 6.01, 0.5)
"""Smoothing values tried by :func:`fill_woltring` (frames are the unit of time)."""


def _present(x: NDArray[np.floating]) -> NDArray[np.bool_]:
    return ~np.isnan(np.asarray(x)[..., 0])


def _sides(
    valid: NDArray[np.bool_], f0: int, f1: int, n: int, search: int
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Up to ``n`` frames where ``valid`` holds just before ``f0`` and just from ``f1`` on,
    looking at most ``search`` frames away from the gap."""
    lo = max(0, f0 - search)
    left = np.flatnonzero(valid[lo:f0]) + lo
    right = np.flatnonzero(valid[f1 : f1 + search]) + f1
    return left[len(left) - n :] if n < len(left) else left, right[:n]


def fill_spline(
    x: NDArray[np.floating], f0: int, f1: int, *, anchors: int = 8
) -> FloatArray | None:
    """A cubic spline (not-a-knot) through up to ``anchors`` samples on each side of the gap."""
    left, right = _sides(_present(x), f0, f1, anchors, 3 * anchors)
    if not len(left) or not len(right):
        return None
    frames = np.concatenate([left, right])
    values = np.asarray(x, dtype=np.float64)[frames]
    gap = np.arange(f0, f1, dtype=np.float64)
    if len(frames) < 4:  # too few samples for a cubic: a straight line between the ends
        return np.column_stack([np.interp(gap, frames, values[:, k]) for k in range(3)])
    return np.asarray(CubicSpline(frames, values, axis=0)(gap), dtype=np.float64)


def _whittaker(y: FloatArray, order: int = 3) -> FloatArray:
    """Smooth ``y`` (n × d, NaN where missing) by penalized least squares with ``order``-th
    differences; missing rows are interpolated. The smoothing is chosen by GCV, pooled over
    the columns."""
    n = len(y)
    observed = ~np.isnan(y[:, 0])
    m = int(observed.sum())
    weights = observed.astype(np.float64)
    data = np.where(observed[:, None], y, 0.0)
    difference = np.diff(np.eye(n), order, axis=0)
    penalty = difference.T @ difference
    best: tuple[float, FloatArray] | None = None
    for lam in _LAMBDAS:
        inverse = np.linalg.inv(np.diag(weights) + lam * penalty)
        z = inverse @ data
        trace = float(np.diag(inverse)[observed].sum())
        residual = float(((data[observed] - z[observed]) ** 2).sum()) / (m * y.shape[1])
        score = residual / max(1.0 - trace / m, 1e-6) ** 2
        if best is None or score < best[0]:
            best = (score, z)
    assert best is not None
    return best[1]


def fill_woltring(
    x: NDArray[np.floating], f0: int, f1: int, *, anchors: int = 10
) -> FloatArray | None:
    """A quintic smoothing spline through up to ``anchors`` samples on each side (at least two
    on each)."""
    left, right = _sides(_present(x), f0, f1, anchors, 3 * anchors)
    if len(left) < 2 or len(right) < 2:
        return None
    a0, a1 = int(left[0]), int(right[-1]) + 1
    window = np.asarray(x[a0:a1], dtype=np.float64)
    return _whittaker(window)[f0 - a0 : f1 - a0]


def _weights(frames: FloatArray, left: FloatArray, right: FloatArray) -> FloatArray:
    """Blend weight of the right side at ``frames``: 0 at the left samples' mean frame, 1 at
    the right samples' (only one side: all 0 or all 1)."""
    if not len(right):
        return np.zeros(len(frames))
    if not len(left):
        return np.ones(len(frames))
    t_left, t_right = float(left.mean()), float(right.mean())
    return np.clip((frames - t_left) / max(t_right - t_left, 1e-9), 0.0, 1.0)


def fill_pattern(
    x: NDArray[np.floating],
    donor: NDArray[np.floating],
    f0: int,
    f1: int,
    *,
    refs: int = 3,
    search: int = 30,
) -> FloatArray | None:
    """Copy the donor's movement over the gap; the offset to the donor is the mean over up to
    ``refs`` frames on each side, blended linearly across the gap."""
    donor = np.asarray(donor, dtype=np.float64)
    if np.isnan(donor[f0:f1]).any():
        return None
    x = np.asarray(x, dtype=np.float64)
    left, right = _sides(_present(x) & _present(donor), f0, f1, refs, search)
    if not len(left) and not len(right):
        return None
    w = _weights(np.arange(f0, f1, dtype=np.float64), left.astype(float), right.astype(float))
    offset_left = (x[left] - donor[left]).mean(axis=0) if len(left) else 0.0
    offset_right = (x[right] - donor[right]).mean(axis=0) if len(right) else 0.0
    if not len(left):
        offset_left = offset_right
    if not len(right):
        offset_right = offset_left
    offset = (1.0 - w)[:, None] * offset_left + w[:, None] * offset_right
    return np.asarray(donor[f0:f1] + offset, dtype=np.float64)


def kabsch(shape: FloatArray, targets: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Rotations and centroids that place ``shape`` (k × 3) on each of ``targets`` (n × k × 3):
    ``targets[i] ≈ (shape - shape.mean(0)) @ R[i].T + c[i]``."""
    centered = shape - shape.mean(axis=0)
    centroids = targets.mean(axis=1)
    moved = targets - centroids[:, None, :]
    cross = np.einsum("ki,nkj->nij", centered, moved)
    u, _, vt = np.linalg.svd(cross)
    v, ut = np.transpose(vt, (0, 2, 1)), np.transpose(u, (0, 2, 1))
    flip = np.sign(np.linalg.det(v @ ut))
    flip[flip == 0] = 1.0
    fix = np.zeros((len(targets), 3, 3))
    fix[:, 0, 0] = fix[:, 1, 1] = 1.0
    fix[:, 2, 2] = flip
    return v @ fix @ ut, centroids


MIN_SPREAD = 10.0
"""Donors must span at least this much (mm) across their line, or they cannot fix a rotation."""


def _turn_to(axis: FloatArray, to: FloatArray) -> FloatArray:
    """The smallest rotations taking the unit vector ``axis`` (3,) to each of ``to`` (n × 3)."""
    cross = np.cross(axis, to)
    cos = to @ axis
    skew = np.zeros((len(to), 3, 3))
    skew[:, 0, 1], skew[:, 0, 2] = -cross[:, 2], cross[:, 1]
    skew[:, 1, 0], skew[:, 1, 2] = cross[:, 2], -cross[:, 0]
    skew[:, 2, 0], skew[:, 2, 1] = -cross[:, 1], cross[:, 0]
    scale = 1.0 / np.maximum(1.0 + cos, 1e-9)
    return np.eye(3) + skew + (skew @ skew) * scale[:, None, None]


def _fill_on_axis(
    x: FloatArray,
    donors: FloatArray,
    left: NDArray[np.intp],
    right: NDArray[np.intp],
    gap: NDArray[np.intp],
) -> FloatArray | None:
    """Two donors: the marker turns with the line through them; how far it turns about that
    line (which two points cannot tell) is blended between the two ends of the gap."""
    references = np.concatenate([left, right])
    frames = np.concatenate([references, gap])
    origin = donors[frames, 0]
    line = donors[frames, 1] - origin
    length = np.linalg.norm(line, axis=1)
    if length.min() < 2 * MIN_SPREAD:
        return None
    unit = line / length[:, None]
    base = unit[0]
    turns = _turn_to(base, unit)
    k = len(references)
    local = np.einsum("nji,nj->ni", turns[:k], x[references] - origin[:k])
    along = local @ base
    across = local - along[:, None] * base
    first = across[0] / max(float(np.linalg.norm(across[0])), 1e-9)
    second = np.cross(base, first)
    radius = np.linalg.norm(across, axis=1)
    angle = np.unwrap(np.arctan2(across @ second, across @ first))

    def side(values: FloatArray, part: slice) -> float:
        chosen = values[part]
        return float(chosen.mean()) if len(chosen) else float("nan")

    parts = (slice(0, len(left)), slice(len(left), k))
    w = _weights(gap.astype(float), left.astype(float), right.astype(float))

    def blend(values: FloatArray) -> FloatArray:
        start, stop = side(values, parts[0]), side(values, parts[1])
        start, stop = (stop if np.isnan(start) else start), (start if np.isnan(stop) else stop)
        return np.asarray((1.0 - w) * start + w * stop, dtype=np.float64)

    turn = blend(angle)
    blended = blend(along)[:, None] * base + blend(radius)[:, None] * (
        np.cos(turn)[:, None] * first + np.sin(turn)[:, None] * second
    )
    return np.asarray(np.einsum("nij,nj->ni", turns[k:], blended) + origin[k:], dtype=np.float64)


def fill_rigid(
    x: NDArray[np.floating],
    donors: NDArray[np.floating],
    f0: int,
    f1: int,
    *,
    refs: int = 3,
    search: int = 30,
) -> FloatArray | None:
    """Move with the donors (frames × k × 3) as one rigid body.

    The marker's place in the donors' frame is averaged over up to ``refs`` frames on each side
    of the gap and blended linearly across it, so the fill meets the samples at both ends.
    With two donors (a segment with only two other markers), the marker follows the line
    through them, and its turn about that line is blended between the two ends.
    """
    moving: FloatArray = np.asarray(donors, dtype=np.float64)
    if moving.ndim != 3 or moving.shape[1] < 2:
        return None
    usable = ~np.isnan(moving[..., 0]).any(axis=1)
    if not usable[f0:f1].all():
        return None
    marker: FloatArray = np.asarray(x, dtype=np.float64)
    left, right = _sides(_present(marker) & usable, f0, f1, refs, search)
    if not len(left) and not len(right):
        return None
    if moving.shape[1] == 2:
        return _fill_on_axis(marker, moving, left, right, np.arange(f0, f1))
    references = np.concatenate([left, right])
    shape = moving[references[0]]
    if np.linalg.svd(shape - shape.mean(axis=0), compute_uv=False)[1] < MIN_SPREAD:
        return None  # (nearly) on one line
    gap = np.arange(f0, f1)
    rotations, centroids = kabsch(shape, moving[np.concatenate([references, gap])])
    k = len(references)
    local = np.einsum("nji,nj->ni", rotations[:k], marker[references] - centroids[:k])
    local_left = local[: len(left)].mean(axis=0) if len(left) else local[len(left) :].mean(axis=0)
    local_right = local[len(left) :].mean(axis=0) if len(right) else local_left
    w = _weights(gap.astype(float), left.astype(float), right.astype(float))
    blended = (1.0 - w)[:, None] * local_left + w[:, None] * local_right
    return np.asarray(
        np.einsum("nij,nj->ni", rotations[k:], blended) + centroids[k:], dtype=np.float64
    )


def regression_fills(
    x: NDArray[np.floating],
    predictors: NDArray[np.floating],
    gaps: Sequence[tuple[int, int]],
    *,
    sides: Sequence[Side] | None = None,
    reach: int = 1000,
    ridge: float = 1e-4,
    refs: int = 3,
    search: int = 30,
) -> list[FloatArray | None]:
    """Fill gaps of one marker with linear models that predict it from other markers
    (frames × k × 3, k ≥ 3). Each gap's model is learned from the frames within ``reach`` of
    the first gap where the marker and all predictors were seen, except that gap's own frames
    (so hiding a stretch where the marker was seen tests the method fairly).

    Positions are taken in the predictors' own frame (their rigid motion removed), so a model
    learns where the marker sits given how its neighbours are arranged; a trial's repeated
    cycles teach it well. Each fill's offset to the samples at the ends of its gap
    (``sides``: ``both`` by default, or only the ``left`` or ``right`` end) is blended across
    the gap, so the fill meets them.
    """
    others: FloatArray = np.asarray(predictors, dtype=np.float64)
    n_frames, k = others.shape[:2]
    results: list[FloatArray | None] = [None] * len(gaps)
    if k < 3 or not gaps:
        return results
    usable = ~np.isnan(others[..., 0]).any(axis=1)
    x = np.asarray(x, dtype=np.float64)
    seen = _present(x) & usable
    lo, hi = max(0, gaps[0][0] - reach), min(n_frames, gaps[0][1] + reach)
    frames = np.flatnonzero(usable[lo:hi]) + lo
    if int(seen[frames].sum()) < max(60, 6 * k) + max(f1 - f0 for f0, f1 in gaps):
        return results
    # The predictors' frame and scaling depend on the predictors only, so every gap's model
    # sees the same features.
    sample = frames[:: max(1, len(frames) // 200)]
    rotations, centroids = kabsch(others[sample[0]], others[sample])
    shape = np.einsum("nji,nkj->nki", rotations, others[sample] - centroids[:, None, :]).mean(
        axis=0
    )
    rotations, centroids = kabsch(shape, others[frames])
    features = np.einsum("nji,nkj->nki", rotations, others[frames] - centroids[:, None, :]).reshape(
        len(frames), 3 * k
    )
    target = np.einsum("nji,nj->ni", rotations, np.nan_to_num(x[frames]) - centroids)
    design = features / (features.std(axis=0) + 1e-6)
    row = np.full(n_frames, -1)
    row[frames] = np.arange(len(frames))
    observed = seen[frames]
    for i, (f0, f1) in enumerate(gaps):
        if not usable[f0:f1].all():
            continue
        train = observed & ((frames < f0) | (frames >= f1))
        m = int(train.sum())
        if m < max(60, 6 * k):
            continue
        a, b = design[train], target[train]
        a_mean, b_mean = a.mean(axis=0), b.mean(axis=0)
        a = a - a_mean
        weights = np.linalg.solve(a.T @ a + ridge * m * np.eye(3 * k), a.T @ (b - b_mean))
        outside = seen.copy()
        outside[f0:f1] = False
        left, right = _sides(outside, f0, f1, refs, search)
        side = sides[i] if sides is not None else "both"
        if side == "right":
            left = left[:0]
        elif side == "left":
            right = right[:0]
        wanted = np.concatenate([left, right, np.arange(f0, f1)])
        rows = row[wanted]
        local = (design[rows] - a_mean) @ weights + b_mean
        estimate = np.einsum("nij,nj->ni", rotations[rows], local) + centroids[rows]
        n_left, n_right = len(left), len(right)
        fill = estimate[n_left + n_right :]
        if n_left or n_right:
            residual = x[wanted[: n_left + n_right]] - estimate[: n_left + n_right]
            begin = residual[:n_left].mean(axis=0) if n_left else residual.mean(axis=0)
            stop = residual[n_left:].mean(axis=0) if n_right else begin
            w = _weights(np.arange(f0, f1, dtype=float), left.astype(float), right.astype(float))
            fill = fill + (1.0 - w)[:, None] * begin + w[:, None] * stop
        results[i] = np.asarray(fill, dtype=np.float64)
    return results


def fill_regression(
    x: NDArray[np.floating],
    predictors: NDArray[np.floating],
    f0: int,
    f1: int,
    *,
    reach: int = 1000,
    ridge: float = 1e-4,
    refs: int = 3,
    search: int = 30,
) -> FloatArray | None:
    """Predict the marker from other markers (frames × k × 3, k ≥ 3) with a linear model
    learned from the trial (see :func:`regression_fills`)."""
    return regression_fills(
        x, predictors, [(f0, f1)], reach=reach, ridge=ridge, refs=refs, search=search
    )[0]
