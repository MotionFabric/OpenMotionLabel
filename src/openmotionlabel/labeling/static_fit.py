"""Fit a static template to a consensus cloud: decide which cluster is which marker.

1. For each pose variant and each of ``headings`` start directions, an assignment-ICP loop
   alternates an optimal (Hungarian) assignment of clusters to the required markers on
   Mahalanobis costs (dummy rows and columns let markers be missing and clusters be ghosts) with
   re-estimating the subject's heading, size and position. The transform only turns about the
   vertical, so left and right can never be mirrored; once the pelvis is matched the template is
   placed from it, the frame it was learned in. Spreads start inflated and shrink.
2. The best start of each variant is refined with the template's joint distribution: every
   marker is predicted from the markers matched so far (Gaussian conditioning) and the
   assignment is redone until it settles. Markers still unmatched are then found by their
   distances to matched markers of the same cluster, which hardly depend on the pose (arms held
   in a way no variant has, a turned head), and swaps within clusters and between left and
   right are tried where distances between markers fit better. The variant that explains the
   clusters best wins.
3. Optional markers and the other options of interchangeable groups (SACR for the PSIs, LBAK
   for RBAK) are matched last, to clusters left over; each group keeps its best-fitting option.
4. Every marker gets a confidence, unmatched clusters a ghost class, and the fit warnings
   (left and right swapped at the pelvis, pelvis incomplete, markers missing, another
   orientation almost as good).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from openmotionlabel.core.tracklets import Ghost
from openmotionlabel.labeling.template import (
    PoseVariant,
    StaticTemplate,
    _blocks,
    estimate_height,
)

__all__ = ["FitOptions", "StaticFit", "fit_static"]

_BIG = 1e6


@dataclass(frozen=True)
class FitOptions:
    headings: int = 24
    """Start directions tried per pose variant (every 15 degrees by default)."""
    iterations: int = 30
    gate: float = 3.5
    """Mahalanobis distance beyond which a cluster is not matched to a marker."""
    optional_gate: float = 2.5
    """The same for markers a lab may leave out (SACR, LBAK, UPA, FRM): they need a closer fit."""
    noise: float = 8.0
    """Spread (mm) added to every marker's template spread."""
    spread: float = 1.0
    """Factor on the template's spreads (subjects outside the training range, frame errors)."""
    scale_tolerance: float = 0.15
    """How far the fitted body height may differ from the height in the file."""
    avoid_heading: float | None = None
    """Skip solutions facing within 60 degrees of this direction (degrees); for "try again"."""
    heading_hint: float | None = None
    """Only start from directions within ``heading_window`` degrees of this one (degrees),
    when the facing direction is roughly known (a walking subject faces where it goes)."""
    heading_window: float = 60.0
    refine: int = 6
    """Refinement passes (each marker predicted from the markers matched so far)."""
    conditional_spread: float = 1.5
    """Factor on the spreads of those predictions (they come from a model of the subjects)."""
    pair_weight: float = 1.0
    """Weight of the distances between markers of one cluster in the final swaps."""


@dataclass
class StaticFit:
    markers: list[str]
    marker_of_point: NDArray[np.int32]
    """(K,) template marker of each cluster, -1 if none."""
    point_of_marker: NDArray[np.int32]
    """(M,) cluster of each template marker, -1 if the marker was not found."""
    confidence: NDArray[np.float64]
    """(M,) 0-1 per marker (NaN when not found)."""
    point_class: NDArray[np.int8]
    """(K,) ghost class (:class:`~openmotionlabel.core.tracklets.Ghost`) of unmatched clusters."""
    heading: float
    """Direction the subject faces, degrees counterclockwise from the lab's +X axis."""
    height: float
    """Fitted body height (mm)."""
    offset: NDArray[np.float64]
    variant: str
    cost: float
    margin: float
    """Cost difference to the best solution facing a clearly different direction."""
    predicted: NDArray[np.float64]
    """(M, 3) where each marker was expected (mm)."""
    warnings: list[str] = field(default_factory=list)

    def label_of_point(self, point: int) -> str | None:
        j = int(self.marker_of_point[point])
        return self.markers[j] if j >= 0 else None

    @property
    def found(self) -> list[str]:
        return [
            m for m, p in zip(self.markers, self.point_of_marker.tolist(), strict=True) if p >= 0
        ]


def _rot(theta: float) -> NDArray[np.float64]:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _inverse_spreads(
    cov: NDArray[np.float64],
    rotation: NDArray[np.float64],
    scale: float,
    inflate: float,
    noise: float,
) -> NDArray[np.float64]:
    world = inflate * scale**2 * np.einsum("ij,mjk,lk->mil", rotation, cov, rotation)
    world += np.eye(3) * noise**2
    return np.linalg.inv(world)


def _mahalanobis2(
    points: NDArray[np.float64], predicted: NDArray[np.float64], inverse: NDArray[np.float64]
) -> NDArray[np.float64]:
    diff = points[:, None, :] - predicted[None, :, :]
    return np.einsum("kmi,mij,kmj->km", diff, inverse, diff)


def _assign(
    cost: NDArray[np.float64],
    point_dummy: float,
    marker_dummy: NDArray[np.float64],
    pins: Mapping[int, int],
) -> tuple[NDArray[np.int32], float]:
    """Optimal assignment with dummies: (marker of each point or -1, total cost)."""
    k, m = cost.shape
    matrix = np.full((k + m, m + k), _BIG)
    matrix[:k, :m] = np.minimum(cost, _BIG)
    matrix[np.arange(k), m + np.arange(k)] = point_dummy
    matrix[k + np.arange(m), np.arange(m)] = marker_dummy
    matrix[k:, m:] = 0.0
    for i, j in pins.items():
        keep = matrix[i, j]
        matrix[i, :] = _BIG
        matrix[:, j] = _BIG
        matrix[i, j] = min(keep, _BIG / 2)
    rows, cols = linear_sum_assignment(matrix)
    marker_of_point = np.full(k, -1, dtype=np.int32)
    real = (rows < k) & (cols < m)
    marker_of_point[rows[real]] = cols[real]
    return marker_of_point, float(matrix[rows, cols].sum())


def _similarity(
    src: NDArray[np.float64],
    dst: NDArray[np.float64],
    weight: NDArray[np.float64],
    scale_limits: tuple[float, float],
) -> tuple[float, float, NDArray[np.float64]]:
    """Heading, scale and translation with ``dst ~ scale * Rz(heading) @ src + t``."""
    w = weight / weight.sum()
    cs = (w[:, None] * src).sum(0)
    cd = (w[:, None] * dst).sum(0)
    a, b = src - cs, dst - cd
    num = float((w * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).sum())
    den = float((w * (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])).sum())
    theta = math.atan2(num, den)
    rotated = a @ _rot(theta).T
    scale = float((w * (rotated * b).sum(1)).sum() / max((w * (a * a).sum(1)).sum(), 1e-12))
    scale = min(max(scale, scale_limits[0]), scale_limits[1])
    t = cd - scale * (_rot(theta) @ cs)
    return theta, scale, t


def _pelvis_frame(
    x: NDArray[np.float64],
    assignment: NDArray[np.int32],
    pelvis: tuple[list[int], list[int], list[int]],
) -> tuple[float, NDArray[np.float64]] | None:
    """Heading and floor origin of the template frame from matched pelvis markers."""
    point_of = {int(j): int(i) for i, j in enumerate(assignment.tolist()) if j >= 0}
    front_ids, back_ids, sacrum = pelvis
    if any(j < 0 or j not in point_of for j in front_ids):
        return None
    back = back_ids if all(j >= 0 and j in point_of for j in back_ids) else sacrum
    if any(j < 0 or j not in point_of for j in back):
        return None
    front = np.mean([x[point_of[j]] for j in front_ids], axis=0)
    rear = np.mean([x[point_of[j]] for j in back], axis=0)
    forward = front - rear
    if float(np.hypot(forward[0], forward[1])) < 1.0:
        return None
    return math.atan2(forward[1], forward[0]), (front + rear) / 2


def _angle_gap(a: float, b: float) -> float:
    d = (a - b) % (2 * math.pi)
    return min(d, 2 * math.pi - d)


@dataclass
class _Hypothesis:
    variant: int
    theta: float
    scale: float
    t: NDArray[np.float64]
    assignment: NDArray[np.int32] | None = None
    """Assignment of the last loop step (used to detect convergence)."""
    iteration: int = 0
    done: bool = False
    final: NDArray[np.int32] | None = None
    """Assignment at the current pose with the uninflated spreads."""
    cost: float = float("inf")
    """Cost of ``final``: comparable between hypotheses."""


def fit_static(
    points: NDArray[np.floating],
    template: StaticTemplate,
    *,
    height: float | None = None,
    pins: Mapping[int, str] | None = None,
    alternatives: Sequence[Sequence[Sequence[str]]] = (),
    late: Sequence[str] = (),
    options: FitOptions | None = None,
) -> StaticFit:
    """Fit ``template`` to cluster positions ``points`` (K, 3) in mm.

    ``height`` is the body height in mm (estimated from the cloud if not given). ``pins`` fixes
    clusters to markers (cluster index -> marker name).

    The required markers are fitted first. Optional markers, ``late`` markers (static-only ones,
    for instance) and the non-default options of ``alternatives`` (interchangeable groups such
    as ``[[LPSI, RPSI], [SACR]]``) are matched afterwards, to clusters left over, so they can
    never take a point from a required marker. Each alternative group then keeps the option
    whose markers fit best.
    """
    opts = options or FitOptions()
    x = np.asarray(points, dtype=np.float64)
    if opts.spread != 1.0:
        template = replace(
            template,
            variants=[replace(v, cov=v.cov * opts.spread**2) for v in template.variants],
        )
    names = template.markers
    m, k = len(names), len(x)
    if height is not None and math.isfinite(height) and height > 0:
        h, tol = float(height), opts.scale_tolerance
    else:
        h, tol = (estimate_height(x[:, 2]) if k else 1700.0), 0.25
    if k == 0 or m == 0:
        return _empty(names, k, h)
    limits = (h * (1 - tol), h * (1 + tol))
    pins_by_name = {n: int(i) for i, n in (pins or {}).items() if n in names and 0 <= int(i) < k}

    deferred = set(late) | set(template.optional)
    deferred |= {n for group in alternatives for option in group[1:] for n in option}
    early = [n for n in names if n not in deferred]
    later = [n for n in names if n in deferred]
    core = template.subset(early)
    core_pins = {i: early.index(n) for n, i in pins_by_name.items() if n in early}
    core_fit = _fit_core(x, core, h, limits, core_pins, opts)

    full = np.full(k, -1, dtype=np.int32)
    matched = np.flatnonzero(core_fit.assignment >= 0)
    lookup = np.asarray([names.index(n) for n in early], dtype=np.int32)
    full[matched] = lookup[core_fit.assignment[matched]]

    variant = template.variants[core_fit.variant]
    rotation = _rot(core_fit.theta)
    base = core_fit.scale * variant.mean @ rotation.T + core_fit.t
    predicted = base.copy()
    predicted[lookup] = core_fit.predicted
    d2 = np.full((k, m), np.inf)
    d2[:, lookup] = core_fit.d2
    if later:
        late_index = np.asarray([names.index(n) for n in later], dtype=np.int32)
        late_pins = {i: names.index(n) for n, i in pins_by_name.items() if n in later}
        full, d2_late, predicted_late = _place_late(
            x, full, late_index, variant, rotation, core_fit.scale, core_fit.t, opts, late_pins
        )
        d2[:, late_index] = d2_late
        predicted[late_index] = predicted_late
    point_dummy = 0.25 * opts.gate**2
    optional = np.asarray([n in deferred for n in names])
    marker_dummy = np.where(optional, 0.5 * opts.optional_gate**2 - point_dummy, point_dummy)
    full = _choose_options(
        full, d2, names, alternatives, point_dummy, marker_dummy, set(pins_by_name)
    )

    point_of_marker = np.full(m, -1, dtype=np.int32)
    found = np.flatnonzero(full >= 0)
    point_of_marker[full[found]] = found
    confidence = _confidence(
        np.where(np.isfinite(d2), d2, 1e6), point_of_marker, point_dummy, marker_dummy
    )
    point_class = _classify(x, full, predicted)
    warnings = _checks(x, names, point_of_marker, template, core_fit.margin)
    return StaticFit(
        markers=list(names),
        marker_of_point=full,
        point_of_marker=point_of_marker,
        confidence=confidence,
        point_class=point_class,
        heading=math.degrees(core_fit.theta) % 360.0,
        height=core_fit.scale,
        offset=core_fit.t,
        variant=variant.name,
        cost=core_fit.cost,
        margin=core_fit.margin,
        predicted=predicted,
        warnings=warnings,
    )


@dataclass
class _CoreFit:
    assignment: NDArray[np.int32]
    """(K,) index into the core template's markers, -1 if none."""
    variant: int
    theta: float
    scale: float
    t: NDArray[np.float64]
    d2: NDArray[np.float64]
    predicted: NDArray[np.float64]
    cost: float
    margin: float


def _fit_core(
    x: NDArray[np.float64],
    template: StaticTemplate,
    h: float,
    limits: tuple[float, float],
    pin_index: Mapping[int, int],
    opts: FitOptions,
) -> _CoreFit:
    """Assignment-ICP over headings and pose variants, then refinement and swaps."""
    k = len(x)
    point_dummy = 0.25 * opts.gate**2
    marker_dummy = np.full(len(template.markers), point_dummy)
    weights = [1.0 / np.trace(v.cov, axis1=1, axis2=2) for v in template.variants]
    index = {n: j for j, n in enumerate(template.markers)}
    pelvis = (
        [index.get(n, -1) for n in ("LASI", "RASI")],
        [index.get(n, -1) for n in ("LPSI", "RPSI")],
        [index.get("SACR", -1)],
    )
    fixed_scale = h if limits[1] - limits[0] < 0.35 * h else None  # height known from the file

    body = x[(x[:, 2] > 0.3 * h) & (x[:, 2] < 1.05 * h)]
    center = np.median(body if len(body) >= 3 else x, axis=0)
    center[2] = 0.0

    hypotheses: list[_Hypothesis] = []
    for vi, variant in enumerate(template.variants):
        tc = variant.mean.mean(0)
        tc[2] = 0.0
        for step in range(opts.headings):
            theta = 2 * math.pi * step / opts.headings
            if opts.heading_hint is not None and _angle_gap(
                theta, math.radians(opts.heading_hint)
            ) > math.radians(opts.heading_window):
                continue
            t = center - h * (_rot(theta) @ tc)
            hypotheses.append(_Hypothesis(vi, theta, h, t))

    def run(hyp: _Hypothesis, until: int) -> None:
        variant = template.variants[hyp.variant]
        while hyp.iteration < until and not hyp.done:
            inflate = max(1.0, 4.0 * 0.7**hyp.iteration)
            rotation = _rot(hyp.theta)
            predicted = hyp.scale * variant.mean @ rotation.T + hyp.t
            inverse = _inverse_spreads(variant.cov, rotation, hyp.scale, inflate, opts.noise)
            cost = 0.5 * _mahalanobis2(x, predicted, inverse)
            assignment, _ = _assign(cost, point_dummy, marker_dummy, pin_index)
            hyp.iteration += 1
            if (
                hyp.assignment is not None
                and inflate == 1.0
                and np.array_equal(assignment, hyp.assignment)
            ):
                hyp.done = True
            hyp.assignment = assignment
            matched = np.flatnonzero(assignment >= 0)
            if len(matched) < 3:
                hyp.done = True
                break
            j = assignment[matched]
            hyp.theta, hyp.scale, hyp.t = _similarity(
                variant.mean[j], x[matched], weights[hyp.variant][j], limits
            )
            if inflate == 1.0:
                # Template positions were learned relative to the pelvis: once the pelvis is
                # matched, place the template from it (the heading and origin it was learned in).
                frame = _pelvis_frame(x, assignment, pelvis)
                if frame is not None:
                    hyp.theta, origin = frame
                    if fixed_scale is not None:
                        hyp.scale = fixed_scale
                    z = x[matched, 2] - hyp.scale * variant.mean[j, 2]
                    w = weights[hyp.variant][j]
                    hyp.t = np.array([origin[0], origin[1], float((w * z).sum() / w.sum())])

    def score(hyp: _Hypothesis) -> None:
        _final_cost(hyp, template, x, opts, point_dummy, marker_dummy, pin_index)

    # A coarse pass for every start, then the most promising ones to convergence.
    for hyp in hypotheses:
        run(hyp, 10)
        score(hyp)
    hypotheses.sort(key=lambda hyp: hyp.cost)
    for hyp in hypotheses[:12]:
        run(hyp, opts.iterations)
        score(hyp)
    ranked = sorted(hypotheses, key=lambda hyp: hyp.cost)
    if opts.avoid_heading is not None:
        avoid = math.radians(opts.avoid_heading)
        allowed = [hyp for hyp in ranked if _angle_gap(hyp.theta, avoid) > math.radians(60)]
        if allowed:
            for hyp in allowed[:4]:
                run(hyp, opts.iterations)
                score(hyp)
            ranked = sorted(allowed, key=lambda hyp: hyp.cost)
    top = ranked[0]
    others = [hyp for hyp in ranked[1:] if _angle_gap(hyp.theta, top.theta) > math.radians(45)]
    margin = (others[0].cost - top.cost) if others else float("inf")

    # The best start of each pose variant facing (about) the same way, refined with the joint
    # model; the variant that explains the clusters best wins (the arms decide it).
    finalists = []
    for vi in range(len(template.variants)):
        same = [
            hyp
            for hyp in ranked
            if hyp.variant == vi and _angle_gap(hyp.theta, top.theta) < math.radians(30)
        ]
        if same:
            finalists.append(same[0])
    results = []
    for hyp in finalists:
        variant = template.variants[hyp.variant]
        rotation = _rot(hyp.theta)
        start = hyp.final if hyp.final is not None else np.full(k, -1, np.int32)
        assignment, d2, predicted = _conditional_refine(
            x, variant, rotation, hyp.scale, hyp.t, start, opts, point_dummy, marker_dummy,
            pin_index,
        )  # fmt: skip
        grown = _grow(x, assignment, template, hyp.scale, predicted)
        if not np.array_equal(grown, assignment):
            # What the distances found stays while the model refines the rest around it.
            added = {
                int(i): int(grown[i]) for i in np.flatnonzero((grown >= 0) & (grown != assignment))
            }
            assignment, d2, predicted = _conditional_refine(
                x, variant, rotation, hyp.scale, hyp.t, grown, opts, point_dummy, marker_dummy,
                {**added, **pin_index},
            )  # fmt: skip
        assignment = _local_search(
            x, d2, assignment, template, hyp.scale, opts, point_dummy, marker_dummy, pin_index
        )
        found = assignment >= 0
        total = float(0.5 * d2[found, assignment[found]].sum())
        total += point_dummy * int((~found).sum())
        total += float(
            marker_dummy[np.setdiff1d(np.arange(len(template.markers)), assignment[found])].sum()
        )
        results.append((total, hyp, assignment, d2, predicted))
    _, best, assignment, d2, predicted = min(results, key=lambda r: r[0])
    return _CoreFit(
        assignment, best.variant, best.theta, best.scale, best.t, d2, predicted, best.cost, margin
    )


def _place_late(
    x: NDArray[np.float64],
    assignment: NDArray[np.int32],
    late: NDArray[np.int32],
    variant: PoseVariant,
    rotation: NDArray[np.float64],
    scale: float,
    t: NDArray[np.float64],
    opts: FitOptions,
    pins: Mapping[int, int],
) -> tuple[NDArray[np.int32], NDArray[np.float64], NDArray[np.float64]]:
    """Match the deferred markers to clusters the required markers left over."""
    u = (x - t) @ rotation / scale
    matched = np.flatnonzero(assignment >= 0)
    observed = assignment[matched].tolist()
    noise = (max(opts.noise, 8.0) / scale) ** 2
    means, covs = _condition(
        variant.mean, variant.joint_cov(), observed, u[matched], noise, late.tolist()
    )
    d2 = _mahalanobis2(u, means, np.linalg.inv(covs * opts.conditional_spread**2))
    predicted = scale * means @ rotation.T + t
    free = np.flatnonzero(assignment < 0)
    out = assignment.copy()
    if not len(free):
        return out, d2, predicted
    dummy = 0.25 * opts.optional_gate**2
    late_pins = {
        int(np.flatnonzero(free == i)[0]): int(np.flatnonzero(late == j)[0])
        for i, j in pins.items()
        if i in free
    }
    chosen, _ = _assign(0.5 * d2[free], dummy, np.full(len(late), dummy), late_pins)
    hit = chosen >= 0
    out[free[hit]] = late[chosen[hit]]
    return out, d2, predicted


def _empty(names: list[str], k: int, height: float) -> StaticFit:
    m = len(names)
    return StaticFit(
        list(names), np.full(k, -1, np.int32), np.full(m, -1, np.int32), np.full(m, np.nan),
        np.full(k, Ghost.BACKGROUND, np.int8), 0.0, height, np.zeros(3), "", float("inf"), 0.0,
        np.full((m, 3), np.nan), ["nothing to label"],
    )  # fmt: skip


def _final_cost(
    hyp: _Hypothesis,
    template: StaticTemplate,
    x: NDArray[np.float64],
    opts: FitOptions,
    point_dummy: float,
    marker_dummy: NDArray[np.float64],
    pins: Mapping[int, int],
) -> None:
    """Score a hypothesis at its fitted pose with the uninflated spreads."""
    variant = template.variants[hyp.variant]
    rotation = _rot(hyp.theta)
    predicted = hyp.scale * variant.mean @ rotation.T + hyp.t
    inverse = _inverse_spreads(variant.cov, rotation, hyp.scale, 1.0, opts.noise)
    cost = 0.5 * _mahalanobis2(x, predicted, inverse)
    hyp.final, hyp.cost = _assign(cost, point_dummy, marker_dummy, pins)


def _grow(
    x: NDArray[np.float64],
    assignment: NDArray[np.int32],
    template: StaticTemplate,
    scale: float,
    predicted: NDArray[np.float64],
    max_z: float = 3.0,
    reach: float = 0.45,
) -> NDArray[np.int32]:
    """Find unmatched markers by their distances to matched markers of the same cluster.

    Distances within a cluster hardly depend on the pose (shoulder to elbow, elbow to wrist,
    head markers among themselves), so this finds limbs and heads held in poses the template
    has not seen. Best-first: the (marker, cluster) pair whose distances to the marker's matched
    cluster mates fit best is added, until nothing fits within ``max_z`` spreads. Candidates
    must lie within ``reach`` (fraction of height) of the marker's predicted position.
    """
    m = len(template.markers)
    pair_mean = template.pair_mean * scale
    pair_sd = np.maximum(template.pair_sd * scale, 8.0)
    mates: list[list[tuple[int, int]]] = [[] for _ in range(m)]
    for p, (a, b) in enumerate(template.pairs.tolist()):
        mates[a].append((b, p))
        mates[b].append((a, p))
    out = assignment.copy()
    point_of = np.full(m, -1, dtype=np.int32)
    found = np.flatnonzero(out >= 0)
    point_of[out[found]] = found
    free = set(np.flatnonzero(out < 0).tolist())
    optional = {template.index(n) for n in template.optional}
    while free:
        best: tuple[float, int, int] | None = None
        for j in range(m):
            if point_of[j] >= 0 or j in optional:
                continue
            known = [(point_of[k], p) for k, p in mates[j] if point_of[k] >= 0]
            if not known:
                # No matched cluster mate (a whole head, say): anchor on a cluster close to
                # where the model expects the marker; the mates then follow by distance.
                for i in free:
                    gap = float(np.linalg.norm(x[i] - predicted[j]))
                    if gap > 0.15 * scale:
                        continue
                    score = (gap / (0.06 * scale)) ** 2 + 1.0
                    if best is None or score < best[0]:
                        best = (score, j, i)
                continue
            anchors = np.asarray([i for i, _ in known])
            expected = pair_mean[[p for _, p in known]]
            spread = pair_sd[[p for _, p in known]]
            for i in free:
                if np.linalg.norm(x[i] - predicted[j]) > reach * scale:
                    continue
                z = (np.linalg.norm(x[anchors] - x[i], axis=1) - expected) / spread
                if np.abs(z).max() > max_z:
                    continue
                score = float((z * z).mean()) - 0.5 * (len(known) - 1)
                if best is None or score < best[0]:
                    best = (score, j, i)
        if best is None:
            break
        _, j, i = best
        point_of[j] = i
        out[i] = j
        free.discard(i)
    return out


def _condition(
    mean: NDArray[np.float64],
    joint: NDArray[np.float64],
    observed: list[int],
    values: NDArray[np.float64],
    noise: float,
    targets: list[int],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Where the ``targets`` markers should be, given the positions ``values`` of the
    ``observed`` markers: Gaussian conditioning on the template's joint distribution. A target
    that is itself observed is predicted from the others (leave one out). Positions are in the
    template frame; every observation carries ``noise`` variance."""
    means = mean[targets].copy()
    covs = (
        np.stack([joint[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] for j in targets]) + np.eye(3) * noise
    )
    if not observed:
        return means, covs
    o = _blocks(observed)
    precision = np.linalg.inv(joint[np.ix_(o, o)] + np.eye(len(o)) * noise)
    residual = values.reshape(-1) - mean.reshape(-1)[o]
    weighted = precision @ residual
    position = {j: p for p, j in enumerate(observed)}
    for row, j in enumerate(targets):
        if j in position:
            b = slice(3 * position[j], 3 * position[j] + 3)
            own = precision[b, b]
            cov = np.linalg.inv(own)
            means[row] = mean[j] - cov @ (weighted[b] - own @ residual[b])
            covs[row] = cov
        else:
            cross = joint[np.ix_(_blocks([j]), o)]
            means[row] = mean[j] + cross @ weighted
            covs[row] = covs[row] - cross @ precision @ cross.T
    return means, covs


def _conditional_refine(
    x: NDArray[np.float64],
    variant: PoseVariant,
    rotation: NDArray[np.float64],
    scale: float,
    t: NDArray[np.float64],
    assignment: NDArray[np.int32],
    opts: FitOptions,
    point_dummy: float,
    marker_dummy: NDArray[np.float64],
    pins: Mapping[int, int],
) -> tuple[NDArray[np.int32], NDArray[np.float64], NDArray[np.float64]]:
    """Predict every marker from the markers matched so far and reassign, until stable.

    Subjects differ in build and posture, but markers on one body move together: a narrow
    pelvis has narrow ASIS and PSIS markers, an arm's elbow tells where its wrist is. The
    template's joint distribution turns the matched markers into tight predictions for the
    others."""
    m = len(variant.mean)
    u = (x - t) @ rotation / scale
    joint = variant.joint_cov()
    noise = (max(opts.noise, 8.0) / scale) ** 2
    everyone = list(range(m))
    means, covs = (
        variant.mean,
        np.stack([joint[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] for j in everyone]),
    )
    d2 = _mahalanobis2(u, means, np.linalg.inv(covs + np.eye(3) * noise))
    for _ in range(opts.refine):
        matched = np.flatnonzero(assignment >= 0)
        means, covs = _condition(
            variant.mean, joint, assignment[matched].tolist(), u[matched], noise, everyone
        )
        d2 = _mahalanobis2(u, means, np.linalg.inv(covs * opts.conditional_spread**2))
        new, _ = _assign(0.5 * d2, point_dummy, marker_dummy, pins)
        if np.array_equal(new, assignment):
            break
        assignment = new
    return assignment, d2, scale * means @ rotation.T + t


def _local_search(
    x: NDArray[np.float64],
    d2: NDArray[np.float64],
    assignment: NDArray[np.int32],
    template: StaticTemplate,
    scale: float,
    opts: FitOptions,
    point_dummy: float,
    marker_dummy: NDArray[np.float64],
    pins: Mapping[int, int],
) -> NDArray[np.int32]:
    """Swap markers within clusters and between left and right while that lowers the cost of
    positions plus distances between markers of one cluster."""
    names = template.markers
    m = len(names)
    pinned_markers = set(pins.values())
    pairs = template.pairs
    pair_mean = template.pair_mean * scale
    pair_sd = np.maximum(template.pair_sd * scale, 5.0)
    index = {n: j for j, n in enumerate(names)}
    mirror = []
    for j, n in enumerate(names):
        if n[:1] == "L" and len(n) > 1 and ("R" + n[1:]) in index:
            mirror.append((j, index["R" + n[1:]]))
    moves = sorted({(int(a), int(b)) for a, b in pairs.tolist()} | set(mirror))

    def total(point_of: NDArray[np.int32]) -> float:
        found = point_of >= 0
        cost = float(0.5 * d2[point_of[found], np.flatnonzero(found)].sum())
        cost += float(marker_dummy[~found].sum())
        cost += point_dummy * (len(x) - int(found.sum()))
        if len(pairs):
            both = found[pairs[:, 0]] & found[pairs[:, 1]]
            a, b = point_of[pairs[both, 0]], point_of[pairs[both, 1]]
            dist = np.linalg.norm(x[a] - x[b], axis=1)
            z = (dist - pair_mean[both]) / pair_sd[both]
            cost += opts.pair_weight * 0.5 * float((z * z).sum())
        return cost

    point_of = np.full(m, -1, dtype=np.int32)
    matched = np.flatnonzero(assignment >= 0)
    point_of[assignment[matched]] = matched
    current = total(point_of)
    # Unmatched clusters a marker could move to (a ghost that is really the marker, or the
    # real marker a ghost took): those within a slightly wider gate of the marker.
    reach = 0.5 * d2 < 0.5 * (opts.gate + 1.0) ** 2
    for _ in range(50):
        best_cost, best_state = current, None
        for a, b in moves:
            if a in pinned_markers or b in pinned_markers or (point_of[a] < 0 and point_of[b] < 0):
                continue
            trial = point_of.copy()
            trial[a], trial[b] = point_of[b], point_of[a]
            cost = total(trial)
            if cost < best_cost - 1e-9:
                best_cost, best_state = cost, trial
        taken = set(point_of[point_of >= 0].tolist())
        for j in range(m):
            if j in pinned_markers:
                continue
            for i in np.flatnonzero(reach[:, j]).tolist():
                if i in taken:
                    continue
                trial = point_of.copy()
                trial[j] = i
                cost = total(trial)
                if cost < best_cost - 1e-9:
                    best_cost, best_state = cost, trial
        if best_state is None:
            break
        point_of, current = best_state, best_cost
    out = np.full(len(x), -1, dtype=np.int32)
    found = np.flatnonzero(point_of >= 0)
    out[point_of[found]] = found
    return out


def _choose_options(
    assignment: NDArray[np.int32],
    d2: NDArray[np.float64],
    names: list[str],
    alternatives: Sequence[Sequence[Sequence[str]]],
    point_dummy: float,
    marker_dummy: NDArray[np.float64],
    pinned: set[str],
) -> NDArray[np.int32]:
    """For each group of interchangeable markers keep the option that explains the group's
    clusters at the lowest cost (an option's absent markers cost nothing for the others)."""
    index = {n: j for j, n in enumerate(names)}
    out = assignment.copy()
    for group in alternatives:
        options = [[index[n] for n in option if n in index] for option in group]
        members = {j for option in options for j in option}
        if len(options) < 2 or not members:
            continue
        pool = np.flatnonzero(np.isin(out, list(members)))
        if not len(pool):
            continue
        forced = [o for o, option in enumerate(options) if any(names[j] in pinned for j in option)]
        best: tuple[float, int, NDArray[np.int32]] | None = None
        for o, option in enumerate(options):
            if forced and o not in forced:
                continue
            cost = 0.5 * np.where(
                np.isfinite(d2[np.ix_(pool, option)]), d2[np.ix_(pool, option)], 1e6
            )
            chosen, total = _assign(cost, point_dummy, marker_dummy[option], {})
            if best is None or total < best[0]:
                best = (total, o, chosen)
        assert best is not None
        _, o, chosen = best
        out[pool] = -1
        hit = chosen >= 0
        out[pool[hit]] = np.asarray(options[o], dtype=np.int32)[chosen[hit]]
    return out


def _confidence(
    d2: NDArray[np.float64],
    point_of_marker: NDArray[np.int32],
    point_dummy: float,
    marker_dummy: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Per marker: how well its cluster fits, times how clearly it beats the next candidate."""
    out = np.full(len(point_of_marker), np.nan)
    for j, i in enumerate(point_of_marker.tolist()):
        if i < 0:
            continue
        own = 0.5 * d2[i, j]
        others = np.delete(0.5 * d2[:, j], i)
        alternative = min(
            float(others.min()) if others.size else math.inf, marker_dummy[j] + point_dummy
        )
        fit = math.exp(-0.5 * (math.sqrt(2 * own) / 2.5) ** 2)
        clear = min(1.0, max(0.0, alternative - own) / 2.0)
        out[j] = fit * clear
    return out


def _classify(
    x: NDArray[np.float64], assignment: NDArray[np.int32], predicted: NDArray[np.float64]
) -> NDArray[np.int8]:
    out = np.full(len(x), Ghost.NONE, dtype=np.int8)
    unmatched = np.flatnonzero(assignment < 0)
    if not len(unmatched):
        return out
    usable = ~np.isnan(predicted).any(axis=1)
    near_marker = (
        cKDTree(predicted[usable]).query(x[unmatched])[0]
        if usable.any()
        else np.full(len(unmatched), np.inf)
    )
    matched = np.flatnonzero(assignment >= 0)
    near_point = (
        cKDTree(x[matched]).query(x[unmatched])[0]
        if len(matched)
        else np.full(len(unmatched), np.inf)
    )
    for i, dm, dp in zip(unmatched.tolist(), near_marker, near_point, strict=True):
        out[i] = (
            Ghost.DUPLICATE if dp < 30 else Ghost.BACKGROUND if dm > 300 else Ghost.ONBODY_EXTRA
        )
    return out


def _checks(
    x: NDArray[np.float64],
    names: list[str],
    point_of_marker: NDArray[np.int32],
    template: StaticTemplate,
    margin: float,
) -> list[str]:
    warnings: list[str] = []
    where = {n: x[i] for n, i in zip(names, point_of_marker.tolist(), strict=True) if i >= 0}
    if "LASI" in where and "RASI" in where:
        back = [where[n] for n in ("LPSI", "RPSI", "SACR") if n in where]
        if back:
            forward = (where["LASI"] + where["RASI"]) / 2 - np.mean(back, axis=0)
            right = where["RASI"] - where["LASI"]
            if float(np.cross(forward, [0.0, 0.0, 1.0]) @ right) <= 0:
                warnings.append("left and right look swapped at the pelvis")
    pelvis = [n for n in ("LASI", "RASI", "LPSI", "RPSI", "SACR") if n in names]
    if pelvis and sum(n in where for n in pelvis) < min(3, len(pelvis)):
        warnings.append(
            "the pelvis was not found completely: the subject may not stand upright "
            "(sitting, squatting, bending), which the static templates do not cover"
        )
    required = [n for n in names if n not in template.optional]
    missing = [n for n in required if n not in where]
    if len(missing) > 0.4 * len(required):
        warnings.append(f"{len(missing)} of {len(required)} markers were not found")
    if margin < 5.0:
        warnings.append("another orientation fits almost as well")
    return warnings
