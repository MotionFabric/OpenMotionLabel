"""A subject's marker geometry, used to predict markers while the subject moves.

Markers of one rigid cluster (pelvis, head, a shank...) keep their relative positions whatever
the pose. So the shape of each cluster, taken from the subject's labeled static (or from frames
of the trial already labeled), predicts where an unlabeled marker of the cluster is in any frame
where three or more of its cluster mates are labeled: fit the shape to the mates (Kabsch) and
read off the marker. With fewer mates, the distances between markers of the cluster still
constrain it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from openmotionlabel.io.c3d_io import ChannelKind, Trial
from openmotionlabel.labeling.template import StaticTemplate
from openmotionlabel.markerset.schema import MarkerSet

__all__ = [
    "SubjectModel",
    "model_from_labels",
    "model_from_positions",
    "model_from_static",
    "model_from_template",
    "model_from_trajectories",
    "pelvis_axes",
    "to_pelvis_frame",
]


@dataclass
class SubjectModel:
    markers: list[str]
    """All markers of the marker set, in its order."""
    clusters: list[NDArray[np.intp]]
    """Marker indices of each rigid cluster (clusters with fewer than two markers are left out)."""
    cluster_names: list[str]
    shapes: list[NDArray[np.float64]]
    """(n, 3) positions of each cluster's markers (mm, any pose); NaN where unknown."""
    pairs: NDArray[np.intp]
    """(P, 2) markers that share a cluster and whose distance is known."""
    pair_dist: NDArray[np.float64]
    pair_sd: NDArray[np.float64]
    side: NDArray[np.int8]
    """+1 for left markers, -1 for right ones, 0 on the midline."""
    mirror: NDArray[np.intp]
    """Index of each marker's mirror partner, -1 for none."""
    static_only: NDArray[np.bool_]
    frame_position: NDArray[np.float64]
    """(M, 3) static position of each marker in the pelvis frame (forward, left, up; mm from
    the middle of the first pelvis pair), NaN where unknown."""
    forward: NDArray[np.float64]
    """The pelvis's forward direction in the coordinates of ``shapes`` (NaN if unknown)."""
    source: str = ""

    @property
    def pelvis_pairs(self) -> list[tuple[int, int]]:
        """(left, right) mirror pairs of the pelvis cluster, the anterior pair first."""
        members: set[int] = set()
        for idx, name in zip(self.clusters, self.cluster_names, strict=True):
            if name == "pelvis":
                members = set(idx.tolist())
        return [
            (j, int(self.mirror[j]))
            for j in sorted(members)
            if self.side[j] == 1 and int(self.mirror[j]) in members
        ]

    def index(self, name: str) -> int:
        return self.markers.index(name)

    @property
    def known(self) -> list[str]:
        """Markers whose position in some cluster shape is known."""
        return [self.markers[j] for j in np.flatnonzero(self.known_mask).tolist()]

    @property
    def known_mask(self) -> NDArray[np.bool_]:
        mask = np.zeros(len(self.markers), dtype=bool)
        for idx, shape in zip(self.clusters, self.shapes, strict=True):
            mask[idx[np.isfinite(shape).all(axis=1)]] = True
        return mask


def _pair_sd(distance: NDArray[np.float64]) -> NDArray[np.float64]:
    """Spread of a distance between two markers of one cluster while the subject moves (skin
    moves over bone, more for markers far apart)."""
    return np.asarray(4.0 + 0.04 * distance, dtype=np.float64)


def pelvis_axes(
    pos: NDArray[np.float64], pairs: Sequence[tuple[int, int]]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per frame, the pelvis's left axis (horizontal unit vector from the right markers to the
    left ones) and the middle of the first pelvis pair, from marker positions ``pos`` (F, M, 3);
    NaN where they are unknown. The middle needs the first pair; the axis any pair."""
    n_frames = pos.shape[0]
    axis = np.zeros((n_frames, 3))
    count = np.zeros(n_frames)
    for left, right in pairs:
        across = pos[:, left] - pos[:, right]
        across[:, 2] = 0.0
        norm = np.linalg.norm(across, axis=1)
        ok = np.isfinite(norm) & (norm > 30.0)
        axis[ok] += across[ok] / norm[ok, None]
        count[ok] += 1
    out_axis = np.full((n_frames, 3), np.nan)
    ok = count > 0
    norm = np.linalg.norm(axis[ok], axis=1)
    out_axis[ok] = axis[ok] / np.maximum(norm, 1e-9)[:, None]
    origin = np.full((n_frames, 3), np.nan)
    if pairs:
        left, right = pairs[0]
        origin = (pos[:, left] + pos[:, right]) / 2
    return out_axis, origin


def to_pelvis_frame(
    x: NDArray[np.float64], axis: NDArray[np.float64], origin: NDArray[np.float64]
) -> NDArray[np.float64]:
    """(forward, left, up) of points ``x`` (..., 3) in the pelvis frames ``axis``/``origin``
    (broadcast against ``x``)."""
    d = x - origin
    left = (d * axis).sum(-1)
    forward = d[..., 0] * axis[..., 1] - d[..., 1] * axis[..., 0]  # (left x up) . d
    return np.stack([forward, left, d[..., 2]], axis=-1)


def _assemble(
    markerset: MarkerSet,
    shapes: Sequence[NDArray[np.float64]] | None,
    source: str,
    positions: NDArray[np.float64] | None = None,
) -> SubjectModel:
    names = [m.name for m in markerset.markers]
    index = {n: j for j, n in enumerate(names)}
    clusters: list[NDArray[np.intp]] = []
    cluster_names: list[str] = []
    for cluster in markerset.clusters:
        idx = np.asarray([index[n] for n in cluster.markers if n in index], dtype=np.intp)
        if len(idx) >= 2:
            clusters.append(idx)
            cluster_names.append(cluster.name)
    if shapes is None:
        shapes = [np.full((len(idx), 3), np.nan) for idx in clusters]
    distances: dict[tuple[int, int], float] = {}
    for idx, shape in zip(clusters, shapes, strict=True):
        known = np.isfinite(shape).all(axis=1)
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if known[a] and known[b]:
                    key = (int(min(idx[a], idx[b])), int(max(idx[a], idx[b])))
                    # Markers shared by two clusters (KNE in thigh and shank) count once.
                    distances.setdefault(key, float(np.linalg.norm(shape[a] - shape[b])))
    keys = sorted(distances)
    dist = np.asarray([distances[k] for k in keys], dtype=np.float64)
    side = np.asarray(
        [1 if m.side == "L" else -1 if m.side == "R" else 0 for m in markerset.markers],
        dtype=np.int8,
    )
    mirror = np.asarray(
        [index.get(m.mirror, -1) if m.mirror else -1 for m in markerset.markers], dtype=np.intp
    )
    model = SubjectModel(
        markers=names,
        clusters=clusters,
        cluster_names=cluster_names,
        shapes=[np.asarray(s, dtype=np.float64) for s in shapes],
        pairs=np.asarray(keys, dtype=np.intp).reshape(-1, 2),
        pair_dist=dist,
        pair_sd=_pair_sd(dist),
        side=side,
        mirror=mirror,
        static_only=np.asarray([m.static_only for m in markerset.markers], dtype=bool),
        frame_position=np.full((len(names), 3), np.nan),
        forward=np.full(3, np.nan),
        source=source,
    )
    if positions is not None:
        axis, origin = pelvis_axes(positions[None], model.pelvis_pairs)
        if np.isfinite(axis).all():
            model.forward = np.array([axis[0, 1], -axis[0, 0], 0.0])
        if np.isfinite(axis).all() and np.isfinite(origin).all():
            model.frame_position = to_pelvis_frame(positions, axis[0], origin[0])
    return model


def model_from_positions(
    markerset: MarkerSet, positions: Mapping[str, NDArray[np.floating]], source: str = ""
) -> SubjectModel:
    """Model from one set of marker positions (a static pose, mm)."""
    empty = _assemble(markerset, None, source)
    every = np.asarray(
        [positions.get(n, np.full(3, np.nan)) for n in empty.markers], dtype=np.float64
    ).reshape(-1, 3)
    shapes = [every[idx] for idx in empty.clusters]
    return _assemble(markerset, shapes, source, every)


def model_from_static(trial: Trial, markerset: MarkerSet, source: str = "") -> SubjectModel | None:
    """Model from a labeled static trial (median position of every labeled marker), or None if
    fewer than four markers are labeled."""
    positions: dict[str, NDArray[np.float64]] = {}
    for c in trial.channels_of(ChannelKind.MARKER).tolist():
        name = markerset.resolve(trial.labels[c])
        column = trial.points[:, c]
        if name is None or name in positions or np.isnan(column[:, 0]).all():
            continue
        positions[name] = np.nanmedian(column, axis=0).astype(np.float64)
    if len(positions) < 4:
        return None
    label = source or (f"static {trial.source.name}" if trial.source else "static")
    return model_from_positions(markerset, positions, label)


def _align(
    moving: NDArray[np.float64], fixed: NDArray[np.float64], use: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """``moving`` (n, 3) moved rigidly so that its rows ``use`` best match ``fixed``."""
    cm, cf = moving[use].mean(0), fixed[use].mean(0)
    u, _, vt = np.linalg.svd((moving[use] - cm).T @ (fixed[use] - cf))
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    rotation = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return np.asarray((moving - cm) @ rotation.T + cf, dtype=np.float64)


def model_from_labels(
    points: NDArray[np.floating],
    labels: NDArray[np.integer],
    markerset: MarkerSet,
    source: str = "this trial",
    *,
    max_frames: int = 200,
) -> SubjectModel:
    """Model from the labeled samples of a trial (see :func:`model_from_trajectories`).

    ``labels`` is (F, C): the index of each sample's marker in ``markerset.markers``, -1 for
    none.
    """
    n_markers = len(markerset.markers)
    xyz = np.asarray(points, dtype=np.float64)
    pos = np.full((labels.shape[0], n_markers, 3), np.nan)
    f, c = np.nonzero(labels >= 0)
    pos[f, labels[f, c]] = xyz[f, c]
    return model_from_trajectories(pos, markerset, source, max_frames=max_frames)


def model_from_trajectories(
    pos: NDArray[np.float64],
    markerset: MarkerSet,
    source: str = "this trial",
    *,
    max_frames: int = 200,
) -> SubjectModel:
    """Model from marker trajectories ``pos`` (F, M, 3; NaN where unlabeled): each cluster's
    shape is the median of the frames with three or more of its markers, aligned onto each
    other."""
    empty = _assemble(markerset, None, source)
    shapes: list[NDArray[np.float64]] = []
    for idx in empty.clusters:
        frames = pos[:, idx]
        seen = np.isfinite(frames[..., 0])
        usable = np.flatnonzero(seen.sum(1) >= 3)
        if not len(usable):
            shapes.append(np.full((len(idx), 3), np.nan))
            continue
        usable = usable[:: max(1, len(usable) // max_frames)]
        reference = frames[usable[int(np.argmax(seen[usable].sum(1)))]].copy()
        for _ in range(2):
            aligned = []
            for f in usable.tolist():
                both = seen[f] & np.isfinite(reference[:, 0])
                if both.sum() < 3:
                    continue
                moved = np.full((len(idx), 3), np.nan)
                moved[seen[f]] = _align(np.nan_to_num(frames[f]), reference, both)[seen[f]]
                aligned.append(moved)
            if not aligned:
                break
            stack = np.asarray(aligned)
            filled = np.isfinite(stack[..., 0]).sum(0) >= 3
            reference = np.full((len(idx), 3), np.nan)
            reference[filled] = np.nanmedian(stack[:, filled], axis=0)
        shapes.append(reference)
    return _assemble(markerset, shapes, source)


def model_from_template(
    template: StaticTemplate, markerset: MarkerSet, height: float
) -> SubjectModel:
    """A rough model from a static template (its arms-down pose at ``height`` mm): left/right
    and front/back order of the markers, approximate cluster shapes. For subjects without a
    labeled static."""
    variant = template.variants[0]
    wrists = [template.index(n) for n in template.markers if n[1:] == "WRA"]
    if wrists:
        variant = min(template.variants, key=lambda v: float(np.mean(v.mean[wrists, 2])))
    positions = {n: variant.mean[j] * height for j, n in enumerate(template.markers)}
    return model_from_positions(markerset, positions, f"the {template.source} template")
