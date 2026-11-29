"""Consensus cloud of a static trial: where the markers are, whatever the channels say.

In a static trial every marker stays (nearly) in place, but Nexus may still link samples of
different markers into one ``*N`` channel. Clustering all samples in space, regardless of
channel, finds the markers anyway: each cluster is one marker (or a ghost), and every sample is
then assigned to the cluster it belongs to.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

__all__ = ["Consensus", "build_consensus"]


@dataclass
class Consensus:
    points: NDArray[np.float64]
    """(K, 3) median position of each cluster (mm)."""
    support: NDArray[np.float64]
    """(K,) fraction of frames in which the cluster has a sample."""
    spread: NDArray[np.float64]
    """(K,) median distance of the cluster's samples from its median (mm)."""
    member: NDArray[np.int32]
    """(F, C) cluster of each sample; -1 where there is no sample or it fits no cluster."""
    moving: bool = False
    """True when the clusters are spread out (the subject did not stand still)."""

    @property
    def n_clusters(self) -> int:
        return len(self.points)


def _split(points: NDArray[np.float64], k: int) -> NDArray[np.intp]:
    """Two (or more) markers merged into one cluster: separate them with k-means."""
    # Start from points far apart from each other.
    centers = [points[0]]
    for _ in range(1, k):
        d = np.min(np.linalg.norm(points[:, None] - np.asarray(centers)[None], axis=2), axis=1)
        centers.append(points[int(d.argmax())])
    c = np.asarray(centers)
    labels = np.zeros(len(points), dtype=np.intp)
    for _ in range(30):
        labels = np.linalg.norm(points[:, None] - c[None], axis=2).argmin(1)
        new = np.asarray(
            [points[labels == j].mean(0) if (labels == j).any() else c[j] for j in range(k)]
        )
        if np.allclose(new, c):
            break
        c = new
    return labels


def build_consensus(
    points: NDArray[np.floating],
    *,
    radius: float = 15.0,
    min_support: float = 0.1,
    max_frames: int = 80,
) -> Consensus:
    """Cluster the samples of a (nearly) static trial.

    ``points`` is (frames, channels, 3) in mm with NaN for missing samples. Samples closer than
    ``radius`` are linked (on up to ``max_frames`` evenly spread frames); groups present in at
    least ``min_support`` of those frames become clusters. Every sample of every frame is then
    assigned to the nearest cluster if it is close enough, and at most one sample per frame
    goes to each cluster.
    """
    xyz = np.asarray(points, dtype=np.float64)
    n_frames, n_channels = xyz.shape[:2]
    member = np.full((n_frames, n_channels), -1, dtype=np.int32)
    valid = ~np.isnan(xyz[..., 0])
    empty = Consensus(np.zeros((0, 3)), np.zeros(0), np.zeros(0), member)
    if not valid.any():
        return empty

    frames = np.unique(np.linspace(0, n_frames - 1, min(max_frames, n_frames)).astype(int))
    sub_valid = valid[frames]
    fi, ci = np.nonzero(sub_valid)
    sample = xyz[frames][fi, ci]
    tree = cKDTree(sample)
    pairs = tree.query_pairs(radius, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(sample), len(sample))
    )
    _, component = connected_components(graph, directed=False)

    needed = max(2, int(np.ceil(min_support * len(frames))))
    centers: list[NDArray[np.float64]] = []
    for comp in np.unique(component):
        idx = np.flatnonzero(component == comp)
        if len(np.unique(fi[idx])) < needed:
            continue
        # More than one sample per frame in most of its frames: markers merged into one group.
        per_frame = np.bincount(fi[idx], minlength=len(frames))
        busy = per_frame[per_frame > 0]
        k = int(np.median(busy)) if busy.size else 1
        if k > 1:
            labels = _split(sample[idx], k)
            for j in range(k):
                part = idx[labels == j]
                if len(np.unique(fi[part])) >= needed:
                    centers.append(np.median(sample[part], axis=0))
        else:
            centers.append(np.median(sample[idx], axis=0))
    if not centers:
        return empty
    center = np.asarray(centers)

    # Assign every sample to its nearest cluster.
    all_f, all_c = np.nonzero(valid)
    every = xyz[all_f, all_c]
    distance, nearest = cKDTree(center).query(every)
    spread = np.zeros(len(center))
    for k in range(len(center)):
        mine = distance[(nearest == k) & (distance < 3 * radius)]
        spread[k] = float(np.median(mine)) if mine.size else radius
    limit = np.maximum(2 * radius, 4 * spread)[nearest]
    ok = distance < limit
    member[all_f[ok], all_c[ok]] = nearest[ok]

    # At most one sample per frame and cluster. A duplicate reconstruction sits right next to
    # the real sample, so prefer the sample whose channel belongs to the cluster most often
    # (the real marker's channel runs on; a ghost's is short), then the closest.
    kf, kc, kk, kd = all_f[ok], all_c[ok], nearest[ok], distance[ok]
    pair_count = np.zeros((n_channels, len(center)), dtype=np.int64)
    np.add.at(pair_count, (kc, kk), 1)
    order = np.lexsort((kd, -pair_count[kc, kk], kk, kf))
    kf, kc, kk = kf[order], kc[order], kk[order]
    first = np.ones(len(kf), dtype=bool)
    first[1:] = (kf[1:] != kf[:-1]) | (kk[1:] != kk[:-1])
    member[kf[~first], kc[~first]] = -1

    support = np.zeros(len(center))
    for k in range(len(center)):
        support[k] = float((member == k).any(axis=1).mean())
    moving = bool(np.median(spread) > 2 * radius)
    return Consensus(center, support, spread, member, moving)
