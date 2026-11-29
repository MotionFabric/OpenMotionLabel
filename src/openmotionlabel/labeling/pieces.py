"""Pieces: the stretches of a channel that are one marker.

A Nexus ``*N`` channel follows a marker across frames but may jump to another marker (two
markers linked into one channel, or swapped). A piece is a run of consecutive samples of one
channel with no gap and no such jump; the dynamic labeler gives labels to pieces.

A jump shows in the second differences of the positions: if the channel moves by ``D`` at
frame ``t`` (on top of its smooth motion), the second difference is about ``+D`` at ``t`` and
``-D`` at ``t + 1``. So the channel is split at ``t`` when ``|a_t - a_(t+1)| / 2`` (the jump
size) is large and ``a_t + a_(t+1)`` is small next to it. A single wild sample gives two such
jumps and becomes a one-frame piece of its own.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["Pieces", "build_pieces", "jump_splits"]


def jump_splits(
    x: NDArray[np.floating],
    *,
    min_jump: float = 15.0,
    factor: float = 6.0,
    max_step: float = 150.0,
) -> list[int]:
    """Indices into ``x`` (consecutive samples of one channel, (n, 3) mm) where the channel
    jumps to another marker, so a new piece starts there.

    A jump must exceed ``min_jump`` mm and ``factor`` robust spreads of the channel's second
    differences; a step longer than ``max_step`` mm always splits.
    """
    n = len(x)
    splits: set[int] = set()
    if n >= 2:
        step = np.linalg.norm(np.diff(x, axis=0), axis=1)
        splits.update((np.flatnonzero(step > max_step) + 1).tolist())
    if n >= 4:
        a = x[2:] - 2 * x[1:-1] + x[:-2]  # a[i]: second difference at sample i + 2
        spread = 1.4826 * float(np.median(np.linalg.norm(a, axis=1)))
        threshold = max(min_jump, factor * spread)
        differ = np.linalg.norm(a[:-1] - a[1:], axis=1)
        agree = np.linalg.norm(a[:-1] + a[1:], axis=1)
        jumps = np.flatnonzero((differ / 2 > threshold) & (agree < 0.5 * differ))
        splits.update((jumps + 2).tolist())
    return sorted(s for s in splits if 0 < s < n)


@dataclass
class Pieces:
    channel: NDArray[np.int32]
    f0: NDArray[np.int32]
    f1: NDArray[np.int32]
    """Frames ``[f0, f1)`` of ``channel``."""
    id_of: NDArray[np.int32]
    """(F, C) piece of each sample, -1 where there is none."""

    def __len__(self) -> int:
        return len(self.channel)

    @property
    def length(self) -> NDArray[np.int32]:
        return self.f1 - self.f0


def build_pieces(
    points: NDArray[np.floating],
    present: NDArray[np.bool_],
    *,
    breaks: NDArray[np.bool_] | None = None,
    **jumps: float,
) -> Pieces:
    """Split every channel of ``points`` (F, C, 3) into pieces, at gaps (where ``present`` is
    False), at jumps (see :func:`jump_splits`) and where ``breaks`` (F, C) is True (a sample
    that must start a new piece, where an existing label changes for instance)."""
    n_frames, n_channels = present.shape
    id_of = np.full((n_frames, n_channels), -1, dtype=np.int32)
    channel: list[int] = []
    f0: list[int] = []
    f1: list[int] = []
    for c in range(n_channels):
        frames = np.flatnonzero(present[:, c])
        if not len(frames):
            continue
        cut = np.flatnonzero(np.diff(frames) > 1) + 1
        for run in np.split(frames, cut):
            inner = set(jump_splits(points[run, c].astype(np.float64), **jumps))
            if breaks is not None:
                inner.update((np.flatnonzero(breaks[run[1:], c]) + 1).tolist())
            bounds = [0, *sorted(inner), len(run)]
            for a, b in itertools.pairwise(bounds):
                id_of[run[a] : run[b - 1] + 1, c] = len(channel)
                channel.append(c)
                f0.append(int(run[a]))
                f1.append(int(run[b - 1]) + 1)
    return Pieces(
        np.asarray(channel, dtype=np.int32),
        np.asarray(f0, dtype=np.int32),
        np.asarray(f1, dtype=np.int32),
        id_of,
    )
