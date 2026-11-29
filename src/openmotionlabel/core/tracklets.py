"""Tracklets: the unit of labeling.

A tracklet is one contiguous run of present samples in one point channel, ``[f0, f1)``.
Labels are assigned per tracklet, so a label is constant within a tracklet; an edit that
applies to part of a tracklet splits it first. Tracklets live in a column store
(:class:`TrackletTable`) whose row index is the tracklet id. Ids never change: a split
appends a row, and undoing that split removes the last row again.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

__all__ = ["UNLABELED", "Ghost", "Source", "Tracklet", "TrackletTable", "build_tracklets"]

UNLABELED = -1
"""Label id of a tracklet without a label."""


class Source(IntEnum):
    """Who set a tracklet's label."""

    AUTO = 0
    """The auto-labeler (or nobody, for unlabeled tracklets)."""
    MANUAL = 1
    """The user."""
    LOCKED = 2
    """The user, and protected from the auto-labeler."""
    IMPORTED = 3
    """The input file."""


class Ghost(IntEnum):
    """Why an unlabeled tracklet is believed not to be a template marker."""

    NONE = 0
    BACKGROUND = 1
    DUPLICATE = 2
    ONBODY_EXTRA = 3
    NOISE = 4


_COLUMNS: dict[str, type[np.generic]] = {
    "channel": np.int32,
    "f0": np.int32,
    "f1": np.int32,
    "label": np.int16,
    "source": np.int8,
    "deleted": np.bool_,
    "conf": np.float32,
    "ghost": np.int8,
}


@dataclass(frozen=True)
class Tracklet:
    """A read-only view of one row of a :class:`TrackletTable`."""

    id: int
    channel: int
    f0: int
    f1: int
    label: int
    source: Source
    deleted: bool
    conf: float
    ghost: Ghost

    @property
    def length(self) -> int:
        return self.f1 - self.f0


class TrackletTable:
    """Column store of tracklets. Column properties are views; re-read them after edits."""

    def __init__(self, capacity: int = 64) -> None:
        self._n = 0
        self._cols: dict[str, NDArray[np.generic]] = {
            name: np.zeros(max(capacity, 1), dtype=dtype) for name, dtype in _COLUMNS.items()
        }

    def __len__(self) -> int:
        return self._n

    def _col(self, name: str) -> NDArray[np.generic]:
        return self._cols[name][: self._n]

    @property
    def channel(self) -> NDArray[np.int32]:
        return self._col("channel")  # type: ignore[return-value]

    @property
    def f0(self) -> NDArray[np.int32]:
        return self._col("f0")  # type: ignore[return-value]

    @property
    def f1(self) -> NDArray[np.int32]:
        return self._col("f1")  # type: ignore[return-value]

    @property
    def label(self) -> NDArray[np.int16]:
        return self._col("label")  # type: ignore[return-value]

    @property
    def source(self) -> NDArray[np.int8]:
        return self._col("source")  # type: ignore[return-value]

    @property
    def deleted(self) -> NDArray[np.bool_]:
        return self._col("deleted")  # type: ignore[return-value]

    @property
    def conf(self) -> NDArray[np.float32]:
        return self._col("conf")  # type: ignore[return-value]

    @property
    def ghost(self) -> NDArray[np.int8]:
        return self._col("ghost")  # type: ignore[return-value]

    @property
    def length(self) -> NDArray[np.int32]:
        return self.f1 - self.f0

    def append(
        self,
        channel: int,
        f0: int,
        f1: int,
        label: int = UNLABELED,
        source: int = Source.AUTO,
        deleted: bool = False,
        conf: float = float("nan"),
        ghost: int = Ghost.NONE,
    ) -> int:
        """Add a tracklet and return its id."""
        if f1 <= f0:
            raise ValueError(f"empty tracklet [{f0}, {f1})")
        if self._n == len(self._cols["channel"]):
            for name, col in self._cols.items():
                grown = np.zeros(2 * len(col), dtype=col.dtype)
                grown[: self._n] = col[: self._n]
                self._cols[name] = grown
        k = self._n
        values = (channel, f0, f1, label, source, deleted, conf, ghost)
        for name, value in zip(_COLUMNS, values, strict=True):
            self._cols[name][k] = value
        self._n += 1
        return k

    def pop(self) -> Tracklet:
        """Remove and return the last tracklet (used to undo a split)."""
        if not self._n:
            raise IndexError("pop from an empty tracklet table")
        last = self[self._n - 1]
        self._n -= 1
        return last

    def __getitem__(self, k: int) -> Tracklet:
        if not 0 <= k < self._n:
            raise IndexError(f"tracklet {k} does not exist")
        c = self._cols
        return Tracklet(
            id=k,
            channel=int(c["channel"][k]),
            f0=int(c["f0"][k]),
            f1=int(c["f1"][k]),
            label=int(c["label"][k]),
            source=Source(int(c["source"][k])),
            deleted=bool(c["deleted"][k]),
            conf=float(c["conf"][k]),
            ghost=Ghost(int(c["ghost"][k])),
        )

    def copy(self) -> TrackletTable:
        other = TrackletTable(capacity=len(self._cols["channel"]))
        other._n = self._n
        other._cols = {name: col.copy() for name, col in self._cols.items()}
        return other

    def equals(self, other: TrackletTable) -> bool:
        """True if both tables hold the same tracklets (NaN confidences compare equal)."""
        if len(self) != len(other):
            return False
        for name in _COLUMNS:
            a, b = self._col(name), other._col(name)
            if name == "conf":
                if not np.array_equal(a, b, equal_nan=True):
                    return False
            elif not np.array_equal(a, b):
                return False
        return True


def build_tracklets(
    valid: NDArray[np.bool_], channel_labels: Sequence[int]
) -> tuple[TrackletTable, NDArray[np.int32]]:
    """Split every channel at its gaps.

    ``valid`` is (frames, channels); ``channel_labels`` gives the label id each channel's
    tracklets start with (``UNLABELED`` for unlabeled channels). Returns the table and the
    (frames, channels) lookup of the tracklet id at each sample (-1 where missing).
    """
    n_frames, n_channels = valid.shape
    if len(channel_labels) != n_channels:
        raise ValueError("one label per channel is required")
    padded = np.zeros((n_channels, n_frames + 2), dtype=np.int8)
    padded[:, 1:-1] = valid.T
    edges = np.diff(padded, axis=1)
    start_ch, starts = np.nonzero(edges == 1)
    end_ch, ends = np.nonzero(edges == -1)
    assert np.array_equal(start_ch, end_ch)

    table = TrackletTable(capacity=len(starts))
    tk_of = np.full((n_frames, n_channels), -1, dtype=np.int32)
    for ch, f0, f1 in zip(start_ch.tolist(), starts.tolist(), ends.tolist(), strict=True):
        label = int(channel_labels[ch])
        source = Source.IMPORTED if label != UNLABELED else Source.AUTO
        k = table.append(ch, f0, f1, label=label, source=source)
        tk_of[f0:f1, ch] = k
    return table, tk_of
