"""Where labels have gaps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

__all__ = ["Gap", "GapKind", "find_gaps"]

GapKind = Literal["inside", "start", "end"]


@dataclass(frozen=True)
class Gap:
    """Frames ``[f0, f1)`` in which ``label`` has no sample.

    ``inside`` gaps have samples on both sides and can be interpolated; ``start`` and ``end``
    gaps run to the first or last frame of the trial and can only be extrapolated.
    """

    label: int
    f0: int
    f1: int
    kind: GapKind

    @property
    def length(self) -> int:
        return self.f1 - self.f0


def find_gaps(present: NDArray[np.bool_], label: int = 0) -> list[Gap]:
    """The gaps of one label, given where it has a sample (frames,). A label without any
    sample has no gaps: there is nothing to fill it from."""
    present = np.asarray(present, dtype=bool)
    n = len(present)
    if not present.any():
        return []
    padded = np.concatenate([[True], present, [True]]).astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == -1)
    stops = np.flatnonzero(edges == 1)
    gaps = []
    for f0, f1 in zip(starts.tolist(), stops.tolist(), strict=True):
        kind: GapKind = "start" if f0 == 0 else "end" if f1 == n else "inside"
        gaps.append(Gap(label, f0, f1, kind))
    return gaps
