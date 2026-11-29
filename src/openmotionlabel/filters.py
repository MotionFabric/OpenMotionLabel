"""Low-pass filtering of marker trajectories.

Filters run on each stretch of samples between gaps separately, so nothing is smeared across
a gap (fill gaps first to filter across them). They never change the session's data: the
labeled trial is filtered when it is saved, following the trial's *filter recipe*
(:class:`FilterRecipe`), which the edit log keeps like any other edit.

* ``butterworth``: a zero-lag Butterworth low-pass, as in most gait labs: ``scipy.signal``'s
  ``butter`` run forward and backward with ``filtfilt``. ``order`` is the order of the design;
  the two passes double it (``order=2`` gives the usual "4th-order zero-lag" filter), and the
  response at the cutoff is -6 dB rather than -3 dB.
* ``spline``: a cubic smoothing spline whose smoothing is chosen by generalized
  cross-validation (``scipy.interpolate.make_smoothing_spline``), close to Woltring's GCVSPL.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import make_smoothing_spline
from scipy.signal import butter, filtfilt

__all__ = [
    "FILTER_METHODS",
    "FilterMethod",
    "FilterRecipe",
    "apply_recipe",
    "butterworth",
    "runs",
    "smoothing_spline",
]

FilterMethod = Literal["none", "butterworth", "spline"]
FILTER_METHODS: tuple[FilterMethod, ...] = ("none", "butterworth", "spline")

SPLINE_MIN = 5
"""Shortest stretch (samples) the smoothing spline handles; shorter ones stay as they are."""


@dataclass(frozen=True)
class FilterRecipe:
    """How a trial's markers are filtered when it is saved."""

    method: FilterMethod = "none"
    cutoff: float = 6.0
    """Butterworth cutoff frequency (Hz)."""
    order: int = 2
    """Butterworth design order (the zero-lag filter has twice this order)."""

    def check(self, rate: float) -> None:
        """Raise ValueError if the recipe cannot run at ``rate`` (Hz)."""
        if self.method not in FILTER_METHODS:
            raise ValueError(f"unknown filter {self.method!r} (use {', '.join(FILTER_METHODS)})")
        if self.method == "butterworth":
            if not 0 < self.cutoff < rate / 2:
                raise ValueError(
                    f"the cutoff must be between 0 and {rate / 2:g} Hz (half the {rate:g} Hz rate)"
                )
            if not 1 <= self.order <= 8:
                raise ValueError("the filter order must be between 1 and 8")

    def describe(self) -> str:
        if self.method == "butterworth":
            return f"Butterworth {self.cutoff:g} Hz (order {self.order}, zero lag)"
        if self.method == "spline":
            return "smoothing spline (GCV)"
        return "no filter"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def runs(valid: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """``[start, stop)`` of every stretch where ``valid`` is True."""
    padded = np.concatenate([[False], np.asarray(valid, dtype=bool), [False]]).astype(np.int8)
    edges = np.diff(padded)
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), stops.tolist(), strict=True))


def _valid_rows(x: NDArray[np.floating]) -> NDArray[np.bool_]:
    x = np.asarray(x)
    return ~np.isnan(x).reshape(len(x), -1).any(axis=1)


def butterworth(
    x: NDArray[np.floating], rate: float, cutoff: float = 6.0, order: int = 2
) -> NDArray[np.float64]:
    """Zero-lag Butterworth low-pass of ``x`` (frames, or frames × columns) sampled at
    ``rate`` Hz, on each stretch between gaps (rows with a NaN). A stretch shorter than the
    filter's padding is padded less; one of fewer than 3 samples is left as it is."""
    FilterRecipe("butterworth", cutoff, order).check(rate)
    b, a = butter(order, cutoff / (rate / 2))
    out = np.array(x, dtype=np.float64)
    pad = 3 * max(len(a), len(b))
    for start, stop in runs(_valid_rows(out)):
        if stop - start >= 3:
            out[start:stop] = filtfilt(
                b, a, out[start:stop], axis=0, padlen=min(pad, stop - start - 1)
            )
    return out


def smoothing_spline(x: NDArray[np.floating]) -> NDArray[np.float64]:
    """Cubic smoothing spline of ``x`` (frames, or frames × columns), its smoothing chosen by
    generalized cross-validation for each column of each stretch between gaps."""
    out = np.array(x, dtype=np.float64)
    columns = out.reshape(len(out), -1)
    for start, stop in runs(_valid_rows(out)):
        if stop - start < SPLINE_MIN:
            continue
        t = np.arange(start, stop, dtype=np.float64)
        for k in range(columns.shape[1]):
            columns[start:stop, k] = make_smoothing_spline(t, columns[start:stop, k])(t)
    return columns.reshape(out.shape)


def apply_recipe(x: NDArray[np.floating], rate: float, recipe: FilterRecipe) -> NDArray[np.float64]:
    """``x`` filtered as ``recipe`` says (a copy, unchanged for ``none``)."""
    if recipe.method == "butterworth":
        return butterworth(x, rate, recipe.cutoff, recipe.order)
    if recipe.method == "spline":
        return smoothing_spline(x)
    return np.array(x, dtype=np.float64)
