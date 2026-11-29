"""Labeling accuracy against synthetic ground truth.

Wrong labels and missing labels are reported separately: a wrong label is worse (it silently
corrupts the model) than a sample left unlabeled (the user sees it and fills it in).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from openmotionlabel.core.state import LabelingState
from openmotionlabel.eval.synth import GT_DUPLICATE, GT_MISSING

__all__ = ["LabelingMetrics", "evaluate", "map_labels", "predicted_from_state"]

_UNKNOWN = -9  # a predicted label name that the ground truth does not have


@dataclass(frozen=True)
class LabelingMetrics:
    real_samples: int
    """Samples that belong to a real marker."""
    ghost_samples: int
    labeled_real: int
    """Real samples that received a label (right or wrong)."""
    wrong: int
    """Real samples with the wrong label."""
    unlabeled: int
    """Real samples left without a label."""
    ghosts_labeled: int
    id_switches: int
    """Times a marker's predicted label changed between frames where it was labeled."""
    label_minutes: float
    runs: int
    """Stretches of one channel carrying one predicted label."""
    pure_runs: int
    edit_effort: int
    """Wrong stretches plus unlabeled stretches of at least ``long_gap`` frames: a rough count
    of the corrections a person would have to make."""

    @property
    def wrong_rate(self) -> float:
        return self.wrong / self.labeled_real if self.labeled_real else 0.0

    @property
    def unlabeled_rate(self) -> float:
        return self.unlabeled / self.real_samples if self.real_samples else 0.0

    @property
    def ghost_labeled_rate(self) -> float:
        return self.ghosts_labeled / self.ghost_samples if self.ghost_samples else 0.0

    @property
    def switches_per_label_minute(self) -> float:
        return self.id_switches / self.label_minutes if self.label_minutes else 0.0

    @property
    def purity(self) -> float:
        """Share of predicted stretches that are at least 99% one marker."""
        return self.pure_runs / self.runs if self.runs else 1.0

    def as_dict(self) -> dict[str, float]:
        out: dict[str, float] = {k: float(v) for k, v in asdict(self).items()}
        for name in (
            "wrong_rate",
            "unlabeled_rate",
            "ghost_labeled_rate",
            "switches_per_label_minute",
            "purity",
        ):
            out[name] = float(getattr(self, name))
        return out


def map_labels(
    predicted: NDArray[np.integer], predicted_names: Sequence[str], truth_names: Sequence[str]
) -> NDArray[np.int16]:
    """Translate predicted label ids into ground-truth ids by name."""
    index = {name: i for i, name in enumerate(truth_names)}
    lut = np.array(
        [index.get(name, _UNKNOWN) for name in predicted_names] or [_UNKNOWN], dtype=np.int16
    )
    out = np.full(predicted.shape, -1, dtype=np.int16)
    labeled = predicted >= 0
    out[labeled] = lut[predicted[labeled]]
    return out


def predicted_from_state(state: LabelingState) -> NDArray[np.int16]:
    """(F, trial channels) predicted label id per sample of the state's trial (-1 = none)."""
    predicted = np.full((state.n_frames, state.trial.n_channels), -1, dtype=np.int16)
    predicted[:, state.channels] = state.label_matrix()
    return predicted


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    padded = np.concatenate([[0], mask.astype(np.int8), [0]])
    edges = np.diff(padded)
    return list(
        zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist(), strict=True)
    )


def evaluate(
    predicted: NDArray[np.integer],
    truth: NDArray[np.integer],
    *,
    point_rate: float,
    predicted_names: Sequence[str] | None = None,
    truth_names: Sequence[str] | None = None,
    purity_threshold: float = 0.99,
    long_gap: int = 10,
) -> LabelingMetrics:
    """Compare predicted labels with the ground truth, sample by sample.

    ``predicted`` and ``truth`` are (frames, channels) over the same channels. If names are
    given, predicted ids are matched to truth ids by name; otherwise ids must already agree.
    """
    if predicted.shape != truth.shape:
        raise ValueError(f"shape mismatch {predicted.shape} != {truth.shape}")
    if predicted_names is not None:
        if truth_names is None:
            raise ValueError("truth_names are needed to match predicted names")
        predicted = map_labels(predicted, predicted_names, truth_names)
    predicted = predicted.astype(np.int16)
    truth = truth.astype(np.int16)

    present = truth != GT_MISSING
    real = truth >= 0
    ghost = truth <= GT_DUPLICATE
    # A sample given a label the ground truth does not have is labeled, and wrong.
    labeled = ((predicted >= 0) | (predicted == _UNKNOWN)) & present
    wrong = labeled & real & (predicted != truth)
    unlabeled = real & ~labeled

    n_labels = int(truth.max()) + 1 if real.any() else 0
    assigned = np.full((truth.shape[0], n_labels), -1, dtype=np.int32)
    frames, channels = np.nonzero(real)
    assigned[frames, truth[frames, channels]] = np.where(
        labeled[frames, channels], predicted[frames, channels], -1
    )
    switches = 0
    for label in range(n_labels):
        sequence = assigned[:, label]
        sequence = sequence[sequence >= 0]
        switches += int((sequence[1:] != sequence[:-1]).sum())

    runs = pure = 0
    for c in range(truth.shape[1]):
        column = np.where(labeled[:, c], predicted[:, c], -1)
        change = np.flatnonzero(np.diff(column) != 0) + 1
        bounds = np.concatenate([[0], change, [len(column)]])
        for start, stop in zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True):
            if column[start] < 0:
                continue
            runs += 1
            _, counts = np.unique(truth[start:stop, c], return_counts=True)
            pure += counts.max() / (stop - start) >= purity_threshold

    effort = sum(len(_runs(wrong[:, c])) for c in range(truth.shape[1]))
    effort += sum(
        1
        for c in range(truth.shape[1])
        for start, stop in _runs(unlabeled[:, c])
        if stop - start >= long_gap
    )
    return LabelingMetrics(
        real_samples=int(real.sum()),
        ghost_samples=int(ghost.sum()),
        labeled_real=int((labeled & real).sum()),
        wrong=int(wrong.sum()),
        unlabeled=int(unlabeled.sum()),
        ghosts_labeled=int((ghost & labeled).sum()),
        id_switches=switches,
        label_minutes=float(real.sum() / point_rate / 60.0),
        runs=runs,
        pure_runs=int(pure),
        edit_effort=int(effort),
    )
