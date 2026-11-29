"""Labeling state: the tracklet table, the label names and the lookups derived from them.

Invariants (checked by :meth:`LabelingState.check_invariants`):

* every present sample of a labeling channel belongs to exactly one tracklet, and
  ``tk_of[frame, channel]`` names it;
* a label appears at most once per frame among tracklets that are not deleted.

Gap fills are kept apart from the samples, per label (:class:`FillTrack`): a label's position
in a frame is its sample when it has one, else its fill. So labeling, unlabeling or deleting
samples never loses a fill, and a sample labeled into a filled gap simply takes over.

Commands (:mod:`openmotionlabel.core.commands`) are the only intended way to change a state;
they go through :meth:`LabelingState._split` / :meth:`LabelingState._unsplit` and direct
column writes, all recorded so they can be undone.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from openmotionlabel.core.tracklets import UNLABELED, Tracklet, TrackletTable, build_tracklets
from openmotionlabel.filters import FilterRecipe, apply_recipe
from openmotionlabel.io.c3d_io import ChannelKind, Event, Trial
from openmotionlabel.io.processing_params import anthropometrics, processing_parameters

__all__ = ["FILL_CODES", "FillSlice", "FillTrack", "LabelRegistry", "LabelingState"]

FILL_CODES: tuple[str, ...] = (
    "",
    "spline",
    "woltring",
    "pattern",
    "rigid",
    "regression",
    "kalman",
    "pca",
    "other",
)
"""Fill methods by the code a :class:`FillTrack` stores: 0 where not filled, then the methods of
:mod:`openmotionlabel.gapfill`, pyCGM2's Kalman and PCA fills, and ``other`` for fills made
elsewhere."""


@dataclass(frozen=True, eq=False)
class FillSlice:
    """Fill data of one label over consecutive frames."""

    xyz: NDArray[np.float32]
    """(n, 3) positions, NaN where the frame is not filled."""
    method: NDArray[np.int8]
    """(n,) index into :data:`FILL_CODES` (0 where not filled)."""
    error: NDArray[np.float32]
    """(n,) expected error of the fill (mm), NaN when unknown."""

    @classmethod
    def empty(cls, n: int) -> FillSlice:
        return cls(
            np.full((n, 3), np.nan, dtype=np.float32),
            np.zeros(n, dtype=np.int8),
            np.full(n, np.nan, dtype=np.float32),
        )

    def copy(self) -> FillSlice:
        return FillSlice(self.xyz.copy(), self.method.copy(), self.error.copy())

    def same(self, other: FillSlice) -> bool:
        return (
            np.array_equal(self.xyz, other.xyz, equal_nan=True)
            and np.array_equal(self.method, other.method)
            and np.array_equal(self.error, other.error, equal_nan=True)
        )


class FillTrack:
    """The fills of one label over the whole trial."""

    def __init__(self, n_frames: int) -> None:
        self.data = FillSlice.empty(n_frames)

    @property
    def filled(self) -> NDArray[np.bool_]:
        return self.data.method > 0

    def get(self, f0: int, f1: int) -> FillSlice:
        d = self.data
        return FillSlice(d.xyz[f0:f1].copy(), d.method[f0:f1].copy(), d.error[f0:f1].copy())

    def put(self, f0: int, values: FillSlice) -> None:
        f1 = f0 + len(values.method)
        self.data.xyz[f0:f1] = values.xyz
        self.data.method[f0:f1] = values.method
        self.data.error[f0:f1] = values.error


class LabelRegistry:
    """Ordered, unique label names; a label's id is its position."""

    def __init__(self, names: Iterable[str] = ()) -> None:
        self._names: list[str] = []
        self._index: dict[str, int] = {}
        for name in names:
            self.add(name)

    @staticmethod
    def validate(name: str) -> str:
        name = name.strip()
        if not name or name.startswith("*"):
            raise ValueError(f"{name!r} is not a valid label")
        return name

    def add(self, name: str) -> int:
        name = self.validate(name)
        if name in self._index:
            raise ValueError(f"label {name!r} already exists")
        self._index[name] = len(self._names)
        self._names.append(name)
        return self._index[name]

    def pop(self) -> str:
        """Remove the most recently added label (used to undo :meth:`add`)."""
        name = self._names.pop()
        del self._index[name]
        return name

    def rename(self, label_id: int, new: str) -> None:
        new = self.validate(new)
        if new in self._index and self._index[new] != label_id:
            raise ValueError(f"label {new!r} already exists")
        old = self._names[label_id]
        del self._index[old]
        self._names[label_id] = new
        self._index[new] = label_id

    def id(self, name: str) -> int:
        try:
            return self._index[name]
        except KeyError:
            raise KeyError(f"unknown label {name!r}") from None

    def get(self, name: str) -> int | None:
        return self._index.get(name)

    def name(self, label_id: int) -> str:
        return self._names[label_id]

    @property
    def names(self) -> list[str]:
        return list(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def __iter__(self) -> Iterator[str]:
        return iter(list(self._names))

    def __contains__(self, name: object) -> bool:
        return name in self._index


class LabelingState:
    """Everything that changes while one trial is labeled.

    Labeling channels are the trial's marker and unlabeled channels (model outputs are not
    labeled; they pass through to the export). A *channel* below is an index into
    ``self.channels``, which maps it to the trial's own channel index.
    """

    def __init__(
        self,
        trial: Trial,
        channels: NDArray[np.intp],
        table: TrackletTable,
        tk_of: NDArray[np.int32],
        labels: LabelRegistry,
    ) -> None:
        self.trial = trial
        self.channels = channels
        self.points: NDArray[np.float32] = trial.points[:, channels]
        self.table = table
        self.tk_of = tk_of
        self.labels = labels
        self.version = 0
        """Incremented by :class:`~openmotionlabel.core.history.History` on every change."""
        self.fills: dict[int, FillTrack] = {}
        """Gap fills by label id (only labels with fills)."""
        self.fill_version = 0
        """Incremented whenever a fill changes."""
        self.recipe = FilterRecipe()
        """How the labeled markers are filtered when the trial is saved."""
        self.subject: dict[str, float] = anthropometrics(processing_parameters(trial))
        """The subject's measurements (canonical names, mm and kg), from the C3D's PROCESSING
        group until they are edited."""
        self.events: list[Event] = list(trial.events)
        """The trial's events (foot strikes, foot offs, others): as in the file until they are
        edited, then by time."""

    @classmethod
    def from_trial(
        cls,
        trial: Trial,
        label_names: Sequence[str] | None = None,
        *,
        keep_file_labels: bool = True,
    ) -> LabelingState:
        """Build the state for ``trial``.

        ``label_names`` (usually a marker set's markers) fixes the label order. Labels found in
        the file are kept on their tracklets unless ``keep_file_labels`` is False; labels the
        file uses but ``label_names`` lacks are appended.
        """
        channels = trial.channels_of(ChannelKind.MARKER, ChannelKind.UNLABELED)
        registry = LabelRegistry(label_names or ())
        channel_labels: list[int] = []
        for c in channels.tolist():
            if keep_file_labels and trial.kinds[c] == ChannelKind.MARKER:
                name = trial.labels[c]
                label_id = registry.get(name)
                channel_labels.append(registry.add(name) if label_id is None else label_id)
            else:
                channel_labels.append(UNLABELED)
        table, tk_of = build_tracklets(trial.valid[:, channels], channel_labels)
        return cls(trial, channels, table, tk_of, registry)

    # ----------------------------------------------------------------- queries

    @property
    def n_frames(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.points.shape[1])

    def tracklet(self, k: int) -> Tracklet:
        return self.table[k]

    def tracklet_at(self, channel: int, frame: int) -> int:
        """Id of the tracklet holding the sample, or -1 if the sample is missing."""
        if not (0 <= frame < self.n_frames and 0 <= channel < self.n_channels):
            return -1
        return int(self.tk_of[frame, channel])

    def tracklets_with_label(self, label_id: int) -> NDArray[np.intp]:
        """Ids of live (not deleted) tracklets with this label, by start frame."""
        t = self.table
        ids = np.flatnonzero((t.label == label_id) & ~t.deleted)
        return ids[np.argsort(t.f0[ids], kind="stable")]

    def conflicts(self, label_id: int, f0: int, f1: int, exclude: int | None = None) -> list[int]:
        """Live tracklets with ``label_id`` that overlap frames ``[f0, f1)``."""
        t = self.table
        ids = self.tracklets_with_label(label_id)
        hits = ids[(t.f0[ids] < f1) & (t.f1[ids] > f0)]
        return [int(k) for k in hits if k != exclude]

    def trajectory(self, label_id: int) -> NDArray[np.float32]:
        """(F, 3) positions of a label, NaN where it has no sample."""
        return self._compose(self.tracklets_with_label(label_id))[0]

    def label_matrix(self) -> NDArray[np.int16]:
        """(F, C) label id of each sample: -1 where missing, unlabeled or deleted."""
        t = self.table
        out = np.full(self.tk_of.shape, UNLABELED, dtype=np.int16)
        present = self.tk_of >= 0
        ids = self.tk_of[present]
        labels = t.label[ids].copy()
        labels[t.deleted[ids]] = UNLABELED
        out[present] = labels
        return out

    def label_present(self) -> NDArray[np.bool_]:
        """(F, L) whether each label has a sample (fills not counted)."""
        out = np.zeros((self.n_frames, len(self.labels)), dtype=bool)
        matrix = self.label_matrix()
        frames, channels = np.nonzero(matrix >= 0)
        out[frames, matrix[frames, channels]] = True
        return out

    def positions(self, *, fills: bool = True) -> NDArray[np.float32]:
        """(F, L, 3) position of every label: its sample, else its fill (with ``fills``); NaN
        where it has neither."""
        out = np.full((self.n_frames, len(self.labels), 3), np.nan, dtype=np.float32)
        matrix = self.label_matrix()
        frames, channels = np.nonzero(matrix >= 0)
        out[frames, matrix[frames, channels]] = self.points[frames, channels]
        if fills:
            for label_id, track in self.fills.items():
                if label_id < out.shape[1]:
                    use = track.filled & np.isnan(out[:, label_id, 0])
                    out[use, label_id] = track.data.xyz[use]
        return out

    def fill_track(self, label_id: int) -> FillTrack | None:
        return self.fills.get(label_id)

    def filled_samples(self) -> int:
        """Frames, over all labels, where a fill stands in for a missing sample."""
        present = self.label_present()
        return sum(
            int((track.filled & ~present[:, label_id]).sum())
            for label_id, track in self.fills.items()
            if label_id < present.shape[1]
        )

    def check_invariants(self) -> list[str]:
        """Violated invariants, as messages (empty when the state is consistent)."""
        t = self.table
        problems: list[str] = []
        if (t.f1 <= t.f0).any():
            problems.append("a tracklet is empty")
        if len(t) and (t.label >= len(self.labels)).any():
            problems.append("a tracklet uses an unknown label id")
        valid = ~np.isnan(self.points[..., 0])
        if not np.array_equal(valid, self.tk_of >= 0):
            problems.append("tracklets do not cover exactly the present samples")
        for k in range(len(t)):
            if not (self.tk_of[t.f0[k] : t.f1[k], t.channel[k]] == k).all():
                problems.append(f"tk_of does not point back to tracklet {k}")
                break
        if int(t.length.sum()) != int((self.tk_of >= 0).sum()):
            problems.append("tracklets overlap within a channel")
        for label_id, track in self.fills.items():
            if not 0 <= label_id < len(self.labels):
                problems.append(f"fills for an unknown label id {label_id}")
            elif len(track.data.method) != self.n_frames:
                problems.append(
                    f"the fills of {self.labels.name(label_id)!r} have the wrong length"
                )
            elif not np.array_equal(track.filled, ~np.isnan(track.data.xyz[:, 0])):
                problems.append(f"the fills of {self.labels.name(label_id)!r} are inconsistent")
        live = ~t.deleted & (t.label != UNLABELED)
        for label_id in np.unique(t.label[live]).tolist():
            ids = np.flatnonzero(live & (t.label == label_id))
            order = ids[np.argsort(t.f0[ids])]
            if (t.f0[order[1:]] < t.f1[order[:-1]]).any():
                problems.append(f"label {self.labels.name(label_id)!r} appears twice in one frame")
        return problems

    # ----------------------------------------------------------------- mutations (commands only)

    def _split(self, k: int, at: int) -> int:
        """Split tracklet ``k`` at frame ``at``; the new tracklet holds ``[at, f1)``."""
        row = self.table[k]
        if not row.f0 < at < row.f1:
            raise ValueError(f"cannot split tracklet {k} [{row.f0}, {row.f1}) at {at}")
        new = self.table.append(
            row.channel, at, row.f1, row.label, row.source, row.deleted, row.conf, row.ghost
        )
        self.table.f1[k] = at
        self.tk_of[at : row.f1, row.channel] = new
        return new

    def _set_fill(self, label_id: int, f0: int, values: FillSlice) -> None:
        """Write fill data of a label from frame ``f0`` on (forgetting a label's track once it
        holds no fill)."""
        track = self.fills.get(label_id)
        if track is None:
            track = self.fills[label_id] = FillTrack(self.n_frames)
        track.put(f0, values)
        if not track.filled.any():
            del self.fills[label_id]
        self.fill_version += 1

    def _set_subject(self, values: dict[str, float]) -> None:
        self.subject = dict(values)

    def _set_events(self, events: Sequence[Event]) -> None:
        self.events = sorted(events, key=lambda e: e.time)

    def _unsplit(self, k: int, new_id: int) -> None:
        """Undo the split that created ``new_id`` (it must be the last tracklet)."""
        if new_id != len(self.table) - 1:
            raise RuntimeError("only the most recent split can be undone")
        row = self.table[new_id]
        if int(self.table.f1[k]) != row.f0 or int(self.table.channel[k]) != row.channel:
            raise RuntimeError(f"tracklet {new_id} was not split from tracklet {k}")
        self.table.f1[k] = row.f1
        self.tk_of[row.f0 : row.f1, row.channel] = k
        self.table.pop()

    # ----------------------------------------------------------------- export

    def _compose(
        self, ids: Sequence[int] | NDArray[np.intp]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
        n = self.n_frames
        points = np.full((n, 3), np.nan, dtype=np.float32)
        residuals = np.full(n, -1.0, dtype=np.float32)
        masks = np.zeros(n, dtype=np.uint8)
        t = self.table
        for k in np.asarray(ids, dtype=np.intp).tolist():
            ch, f0, f1 = int(t.channel[k]), int(t.f0[k]), int(t.f1[k])
            source_channel = int(self.channels[ch])
            points[f0:f1] = self.points[f0:f1, ch]
            residuals[f0:f1] = self.trial.residuals[f0:f1, source_channel]
            masks[f0:f1] = self.trial.camera_masks[f0:f1, source_channel]
        return points, residuals, masks

    def to_trial(
        self,
        *,
        unlabeled: Literal["keep", "drop"] = "keep",
        model_outputs: Literal["keep", "drop"] = "keep",
        empty_labels: Literal["drop", "keep"] = "drop",
        fills: bool = True,
        filtered: bool = True,
    ) -> Trial:
        """The labeled trial, ready for :func:`~openmotionlabel.io.write_c3d`.

        Channels: one per label (in label order), then one ``*N`` channel per original
        channel that still has unlabeled samples, then the original model outputs. Deleted
        tracklets are left out. With ``fills``, a label's fills stand in for its missing
        samples (residual 0, seen by no camera); with ``filtered``, labels are filtered as the
        recipe says.
        """
        trial = self.trial
        file_descriptions = {
            trial.labels[c]: trial.descriptions[c] for c in trial.channels_of(ChannelKind.MARKER)
        }
        columns: list[tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]] = []
        names: list[str] = []
        descriptions: list[str] = []
        kinds: list[int] = []
        for label_id, name in enumerate(self.labels):
            ids = self.tracklets_with_label(label_id)
            track = self.fills.get(label_id) if fills else None
            if not len(ids) and track is None and empty_labels == "drop":
                continue
            points, residuals, masks = self._compose(ids)
            if track is not None:
                use = track.filled & np.isnan(points[:, 0])
                points[use] = track.data.xyz[use]
                residuals[use] = 0.0
                masks[use] = 0
            if filtered and self.recipe.method != "none":
                points = apply_recipe(points, trial.point_rate, self.recipe).astype(np.float32)
            columns.append((points, residuals, masks))
            names.append(name)
            descriptions.append(file_descriptions.get(name, ""))
            kinds.append(ChannelKind.MARKER)
        if unlabeled == "keep":
            t = self.table
            loose = np.flatnonzero((t.label == UNLABELED) & ~t.deleted)
            for number, ch in enumerate(np.unique(t.channel[loose]).tolist()):
                columns.append(self._compose(loose[t.channel[loose] == ch]))
                names.append(f"*{number}")
                descriptions.append("")
                kinds.append(ChannelKind.UNLABELED)
        if model_outputs == "keep":
            for c in trial.channels_of(ChannelKind.MODEL_OUTPUT).tolist():
                columns.append(
                    (trial.points[:, c], trial.residuals[:, c], trial.camera_masks[:, c])
                )
                names.append(trial.labels[c])
                descriptions.append(trial.descriptions[c])
                kinds.append(ChannelKind.MODEL_OUTPUT)

        n = self.n_frames
        if columns:
            points = np.stack([col[0] for col in columns], axis=1)
            residuals = np.stack([col[1] for col in columns], axis=1)
            masks = np.stack([col[2] for col in columns], axis=1)
        else:
            points = np.zeros((n, 0, 3), dtype=np.float32)
            residuals = np.zeros((n, 0), dtype=np.float32)
            masks = np.zeros((n, 0), dtype=np.uint8)
        return trial.replace_points(
            points,
            names,
            residuals=residuals,
            camera_masks=masks,
            descriptions=descriptions,
            kinds=np.asarray(kinds, dtype=np.int8),
            events=self.events,
        )
