"""Edit commands, shared by the browser UI, the CLI and the auto-labeler.

A command does not change the state directly: it runs against an :class:`Editor`, which
applies small primitive operations (split a tracklet, set a label, ...) and records them.
The recorded operations form a *patch*; inverting the patch undoes the command exactly, and
re-applying it redoes it without re-running any algorithm. If a command fails half-way, the
editor rolls back what it already applied, so a state is never left half-edited.

Commands are plain frozen dataclasses and serialise to JSON-friendly dicts
(:meth:`Command.to_dict` / :func:`command_from_dict`), which is what the project log stores.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol

import numpy as np

from openmotionlabel.core.state import FILL_CODES, FillSlice, LabelingState
from openmotionlabel.core.tracklets import UNLABELED, Ghost, Source
from openmotionlabel.filters import FILTER_METHODS, FilterRecipe
from openmotionlabel.io.c3d_io import Event
from openmotionlabel.io.processing_params import ANTHROPOMETRIC_ALIASES

__all__ = [
    "COMMANDS",
    "AddLabel",
    "Assign",
    "Command",
    "CommandRejected",
    "Delete",
    "DeleteUnlabeled",
    "Editor",
    "FillGaps",
    "Macro",
    "Op",
    "Patch",
    "RemoveFills",
    "RenameLabel",
    "SetEvents",
    "SetFilter",
    "SetLocked",
    "SetSubject",
    "Split",
    "SwapLabels",
    "Target",
    "Unassign",
    "apply_patch",
    "command_from_dict",
    "invert_patch",
]


class CommandRejected(Exception):
    """The command does not fit the current labels; nothing was changed."""


# =========================================================================== primitive operations


class Op(Protocol):
    def apply(self, state: LabelingState) -> None: ...

    def invert(self) -> Op: ...


@dataclass(frozen=True)
class SplitOp:
    k: int
    at: int
    new_id: int

    def apply(self, state: LabelingState) -> None:
        if state._split(self.k, self.at) != self.new_id:
            raise RuntimeError("split produced an unexpected tracklet id")

    def invert(self) -> Op:
        return UnsplitOp(self.k, self.at, self.new_id)


@dataclass(frozen=True)
class UnsplitOp:
    k: int
    at: int
    new_id: int

    def apply(self, state: LabelingState) -> None:
        state._unsplit(self.k, self.new_id)

    def invert(self) -> Op:
        return SplitOp(self.k, self.at, self.new_id)


@dataclass(frozen=True)
class SetLabelOp:
    k: int
    old: int
    new: int
    old_source: int
    new_source: int

    def apply(self, state: LabelingState) -> None:
        state.table.label[self.k] = self.new
        state.table.source[self.k] = self.new_source

    def invert(self) -> Op:
        return SetLabelOp(self.k, self.new, self.old, self.new_source, self.old_source)


@dataclass(frozen=True)
class SetDeletedOp:
    k: int
    old: bool
    new: bool

    def apply(self, state: LabelingState) -> None:
        state.table.deleted[self.k] = self.new

    def invert(self) -> Op:
        return SetDeletedOp(self.k, self.new, self.old)


@dataclass(frozen=True)
class SetGhostOp:
    k: int
    old: int
    new: int

    def apply(self, state: LabelingState) -> None:
        state.table.ghost[self.k] = self.new

    def invert(self) -> Op:
        return SetGhostOp(self.k, self.new, self.old)


@dataclass(frozen=True)
class SetConfOp:
    k: int
    old: float
    new: float

    def apply(self, state: LabelingState) -> None:
        state.table.conf[self.k] = self.new

    def invert(self) -> Op:
        return SetConfOp(self.k, self.new, self.old)


@dataclass(frozen=True)
class AddLabelOp:
    name: str
    label_id: int

    def apply(self, state: LabelingState) -> None:
        if state.labels.add(self.name) != self.label_id:
            raise RuntimeError("label added with an unexpected id")

    def invert(self) -> Op:
        return RemoveLabelOp(self.name, self.label_id)


@dataclass(frozen=True)
class RemoveLabelOp:
    name: str
    label_id: int

    def apply(self, state: LabelingState) -> None:
        if len(state.labels) - 1 != self.label_id or state.labels.name(self.label_id) != self.name:
            raise RuntimeError("only the most recently added label can be removed")
        state.labels.pop()

    def invert(self) -> Op:
        return AddLabelOp(self.name, self.label_id)


@dataclass(frozen=True)
class RenameLabelOp:
    label_id: int
    old: str
    new: str

    def apply(self, state: LabelingState) -> None:
        state.labels.rename(self.label_id, self.new)

    def invert(self) -> Op:
        return RenameLabelOp(self.label_id, self.new, self.old)


@dataclass(frozen=True, eq=False)
class SetFillOp:
    label: int
    f0: int
    old: FillSlice
    new: FillSlice

    def apply(self, state: LabelingState) -> None:
        state._set_fill(self.label, self.f0, self.new)

    def invert(self) -> Op:
        return SetFillOp(self.label, self.f0, self.new, self.old)


@dataclass(frozen=True)
class SetRecipeOp:
    old: FilterRecipe
    new: FilterRecipe

    def apply(self, state: LabelingState) -> None:
        state.recipe = self.new

    def invert(self) -> Op:
        return SetRecipeOp(self.new, self.old)


@dataclass(frozen=True)
class SetEventsOp:
    old: tuple[Event, ...]
    new: tuple[Event, ...]

    def apply(self, state: LabelingState) -> None:
        state._set_events(self.new)

    def invert(self) -> Op:
        return SetEventsOp(self.new, self.old)


@dataclass(frozen=True, eq=False)
class SetSubjectOp:
    old: dict[str, float]
    new: dict[str, float]

    def apply(self, state: LabelingState) -> None:
        state._set_subject(self.new)

    def invert(self) -> Op:
        return SetSubjectOp(self.new, self.old)


Patch = tuple[Op, ...]


def apply_patch(state: LabelingState, patch: Patch) -> None:
    for op in patch:
        op.apply(state)


def invert_patch(patch: Patch) -> Patch:
    return tuple(op.invert() for op in reversed(patch))


# =========================================================================== editor


class Editor:
    """Applies operations to a state while a command runs, and records them."""

    def __init__(self, state: LabelingState) -> None:
        self.state = state
        self.ops: list[Op] = []

    def apply(self, op: Op) -> None:
        op.apply(self.state)
        self.ops.append(op)

    def rollback(self) -> None:
        for op in reversed(self.ops):
            op.invert().apply(self.state)
        self.ops.clear()

    # -- tracklet geometry

    def split(self, k: int, at: int) -> int:
        """Split tracklet ``k`` at frame ``at``; return the id of the part that starts at ``at``."""
        t = self.state.table
        if not int(t.f0[k]) < at < int(t.f1[k]):
            raise ValueError(f"frame {at} is not inside tracklet {k}")
        new_id = len(t)
        self.apply(SplitOp(k, at, new_id))
        return new_id

    def isolate(self, k: int, f0: int, f1: int) -> int | None:
        """Split ``k`` so that its frames inside ``[f0, f1)`` form one tracklet; return its id."""
        t = self.state.table
        start, stop = int(t.f0[k]), int(t.f1[k])
        lo, hi = max(start, f0), min(stop, f1)
        if lo >= hi:
            return None
        if lo > start:
            k = self.split(k, lo)
        if hi < stop:
            self.split(k, hi)
        return k

    def isolate_channel(self, channel: int, f0: int, f1: int) -> list[int]:
        """Isolate every tracklet of ``channel`` overlapping ``[f0, f1)``; ids by start frame."""
        f0, f1 = max(0, f0), min(self.state.n_frames, f1)
        column = self.state.tk_of[f0:f1, channel]
        ids = list(dict.fromkeys(column[column >= 0].tolist()))
        pieces = [self.isolate(k, f0, f1) for k in ids]
        return [p for p in pieces if p is not None]

    # -- tracklet attributes

    def set_label(self, k: int, label: int, source: int) -> None:
        t = self.state.table
        old, old_source = int(t.label[k]), int(t.source[k])
        if (old, old_source) != (label, int(source)):
            self.apply(SetLabelOp(k, old, label, old_source, int(source)))

    def set_deleted(self, k: int, deleted: bool) -> None:
        old = bool(self.state.table.deleted[k])
        if old != deleted:
            self.apply(SetDeletedOp(k, old, deleted))

    def set_ghost(self, k: int, ghost: int) -> None:
        old = int(self.state.table.ghost[k])
        if old != ghost:
            self.apply(SetGhostOp(k, old, int(ghost)))

    def set_conf(self, k: int, conf: float) -> None:
        old = float(self.state.table.conf[k])
        if not (old == conf or (math.isnan(old) and math.isnan(conf))):
            self.apply(SetConfOp(k, old, float(conf)))

    # -- labels

    def add_label(self, name: str) -> int:
        """Id of ``name``, adding the label first if needed."""
        name = self.state.labels.validate(name)
        existing = self.state.labels.get(name)
        if existing is not None:
            return existing
        label_id = len(self.state.labels)
        self.apply(AddLabelOp(name, label_id))
        return label_id

    def rename_label(self, label_id: int, new: str) -> None:
        old = self.state.labels.name(label_id)
        if old != new:
            self.apply(RenameLabelOp(label_id, old, self.state.labels.validate(new)))

    # -- fills and filtering

    def fill_slice(self, label_id: int, f0: int, f1: int) -> FillSlice:
        track = self.state.fill_track(label_id)
        return track.get(f0, f1) if track is not None else FillSlice.empty(f1 - f0)

    def set_fill(self, label_id: int, f0: int, values: FillSlice) -> None:
        old = self.fill_slice(label_id, f0, f0 + len(values.method))
        if not old.same(values):
            self.apply(SetFillOp(label_id, f0, old, values))

    def clear_fills(self, label_id: int, f0: int = 0, f1: int | None = None) -> bool:
        """Remove a label's fills in ``[f0, f1)``; whether there were any."""
        track = self.state.fill_track(label_id)
        stop = self.state.n_frames if f1 is None else min(f1, self.state.n_frames)
        start = max(0, f0)
        if track is None or start >= stop or not track.filled[start:stop].any():
            return False
        self.set_fill(label_id, start, FillSlice.empty(stop - start))
        return True

    def set_events(self, events: tuple[Event, ...]) -> None:
        old = tuple(self.state.events)
        if sorted(events, key=lambda e: e.time) != list(old):
            self.apply(SetEventsOp(old, events))

    def set_recipe(self, recipe: FilterRecipe) -> None:
        if recipe != self.state.recipe:
            self.apply(SetRecipeOp(self.state.recipe, recipe))


# =========================================================================== targets


Extent = Literal["whole", "forward", "backward", "range"]


@dataclass(frozen=True)
class Target:
    """The samples a command applies to.

    * ``tracklet`` - a whole tracklet; or ``channel`` + ``frame`` - the tracklet through that
      sample. With ``extent="forward"`` only the part from ``frame`` on is used, with
      ``"backward"`` only the part up to and including ``frame``.
    * ``channel`` + ``f0`` + ``f1`` with ``extent="range"`` - every sample of the channel in
      frames ``[f0, f1)``.
    """

    tracklet: int | None = None
    channel: int | None = None
    frame: int | None = None
    f0: int | None = None
    f1: int | None = None
    extent: Extent = "whole"

    def resolve(self, editor: Editor) -> list[int]:
        """Split as needed and return the ids of the tracklets the target covers."""
        state = editor.state
        if self.extent == "range":
            if self.channel is None or self.f0 is None or self.f1 is None:
                raise ValueError("a range target needs channel, f0 and f1")
            return editor.isolate_channel(self.channel, self.f0, self.f1)
        if self.tracklet is not None:
            k = self.tracklet
            if not 0 <= k < len(state.table):
                raise CommandRejected(f"tracklet {k} does not exist")
        elif self.channel is not None and self.frame is not None:
            k = state.tracklet_at(self.channel, self.frame)
            if k < 0:
                raise CommandRejected(f"channel {self.channel} has no sample at frame {self.frame}")
        else:
            raise ValueError("a target needs a tracklet, or a channel and a frame")
        if self.extent == "whole":
            return [k]
        if self.frame is None:
            raise ValueError(f"extent {self.extent!r} needs a frame")
        start, stop = int(state.table.f0[k]), int(state.table.f1[k])
        piece = (
            editor.isolate(k, self.frame, stop)
            if self.extent == "forward"
            else editor.isolate(k, start, self.frame + 1)
        )
        if piece is None:
            raise CommandRejected(f"frame {self.frame} is outside tracklet {k}")
        return [piece]


# =========================================================================== commands

COMMANDS: dict[str, type[Command]] = {}


class Command:
    """Base class of all commands."""

    kind: ClassVar[str] = "Command"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls.kind = cls.__name__
        COMMANDS[cls.__name__] = cls

    def run(self, editor: Editor) -> None:
        raise NotImplementedError

    def describe(self, first_frame: int = 0) -> str:
        """What the command does, for undo/redo menus (frames numbered from ``first_frame``)."""
        return type(self).__name__

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)  # type: ignore[call-overload]
        return {"type": type(self).__name__, **_jsonable(data)}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    return value


@dataclass(frozen=True)
class Assign(Command):
    """Give ``label`` to the target's samples.

    If the label is already used in some of those frames: ``"steal"`` unlabels the other
    samples, ``"swap"`` gives them the target's previous label, ``"reject"`` refuses.
    Commands from the auto-labeler (``source=AUTO``) never override a label set by a person or
    read from the file.
    """

    label: str
    target: Target
    on_conflict: Literal["steal", "swap", "reject"] = "steal"
    source: int = Source.MANUAL

    def run(self, editor: Editor) -> None:
        state = editor.state
        # Deleted samples are not labeled: their old label no longer counts, so handing it
        # over in a swap could put a label twice in one frame.
        pieces = [k for k in self.target.resolve(editor) if not state.table.deleted[k]]
        if not pieces:
            raise CommandRejected("the target has no samples that are not deleted")
        label_id = editor.add_label(self.label)
        for k in pieces:
            t = state.table
            start, stop, previous = int(t.f0[k]), int(t.f1[k]), int(t.label[k])
            if (
                self.source == Source.AUTO
                and int(t.source[k]) != Source.AUTO
                and previous != UNLABELED
            ):
                raise CommandRejected(f"tracklet {k} was labeled by hand or by the file")
            for other in state.conflicts(label_id, start, stop, exclude=k):
                protected = int(state.table.source[other]) != Source.AUTO
                if self.on_conflict == "reject" or (self.source == Source.AUTO and protected):
                    raise CommandRejected(
                        f"{self.label} is already used in frames {start}-{stop - 1}"
                    )
                piece = editor.isolate(other, start, stop)
                assert piece is not None
                replacement = previous if self.on_conflict == "swap" else UNLABELED
                editor.set_label(piece, replacement, self.source)
            editor.set_label(k, label_id, self.source)

    def describe(self, first_frame: int = 0) -> str:
        return f"Label {self.label}"


@dataclass(frozen=True)
class Unassign(Command):
    """Remove the label from the target's samples."""

    target: Target

    def run(self, editor: Editor) -> None:
        for k in self.target.resolve(editor):
            editor.set_label(k, UNLABELED, Source.MANUAL)

    def describe(self, first_frame: int = 0) -> str:
        return "Unlabel"


@dataclass(frozen=True)
class ClearLabel(Command):
    """Remove ``label`` from every sample in the trial; the samples stay, unlabeled. The
    label's gap fills go too."""

    label: str

    def run(self, editor: Editor) -> None:
        label_id = editor.state.labels.id(self.label)
        pieces = editor.state.tracklets_with_label(label_id).tolist()
        filled = editor.clear_fills(label_id)
        if not pieces and not filled:
            raise CommandRejected(f"{self.label} has no samples")
        for k in pieces:
            editor.set_label(k, UNLABELED, Source.MANUAL)

    def describe(self, first_frame: int = 0) -> str:
        return f"Unlabel {self.label} everywhere"


@dataclass(frozen=True)
class SwapLabels(Command):
    """Exchange two labels in frames ``[f0, f1)`` (to the end when ``f1`` is None), with their
    gap fills."""

    a: str
    b: str
    f0: int = 0
    f1: int | None = None

    def run(self, editor: Editor) -> None:
        state = editor.state
        ia, ib = state.labels.id(self.a), state.labels.id(self.b)
        stop = state.n_frames if self.f1 is None else self.f1
        before_a = state.tracklets_with_label(ia).tolist()
        before_b = state.tracklets_with_label(ib).tolist()
        pieces_a = [p for k in before_a if (p := editor.isolate(k, self.f0, stop)) is not None]
        pieces_b = [p for k in before_b if (p := editor.isolate(k, self.f0, stop)) is not None]
        start = max(0, self.f0)
        fills_a = editor.fill_slice(ia, start, stop)
        fills_b = editor.fill_slice(ib, start, stop)
        has_fills = bool((fills_a.method > 0).any() or (fills_b.method > 0).any())
        if not pieces_a and not pieces_b and not has_fills:
            raise CommandRejected(f"neither {self.a} nor {self.b} has samples in those frames")
        for k in pieces_a:
            editor.set_label(k, ib, Source.MANUAL)
        for k in pieces_b:
            editor.set_label(k, ia, Source.MANUAL)
        if has_fills:  # the fills follow the samples they were made from
            editor.set_fill(ia, start, fills_b)
            editor.set_fill(ib, start, fills_a)

    def describe(self, first_frame: int = 0) -> str:
        return f"Swap {self.a} and {self.b} from frame {self.f0 + first_frame}"


@dataclass(frozen=True)
class Split(Command):
    """Split the tracklet through ``(channel, frame)`` so that a new tracklet starts at ``frame``."""

    channel: int
    frame: int

    def run(self, editor: Editor) -> None:
        k = editor.state.tracklet_at(self.channel, self.frame)
        if k < 0:
            raise CommandRejected(f"channel {self.channel} has no sample at frame {self.frame}")
        if int(editor.state.table.f0[k]) == self.frame:
            raise CommandRejected("a tracklet already starts at this frame")
        editor.split(k, self.frame)

    def describe(self, first_frame: int = 0) -> str:
        return f"Split at frame {self.frame + first_frame}"


@dataclass(frozen=True)
class Delete(Command):
    """Delete the target's samples (they are left out of the export)."""

    target: Target

    def run(self, editor: Editor) -> None:
        for k in self.target.resolve(editor):
            editor.set_deleted(k, True)

    def describe(self, first_frame: int = 0) -> str:
        return "Delete"


@dataclass(frozen=True)
class DeleteUnlabeled(Command):
    """Delete unlabeled tracklets: all of them, or those of at most ``max_length`` frames."""

    max_length: int | None = None

    def run(self, editor: Editor) -> None:
        t = editor.state.table
        mask = (t.label == UNLABELED) & ~t.deleted
        if self.max_length is not None:
            mask &= t.length <= self.max_length
        for k in np.flatnonzero(mask).tolist():
            editor.set_deleted(k, True)

    def describe(self, first_frame: int = 0) -> str:
        return "Delete unlabeled"


@dataclass(frozen=True)
class SetLocked(Command):
    """Lock (or unlock) every sample of a label against the auto-labeler."""

    label: str
    locked: bool = True

    def run(self, editor: Editor) -> None:
        label_id = editor.state.labels.id(self.label)
        source = Source.LOCKED if self.locked else Source.MANUAL
        for k in editor.state.tracklets_with_label(label_id).tolist():
            editor.set_label(k, label_id, source)

    def describe(self, first_frame: int = 0) -> str:
        return f"{'Lock' if self.locked else 'Unlock'} {self.label}"


@dataclass(frozen=True)
class AddLabel(Command):
    name: str

    def run(self, editor: Editor) -> None:
        if self.name.strip() in editor.state.labels:
            raise CommandRejected(f"label {self.name!r} already exists")
        editor.add_label(self.name)

    def describe(self, first_frame: int = 0) -> str:
        return f"Add label {self.name}"


@dataclass(frozen=True)
class RenameLabel(Command):
    old: str
    new: str

    def run(self, editor: Editor) -> None:
        if self.new.strip() in editor.state.labels:
            raise CommandRejected(f"label {self.new!r} already exists")
        editor.rename_label(editor.state.labels.id(self.old), self.new)

    def describe(self, first_frame: int = 0) -> str:
        return f"Rename {self.old} to {self.new}"


@dataclass(frozen=True)
class ApplyLabels(Command):
    """Labels computed by the auto-labeler, applied as one step.

    Run ``i`` gives the samples ``[f0[i], f1[i])`` of ``channel[i]`` the label ``label[i]``
    (``""`` for none, then ``ghost[i]`` says why), with confidence ``conf[i]``. The runs are
    stored rather than recomputed, so replaying a log gives the same labels whatever the
    auto-labeler's version.

    Earlier automatic labels are cleared first. Labels set by a person (MANUAL, LOCKED) are never
    changed; labels read from the file (IMPORTED) only with ``replace``.
    """

    channel: tuple[int, ...]
    f0: tuple[int, ...]
    f1: tuple[int, ...]
    label: tuple[str, ...]
    conf: tuple[float, ...] = ()
    ghost: tuple[int, ...] = ()
    replace: bool = False
    description: str = "Auto-label"
    engine: str = ""

    def __post_init__(self) -> None:
        for name in ("channel", "f0", "f1", "label", "conf", "ghost"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        n = len(self.channel)
        if not len(self.f0) == len(self.f1) == len(self.label) == n:
            raise ValueError("channel, f0, f1 and label must have the same length")
        if (self.conf and len(self.conf) != n) or (self.ghost and len(self.ghost) != n):
            raise ValueError("conf and ghost must be empty or match the runs")

    def run(self, editor: Editor) -> None:
        state = editor.state
        protected = {int(Source.MANUAL), int(Source.LOCKED)}
        if not self.replace:
            protected.add(int(Source.IMPORTED))

        def is_protected(k: int) -> bool:
            table = state.table
            return int(table.source[k]) in protected and int(table.label[k]) != UNLABELED

        table = state.table
        for k in np.flatnonzero((table.label != UNLABELED) & ~table.deleted).tolist():
            if not is_protected(k):
                editor.set_label(k, UNLABELED, Source.AUTO)
        for i, channel in enumerate(self.channel):
            start, stop = self.f0[i], self.f1[i]
            name = self.label[i]
            label_id = editor.add_label(name) if name else UNLABELED
            column = state.tk_of[max(0, start) : min(state.n_frames, stop), channel]
            for k in dict.fromkeys(column[column >= 0].tolist()):
                if state.table.deleted[k] or is_protected(k):
                    continue
                piece = editor.isolate(k, start, stop)
                if piece is None:
                    continue
                if label_id != UNLABELED:
                    lo, hi = int(state.table.f0[piece]), int(state.table.f1[piece])
                    others = state.conflicts(label_id, lo, hi, exclude=piece)
                    if any(is_protected(o) for o in others):
                        continue  # a person's (or the file's) label wins
                    for other in others:
                        part = editor.isolate(other, lo, hi)
                        if part is not None:
                            editor.set_label(part, UNLABELED, Source.AUTO)
                editor.set_label(piece, label_id, Source.AUTO)
                labeled = label_id != UNLABELED
                editor.set_conf(piece, float(self.conf[i]) if self.conf and labeled else math.nan)
                editor.set_ghost(
                    piece, Ghost.NONE if labeled or not self.ghost else int(self.ghost[i])
                )

    def describe(self, first_frame: int = 0) -> str:
        return self.description


@dataclass(frozen=True)
class FillGaps(Command):
    """Positions filled into gaps of labels, as one step.

    Run ``i`` fills frames ``[f0[i], f1[i])`` of label ``label[i]`` with positions from ``xyz``
    (three values per frame; the runs' values follow one another), made by ``method[i]`` with
    an expected error of ``error[i]`` mm (negative: unknown). The positions are stored rather
    than recomputed, so replaying a log gives the same fills whatever the version of the fill
    methods. Frames where the label has a sample are left alone: a sample wins over a fill.
    """

    label: tuple[str, ...]
    f0: tuple[int, ...]
    f1: tuple[int, ...]
    xyz: tuple[float, ...]
    method: tuple[str, ...] = ()
    error: tuple[float, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        for name in ("label", "f0", "f1", "xyz", "method", "error"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        n = len(self.label)
        if not len(self.f0) == len(self.f1) == n:
            raise ValueError("label, f0 and f1 must have the same length")
        if (self.method and len(self.method) != n) or (self.error and len(self.error) != n):
            raise ValueError("method and error must be empty or match the runs")
        if any(b <= a for a, b in zip(self.f0, self.f1, strict=True)):
            raise ValueError("every run needs f0 < f1")
        if len(self.xyz) != 3 * sum(b - a for a, b in zip(self.f0, self.f1, strict=True)):
            raise ValueError("xyz needs three values for every frame of every run")
        unknown = set(self.method) - set(FILL_CODES[1:])
        if unknown:
            raise ValueError(f"unknown fill method {sorted(unknown)[0]!r}")

    def run(self, editor: Editor) -> None:
        state = editor.state
        present = state.label_present()
        values = np.asarray(self.xyz, dtype=np.float32).reshape(-1, 3)
        offset, changed = 0, False
        for i, name in enumerate(self.label):
            f0, f1 = self.f0[i], self.f1[i]
            run = values[offset : offset + f1 - f0]
            offset += f1 - f0
            if f0 < 0 or f1 > state.n_frames:
                raise CommandRejected(f"frames {f0}-{f1 - 1} are outside the trial")
            label_id = state.labels.get(name)
            if label_id is None:
                raise CommandRejected(f"there is no label {name!r}")
            free = ~present[f0:f1, label_id] & ~np.isnan(run[:, 0])
            if not free.any():
                continue
            fill = editor.fill_slice(label_id, f0, f1)
            code = FILL_CODES.index(self.method[i] if self.method else "other")
            error = self.error[i] if self.error and self.error[i] >= 0 else math.nan
            fill.xyz[free] = run[free]
            fill.method[free] = code
            fill.error[free] = error
            editor.set_fill(label_id, f0, fill)
            changed = True
        if not changed:
            raise CommandRejected("nothing to fill: the labels have samples in those frames")

    def describe(self, first_frame: int = 0) -> str:
        if self.description:
            return self.description
        if len(self.label) == 1:
            return f"Fill {self.label[0]} frames {self.f0[0] + first_frame}-{self.f1[0] - 1 + first_frame}"
        return f"Fill {len(self.label)} gaps"


@dataclass(frozen=True)
class RemoveFills(Command):
    """Remove the gap fills of ``label`` (every label when empty) in frames ``[f0, f1)`` (to
    the end when ``f1`` is None)."""

    label: str = ""
    f0: int = 0
    f1: int | None = None

    def run(self, editor: Editor) -> None:
        state = editor.state
        labels = [state.labels.id(self.label)] if self.label else sorted(state.fills)
        removed = [editor.clear_fills(label_id, self.f0, self.f1) for label_id in labels]
        if not any(removed):
            raise CommandRejected("there are no fills to remove there")

    def describe(self, first_frame: int = 0) -> str:
        return f"Remove fills of {self.label}" if self.label else "Remove all fills"


@dataclass(frozen=True)
class SetFilter(Command):
    """How the labeled markers are filtered when the trial is saved (see
    :class:`~openmotionlabel.filters.FilterRecipe`)."""

    method: str = "none"
    cutoff: float = 6.0
    order: int = 2

    def run(self, editor: Editor) -> None:
        if self.method not in FILTER_METHODS:
            raise CommandRejected(f"unknown filter {self.method!r}")
        recipe = FilterRecipe(self.method, float(self.cutoff), int(self.order))
        try:
            recipe.check(editor.state.trial.point_rate)
        except ValueError as error:
            raise CommandRejected(str(error)) from error
        if recipe == editor.state.recipe:
            raise CommandRejected("the filter is already set that way")
        editor.set_recipe(recipe)

    def describe(self, first_frame: int = 0) -> str:
        return f"Filter: {FilterRecipe(self.method, self.cutoff, self.order).describe()}"  # type: ignore[arg-type]


_EVENT_FIELDS = ("label", "context", "time", "subject", "description", "icon_id", "generic_flag")


@dataclass(frozen=True)
class SetEvents(Command):
    """The trial's events (foot strikes, foot offs and any others), all at once.

    Each event is a mapping with the fields of :class:`~openmotionlabel.io.c3d_io.Event`:
    ``label``, ``context`` (``Left``, ``Right``, ``General``), ``time`` (seconds, as in the C3D
    EVENT group) and optionally ``subject``, ``description``, ``icon_id``, ``generic_flag``.
    Adding, moving, deleting and detecting events are all this command, so each is one undo
    step and the log replays them exactly.
    """

    events: tuple[dict[str, Any], ...]
    description: str = ""

    def __post_init__(self) -> None:
        events = []
        for raw in self.events:
            event = dict(raw)
            unknown = set(event) - set(_EVENT_FIELDS)
            if unknown:
                raise ValueError(f"unknown event field {sorted(unknown)[0]!r}")
            if not str(event.get("label", "")).strip():
                raise ValueError("every event needs a label")
            time = float(event.get("time", math.nan))
            if not math.isfinite(time):
                raise ValueError("every event needs a time")
            events.append(
                {
                    "label": str(event["label"]).strip(),
                    "context": str(event.get("context", "")).strip(),
                    "time": time,
                    "subject": str(event.get("subject", "")),
                    "description": str(event.get("description", "")),
                    "icon_id": int(event.get("icon_id", 0)),
                    "generic_flag": int(event.get("generic_flag", 0)),
                }
            )
        object.__setattr__(self, "events", tuple(events))

    @classmethod
    def of(cls, events: Sequence[Event], description: str = "") -> SetEvents:
        return cls(tuple(dataclasses.asdict(e) for e in events), description)

    def run(self, editor: Editor) -> None:
        new = tuple(sorted((Event(**e) for e in self.events), key=lambda e: e.time))
        if list(new) == editor.state.events:
            raise CommandRejected("the events are already like that")
        editor.set_events(new)

    def describe(self, first_frame: int = 0) -> str:
        return self.description or "Edit events"


@dataclass(frozen=True)
class SetSubject(Command):
    """The subject's measurements (``Bodymass`` in kg, lengths in mm, rotations in degrees,
    with the canonical names of :data:`~openmotionlabel.io.processing_params.
    ANTHROPOMETRIC_ALIASES`), all at once; pyCGM2 uses them to calibrate the CGM."""

    values: dict[str, float]
    description: str = ""

    def __post_init__(self) -> None:
        values: dict[str, float] = {}
        for key, value in dict(self.values).items():
            if key not in ANTHROPOMETRIC_ALIASES:
                raise ValueError(f"unknown measurement {key!r}")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"{key} must be a number")
            values[key] = number
        object.__setattr__(self, "values", values)

    def run(self, editor: Editor) -> None:
        if self.values == editor.state.subject:
            raise CommandRejected("the measurements are already like that")
        editor.apply(SetSubjectOp(dict(editor.state.subject), dict(self.values)))

    def describe(self, first_frame: int = 0) -> str:
        return self.description or "Edit the subject's measurements"


@dataclass(frozen=True)
class Macro(Command):
    """Several commands that undo and redo as one."""

    commands: tuple[Command, ...]
    description: str = ""

    def run(self, editor: Editor) -> None:
        for command in self.commands:
            command.run(editor)

    def describe(self, first_frame: int = 0) -> str:
        return self.description or ", ".join(c.describe(first_frame) for c in self.commands)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "Macro",
            "commands": [c.to_dict() for c in self.commands],
            "description": self.description,
        }


def command_from_dict(data: Mapping[str, Any]) -> Command:
    """Rebuild a command from :meth:`Command.to_dict` output."""
    fields = dict(data)
    kind = fields.pop("type")
    if kind == "Macro":
        return Macro(
            tuple(command_from_dict(c) for c in fields["commands"]), fields.get("description", "")
        )
    cls = COMMANDS.get(kind)
    if cls is None or cls is Command:
        raise ValueError(f"unknown command type {kind!r}")
    if isinstance(fields.get("target"), Mapping):
        fields["target"] = Target(**fields["target"])
    return cls(**fields)
