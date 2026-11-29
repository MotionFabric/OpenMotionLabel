"""Undo and redo for a :class:`~openmotionlabel.core.state.LabelingState`."""

from __future__ import annotations

from openmotionlabel.core.commands import Command, Editor, Patch, apply_patch, invert_patch
from openmotionlabel.core.state import LabelingState

__all__ = ["History"]


class History:
    """Runs commands on a state and keeps their patches for undo and redo.

    Redo re-applies the recorded patch; it never re-runs the command, so an auto-labeling
    result comes back exactly as it was.
    """

    def __init__(self, state: LabelingState, *, first_frame: int = 0) -> None:
        self.state = state
        self.first_frame = first_frame
        """Number of the trial's first frame, for the descriptions of undo and redo."""
        self._undo: list[tuple[Command, Patch]] = []
        self._redo: list[tuple[Command, Patch]] = []

    def execute(self, command: Command) -> Patch:
        """Run ``command``; on any error the state is restored and the error re-raised."""
        editor = Editor(self.state)
        try:
            command.run(editor)
        except BaseException:
            editor.rollback()
            raise
        patch: Patch = tuple(editor.ops)
        if patch:
            self._undo.append((command, patch))
            self._redo.clear()
            self.state.version += 1
        return patch

    def undo(self) -> Patch | None:
        """Undo the last command; returns the operations applied (None if nothing to undo)."""
        if not self._undo:
            return None
        command, patch = self._undo.pop()
        inverse = invert_patch(patch)
        apply_patch(self.state, inverse)
        self._redo.append((command, patch))
        self.state.version += 1
        return inverse

    def redo(self) -> Patch | None:
        """Redo the last undone command (None if nothing to redo)."""
        if not self._redo:
            return None
        command, patch = self._redo.pop()
        apply_patch(self.state, patch)
        self._undo.append((command, patch))
        self.state.version += 1
        return patch

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_description(self) -> str | None:
        return self._undo[-1][0].describe(self.first_frame) if self._undo else None

    @property
    def redo_description(self) -> str | None:
        return self._redo[-1][0].describe(self.first_frame) if self._redo else None

    def applied_commands(self) -> list[Command]:
        """Commands currently in effect, oldest first (what a project log replays)."""
        return [command for command, _ in self._undo]
