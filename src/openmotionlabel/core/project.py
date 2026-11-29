"""Project logs: the edits of a labeling session, so it can be resumed or reproduced.

A log is a JSON-lines file next to the trial (``<name>.oml.jsonl``). The first line is a header
naming the source C3D, its SHA-256 and the marker set; every following line is one command
(:meth:`~openmotionlabel.core.commands.Command.to_dict`). Replaying the commands on the same
source file gives exactly the same labels, which is what ``oml apply`` does.

The browser UI rewrites the log after every edit (crash recovery) and marks it saved when the
labeled C3D is written. A save over the source keeps the original as ``<name>.orig``; the log
still starts from that original, and records the SHA-256 of the file the save wrote, so a later
session can tell the trial is still exactly that output and pick up the edits from the original.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openmotionlabel.core.commands import Command, command_from_dict
from openmotionlabel.core.history import History
from openmotionlabel.core.state import LabelingState

__all__ = ["FORMAT", "ProjectLog", "find_source", "log_path_for", "replay", "sha256_file"]

FORMAT = "openmotionlabel-log"
VERSION = 1


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def log_path_for(source: Path) -> Path:
    """Where the log of ``source`` lives: ``gait01.c3d`` -> ``gait01.oml.jsonl``."""
    return source.with_name(f"{source.stem}.oml.jsonl")


def backup_path_for(source: Path) -> Path:
    """Where the original is kept when a save overwrites it: ``gait01.c3d.orig``."""
    return source.with_name(f"{source.name}.orig")


@dataclass
class ProjectLog:
    source: str
    """File name of the source C3D, relative to the log's folder."""
    sha256: str
    markerset: str
    keep_file_labels: bool = True
    commands: list[Command] = field(default_factory=list)
    saved: bool = False
    """The commands are exactly those of the last save."""
    saved_to: str | None = None
    """Where the last save wrote, relative to the log's folder."""
    saved_sha256: str | None = None
    """SHA-256 of the file the last save wrote."""
    saved_edits: int | None = None
    """How many of the first commands the last save contained (None: not a prefix any more)."""

    @property
    def unsaved_edits(self) -> int:
        """Commands after those the last save contained."""
        return len(self.commands) - (self.saved_edits or 0)

    def header(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "version": VERSION,
            "source": self.source,
            "sha256": self.sha256,
            "markerset": self.markerset,
            "keep_file_labels": self.keep_file_labels,
            "saved": self.saved,
            "saved_to": self.saved_to,
            "saved_sha256": self.saved_sha256,
            "saved_edits": self.saved_edits,
        }

    def write(self, path: Path) -> None:
        """Write the log atomically."""
        lines = [json.dumps(self.header())] + [json.dumps(c.to_dict()) for c in self.commands]
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @classmethod
    def read(cls, path: str | Path) -> ProjectLog:
        lines = [
            line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        if not lines:
            raise ValueError(f"{path} is empty")
        header = json.loads(lines[0])
        if header.get("format") != FORMAT:
            raise ValueError(f"{path} is not an OpenMotionLabel log")
        if int(header.get("version", 0)) > VERSION:
            raise ValueError(
                f"{path} was written by a newer OpenMotionLabel (log version {header['version']})"
            )
        return cls(
            source=str(header["source"]),
            sha256=str(header["sha256"]),
            markerset=str(header["markerset"]),
            keep_file_labels=bool(header.get("keep_file_labels", True)),
            commands=[command_from_dict(json.loads(line)) for line in lines[1:]],
            saved=bool(header.get("saved", False)),
            saved_to=header.get("saved_to"),
            saved_sha256=header.get("saved_sha256"),
            saved_edits=header.get("saved_edits"),
        )


def find_source(log: ProjectLog, log_file: Path, source: Path | None = None) -> Path:
    """The source file whose SHA-256 matches the log.

    Tries ``source`` if given, else the file named in the log, then its ``.orig`` backup
    (left behind when a save overwrote the original).
    """
    candidates = [source] if source is not None else [log_file.parent / log.source]
    candidates.append(backup_path_for(candidates[0]))
    for candidate in candidates:
        if candidate.is_file() and sha256_file(candidate) == log.sha256:
            return candidate
    raise FileNotFoundError(
        f"no source file matching the log's SHA-256 (tried {', '.join(str(c) for c in candidates)})"
    )


def replay(log: ProjectLog, state: LabelingState) -> History:
    """Apply the log's commands to a fresh state; returns the history (undo still works)."""
    history = History(state)
    for command in log.commands:
        history.execute(command)
    return history
