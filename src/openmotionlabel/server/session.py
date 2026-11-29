"""The trials a running ``oml serve`` has open, and the folder it may browse."""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import os
import shutil
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from openmotionlabel.bridges.pycgm2.client import BridgeUnavailable, PyCGM2Bridge
from openmotionlabel.bridges.pycgm2.service import (
    CGMSession,
    labeled_trial,
    session_measurements,
)
from openmotionlabel.core.commands import Command, CommandRejected, SetEvents, command_from_dict
from openmotionlabel.core.history import History
from openmotionlabel.core.project import ProjectLog, backup_path_for, log_path_for, sha256_file
from openmotionlabel.core.state import FILL_CODES, LabelingState
from openmotionlabel.events import FOOT_OFF, FOOT_STRIKE, EventOptions, detect_events, make_event
from openmotionlabel.filters import FilterRecipe, apply_recipe
from openmotionlabel.forceplates import ForcePlates, compute_force_plates
from openmotionlabel.gapfill.fill import (
    DEFAULT_MAX_ERROR,
    DEFAULT_MAX_LENGTH,
    FillResult,
    fill_all,
    fill_one,
    plan_dict,
)
from openmotionlabel.io.c3d_header import read_c3d_info
from openmotionlabel.io.c3d_io import ChannelKind, Event, PrefixMode, Trial, read_c3d, write_c3d
from openmotionlabel.io.mkr_mp import read_mp
from openmotionlabel.io.processing_params import anthropometrics, processing_parameters
from openmotionlabel.io.vsk import read_vsk
from openmotionlabel.labeling.autolabel import autolabel, find_subject_static, subject_names
from openmotionlabel.labeling.static_label import STATIC_SPEED, Mode, typical_speed
from openmotionlabel.markerset.match import best_markerset
from openmotionlabel.markerset.schema import MarkerSet, load_markerset

__all__ = ["OpenTrial", "PendingEdits", "Session", "events_json"]

Keep = Literal["keep", "drop"]


def events_json(trial: Trial, events: list[Event]) -> list[dict[str, Any]]:
    """Events as the UI shows them: with their 1-based frame number and frame index."""
    rate = trial.point_rate
    return [
        {
            "label": e.label,
            "context": e.context,
            "time": e.time,
            "frame": e.frame(rate),
            "index": trial.event_index(e),
            "subject": e.subject,
            "description": e.description,
            "icon_id": e.icon_id,
            "generic_flag": e.generic_flag,
        }
        for e in events
    ]


class PendingEdits(RuntimeError):
    """Unsaved edits from an earlier session must be restored or discarded first."""


@dataclass
class OpenTrial:
    id: str
    rel: str
    path: Path
    trial: Trial
    state: LabelingState
    history: History
    markerset_name: str
    markerset: MarkerSet
    sha256: str
    """SHA-256 of the file the edits start from (``base``)."""
    base: Path | None = None
    """The file the edits start from: the trial itself, or the original a save wrote over."""
    pending: ProjectLog | None = None
    """Unsaved edits found in the log when the trial was opened."""
    saved_to: str | None = None
    """Where the last save wrote (relative to the trial's folder)."""
    saved_sha256: str | None = None
    """SHA-256 of the file the last save wrote."""
    saved_commands: list[Command] | None = field(default_factory=list)
    """The edits contained in the last save (or none: the file as opened); None if unknown."""
    autosave_error: str | None = None
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _plates: ForcePlates | None = field(default=None, repr=False)

    @property
    def log_path(self) -> Path:
        return log_path_for(self.path)

    @property
    def base_path(self) -> Path:
        return self.base or self.path

    @property
    def dirty(self) -> bool:
        """Whether the labels differ from the last save (or from the file as opened)."""
        return self.saved_commands is None or self.history.applied_commands() != self.saved_commands

    def plates(self) -> ForcePlates:
        if self._plates is None:
            self._plates = compute_force_plates(self.trial)
        return self._plates

    # ------------------------------------------------------------------ editing

    def payload(self) -> dict[str, Any]:
        """Everything the UI needs after an edit: labels, tracklets and undo state."""
        t = self.state.table
        return {
            "version": self.state.version,
            "labels": self.state.labels.names,
            "tracklets": {
                "channel": t.channel.tolist(),
                "f0": t.f0.tolist(),
                "f1": t.f1.tolist(),
                "label": t.label.tolist(),
                "source": t.source.tolist(),
                "deleted": t.deleted.tolist(),
                "conf": [None if math.isnan(c) else round(float(c), 3) for c in t.conf.tolist()],
                "ghost": t.ghost.tolist(),
            },
            "history": {
                "can_undo": self.history.can_undo,
                "can_redo": self.history.can_redo,
                "undo": self.history.undo_description,
                "redo": self.history.redo_description,
                "edits": len(self.history.applied_commands()),
                "dirty": self.dirty,
            },
            "project": {
                "log": self.log_path.name,
                "base": self.base_path.name,
                "pending": self.pending.unsaved_edits if self.pending else 0,
                "autosave_error": self.autosave_error,
            },
            "fills": {
                "version": self.state.fill_version,
                "samples": self.state.filled_samples(),
            },
            "filter": self.state.recipe.to_dict(),
            "events": events_json(self.trial, self.state.events),
            "subject": self.state.subject,
        }

    # ------------------------------------------------------------------ pyCGM2

    def subject_sources(self, root: Path) -> list[dict[str, Any]]:
        """Measurements found for this subject: the C3D's PROCESSING group, and VSK and MP
        files in the trial's folder or the one above it (as Nexus sessions keep them)."""
        sources: list[dict[str, Any]] = []
        values = anthropometrics(processing_parameters(self.trial))
        if values:
            sources.append({"kind": "c3d", "name": self.path.name, "values": values})
        folders = [self.path.parent]
        if self.path.parent.parent != self.path.parent and root in self.path.parent.parent.parents:
            folders.append(self.path.parent.parent)
        for folder in folders:
            for pattern, kind in (("*.vsk", "vsk"), ("*.mp", "mp")):
                for found in sorted(folder.glob(pattern))[:10]:
                    try:
                        raw = read_vsk(found).parameters if kind == "vsk" else read_mp(found)
                    except (OSError, ValueError):
                        continue
                    values = anthropometrics(raw)
                    if values:
                        name = (
                            found.relative_to(root).as_posix()
                            if root in found.parents
                            else found.name
                        )
                        sources.append({"kind": kind, "name": name, "values": values})
        return sources

    def cgm_check(
        self, cgm: CGMSession, *, model: str = "CGM1.1", static: Path | None = None
    ) -> dict[str, Any]:
        """Calibrate the CGM on the subject's static and fit it to this trial (a static is
        only calibrated); nothing in the trial changes."""
        with self.lock:
            trial = self.state.to_trial(unlabeled="drop", model_outputs="drop", filtered=False)
            moving = typical_speed(self.trial.points, self.trial.point_rate) > STATIC_SPEED
            static_trial: Trial | None = None
            static_name = self.path.name
            if moving:
                path = static
                if path is None:
                    found = find_subject_static(
                        self.path, self.markerset, subjects=subject_names(self.trial) or None
                    )
                    path = found.path if found is not None else None
                if path is None:
                    raise RuntimeError(
                        "no labeled static of this subject was found next to the trial: "
                        "label the static first"
                    )
                static_trial, static_name = labeled_trial(path, self.markerset), path.name
            measurements = session_measurements(
                self.state.subject, static=static_trial, trial_path=self.path
            )
            report = cgm.check(
                trial, static=static_trial, model=model, mp=measurements, moving=moving
            )
            return {**report, "static": static_name, "moving": moving}

    def cgm_fill(self, cgm: CGMSession, method: str) -> dict[str, Any]:
        """Fill every open gap with pyCGM2's Kalman or PCA method, as one undo step."""
        with self.lock:
            self._check_no_pending()
            command = cgm.fill(self.state, method)
            report = {"method": method, "filled": 0, "frames": 0}
            if command is not None:
                self.history.execute(command)
                self._autosave()
                report["filled"] = len(command.label)
                report["frames"] = sum(b - a for a, b in zip(command.f0, command.f1, strict=True))
            payload = self.payload()
            payload["fill_report"] = report
            return payload

    def cgm_events(self, cgm: CGMSession, method: str) -> dict[str, Any]:
        """Replace the foot strikes and foot offs with those of a pyCGM2 detector."""
        with self.lock:
            self._check_no_pending()
            trial = self.state.to_trial(unlabeled="drop", model_outputs="drop", filtered=False)
            found = cgm.events(trial, method)
            if not found:
                raise RuntimeError(f"pyCGM2 ({method}) found no foot strike or foot off")
            kept = [e for e in self.state.events if e.label not in (FOOT_STRIKE, FOOT_OFF)]
            subject = self.trial.subject_names[0] if self.trial.subject_names else ""
            detected = [
                Event(e.label, e.context, e.time, subject, e.description, e.icon_id, e.generic_flag)
                for e in found
            ]
            with contextlib.suppress(CommandRejected):
                self.history.execute(
                    SetEvents.of(kept + detected, f"Detect events ({method}, pyCGM2)")
                )
                self._autosave()
            payload = self.payload()
            payload["event_report"] = {"method": method, "events": len(detected), "kept": len(kept)}
            return payload

    def detect_events(self, *, threshold: float = 20.0, min_contact: float = 0.1) -> dict[str, Any]:
        """Replace the trial's foot strikes and foot offs with detected ones (other events
        stay), as one undo step; the payload carries a report."""
        with self.lock:
            self._check_no_pending()
            options = EventOptions(threshold=threshold, min_contact=min_contact)
            positions = self.state.positions(fills=True)
            named = {name: positions[:, i] for i, name in enumerate(self.state.labels)}
            found = detect_events(
                named,
                self.trial.point_rate,
                self.state.n_frames,
                plates=self.plates(),
                options=options,
            )
            if not found.events:
                raise RuntimeError(
                    "no foot strike or foot off was found: label the heel, toe and pelvis "
                    "markers of a walking trial first"
                )
            kept = [e for e in self.state.events if e.label not in (FOOT_STRIKE, FOOT_OFF)]
            detected = [make_event(self.trial, e.label, e.context, e.frame) for e in found.events]
            with contextlib.suppress(CommandRejected):  # the same events as before: no edit
                self.history.execute(SetEvents.of(kept + detected, "Detect events"))
                self._autosave()
            payload = self.payload()
            payload["event_report"] = {**found.report(), "kept": len(kept)}
            return payload

    def fills_payload(self) -> dict[str, Any]:
        """Every fill, as runs of frames filled the same way (positions to 0.01 mm)."""
        with self.lock:
            runs = []
            for label_id in sorted(self.state.fills):
                data = self.state.fills[label_id].data
                key = np.where(data.method > 0, data.method.astype(np.int32), -1)
                error = np.nan_to_num(data.error, nan=-1.0)
                change = np.flatnonzero((np.diff(key) != 0) | (np.diff(error) != 0)) + 1
                bounds = [0, *change.tolist(), len(key)]
                for f0, f1 in itertools.pairwise(bounds):
                    if key[f0] < 0:
                        continue
                    runs.append(
                        {
                            "label": label_id,
                            "f0": f0,
                            "f1": f1,
                            "method": FILL_CODES[int(key[f0])],
                            "error": None if error[f0] < 0 else round(float(error[f0]), 2),
                            "xyz": np.round(data.xyz[f0:f1].astype(np.float64), 2).ravel().tolist(),
                        }
                    )
            return {"version": self.state.fill_version, "runs": runs}

    def _label_id(self, name: str) -> int:
        label_id = self.state.labels.get(name)
        if label_id is None:
            raise KeyError(f"there is no label {name!r}")
        return label_id

    def preview_fill(
        self,
        label: str,
        f0: int,
        f1: int,
        *,
        method: str = "auto",
        donors: list[str] | None = None,
    ) -> dict[str, Any]:
        """Every way to fill one gap, with its expected error; nothing changes."""
        with self.lock:
            label_id = self._label_id(label)
            donor_ids = [self._label_id(d) for d in donors] if donors else None
            _, plan = fill_one(self.state, label_id, f0, f1, method=method, donors=donor_ids)
            return plan_dict(self.state, plan)

    def fill(
        self,
        *,
        label: str | None = None,
        f0: int | None = None,
        f1: int | None = None,
        method: str = "auto",
        donors: list[str] | None = None,
        labels: list[str] | None = None,
        max_length: int | None = DEFAULT_MAX_LENGTH,
        max_error: float | None = DEFAULT_MAX_ERROR,
        edges: bool = False,
    ) -> dict[str, Any]:
        """Fill one gap (``label``, ``f0``, ``f1``) or every open gap (of ``labels``) as one
        undo step; the payload carries a report."""
        with self.lock:
            self._check_no_pending()
            result: FillResult
            if label is not None:
                if f0 is None or f1 is None:
                    raise ValueError("one gap needs label, f0 and f1")
                label_id = self._label_id(label)
                donor_ids = [self._label_id(d) for d in donors] if donors else None
                result, _ = fill_one(self.state, label_id, f0, f1, method=method, donors=donor_ids)
            else:
                ids = [self._label_id(n) for n in labels] if labels else None
                result = fill_all(
                    self.state,
                    labels=ids,
                    method=method,
                    max_length=max_length,
                    max_error=max_error,
                    edges=edges,
                )
            if result.command is not None:
                self.history.execute(result.command)
                self._autosave()
            payload = self.payload()
            payload["fill_report"] = result.report
            return payload

    def filtered(self, label: str, recipe: FilterRecipe | None = None) -> np.ndarray:
        """(frames, 3) positions of a label (with its fills), filtered by ``recipe`` (default:
        the trial's own); NaN where it has neither a sample nor a fill."""
        with self.lock:
            label_id = self._label_id(label)
            points = self.state.positions(fills=True)[:, label_id]
            recipe = recipe or self.state.recipe
            recipe.check(self.trial.point_rate)
            return apply_recipe(points, self.trial.point_rate, recipe)

    def _check_no_pending(self) -> None:
        if self.pending is not None:
            raise PendingEdits(
                "restore or discard the unsaved edits from the previous session first"
            )

    def execute(self, data: Mapping[str, Any]) -> dict[str, Any]:
        command = command_from_dict(data)
        with self.lock:
            self._check_no_pending()
            self.history.execute(command)
            self._autosave()
            return self.payload()

    def undo(self) -> dict[str, Any]:
        with self.lock:
            self._check_no_pending()
            if self.history.undo() is not None:
                self._autosave()
            return self.payload()

    def redo(self) -> dict[str, Any]:
        with self.lock:
            self._check_no_pending()
            if self.history.redo() is not None:
                self._autosave()
            return self.payload()

    def autolabel(
        self,
        *,
        mode: Mode = "keep",
        avoid_heading: float | None = None,
        static: Path | None = None,
    ) -> dict[str, Any]:
        """Label the trial automatically, as one undo step; the payload carries a report.

        A still trial is labeled as a static; a moving one with the subject's labeled static
        (``static``; by default one is looked for next to the trial).
        """
        with self.lock:
            self._check_no_pending()
            try:
                result = autolabel(
                    self.state,
                    self.markerset,
                    self.markerset_name,
                    mode=mode,
                    path=self.path,
                    static=static,
                    avoid_heading=avoid_heading,
                )
            except ValueError as error:  # the static named is not a labeled static
                raise RuntimeError(str(error)) from error
            if not result.report["markers"]:
                raise RuntimeError("no marker could be recognized in this trial")
            self.history.execute(result.command)
            self._autosave()
            payload = self.payload()
            payload["report"] = result.report
            return payload

    def restore(self) -> dict[str, Any]:
        """Replay the unsaved edits found at open time.

        Edits made after a save over the trial start from the original (``<name>.orig``), so
        the trial is rebuilt from it first: its channels then differ from the file on disk.
        """
        with self.lock:
            log = self.pending
            if log is None:
                raise RuntimeError("there are no unsaved edits to restore")
            if log.sha256 != self.sha256:
                original = backup_path_for(self.path)
                if not original.is_file() or sha256_file(original) != log.sha256:
                    raise RuntimeError(
                        f"the edits start from {original.name}, which is missing or has changed"
                    )
                self._start_from(original, log, log.commands)
            else:
                self._start_from(None, log, log.commands)
            self.pending = None
            self.saved_commands = _saved_part(log)
            self._autosave()
            return self.payload()

    def discard(self) -> dict[str, Any]:
        """Forget the unsaved edits found at open time.

        What the last save over the trial wrote is kept, with its history (the trial then
        starts from the original again); otherwise the log is deleted.
        """
        with self.lock:
            log = self.pending
            if log is None:
                return self.payload()
            saved = _saved_part(log)
            original = backup_path_for(self.path)
            if (
                log.sha256 != self.sha256
                and saved is not None
                and original.is_file()
                and sha256_file(original) == log.sha256
            ):
                self._start_from(original, log, saved)
                self.pending = None
                self.saved_commands = list(saved)
                self._autosave()
            else:
                self.pending = None
                self.log_path.unlink(missing_ok=True)
            return self.payload()

    def _start_from(self, original: Path | None, log: ProjectLog, commands: list[Command]) -> None:
        """Start over from the trial as opened, or from the original a save wrote over, and
        replay ``commands``. Nothing changes if a command fails."""
        trial = self.trial if original is None else read_c3d(original)
        state = LabelingState.from_trial(
            trial, self.markerset.marker_names, keep_file_labels=log.keep_file_labels
        )
        history = History(state, first_frame=trial.first_frame)
        for command in commands:
            history.execute(command)
        self.trial, self.state, self.history = trial, state, history
        if original is not None:
            self.sha256, self.base, self._plates = log.sha256, original, None

    def project_log(self) -> ProjectLog:
        commands = self.history.applied_commands()
        saved = self.saved_commands
        prefix = saved is not None and commands[: len(saved)] == saved
        return ProjectLog(
            source=self.path.name,
            sha256=self.sha256,
            markerset=self.markerset_name,
            commands=commands,
            saved=self.saved_sha256 is not None and not self.dirty,
            saved_to=self.saved_to,
            saved_sha256=self.saved_sha256,
            saved_edits=len(saved) if saved is not None and prefix else None,
        )

    def _autosave(self) -> None:
        try:
            self.project_log().write(self.log_path)
            self.autosave_error = None
        except OSError as error:
            self.autosave_error = f"could not write {self.log_path.name}: {error}"


def _saved_part(log: ProjectLog) -> list[Command] | None:
    """The commands of ``log`` its last save contained, if they are still known."""
    return None if log.saved_edits is None else log.commands[: log.saved_edits]


def _marker_labels(trial: Trial) -> list[str]:
    return [trial.labels[i] for i in trial.channels_of(ChannelKind.MARKER)]


def _read_log(path: Path) -> ProjectLog | None:
    log_file = log_path_for(path)
    if not log_file.is_file():
        return None
    try:
        return ProjectLog.read(log_file)
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _written_by_save(path: Path, sha256: str, log: ProjectLog) -> bool:
    """Whether ``path`` is exactly what a save of ``log`` wrote over its source (the original
    being kept as ``<name>.orig``)."""
    original = backup_path_for(path)
    return (
        log.saved_to == path.name
        and log.saved_sha256 == sha256
        and original.is_file()
        and sha256_file(original) == log.sha256
    )


def _set_aside(path: Path, log: ProjectLog) -> None:
    """Move a log with unsaved edits for another version of the file out of the way, so the
    first edit of this version does not overwrite it."""
    if log.saved or not log.commands:
        return
    log_file = log_path_for(path)
    with contextlib.suppress(OSError):
        log_file.replace(log_file.with_name(f"{log_file.name}.stale"))


class Session:
    """Open trials, and the root folder the data manager is confined to."""

    def __init__(self, root: str | Path, *, bridge: PyCGM2Bridge | None = None) -> None:
        self.root = Path(root).resolve()
        self._trials: dict[str, OpenTrial] = {}
        self._lock = threading.RLock()
        self._bridge = bridge
        self._cgm: CGMSession | None = None

    # ------------------------------------------------------------------ pyCGM2

    @property
    def bridge(self) -> PyCGM2Bridge:
        """The pyCGM2 bridge (nothing is started until it is used)."""
        with self._lock:
            if self._bridge is None:
                self._bridge = PyCGM2Bridge()
            return self._bridge

    def pycgm2_status(self, *, refresh: bool = False) -> dict[str, Any]:
        return self.bridge.status(refresh=refresh)

    def cgm(self) -> CGMSession:
        """pyCGM2, ready to use; BridgeUnavailable (with the reason) when it is not."""
        status = self.bridge.status()
        if not status["available"]:
            raise BridgeUnavailable(f"pyCGM2 is not available: {status['reason']}")
        with self._lock:
            if self._cgm is None:
                self._cgm = CGMSession(self.bridge)
            return self._cgm

    def shutdown(self) -> None:
        """Stop the pyCGM2 worker and remove its files."""
        if self._cgm is not None:
            self._cgm.close()
        if self._bridge is not None:
            self._bridge.close()

    def resolve(self, rel: str) -> Path:
        """Absolute path of ``rel`` (relative to the root); refuses anything outside the root."""
        path = (self.root / rel).resolve() if rel else self.root
        if path != self.root and self.root not in path.parents:
            raise PermissionError(f"{rel!r} is outside the data folder")
        return path

    def is_open(self, path: Path) -> bool:
        """Whether the trial at ``path`` is open in this session."""
        resolved = path.resolve()
        with self._lock:
            return any(t.path.resolve() == resolved for t in self._trials.values())

    def relative(self, path: Path) -> str:
        return "" if path == self.root else path.relative_to(self.root).as_posix()

    def list_folder(self, rel: str = "") -> dict[str, Any]:
        folder = self.resolve(rel)
        if not folder.is_dir():
            raise FileNotFoundError(f"{rel!r} is not a folder")
        children = sorted(folder.iterdir(), key=lambda p: p.name.lower())
        folders = [p for p in children if p.is_dir() and not p.name.startswith(".")]
        files = [
            p
            for p in children
            if p.is_file() and p.suffix.lower() == ".c3d" and not p.name.startswith(".")
        ]
        entries = []
        for path in files:
            stat = path.stat()
            entry: dict[str, Any] = {
                "name": path.name,
                "path": self.relative(path),
                "size": stat.st_size,
                "modified": stat.st_mtime,
                "has_log": log_path_for(path).is_file(),
            }
            try:
                entry["info"] = read_c3d_info(path).as_dict()
            except (OSError, ValueError) as error:
                entry["error"] = str(error)
            entries.append(entry)
        return {
            "path": self.relative(folder),
            "name": folder.name,
            "parent": None if folder == self.root else self.relative(folder.parent),
            "folders": [{"name": p.name, "path": self.relative(p)} for p in folders],
            "files": entries,
        }

    def open(self, rel: str, markerset: str | None = None) -> OpenTrial:
        path = self.resolve(rel)
        if not path.is_file() or path.suffix.lower() != ".c3d":
            raise FileNotFoundError(f"{rel!r} is not a C3D file")
        with self._lock:
            for existing in self._trials.values():
                if existing.path == path:
                    return self.set_markerset(existing.id, markerset) if markerset else existing
            sha256 = sha256_file(path)
            log = _read_log(path)
            base, base_sha, pending, resume = path, sha256, None, False
            if log is not None:
                if log.sha256 == sha256:
                    pending = log if not log.saved and log.commands else None
                elif _written_by_save(path, sha256, log):
                    if log.saved:  # carry on from the original and the edits that save wrote
                        base, base_sha, resume = backup_path_for(path), log.sha256, True
                    elif log.commands:
                        pending = log  # restoring them switches to the original
                else:
                    _set_aside(path, log)
            trial = read_c3d(base)
            if markerset:
                name = markerset
            elif log is not None and (pending is not None or resume):
                name = log.markerset
            else:
                name = best_markerset(
                    _marker_labels(trial),
                    [str(v) for v in trial.parameters.get("SUBJECTS", {}).get("MARKER_SETS", [])],
                )
            trial_id = uuid.uuid4().hex[:12]
            opened = self._build(trial_id, self.relative(path), path, trial, name, base_sha, base)
            if log is not None and resume:
                try:
                    for command in log.commands:
                        opened.history.execute(command)
                    opened.saved_commands = list(log.commands)
                except (CommandRejected, KeyError, ValueError):  # open the file as it is
                    trial, resume = read_c3d(path), False
                    opened = self._build(trial_id, self.relative(path), path, trial, name, sha256)
            if log is not None and (pending is not None or resume):
                opened.saved_to, opened.saved_sha256 = log.saved_to, log.saved_sha256
            opened.pending = pending
            self._trials[opened.id] = opened
            return opened

    def _build(
        self,
        trial_id: str,
        rel: str,
        path: Path,
        trial: Trial,
        markerset_name: str,
        sha256: str,
        base: Path | None = None,
    ) -> OpenTrial:
        markerset = load_markerset(markerset_name)
        state = LabelingState.from_trial(trial, markerset.marker_names)
        return OpenTrial(
            trial_id,
            rel,
            path,
            trial,
            state,
            History(state, first_frame=trial.first_frame),
            markerset_name,
            markerset,
            sha256,
            base=base or path,
        )

    def get(self, trial_id: str) -> OpenTrial:
        try:
            return self._trials[trial_id]
        except KeyError:
            raise KeyError(f"trial {trial_id!r} is not open") from None

    def set_markerset(self, trial_id: str, name: str) -> OpenTrial:
        """Switch the marker set (only before any edit, since label order changes)."""
        with self._lock:
            current = self.get(trial_id)
            if current.markerset_name == name:
                return current
            if current.history.can_undo or current.pending is not None:
                raise RuntimeError("the marker set can only be changed before labels are edited")
            rebuilt = self._build(
                current.id,
                current.rel,
                current.path,
                current.trial,
                name,
                current.sha256,
                current.base,
            )
            rebuilt._plates = current._plates
            self._trials[trial_id] = rebuilt
            return rebuilt

    def save(
        self,
        trial_id: str,
        *,
        path: str | None = None,
        overwrite: bool = False,
        prefixes: PrefixMode = "auto",
        unlabeled: Keep = "keep",
        model_outputs: Keep = "keep",
        filtered: bool = True,
    ) -> dict[str, Any]:
        """Write the labeled trial, with its gap fills, filtered as its recipe says (unless
        ``filtered`` is False).

        Without ``path`` (or with the trial's own path) the source file is overwritten, which
        needs ``overwrite=True``; the first such save keeps the original as ``<name>.orig``.
        The file is only overwritten while it is still the one the edits know about (opened,
        or written by the last save), never after another program changed it.
        Any other path inside the data folder must end in ``.c3d`` and may only replace an
        existing file with ``overwrite=True``.
        """
        opened = self.get(trial_id)
        with opened.lock:
            target = opened.path if not path else self.resolve(path)
            if target.suffix.lower() != ".c3d":
                raise ValueError("the file name must end in .c3d")
            if target.exists() and not overwrite:
                raise FileExistsError(f"{self.relative(target)} exists; confirm to replace it")
            backup: Path | None = None
            if target == opened.path:
                known = {opened.saved_sha256}
                if opened.base_path == opened.path:
                    known.add(opened.sha256)
                if sha256_file(opened.path) not in known:
                    raise RuntimeError(
                        f"{opened.path.name} was changed by another program since it was "
                        "opened; save a copy instead"
                    )
                backup = backup_path_for(opened.path)
                if not backup.exists():
                    shutil.copy2(opened.path, backup)
                if opened.base_path == opened.path and opened.sha256 == sha256_file(backup):
                    opened.base = backup  # the edits now start from the kept original
            exported = opened.state.to_trial(
                unlabeled=unlabeled, model_outputs=model_outputs, filtered=filtered
            )
            write_c3d(exported, target, prefixes=prefixes)
            opened.saved_to = Path(os.path.relpath(target, opened.path.parent)).as_posix()
            opened.saved_sha256 = sha256_file(target)
            opened.saved_commands = opened.history.applied_commands()
            try:
                opened.project_log().write(opened.log_path)
                opened.autosave_error = None
            except OSError as error:
                opened.autosave_error = f"could not write {opened.log_path.name}: {error}"
            return {
                "path": self.relative(target),
                "backup": self.relative(backup) if backup is not None else None,
                "log": opened.log_path.name,
                "channels": exported.n_channels,
            }

    def close(self, trial_id: str) -> None:
        with self._lock:
            self._trials.pop(trial_id, None)

    @property
    def open_trials(self) -> list[OpenTrial]:
        return list(self._trials.values())
