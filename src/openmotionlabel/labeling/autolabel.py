"""Auto-labeling's front door: a static trial or a moving one, the latter with the subject's
labeled static when one can be found next to the trial.

The subject's static is looked for in the trial's folder and its sibling folders (a Nexus
session keeps the calibration trial in ``Calibration`` next to ``gait``, or in the same
folder). A static counts when it is still, and labeled: in the file, or in OpenMotionLabel
(its edit log is replayed, so a static labeled but not saved yet works too).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openmotionlabel.core.commands import ApplyLabels
from openmotionlabel.core.project import ProjectLog, find_source, log_path_for, replay
from openmotionlabel.core.state import LabelingState
from openmotionlabel.io.c3d_header import read_c3d_info
from openmotionlabel.io.c3d_io import Trial, read_c3d
from openmotionlabel.io.processing_params import processing_parameters, subject_height
from openmotionlabel.labeling.dynamic_label import DynamicOptions, autolabel_dynamic
from openmotionlabel.labeling.static_fit import FitOptions
from openmotionlabel.labeling.static_label import (
    STATIC_SPEED,
    Mode,
    autolabel_static,
    typical_speed,
)
from openmotionlabel.labeling.subject import SubjectModel, model_from_static
from openmotionlabel.labeling.template import (
    StaticSample,
    StaticTemplate,
    load_template,
    static_sample,
    subject_template,
)
from openmotionlabel.markerset.schema import MarkerSet

__all__ = [
    "AutoLabelResult",
    "SubjectStatic",
    "autolabel",
    "find_subject_static",
    "load_subject_static",
    "looks_like_static_name",
    "subject_names",
]

_STATIC_WORDS = ("calibration", "static", " cal ", "cal0", "cal1", "cal_")


def looks_like_static_name(path: Path) -> bool:
    """Whether a file's path suggests a static (calibration) trial."""
    text = f" {path.as_posix().lower()} "
    return any(word in text for word in _STATIC_WORDS)


@dataclass
class SubjectStatic:
    path: Path
    model: SubjectModel
    sample: StaticSample | None
    markers: int
    """Marker-set markers labeled in the static."""
    edits: int
    """Edits replayed from the static's OpenMotionLabel log."""
    subjects: set[str]
    """Subject names the static declares (lower-case)."""


@dataclass
class AutoLabelResult:
    command: ApplyLabels
    report: dict[str, Any]


def subject_names(trial: Trial) -> set[str]:
    """The subject names a C3D file declares (``SUBJECTS:NAMES``), lower-case."""
    return {str(n).strip().lower() for n in trial.subject_names if str(n).strip()}


_CACHE: dict[tuple[str, str, int, int, int, int], SubjectStatic | None] = {}


def _file_state(path: Path) -> tuple[int, int]:
    try:
        stat = path.stat()
    except OSError:
        return (0, 0)
    return (stat.st_mtime_ns, stat.st_size)


def load_subject_static(
    path: Path, markerset: MarkerSet, *, min_markers: int = 12, subjects: set[str] | None = None
) -> SubjectStatic | None:
    """The subject's geometry from a labeled static at ``path`` (see :func:`_load_static`);
    remembered until the file or its edit log changes."""
    key = (str(Path(path).resolve()), markerset.name, *_file_state(path),
           *_file_state(log_path_for(path)))  # fmt: skip
    if key not in _CACHE:
        if len(_CACHE) > 64:
            _CACHE.clear()
        _CACHE[key] = _load_static(path, markerset)
    static = _CACHE[key]
    if static is None or static.markers < min_markers:
        return None
    if subjects and static.subjects and not subjects & static.subjects:
        return None  # another subject's static
    return static


def _load_static(path: Path, markerset: MarkerSet) -> SubjectStatic | None:
    """The subject's geometry from the static at ``path`` (labels from the file, or from its
    edit log when it was labeled here), or None if the file is not a still trial with
    marker-set markers labeled. ``load_subject_static`` then also checks how many markers are
    labeled, and that the static declares the same subject as the trial (when both declare
    one)."""
    log = log_path_for(path)
    project: ProjectLog | None = None
    source = path
    if log.is_file():
        try:
            project = ProjectLog.read(log)
            source = find_source(project, log)
        except (OSError, ValueError, KeyError, FileNotFoundError):
            project, source = None, path
    try:
        trial = read_c3d(source)
    except (OSError, RuntimeError, ValueError):
        return None
    if typical_speed(trial.points, trial.point_rate) > STATIC_SPEED:
        return None
    declared = subject_names(trial)
    edits = 0
    if project is not None and project.commands:
        state = LabelingState.from_trial(
            trial, markerset.marker_names, keep_file_labels=project.keep_file_labels
        )
        try:
            replay(project, state)
        except Exception:  # a log that no longer applies: use the file as it is
            state = None  # type: ignore[assignment]
        if state is not None:
            trial = state.to_trial(unlabeled="drop")
            edits = len(project.commands)
    model = model_from_static(trial, markerset, f"static {path.name}")
    if model is None:
        return None
    markers = int(model.known_mask.sum())
    sample = static_sample(trial, markerset, path.name)
    return SubjectStatic(path, model, sample, markers, edits, declared)


def find_subject_static(
    trial_path: Path, markerset: MarkerSet, *, limit: int = 12, subjects: set[str] | None = None
) -> SubjectStatic | None:
    """A labeled static of the same session as ``trial_path``, of the same subject
    (``subjects``: the names the trial declares), the most completely labeled one. Files named
    like a static are looked at first.

    The static is looked for in the trial's folder. Only when no file there is named like a
    static are sibling folders searched too: a Vicon Nexus session keeps its static in
    ``Calibration`` next to ``gait``, while in ``<subject>/<session>/`` folders (as uploads
    store them) the siblings are the subject's other sessions, whose statics don't fit."""
    trial_path = Path(trial_path)
    folder = trial_path.parent

    def files_in(place: Path) -> list[Path]:
        try:
            files = sorted(place.glob("*.c3d")) + sorted(place.glob("*.C3D"))
        except OSError:
            return []
        return [f for f in files if f.resolve() != trial_path.resolve()]

    candidates = files_in(folder)
    if folder.parent.is_dir() and not any(looks_like_static_name(Path(f.name)) for f in candidates):
        for place in sorted(p for p in folder.parent.iterdir() if p.is_dir() and p != folder):
            candidates += files_in(place)

    def rank(path: Path) -> tuple[int, int, float]:
        try:
            changed = path.stat().st_mtime
        except OSError:
            changed = 0.0
        return (
            0 if looks_like_static_name(path) else 1,
            0 if path.parent == folder else 1,
            -changed,
        )

    # Files named like a static are read first; others only if none of those is one (reading
    # a C3D costs time, and a session folder is mostly walking trials).
    ordered = sorted(dict.fromkeys(candidates), key=rank)
    for group in (
        [p for p in ordered if looks_like_static_name(p)],
        [p for p in ordered if not looks_like_static_name(p)],
    ):
        found: list[tuple[tuple[int, int, int, int, float], SubjectStatic]] = []
        for path in group[:limit]:
            try:
                info = read_c3d_info(path)
            except (OSError, RuntimeError, ValueError):
                continue
            if info.n_markers < 12 and not log_path_for(path).is_file():
                continue  # not labeled in the file, and never opened here
            static = load_subject_static(path, markerset, subjects=subjects)
            if static is not None:
                here = 0 if path.parent == folder else 1
                found.append(((here, -static.markers, *rank(path)), static))
        if found:
            # A static in the trial's own folder wins over the siblings' (other sessions, in
            # <subject>/<session>/ folders); then the most completely labeled one (a session
            # may keep a half-labeled try).
            return min(found, key=lambda item: item[0])[1]
    return None


def autolabel(
    state: LabelingState,
    markerset: MarkerSet,
    key: str = "",
    *,
    mode: Mode = "keep",
    path: Path | None = None,
    static: Path | None = None,
    search: bool = True,
    avoid_heading: float | None = None,
    template: StaticTemplate | None = None,
    options: DynamicOptions | None = None,
) -> AutoLabelResult:
    """Auto-label ``state``: a still trial as a static, a moving one with the subject's static.

    ``static`` names the subject's labeled static; without it, one is looked for next to
    ``path`` (the trial's file) when ``search`` is on. Nothing changes until the returned
    command is executed.
    """
    trial = state.trial
    speed = typical_speed(state.points, trial.point_rate)
    base = template or load_template(markerset, key)
    height = subject_height(processing_parameters(trial))
    if speed <= STATIC_SPEED:
        result = autolabel_static(
            state,
            markerset,
            base,
            mode=mode,
            height=height,
            options=FitOptions(avoid_heading=avoid_heading),
        )
        return AutoLabelResult(result.command, {"kind": "static", **result.report})
    subject = None
    if static is not None:
        subject = load_subject_static(Path(static), markerset)
        if subject is None:
            raise ValueError(f"{Path(static).name} is not a labeled static trial")
    elif search and path is not None:
        subject = find_subject_static(Path(path), markerset, subjects=subject_names(trial))
    seeds = base
    if subject is not None and subject.sample is not None:
        seeds = subject_template(base, subject.sample)
        height = height or subject.sample.height
    dynamic = autolabel_dynamic(
        state,
        markerset,
        seeds,
        mode=mode,
        model=subject.model if subject is not None else None,
        height=height,
        options=options,
    )
    report = {
        **dynamic.report,
        "static": subject.path.name if subject is not None else None,
        "static_path": str(subject.path) if subject is not None else None,
        "static_edits": subject.edits if subject is not None else 0,
        "speed": round(speed),
    }
    if subject is None:
        report["warnings"] = [
            "no labeled static of this subject was found next to the trial: label the "
            "session's static first for much better results",
            *[w for w in report["warnings"] if not w.startswith("no labeled static")],
        ]
    return AutoLabelResult(dynamic.command, report)
