"""Read and write C3D files without losing information.

:func:`read_c3d` turns a C3D file into a :class:`Trial`: marker coordinates as a
``(frames, channels, 3)`` float32 array with NaN for missing samples, plus the labels,
residuals, camera masks, analogs, events and metadata the rest of OpenMotionLabel needs.

:func:`write_c3d` starts from the original file (re-opened from ``Trial.source``) and only
replaces what OpenMotionLabel changes: point data, labels, descriptions, residuals, camera
masks and, when they differ, events. Every other group and parameter (FORCE_PLATFORM,
PROCESSING, ANALYSIS, MANUFACTURER, ...) and the analog data are written back untouched.

Gap convention (checked on Vicon Nexus exports): a sample is missing when its residual is
negative, its coordinates are not finite, or all three coordinates are exactly zero. Valid
Nexus samples carry residual 0, so a residual of 0 does not mean "interpolated" on input.
Missing samples are written with coordinates 0 and residual -1, as the C3D standard asks.
"""

from __future__ import annotations

import copy
import math
import os
import struct
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal

import ezc3d
import numpy as np
from ezc3d import ezc3d as _swig  # parameter type constants (INT, FLOAT, CHAR)
from numpy.typing import NDArray

__all__ = [
    "KNOWN_MODEL_OUTPUTS",
    "MODEL_OUTPUT_PARAMETERS",
    "ChannelKind",
    "Event",
    "Trial",
    "classify_labels",
    "diff_trials",
    "read_c3d",
    "strip_prefix",
    "write_c3d",
]

#: POINT parameters in which Vicon / Plug-in Gait list the labels of model outputs.
MODEL_OUTPUT_PARAMETERS = ("ANGLES", "FORCES", "MOMENTS", "POWERS", "SCALARS", "REACTIONS")
#: Model outputs that are not listed in any POINT parameter.
KNOWN_MODEL_OUTPUTS = frozenset(
    {"CentreOfMass", "CentreOfMassFloor", "CenterOfMass", "CenterOfMassFloor"}
)
#: Plug-in Gait writes each segment as four points: origin, anterior, lateral, proximal.
_BONE_AXES = "OALP"
#: C3D stores which of up to 7 cameras saw a point in the high byte of the residual word.
_N_CAMERA_BITS = 7
#: Parameters that ezc3d manages itself and that legitimately change on every write.
_WRITER_MANAGED = {("POINT", "DATA_START")}
_WRITER_ADDED_GROUPS = {"ROTATION", "EZC3D"}

PrefixMode = Literal["auto", "none", "subject"]
EventMode = Literal["auto", "always", "never"]


class ChannelKind(IntEnum):
    """What a C3D point channel holds."""

    MARKER = 0
    UNLABELED = 1
    MODEL_OUTPUT = 2


@dataclass(frozen=True)
class Event:
    """A C3D event such as a left foot strike."""

    label: str
    context: str
    time: float
    """Seconds, as stored in EVENT:TIMES (minutes * 60 + seconds)."""
    subject: str = ""
    description: str = ""
    icon_id: int = 0
    generic_flag: int = 0

    def frame(self, rate: float) -> int:
        """1-based C3D frame number (Vicon convention: time = (frame - 1) / rate)."""
        return math.floor(self.time * rate + 0.5) + 1


@dataclass(eq=False)
class Trial:
    """One C3D recording, ready for labeling.

    Point arrays are indexed ``[frame, channel]``. ``labels`` have any subject prefix
    (``"Subject:LASI"``) removed; the prefix policy is kept in ``label_prefixes`` and
    ``uses_prefixes`` so it can be re-applied on writing.
    """

    points: NDArray[np.float32]
    """(F, C, 3) coordinates in ``point_units``; NaN where the sample is missing."""
    residuals: NDArray[np.float32]
    """(F, C) residuals; -1 where the sample is missing."""
    camera_masks: NDArray[np.uint8]
    """(F, C) bit masks of the cameras (up to 7) that saw each sample."""
    labels: list[str]
    descriptions: list[str]
    kinds: NDArray[np.int8]
    """(C,) :class:`ChannelKind` of each channel."""
    point_rate: float
    first_frame: int = 1
    """1-based C3D frame number of the first sample."""
    analogs: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 0)))
    """(A, F * analog_rate / point_rate) analog signals, as scaled by ezc3d."""
    analog_labels: list[str] = field(default_factory=list)
    analog_rate: float = 0.0
    events: list[Event] = field(default_factory=list)
    subject_names: list[str] = field(default_factory=list)
    label_prefixes: list[str] = field(default_factory=list)
    uses_prefixes: bool = False
    point_units: str = "mm"
    source: Path | None = None
    """File the trial was read from."""
    parameters: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    """Snapshot of every parameter value in the source file, ``{group: {name: value}}``."""
    _template: Any = field(default=None, repr=False)
    """The ezc3d container read from ``source``; deep-copied as the template when writing."""

    def __post_init__(self) -> None:
        n_frames, n_channels = self.points.shape[:2]
        if self.points.ndim != 3 or self.points.shape[2] != 3:
            raise ValueError(f"points must be (frames, channels, 3), got {self.points.shape}")
        for name in ("residuals", "camera_masks"):
            arr = getattr(self, name)
            if arr.shape != (n_frames, n_channels):
                raise ValueError(f"{name} must be {(n_frames, n_channels)}, got {arr.shape}")
        for name in ("labels", "descriptions"):
            if len(getattr(self, name)) != n_channels:
                raise ValueError(f"{name} must have {n_channels} entries")
        if self.kinds.shape != (n_channels,):
            raise ValueError(f"kinds must be ({n_channels},), got {self.kinds.shape}")

    @property
    def n_frames(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.points.shape[1])

    @property
    def last_frame(self) -> int:
        """1-based C3D frame number of the last sample."""
        return self.first_frame + self.n_frames - 1

    @property
    def duration(self) -> float:
        """Seconds between the first and the last sample."""
        return (self.n_frames - 1) / self.point_rate if self.n_frames else 0.0

    @property
    def valid(self) -> NDArray[np.bool_]:
        """(F, C) True where a sample is present."""
        return ~np.isnan(self.points[..., 0])

    def channels_of(self, *kinds: ChannelKind) -> NDArray[np.intp]:
        """Indices of the channels whose kind is one of ``kinds``."""
        return np.flatnonzero(np.isin(self.kinds, [int(k) for k in kinds]))

    def frame_index(self, frame_number: int) -> int:
        """Array index of a 1-based C3D frame number."""
        return frame_number - self.first_frame

    def event_index(self, event: Event) -> int:
        """Array index of the frame an event falls on."""
        return self.frame_index(event.frame(self.point_rate))

    def replace_points(
        self,
        points: NDArray[np.float32],
        labels: Sequence[str],
        *,
        residuals: NDArray[np.float32] | None = None,
        camera_masks: NDArray[np.uint8] | None = None,
        descriptions: Sequence[str] | None = None,
        kinds: NDArray[np.int8] | None = None,
        events: Sequence[Event] | None = None,
    ) -> Trial:
        """A new trial with different point channels and the same everything else.

        Missing residuals default to 0 for present samples, camera masks to 0, descriptions
        to empty strings and kinds to :func:`classify_labels` of the new labels.
        """
        points = np.asarray(points, dtype=np.float32)
        n_frames, n_channels = points.shape[:2]
        missing = np.isnan(points).any(axis=2)
        if residuals is None:
            residuals = np.zeros((n_frames, n_channels), dtype=np.float32)
        residuals = np.where(missing, np.float32(-1), residuals).astype(np.float32)
        if camera_masks is None:
            camera_masks = np.zeros((n_frames, n_channels), dtype=np.uint8)
        labels = list(labels)
        if kinds is None:
            kinds = classify_labels(labels, self._model_output_names())
        return Trial(
            points=points,
            residuals=residuals,
            camera_masks=np.where(missing, 0, camera_masks).astype(np.uint8),
            labels=labels,
            descriptions=list(descriptions) if descriptions is not None else [""] * n_channels,
            kinds=np.asarray(kinds, dtype=np.int8),
            point_rate=self.point_rate,
            first_frame=self.first_frame,
            analogs=self.analogs,
            analog_labels=list(self.analog_labels),
            analog_rate=self.analog_rate,
            events=list(self.events if events is None else events),
            subject_names=list(self.subject_names),
            label_prefixes=list(self.label_prefixes),
            uses_prefixes=self.uses_prefixes,
            point_units=self.point_units,
            source=self.source,
            parameters=self.parameters,
            _template=self._template,
        )

    def _model_output_names(self) -> set[str]:
        point = self.parameters.get("POINT", {})
        return {
            strip_prefix(str(v), self.label_prefixes)
            for key in MODEL_OUTPUT_PARAMETERS
            for v in _as_list(point.get(key, []))
        }


# --------------------------------------------------------------------------- labels


def strip_prefix(label: str, prefixes: Iterable[str] = ()) -> str:
    """Remove a subject prefix: ``"S073:LASI" -> "LASI"``."""
    label = label.strip()
    for prefix in prefixes:
        if prefix and label.startswith(prefix):
            return label[len(prefix) :]
    if ":" in label:
        return label.rsplit(":", 1)[1]
    return label


def classify_labels(labels: Sequence[str], model_outputs: Iterable[str] = ()) -> NDArray[np.int8]:
    """:class:`ChannelKind` of each (prefix-free) label.

    Unlabeled: empty or ``*N``. Model output: listed in a POINT model-output parameter, a
    known model output, or part of a complete Plug-in Gait segment quartet (``PELO``,
    ``PELA``, ``PELL``, ``PELP``). Everything else is a marker.
    """
    model = set(model_outputs) | KNOWN_MODEL_OUTPUTS
    names = set(labels)
    kinds = np.empty(len(labels), dtype=np.int8)
    for i, label in enumerate(labels):
        if not label or label.startswith("*"):
            kinds[i] = ChannelKind.UNLABELED
        elif label in model or _is_bone_point(label, names):
            kinds[i] = ChannelKind.MODEL_OUTPUT
        else:
            kinds[i] = ChannelKind.MARKER
    return kinds


def _is_bone_point(label: str, names: set[str]) -> bool:
    return (
        len(label) == 4
        and label[3] in _BONE_AXES
        and all(label[:3] + axis in names for axis in _BONE_AXES)
    )


# --------------------------------------------------------------------------- reading


def read_c3d(path: str | os.PathLike[str]) -> Trial:
    """Read a C3D file into a :class:`Trial`."""
    path = Path(path)
    c = ezc3d.c3d(str(path))
    return _trial_from_ezc3d(c, source=path)


def _trial_from_ezc3d(c: Any, source: Path | None) -> Trial:
    params = c["parameters"]
    point = params["POINT"]
    data = c["data"]

    xyz = np.asarray(data["points"], dtype=np.float64)[:3]  # (3, C, F)
    n_channels, n_frames = int(xyz.shape[1]), int(xyz.shape[2])
    points = np.ascontiguousarray(xyz.transpose(2, 1, 0), dtype=np.float32)

    meta = data.get("meta_points", {})
    residuals = np.zeros((n_frames, n_channels), dtype=np.float32)
    if "residuals" in meta and np.asarray(meta["residuals"]).size:
        residuals = np.asarray(meta["residuals"], dtype=np.float32)[0].T.copy()
    masks = np.zeros((n_frames, n_channels), dtype=np.uint8)
    if "camera_masks" in meta and np.asarray(meta["camera_masks"]).size:
        masks = _pack_masks(np.asarray(meta["camera_masks"], dtype=bool))

    missing = ~np.isfinite(points).all(axis=2) | (residuals < 0) | (points == 0).all(axis=2)
    points[missing] = np.nan
    residuals[missing] = -1.0
    masks[missing] = 0

    prefixes = _strings(params, "SUBJECTS", "LABEL_PREFIXES")
    labels = [strip_prefix(lab, prefixes) for lab in _joined_strings(point, "LABELS", n_channels)]
    descriptions = _joined_strings(point, "DESCRIPTIONS", n_channels)
    model_names = {
        strip_prefix(v, prefixes)
        for key in MODEL_OUTPUT_PARAMETERS
        for v in _strings(params, "POINT", key)
    }

    analog_data = np.asarray(data["analogs"], dtype=np.float64)
    if analog_data.ndim == 3 and analog_data.shape[1] > 0:
        analogs = np.ascontiguousarray(analog_data[0])
    else:
        analogs = np.zeros((0, analog_data.shape[-1] if analog_data.ndim == 3 else 0))
    analog_rate = _first_number(params, "ANALOG", "RATE", 0.0) if analogs.shape[0] else 0.0

    units = _strings(params, "POINT", "UNITS")
    return Trial(
        points=points,
        residuals=residuals,
        camera_masks=masks,
        labels=labels,
        descriptions=descriptions,
        kinds=classify_labels(labels, model_names),
        point_rate=_first_number(params, "POINT", "RATE", 0.0),
        first_frame=int(c["header"]["points"]["first_frame"]) + 1,
        analogs=analogs,
        analog_labels=_joined_strings(params.get("ANALOG", {}), "LABELS", analogs.shape[0]),
        analog_rate=analog_rate,
        events=_read_events(params.get("EVENT")),
        subject_names=_strings(params, "SUBJECTS", "NAMES"),
        label_prefixes=prefixes,
        uses_prefixes=bool(_first_number(params, "SUBJECTS", "USES_PREFIXES", 0.0)),
        point_units=units[0] if units else "mm",
        source=source,
        parameters=_snapshot(params),
        _template=c,
    )


def _snapshot(params: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for group, content in params.items():
        if group.startswith("__") or not isinstance(content, Mapping):
            continue
        out[group] = {
            name: _copy_value(p["value"])
            for name, p in content.items()
            if not name.startswith("__") and isinstance(p, Mapping) and "value" in p
        }
    return out


def _copy_value(value: Any) -> Any:
    return (
        value.copy()
        if isinstance(value, np.ndarray)
        else list(value)
        if isinstance(value, list)
        else value
    )


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, np.ndarray):
        return list(value.ravel())
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _strings(params: Mapping[str, Any], group: str, name: str) -> list[str]:
    try:
        value = params[group][name]["value"]
    except (KeyError, TypeError):
        return []
    return [str(v).strip() for v in _as_list(value)]


def _first_number(params: Mapping[str, Any], group: str, name: str, default: float) -> float:
    try:
        values = _as_list(params[group][name]["value"])
    except (KeyError, TypeError):
        return default
    return float(values[0]) if values else default


def _joined_strings(group: Mapping[str, Any], base: str, n: int) -> list[str]:
    """Concatenate ``base``, ``base2``, ``base3``, ... (how C3D stores more than 255 entries)."""
    values: list[str] = []
    key, index = base, 1
    while key in group and isinstance(group[key], Mapping):
        values.extend(str(v).strip() for v in _as_list(group[key].get("value", [])))
        index += 1
        key = f"{base}{index}"
    values += [""] * max(0, n - len(values))
    return values[:n]


def _read_events(group: Mapping[str, Any] | None) -> list[Event]:
    if not group or "TIMES" not in group:
        return []
    times = np.asarray(group["TIMES"]["value"], dtype=np.float64)
    if times.size == 0:
        return []
    times = times.reshape(2, -1)
    n = times.shape[1]
    if "USED" in group:
        n = min(n, int(_as_list(group["USED"]["value"])[0]))

    def column(name: str, default: Any) -> list[Any]:
        values = _as_list(group[name]["value"]) if name in group else []
        return values + [default] * max(0, n - len(values))

    labels, contexts = column("LABELS", ""), column("CONTEXTS", "")
    subjects, descriptions = column("SUBJECTS", ""), column("DESCRIPTIONS", "")
    icons, flags = column("ICON_IDS", 0), column("GENERIC_FLAGS", 0)
    return [
        Event(
            label=str(labels[i]).strip(),
            context=str(contexts[i]).strip(),
            time=float(times[0, i] * 60.0 + times[1, i]),
            subject=str(subjects[i]).strip(),
            description=str(descriptions[i]).strip(),
            icon_id=int(icons[i]),
            generic_flag=int(flags[i]),
        )
        for i in range(n)
    ]


def _pack_masks(masks: NDArray[np.bool_]) -> NDArray[np.uint8]:
    """(7, C, F) booleans -> (F, C) bit masks."""
    bits = masks[:_N_CAMERA_BITS].astype(np.uint8)
    weights = (1 << np.arange(bits.shape[0], dtype=np.uint8))[:, None, None]
    return np.ascontiguousarray((bits * weights).sum(axis=0, dtype=np.uint8).T)


def _unpack_masks(packed: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """(F, C) bit masks -> (7, C, F) booleans."""
    bits = (packed[None, :, :] >> np.arange(_N_CAMERA_BITS, dtype=np.uint8)[:, None, None]) & 1
    return np.ascontiguousarray(bits.astype(bool).transpose(0, 2, 1))


# --------------------------------------------------------------------------- writing


def write_c3d(
    trial: Trial,
    path: str | os.PathLike[str],
    *,
    prefixes: PrefixMode = "auto",
    events: EventMode = "auto",
) -> Path:
    """Write ``trial`` to ``path`` atomically and return the path.

    ``prefixes``: ``"auto"`` re-applies the subject prefix if the source used one,
    ``"subject"`` always adds it, ``"none"`` writes bare labels.
    ``events``: ``"auto"`` rewrites the EVENT group only when ``trial.events`` differ from
    the template's; ``"always"`` and ``"never"`` force the choice.
    """
    path = Path(path)
    c = _template_for(trial)
    _write_points(c, trial, prefixes)
    scale = _normalise_point_scale(c)
    if events == "always" or (
        events == "auto" and _read_events(c["parameters"].get("EVENT")) != list(trial.events)
    ):
        _write_events(c, trial.events)

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(suffix=".c3d", prefix=f".{path.stem}-", dir=path.parent)
    os.close(fd)
    try:
        c.write(tmp_name)
        _patch_header_scale(Path(tmp_name), scale)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return path


def _normalise_point_scale(c: Any) -> float:
    """Make POINT:SCALE negative (ezc3d always writes float data) and return it.

    ezc3d encodes residuals with |POINT:SCALE| as the resolution, so the original magnitude
    is kept (Vicon uses -0.01 or -0.1); only a positive or zero value is changed.
    """
    entry = c["parameters"]["POINT"].get("SCALE")
    values = _as_list(entry["value"]) if entry is not None else []
    scale = float(values[0]) if values else -1.0
    if scale >= 0:
        scale = -abs(scale) if scale else -1.0
        if entry is not None:
            entry["value"] = np.array([scale])
        else:
            c.add_parameter("POINT", "SCALE", [scale])
    return scale


def _patch_header_scale(path: Path, scale: float) -> None:
    """Write ``scale`` into the file header so it matches POINT:SCALE.

    ezc3d always writes -1.0 in the header while copying POINT:SCALE from the template;
    readers that trust the header would then refuse the file or misread residuals.
    The header scale factor is the float at byte offset 12 (C3D header words 7-8).
    """
    with open(path, "r+b") as f:
        header = f.read(512)
        if len(header) < 512 or header[1] != 0x50:
            return
        f.seek((header[0] - 1) * 512)
        parameter_header = f.read(4)
        if len(parameter_header) < 4:
            return
        processor = parameter_header[3]
        if processor == 84:  # Intel (little-endian IEEE)
            fmt = "<f"
        elif processor == 86:  # MIPS (big-endian IEEE)
            fmt = ">f"
        else:  # DEC floats are not IEEE; leave the header untouched
            return
        f.seek(12)
        f.write(struct.pack(fmt, scale))


def _template_for(trial: Trial) -> Any:
    if trial._template is not None:
        return copy.deepcopy(trial._template)
    if trial.source is not None and trial.source.exists():
        return ezc3d.c3d(str(trial.source))
    return _new_c3d(trial)


def _set_int(c: Any, group: str, name: str, values: Sequence[int]) -> None:
    """Create or overwrite a parameter stored as C3D INT, as Vicon does.

    ``ezc3d.c3d.add_parameter`` stores Python integers as REAL, which other readers reject
    for parameters such as TRIAL:ACTUAL_START_FIELD, so the type is set explicitly.
    """
    c.add_parameter(group, name, [0.0])
    entry = c["parameters"][group][name]
    entry["type"] = _swig.INT
    entry["value"] = np.asarray([int(v) for v in values], dtype=int)


def _new_c3d(trial: Trial) -> Any:
    """A C3D container for a trial that has no source file (built in memory)."""
    c = ezc3d.c3d()
    c["header"]["points"]["first_frame"] = trial.first_frame - 1
    c["parameters"]["POINT"]["RATE"]["value"] = [float(trial.point_rate)]
    c.add_parameter("POINT", "UNITS", [trial.point_units])
    if trial.analogs.shape[0]:
        c["parameters"]["ANALOG"]["RATE"]["value"] = [float(trial.analog_rate)]
        c["parameters"]["ANALOG"]["LABELS"]["value"] = list(trial.analog_labels)
        c["data"]["analogs"] = trial.analogs[np.newaxis].astype(np.float64)
    _set_int(c, "TRIAL", "ACTUAL_START_FIELD", [trial.first_frame, 0])
    _set_int(c, "TRIAL", "ACTUAL_END_FIELD", [trial.last_frame, 0])
    if trial.subject_names:
        _set_int(c, "SUBJECTS", "USED", [len(trial.subject_names)])
        c.add_parameter("SUBJECTS", "NAMES", list(trial.subject_names))
        c.add_parameter("SUBJECTS", "LABEL_PREFIXES", list(trial.label_prefixes) or [""])
        _set_int(c, "SUBJECTS", "USES_PREFIXES", [int(trial.uses_prefixes)])
    if trial.events:
        _write_events(c, trial.events)
    # The subject's measurements (Height, Bodymass, ...), where Vicon Nexus keeps them.
    for name, value in trial.parameters.get("PROCESSING", {}).items():
        values = _as_list(value)
        if values and all(isinstance(v, (int, float, np.number)) for v in values):
            c.add_parameter("PROCESSING", str(name), [float(v) for v in values])
    return c


def _labels_for_writing(trial: Trial, mode: PrefixMode) -> list[str]:
    use = mode == "subject" or (mode == "auto" and trial.uses_prefixes)
    if not use:
        return list(trial.labels)
    prefix = next((p for p in trial.label_prefixes if p), "")
    if not prefix and trial.subject_names:
        prefix = f"{trial.subject_names[0]}:"
    return [
        f"{prefix}{label}" if kind != ChannelKind.UNLABELED else label
        for label, kind in zip(trial.labels, trial.kinds, strict=True)
    ]


def _write_points(c: Any, trial: Trial, prefixes: PrefixMode) -> None:
    missing = np.isnan(trial.points).any(axis=2)
    xyz = np.where(missing[..., None], 0.0, trial.points).astype(np.float64)
    points = np.ones((4, trial.n_channels, trial.n_frames))
    points[:3] = xyz.transpose(2, 1, 0)
    residuals = np.where(missing, -1.0, trial.residuals).astype(np.float64)
    masks = _unpack_masks(np.where(missing, 0, trial.camera_masks).astype(np.uint8))

    c["data"]["points"] = points
    c["data"]["meta_points"]["residuals"] = residuals.T[np.newaxis]
    c["data"]["meta_points"]["camera_masks"] = masks

    labels = _labels_for_writing(trial, prefixes)
    _set_string_list(c, "POINT", "LABELS", labels)  # ezc3d splits >255 labels itself
    _set_string_list(c, "POINT", "DESCRIPTIONS", list(trial.descriptions), chunk=True)

    # Keep the model-output lists consistent with the channels that are actually written.
    present = set(trial.labels)
    original_point = trial.parameters.get("POINT", {})
    for key in MODEL_OUTPUT_PARAMETERS:
        if key not in original_point:
            continue
        original = [str(v).strip() for v in _as_list(original_point[key])]
        kept = [v for v in original if strip_prefix(v, trial.label_prefixes) in present]
        if kept == original:
            continue
        if kept:
            c.add_parameter("POINT", key, kept)
        else:
            del c["parameters"]["POINT"][key]

    if prefixes == "subject" or (prefixes == "none" and trial.uses_prefixes):
        subjects = c["parameters"].get("SUBJECTS")
        if subjects is not None and "USES_PREFIXES" in subjects:
            _set_int(c, "SUBJECTS", "USES_PREFIXES", [1 if prefixes == "subject" else 0])


_MAX_PARAMETER_ENTRIES = 255


def _set_string_list(
    c: Any, group: str, base: str, values: list[str], *, chunk: bool = False
) -> None:
    """Set a string-list parameter, replacing any ``base2``, ``base3``... continuation.

    ``chunk=False`` leaves splitting to ezc3d (it does so for POINT:LABELS). ``chunk=True``
    splits into blocks of 255 here, because a single parameter may not hold more.
    Known ezc3d 1.7.2 limitation: for more than 255 points it rewrites the first block of
    POINT:DESCRIPTIONS as empty strings; the following blocks are kept.
    """
    content = c["parameters"][group]
    index = 2
    while f"{base}{index}" in content:
        del content[f"{base}{index}"]
        index += 1
    blocks = [values]
    if chunk and len(values) > _MAX_PARAMETER_ENTRIES:
        n = _MAX_PARAMETER_ENTRIES
        blocks = [values[i : i + n] for i in range(0, len(values), n)]
    if base in content:
        content[base]["value"] = blocks[0]
    else:
        c.add_parameter(group, base, blocks[0])
    for i, block in enumerate(blocks[1:], start=2):
        c.add_parameter(group, f"{base}{i}", block)


def _write_events(c: Any, events: Sequence[Event]) -> None:
    n = len(events)
    _set_int(c, "EVENT", "USED", [n])
    c.add_parameter("EVENT", "CONTEXTS", [e.context for e in events])
    c.add_parameter("EVENT", "LABELS", [e.label for e in events])
    c.add_parameter("EVENT", "DESCRIPTIONS", [e.description for e in events])
    c.add_parameter("EVENT", "SUBJECTS", [e.subject for e in events])
    _set_int(c, "EVENT", "ICON_IDS", [e.icon_id for e in events])
    _set_int(c, "EVENT", "GENERIC_FLAGS", [e.generic_flag for e in events])
    times = np.zeros((2, n))
    times[1] = [e.time for e in events]
    c.add_parameter("EVENT", "TIMES", times)


# --------------------------------------------------------------------------- comparing


def diff_trials(a: Trial, b: Trial, *, atol: float = 1e-4) -> list[str]:
    """Human-readable differences between two trials (empty when they match).

    Points are compared within ``atol`` (in point units) and must be missing at the same
    samples; analogs are compared to float32 precision; every parameter is compared except
    those ezc3d manages itself when writing.
    """
    out: list[str] = []
    if a.points.shape != b.points.shape:
        return [f"point array shape {a.points.shape} != {b.points.shape}"]
    if a.labels != b.labels:
        changed = [i for i, (x, y) in enumerate(zip(a.labels, b.labels, strict=True)) if x != y]
        out.append(f"{len(changed)} labels differ, first at channel {changed[0]}")
    if not np.array_equal(a.kinds, b.kinds):
        out.append("channel kinds differ")
    va, vb = a.valid, b.valid
    if not np.array_equal(va, vb):
        out.append(f"missing-sample masks differ at {int((va != vb).sum())} samples")
    both = va & vb
    if both.any():
        worst = float(np.abs(a.points[both] - b.points[both]).max())
        if worst > atol:
            out.append(f"points differ by up to {worst:.3g} {a.point_units}")
        if not np.allclose(a.residuals[both], b.residuals[both], atol=1e-3):
            out.append("residuals differ")
    if not np.array_equal(a.camera_masks, b.camera_masks):
        out.append("camera masks differ")
    if (a.point_rate, a.first_frame) != (b.point_rate, b.first_frame):
        out.append(
            f"rate/first frame {(a.point_rate, a.first_frame)} != {(b.point_rate, b.first_frame)}"
        )
    if a.analogs.shape != b.analogs.shape:
        out.append(f"analog shape {a.analogs.shape} != {b.analogs.shape}")
    elif a.analogs.size:
        scale = max(1.0, float(np.abs(a.analogs).max()))
        if not np.allclose(a.analogs, b.analogs, atol=1e-6 * scale, rtol=1e-6):
            out.append(f"analogs differ by up to {float(np.abs(a.analogs - b.analogs).max()):.3g}")
    if a.analog_labels != b.analog_labels or a.analog_rate != b.analog_rate:
        out.append("analog labels or rate differ")
    if len(a.events) != len(b.events) or any(
        (x.label, x.context, x.subject) != (y.label, y.context, y.subject)
        or abs(x.time - y.time) > 1e-4
        for x, y in zip(a.events, b.events, strict=False)
    ):
        out.append("events differ")
    out += _diff_parameters(a.parameters, b.parameters)
    return out


def _diff_parameters(
    a: Mapping[str, Mapping[str, Any]], b: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    out: list[str] = []
    for group in sorted(set(a) | set(b)):
        if group in _WRITER_ADDED_GROUPS:
            continue
        ga, gb = a.get(group, {}), b.get(group, {})
        for name in sorted(set(ga) | set(gb)):
            if (group, name) in _WRITER_MANAGED:
                continue
            if name not in ga or name not in gb:
                out.append(
                    f"parameter {group}:{name} only in {'first' if name in ga else 'second'}"
                )
            elif not _same_value(ga[name], gb[name]):
                out.append(f"parameter {group}:{name} differs")
    return out


def _same_value(x: Any, y: Any) -> bool:
    ax, ay = (
        np.asarray(_as_list(x) if not isinstance(x, np.ndarray) else x),
        np.asarray(_as_list(y) if not isinstance(y, np.ndarray) else y),
    )
    if ax.shape != ay.shape:
        return False
    if ax.dtype.kind in "fiub" and ay.dtype.kind in "fiub":
        return bool(
            np.allclose(ax.astype(float), ay.astype(float), rtol=1e-6, atol=1e-6, equal_nan=True)
        )
    return [str(v).strip() for v in ax.ravel()] == [str(v).strip() for v in ay.ravel()]
