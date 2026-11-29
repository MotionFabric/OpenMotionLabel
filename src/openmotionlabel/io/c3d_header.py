"""Read a C3D file's header and parameters only, without the sample data.

This reads the 512-byte header and the parameter blocks (a few kilobytes) instead of the whole
recording, so a folder of hundreds of trials can be summarised in well under a second.
It follows the C3D specification: Intel and MIPS files are IEEE floats (little- and
big-endian), DEC files use VAX floats.
"""

from __future__ import annotations

import struct
from collections import Counter
from dataclasses import dataclass, field
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from openmotionlabel.io.c3d_io import (
    MODEL_OUTPUT_PARAMETERS,
    ChannelKind,
    classify_labels,
    strip_prefix,
)

__all__ = ["C3DFormatError", "C3DInfo", "read_c3d_info", "read_c3d_parameters"]

_INTEL, _DEC, _MIPS = 84, 85, 86
_PROCESSORS = {_INTEL: "intel", _DEC: "dec", _MIPS: "mips"}


class C3DFormatError(ValueError):
    """The file is not a C3D file, or its parameter section is damaged."""


@dataclass(frozen=True)
class C3DInfo:
    """What a C3D file contains, from its header and parameters."""

    path: Path
    processor: str
    points: int
    frames: int
    first_frame: int
    """1-based C3D frame number of the first sample."""
    last_frame: int
    point_rate: float
    analog_channels: int
    analog_rate: float
    labels: list[str] = field(default_factory=list)
    """Point labels without subject prefixes."""
    kinds: list[int] = field(default_factory=list)
    events: int = 0
    event_summary: dict[str, int] = field(default_factory=dict)
    subjects: list[str] = field(default_factory=list)
    marker_sets: list[str] = field(default_factory=list)
    force_plates: int = 0
    force_plate_types: list[int] = field(default_factory=list)

    @property
    def n_markers(self) -> int:
        return sum(k == ChannelKind.MARKER for k in self.kinds)

    @property
    def n_unlabeled(self) -> int:
        return sum(k == ChannelKind.UNLABELED for k in self.kinds)

    @property
    def n_model_outputs(self) -> int:
        return sum(k == ChannelKind.MODEL_OUTPUT for k in self.kinds)

    @property
    def status(self) -> str:
        """``empty``, ``unlabeled``, ``partial`` (some ``*N`` left) or ``labeled``."""
        if not self.n_markers and not self.n_unlabeled:
            return "empty"
        if not self.n_markers:
            return "unlabeled"
        return "partial" if self.n_unlabeled else "labeled"

    @property
    def duration(self) -> float:
        return (self.frames - 1) / self.point_rate if self.point_rate and self.frames else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "points": self.points,
            "frames": self.frames,
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "point_rate": self.point_rate,
            "duration": round(self.duration, 3),
            "analog_channels": self.analog_channels,
            "analog_rate": self.analog_rate,
            "markers": self.n_markers,
            "unlabeled": self.n_unlabeled,
            "model_outputs": self.n_model_outputs,
            "status": self.status,
            "events": self.events,
            "event_summary": self.event_summary,
            "subjects": self.subjects,
            "marker_sets": self.marker_sets,
            "force_plates": self.force_plates,
            "force_plate_types": self.force_plate_types,
        }


# --------------------------------------------------------------------------- low level


def _float(raw: bytes, processor: int) -> float:
    if processor == _MIPS:
        return float(struct.unpack(">f", raw)[0])
    if processor == _DEC:
        # VAX F floats: swap the 16-bit halves, read as IEEE, divide by 4 (exponent bias).
        return float(struct.unpack("<f", raw[2:4] + raw[0:2])[0]) / 4.0
    return float(struct.unpack("<f", raw)[0])


def _decode(dtype: int, dims: list[int], raw: bytes, processor: int) -> Any:
    endian = ">" if processor == _MIPS else "<"
    if dtype == -1:
        text = raw.decode("latin-1")
        if len(dims) <= 1:
            return [text.strip()]
        width, count = dims[0], prod(dims[1:])
        if width == 0:
            return [""] * count
        return [text[i : i + width].strip() for i in range(0, width * count, width)]
    if dtype == 1:
        values: NDArray[Any] = np.frombuffer(raw, dtype=np.int8).astype(np.int64)
    elif dtype == 2:
        values = np.frombuffer(raw, dtype=f"{endian}i2").astype(np.int64)
    elif dtype == 4:
        if processor == _DEC:
            values = np.array([_float(raw[i : i + 4], processor) for i in range(0, len(raw), 4)])
        else:
            values = np.frombuffer(raw, dtype=f"{endian}f4").astype(np.float64)
    else:
        raise C3DFormatError(f"unknown parameter type {dtype}")
    return values.reshape(dims, order="F") if dims and prod(dims) == values.size else values


def read_c3d_parameters(path: str | Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The header fields and ``{group: {parameter: value}}`` of a C3D file."""
    with open(path, "rb") as f:
        head = f.read(512)
        if len(head) < 512 or head[1] != 0x50:
            raise C3DFormatError(f"{path} is not a C3D file")
        block = head[0]
        f.seek((block - 1) * 512)
        first = f.read(4)
        if len(first) < 4:
            raise C3DFormatError("the parameter section is missing")
        processor = first[3] if first[3] in _PROCESSORS else _INTEL
        endian = ">" if processor == _MIPS else "<"
        data_start = struct.unpack(f"{endian}H", head[16:18])[0]
        n_blocks = max(first[2], data_start - block if data_start > block else 0, 1)
        f.seek((block - 1) * 512)
        section = f.read(n_blocks * 512)

    header = {
        "processor": processor,
        "points": struct.unpack(f"{endian}H", head[2:4])[0],
        "analog_per_frame": struct.unpack(f"{endian}H", head[4:6])[0],
        "first_frame": struct.unpack(f"{endian}H", head[6:8])[0],
        "last_frame": struct.unpack(f"{endian}H", head[8:10])[0],
        "scale": _float(head[12:16], processor),
        "analog_samples_per_frame": struct.unpack(f"{endian}H", head[18:20])[0],
        "frame_rate": _float(head[20:24], processor),
    }

    groups: dict[int, str] = {}
    by_group: dict[int, dict[str, Any]] = {}
    pos = 4
    while pos + 2 <= len(section):
        name_length, group_id = struct.unpack("bb", section[pos : pos + 2])
        if name_length == 0:
            break
        n = abs(name_length)
        name = section[pos + 2 : pos + 2 + n].decode("latin-1").upper()
        offset_pos = pos + 2 + n
        if offset_pos + 2 > len(section):
            break
        offset = struct.unpack(f"{endian}h", section[offset_pos : offset_pos + 2])[0]
        body = offset_pos + 2
        if group_id < 0:
            groups[-group_id] = name
        elif body + 2 <= len(section):
            dtype, n_dims = struct.unpack("bB", section[body : body + 2])
            dims = list(section[body + 2 : body + 2 + n_dims])
            start = body + 2 + n_dims
            size = abs(dtype) * (prod(dims) if dims else 1)
            by_group.setdefault(group_id, {})[name] = _decode(
                dtype, dims, section[start : start + size], processor
            )
        if offset == 0:
            break
        next_pos = offset_pos + offset
        if next_pos <= pos:
            break
        pos = next_pos

    parameters = {groups.get(gid, f"GROUP{gid}"): params for gid, params in by_group.items()}
    for name in groups.values():
        parameters.setdefault(name, {})
    return header, parameters


# --------------------------------------------------------------------------- summary


def _flat(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return list(value.ravel(order="F"))
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _number(group: dict[str, Any], name: str, default: float) -> float:
    values = _flat(group.get(name))
    return float(values[0]) if values else default


def _words_to_frame(value: Any) -> int | None:
    words = [int(v) & 0xFFFF for v in _flat(value)]
    if not words:
        return None
    return words[0] + (words[1] << 16 if len(words) > 1 else 0)


def _joined(group: dict[str, Any], base: str, n: int) -> list[str]:
    values: list[str] = []
    key, index = base, 1
    while key in group:
        values += [str(v) for v in _flat(group[key])]
        index += 1
        key = f"{base}{index}"
    values += [""] * max(0, n - len(values))
    return values[:n]


def read_c3d_info(path: str | Path) -> C3DInfo:
    """Summarise a C3D file from its header and parameters."""
    path = Path(path)
    header, params = read_c3d_parameters(path)
    point = params.get("POINT", {})
    analog = params.get("ANALOG", {})
    trial = params.get("TRIAL", {})
    subjects = params.get("SUBJECTS", {})
    event = params.get("EVENT", {})
    plates = params.get("FORCE_PLATFORM", {})

    n_points = int(_number(point, "USED", header["points"])) & 0xFFFF
    prefixes = [str(p) for p in _flat(subjects.get("LABEL_PREFIXES"))]
    labels = [strip_prefix(lab, prefixes) for lab in _joined(point, "LABELS", n_points)]
    model_names = {
        strip_prefix(str(v), prefixes)
        for key in MODEL_OUTPUT_PARAMETERS
        for v in _flat(point.get(key))
    }
    first = _words_to_frame(trial.get("ACTUAL_START_FIELD")) or header["first_frame"]
    last = _words_to_frame(trial.get("ACTUAL_END_FIELD")) or header["last_frame"]
    n_events = int(_number(event, "USED", 0))
    event_names = [
        f"{c} {lab}".strip()
        for c, lab in zip(_flat(event.get("CONTEXTS")), _flat(event.get("LABELS")), strict=False)
    ][:n_events]
    n_plates = int(_number(plates, "USED", 0))
    return C3DInfo(
        path=path,
        processor=_PROCESSORS.get(header["processor"], "intel"),
        points=n_points,
        frames=max(0, last - first + 1),
        first_frame=first,
        last_frame=last,
        point_rate=_number(point, "RATE", header["frame_rate"]),
        analog_channels=int(_number(analog, "USED", 0)) & 0xFFFF,
        analog_rate=_number(analog, "RATE", 0.0),
        labels=labels,
        kinds=[int(k) for k in classify_labels(labels, model_names)],
        events=n_events,
        event_summary=dict(Counter(event_names)),
        subjects=[str(s) for s in _flat(subjects.get("NAMES"))],
        marker_sets=[str(s) for s in _flat(subjects.get("MARKER_SETS"))],
        force_plates=n_plates,
        force_plate_types=[int(t) for t in _flat(plates.get("TYPE"))[:n_plates]],
    )
