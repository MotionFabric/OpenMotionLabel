"""A BTK-compatible module over ezc3d and numpy, so pyCGM2 runs without BTK.

Part of OpenMotionLabel (PolyForm Noncommercial licence). pyCGM2 reads and writes C3D files, and computes the
ground reaction wrenches of force platforms, through BTK (the Biomechanical ToolKit), whose
last release dates from 2015 and which conda-forge only publishes for Windows. This module
gives pyCGM2 the part of BTK's Python API it uses, with BTK's conventions and numbers, on top
of ezc3d and numpy, which install on Windows, macOS and Linux. OpenMotionLabel's pyCGM2 worker
registers it as ``btk`` (``sys.modules["btk"]``) before pyCGM2 is imported.

It runs in the pyCGM2 environment, so it keeps to Python 3.9 syntax and imports only the
standard library, numpy and ezc3d.

Covered: acquisitions with their points, analog channels, events and metadata
(``btkAcquisition``, ``btkPoint``, ``btkAnalog``, ``btkEvent``, ``btkMetaData``,
``btkMetaDataInfo``, the collections and ``Iterate``), C3D reading and writing
(``btkAcquisitionFileReader``, ``btkAcquisitionFileWriter``), and force platforms
(``btkForcePlatformsExtractor``, ``btkForcePlatformWrenchFilter``,
``btkGroundReactionWrenchFilter``, ``btkWrench``). The C3D conventions follow BTK's C3DFileIO
and the force-platform computations are ports of BTK's C++ (BSD licence; see the notice at the
end of this file).

Known differences from BTK:

* C3D files, and TRC files for writing (pyCGM2's OpenSim steps hand OpenSim the trial as a
  TRC file). BTK also handles other formats, which pyCGM2 does not use.
* A sample marked invalid (negative residual) reads as (0, 0, 0): ezc3d does not expose what
  the file stores there. Vicon Nexus, OpenMotionLabel and BTK all store zeros.
* ``Iterate`` walks over a snapshot of the collection, so removing items while iterating is
  safe. pyCGM2's ``btkTools.cleanAcq`` does that; with BTK it reads freed memory (it happens
  to work on Windows and crashes on macOS).
* Metadata: a parameter stored without dimensions and one with a single dimension of 1 both
  report ``(1,)``, except for the usual scalars (POINT:USED and the like), which report ``()``.
* Written files are encoded by ezc3d: analog channels are stored with ANALOG:OFFSET 0 (the
  values read back are the same), camera masks are not kept (BTK does not keep them either).
* ``FindChild(...).value()`` on a missing entry raises RuntimeError (BTK crashes).
"""

from __future__ import annotations

import copy
import math
import os
import re
import struct
import sys
from collections.abc import Iterator, Sequence
from typing import Any

import ezc3d
import numpy as np

__version__ = "0.4.dev0-ezc3d"
EZC3D_VERSION = getattr(ezc3d, "__version__", "?")

_CHAR, _BYTE, _INTEGER, _REAL = -1, 1, 2, 4
_FORMAT_NAMES = {_CHAR: "Char", _BYTE: "Byte", _INTEGER: "Integer", _REAL: "Real"}
_SCALARS = {
    ("POINT", "USED"),
    ("POINT", "SCALE"),
    ("POINT", "RATE"),
    ("POINT", "FRAMES"),
    ("POINT", "DATA_START"),
    ("ANALOG", "USED"),
    ("ANALOG", "RATE"),
    ("ANALOG", "GEN_SCALE"),
    ("ANALOG", "BITS"),
    ("FORCE_PLATFORM", "USED"),
    ("EVENT", "USED"),
    ("EVENT_CONTEXT", "USED"),
    ("ANALYSIS", "USED"),
    ("SUBJECTS", "USED"),
    ("SUBJECTS", "USES_PREFIXES"),
    ("SUBJECTS", "IS_STATIC"),
}
"""Parameters stored without dimensions in the files BTK writes (ezc3d reports ``[1]``)."""

_DEFAULT_UNITS = ["mm", "deg", "N", "Nmm", "W", "mm", ""]
_TYPE_NAMES = ["ANGLE", "FORCE", "MOMENT", "POWER", "SCALAR", "REACTION"]
_GAIN_FROM_CODE = {1: 10000, 2: 5000, 3: 2500, 4: 1250, 5: 1000}
_GAIN_TO_CODE = {10000: 1, 5000: 2, 2500: 3, 1250: 4, 1000: 5}
_HEADER_EVENT_FLAG = 0x10000
_NUMBER = re.compile(r"\s*[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_LABEL_EPOCH = [0]
"""Bumped whenever a point or analog channel is relabeled (invalidates label lookups)."""


def _warning(message: str) -> None:
    sys.stderr.write(f"[btk_compat WARNING] {message}\n")


def _error(message: str) -> None:
    sys.stderr.write(f"[btk_compat ERROR] {message}\n")


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _is_number(value: Any) -> bool:
    return _is_int(value) or isinstance(value, (float, np.floating))


def _to_int16(value: Any) -> int:
    return (int(value) + 32768) % 65536 - 32768


def _to_int8(value: Any) -> int:
    return (int(value) + 128) % 256 - 128


def _c_int(value: float) -> int:
    """``static_cast<int>`` of a double as BTK gets it on ARM64: truncated and saturated, 0 for
    NaN (undefined in C++; x86 gives INT_MIN for all of these)."""
    if math.isnan(value):
        return 0
    if value >= 2**31 - 1:
        return 2**31 - 1
    if value <= -(2**31):
        return -(2**31)
    return int(value)


def _to_float32(value: Any) -> float:
    return float(np.float32(value))


def _parse_number(text: str) -> float:
    """A string read as a number the way BTK does (``std::istringstream``): 0 if none."""
    match = _NUMBER.match(text)
    return float(match.group(0)) if match else 0.0


def _trim(text: str) -> str:
    return text.strip(" \t\r\n\x00")


def _product(dims: Sequence[int]) -> int:
    total = 1
    for d in dims:
        total *= int(d)
    return total


# --------------------------------------------------------------------------- arrays


class _Array(list):
    """``std::vector`` as BTK's SWIG wrappers expose it."""

    _default: Any = None

    def __init__(self, *args: Any) -> None:
        if not args:
            super().__init__()
        elif len(args) == 1 and _is_int(args[0]):
            super().__init__([self._convert(self._default)] * int(args[0]))
        elif len(args) == 2 and _is_int(args[0]):
            super().__init__([self._convert(args[1])] * int(args[0]))
        elif len(args) == 1:
            super().__init__(self._convert(v) for v in args[0])
        else:
            raise TypeError(f"{type(self).__name__}: unexpected arguments {args!r}")

    @staticmethod
    def _convert(value: Any) -> Any:
        return value

    def push_back(self, value: Any) -> None:
        self.append(self._convert(value))

    def size(self) -> int:
        return len(self)


class btkStringArray(_Array):
    _default = ""

    @staticmethod
    def _convert(value: Any) -> Any:
        return str(value)


class btkDoubleArray(_Array):
    _default = 0.0

    @staticmethod
    def _convert(value: Any) -> Any:
        return float(value)


class btkIntArray(_Array):
    _default = 0

    @staticmethod
    def _convert(value: Any) -> Any:
        return int(value)


# --------------------------------------------------------------------------- metadata


class btkMetaDataInfo:
    """The value of a metadata entry: a format, dimensions and the values (flattened in C3D
    order, first dimension fastest). Char values are kept padded to the first dimension."""

    Char = _CHAR
    Byte = _BYTE
    Integer = _INTEGER
    Real = _REAL

    def __init__(self, *args: Any) -> None:
        self._format = _CHAR
        self._dims: tuple[int, ...] = ()
        self._values: list[Any] = []
        if args:
            self.SetValues(*args)

    # -- values
    @staticmethod
    def _infer(values: Any) -> tuple[int, list[Any]]:
        if isinstance(values, btkStringArray):
            return _CHAR, [str(v) for v in values]
        if isinstance(values, btkDoubleArray):
            return _REAL, [float(v) for v in values]
        if isinstance(values, btkIntArray):
            return _INTEGER, [int(v) for v in values]
        if isinstance(values, np.ndarray):
            flat = values.ravel(order="F").tolist()
            if values.dtype.kind in "iub":
                return _INTEGER, [int(v) for v in flat]
            if values.dtype.kind in "US":
                return _CHAR, [str(v) for v in flat]
            return _REAL, [float(v) for v in flat]
        items = list(values)
        if items and all(isinstance(v, str) for v in items):
            return _CHAR, items
        if any(isinstance(v, (float, np.floating)) for v in items):
            return _REAL, [float(v) for v in items]
        return _INTEGER, [int(v) for v in items]

    def _store(self, fmt: int, dims: Sequence[int], values: list[Any]) -> None:
        self._format = fmt
        self._dims = tuple(int(d) for d in dims)
        if fmt == _CHAR:
            width = self._dims[0] if self._dims else 0
            count = _product(self._dims[1:]) if len(self._dims) > 1 else (1 if self._dims else 0)
            strings = [str(v) for v in values][:count]
            strings += [""] * (count - len(strings))
            self._values = [s[:width].ljust(width) for s in strings]
        else:
            count = _product(self._dims)
            converted = [self._number(v) for v in values][:count]
            converted += [self._number(0)] * (count - len(converted))
            self._values = converted

    def _number(self, value: Any) -> Any:
        if isinstance(value, str):
            value = _parse_number(value)
        if self._format == _REAL:
            return _to_float32(value)
        if self._format == _INTEGER:
            return _to_int16(math.trunc(float(value)))
        return _to_int8(math.trunc(float(value)))

    def SetValues(self, *args: Any) -> None:
        if len(args) == 2:
            dims, values = args
            fmt, items = self._infer(values)
            self._store(fmt, list(dims), items)
            return
        (value,) = args
        if isinstance(value, str):
            self._store(_CHAR, (len(value),), [value])
        elif _is_int(value) or isinstance(value, (bool, np.bool_)):
            self._store(_INTEGER, (), [int(value)])
        elif isinstance(value, (float, np.floating)):
            self._store(_REAL, (), [float(value)])
        else:
            fmt, items = self._infer(value)
            if fmt == _CHAR:
                width = max((len(s) for s in items), default=0)
                self._store(_CHAR, (width, len(items)), items)
            else:
                self._store(fmt, (len(items),), items)

    def SetValue(self, index: int, value: Any) -> None:
        if not 0 <= index < len(self._values):
            _error("Index out of range.")
            return
        if self._format == _CHAR:
            text = str(value)
            width = self._dims[0] if self._dims else 0
            if len(text) > width:
                self._dims = (len(text), *self._dims[1:])
                self._values = [v.ljust(len(text)) for v in self._values]
                width = len(text)
            self._values[index] = text.ljust(width)
        else:
            self._values[index] = self._number(value)

    def GetValues(self) -> tuple[Any, ...]:
        return tuple(self._values)

    def ResizeValues(self, count: int) -> None:
        self._store(
            self._format, (*self._dims[:-1], count) if self._dims else (count,), self._values
        )

    # -- format and dimensions
    def GetFormat(self) -> int:
        return self._format

    def GetFormatAsString(self) -> str:
        return _FORMAT_NAMES[self._format]

    def SetFormat(self, fmt: Any) -> None:
        if isinstance(fmt, str):
            fmt = {v: k for k, v in _FORMAT_NAMES.items()}[fmt]
        if fmt == self._format:
            return
        texts = self.ToString()
        self._format = int(fmt)
        if self._format == _CHAR:
            self._store(_CHAR, (max((len(t) for t in texts), default=0), *self._dims), list(texts))
        else:
            dims = self._dims[1:] if self._dims else ()
            self._store(self._format, dims, [_parse_number(t) for t in texts])

    def GetDimensions(self) -> tuple[int, ...]:
        return self._dims

    def GetDimension(self, index: int) -> int:
        if not 0 <= index < len(self._dims):
            _error("Index out of range.")
            return 0
        return self._dims[index]

    def SetDimensions(self, dims: Sequence[int]) -> None:
        self._store(self._format, list(dims), self._values)

    def SetDimension(self, index: int, value: int) -> None:
        dims = list(self._dims)
        dims[index] = int(value)
        self._store(
            self._format,
            dims,
            [_trim(v) for v in self._values] if self._format == _CHAR else self._values,
        )

    def GetDimensionsProduct(self, start: int = 0) -> int:
        return _product(self._dims[start:])

    # -- conversions
    def _convert_all(self, to: str) -> list[Any]:
        if self._format == _CHAR:
            numbers = [_parse_number(v) for v in self._values]
        else:
            numbers = list(self._values)
        if to == "string":
            if self._format == _CHAR:
                return list(self._values)
            if self._format == _REAL:
                return [f"{v:g}" for v in self._values]  # as C++ streams
            return [str(int(v)) for v in self._values]
        if to == "double":
            return [float(v) for v in numbers]
        if to == "float":
            return [_to_float32(v) for v in numbers]
        integers = [math.trunc(v) if math.isfinite(v) else 0 for v in numbers]
        if to == "int16":
            return [_to_int16(v) for v in integers]
        if to == "int8":
            return [_to_int8(v) for v in integers]
        if to == "uint8":
            return [int(v) % 256 for v in integers]
        if to == "uint16":
            return [int(v) % 65536 for v in integers]
        return integers

    def _to(self, to: str, args: tuple[Any, ...]) -> Any:
        values = self._convert_all(to)
        if args:
            index = args[0]
            if isinstance(index, list):  # BTK's ToX(std::vector&) form
                index[:] = values
                return None
            if not 0 <= index < len(values):
                _error("Index out of range.")
                return "" if to == "string" else 0
            return values[index]
        return tuple(values)

    def ToString(self, *args: Any) -> Any:
        return self._to("string", args)

    def ToDouble(self, *args: Any) -> Any:
        return self._to("double", args)

    def ToFloat(self, *args: Any) -> Any:
        return self._to("float", args)

    def ToInt(self, *args: Any) -> Any:
        return self._to("int", args)

    def ToUInt(self, *args: Any) -> Any:
        return self._to("int", args)

    def ToInt16(self, *args: Any) -> Any:
        return self._to("int16", args)

    def ToUInt16(self, *args: Any) -> Any:
        return self._to("uint16", args)

    def ToInt8(self, *args: Any) -> Any:
        return self._to("int8", args)

    def ToUInt8(self, *args: Any) -> Any:
        return self._to("uint8", args)

    def Clone(self) -> btkMetaDataInfo:
        return copy.deepcopy(self)


class _MetaDataIterator:
    """BTK's ``MetaData::Iterator`` as SWIG exposes it (``value()``, ``incr()``, ``==``)."""

    def __init__(self, parent: btkMetaData, index: int) -> None:
        self._parent = parent
        self._index = index

    def value(self) -> btkMetaData:
        if not 0 <= self._index < len(self._parent._children):
            raise RuntimeError(
                f"no metadata entry here (end of '{self._parent.GetLabel()}'); BTK would crash"
            )
        return self._parent._children[self._index]

    def incr(self) -> _MetaDataIterator:
        self._index += 1
        return self

    def decr(self) -> _MetaDataIterator:
        self._index -= 1
        return self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _MetaDataIterator):
            return NotImplemented
        size = len(self._parent._children)
        return self._parent is other._parent and min(self._index, size) == min(other._index, size)

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    __hash__ = None  # type: ignore[assignment]


btkMetaDataIterator = _MetaDataIterator


class btkMetaData:
    """A metadata entry: a group (children only) or a parameter (with a ``btkMetaDataInfo``)."""

    def __init__(self, label: str = "", *args: Any) -> None:
        self._label = str(label)
        self._description = ""
        self._unlock = True
        self._info: btkMetaDataInfo | None = None
        self._children: list[btkMetaData] = []
        rest = list(args)
        if (
            rest
            and isinstance(rest[0], (list, tuple))
            and len(rest) >= 2
            and not isinstance(rest[1], str)
        ):
            self._info = btkMetaDataInfo(rest[0], rest[1])
            rest = rest[2:]
        elif rest:
            value = rest.pop(0)
            if isinstance(value, btkMetaDataInfo):
                self._info = value
            else:
                self._info = btkMetaDataInfo(value)
        if rest:
            self._description = str(rest.pop(0))
        if rest:
            self._unlock = bool(rest.pop(0))

    # -- own data
    def GetLabel(self) -> str:
        return self._label

    def SetLabel(self, label: str) -> None:
        self._label = str(label)

    def GetDescription(self) -> str:
        return self._description

    def SetDescription(self, description: str) -> None:
        self._description = str(description)

    def GetUnlockState(self) -> bool:
        return self._unlock

    def SetUnlockState(self, unlock: bool) -> None:
        self._unlock = bool(unlock)

    def HasInfo(self) -> bool:
        return self._info is not None

    def GetInfo(self) -> btkMetaDataInfo | None:
        return self._info

    def SetInfo(self, info: btkMetaDataInfo | None) -> None:
        self._info = info

    # -- children
    def GetChildNumber(self) -> int:
        return len(self._children)

    def HasChildren(self) -> bool:
        return bool(self._children)

    def HasChild(self, label: str) -> bool:
        return self._find(label) >= 0

    def _find(self, label: str) -> int:
        for i, child in enumerate(self._children):
            if child._label == label:
                return i
        return -1

    def GetChild(self, key: Any) -> btkMetaData:
        if isinstance(key, str):
            i = self._find(key)
            if i < 0:
                raise RuntimeError("MetaData::GetChild(string)")
            return self._children[i]
        if not 0 <= int(key) < len(self._children):
            raise RuntimeError("MetaData::GetChild(int)")
        return self._children[int(key)]

    def SetChild(self, index: int, entry: btkMetaData) -> None:
        self._children[index] = entry

    def FindChild(self, label: str) -> _MetaDataIterator:
        i = self._find(label)
        return _MetaDataIterator(self, i if i >= 0 else len(self._children))

    def Begin(self) -> _MetaDataIterator:
        return _MetaDataIterator(self, 0)

    def End(self) -> _MetaDataIterator:
        return _MetaDataIterator(self, len(self._children))

    def AppendChild(self, entry: btkMetaData) -> bool:
        return self.InsertChild(len(self._children), entry)

    def InsertChild(self, where: Any, entry: btkMetaData) -> bool:
        if entry is None:
            _error("Impossible to insert an empty entry")
            return False
        if self._find(entry._label) >= 0:
            _error(f"Label '{entry._label}' already exists in the entries' list")
            return False
        index = where._index if isinstance(where, _MetaDataIterator) else int(where)
        if index > len(self._children):
            _warning("Out of range, the entry is appended")
            index = len(self._children)
        self._children.insert(index, entry)
        return True

    def RemoveChild(self, key: Any) -> _MetaDataIterator:
        index = self._index_of(key)
        if index >= 0:
            del self._children[index]
            return _MetaDataIterator(self, index)
        return self.End()

    def TakeChild(self, key: Any) -> btkMetaData | None:
        index = self._index_of(key)
        return self._children.pop(index) if index >= 0 else None

    def _index_of(self, key: Any) -> int:
        if isinstance(key, _MetaDataIterator):
            return key._index if 0 <= key._index < len(self._children) else -1
        if isinstance(key, str):
            return self._find(key)
        return int(key) if 0 <= int(key) < len(self._children) else -1

    def ClearChildren(self) -> None:
        self._children = []

    def Clone(self) -> btkMetaData:
        return copy.deepcopy(self)

    def __iter__(self) -> Iterator[btkMetaData]:
        return iter(list(self._children))


def btkMetaDataCreateChild(parent: btkMetaData, label: str, *args: Any) -> btkMetaData:
    """BTK's ``MetaDataCreateChild``: the child ``label`` of ``parent``, created if needed,
    holding the given value (if any); an existing child gets the value, an empty description
    and an unlocked state."""
    if not args:
        index = parent._find(label)
        if index >= 0:
            return parent._children[index]
        child = btkMetaData(label)
        parent.AppendChild(child)
        return child
    value = args[0]
    info = btkMetaDataInfo()
    if len(args) == 2 and _is_int(args[1]):  # (values, number of columns)
        fmt, items = btkMetaDataInfo._infer(value)
        columns = int(args[1])
        info._store(fmt, (columns, len(items) // columns), items)
    else:
        info.SetValues(value)
    index = parent._find(label)
    if index >= 0:
        child = parent._children[index]
        child._description = ""
        child._info = info
        child._unlock = True
        return child
    child = btkMetaData(label, info)
    parent.AppendChild(child)
    return child


def _create_list(
    parent: btkMetaData, label: str, values: list[Any], fmt: int, columns: int = 0
) -> None:
    """BTK's ``MetaDataCreateChild`` for vectors: split in blocks of 255 (``LABELS``,
    ``LABELS2``...), each block created or replaced."""
    per_entry = 255
    blocks = [
        values[i : i + per_entry * max(columns, 1)]
        for i in range(0, max(len(values), 1), per_entry * max(columns, 1))
    ]
    for k, block in enumerate(blocks):
        name = label if k == 0 else f"{label}{k + 1}"
        info = btkMetaDataInfo()
        if fmt == _CHAR:
            width = max((len(s) for s in block), default=0)
            info._store(_CHAR, (width, len(block)), block)
        elif columns:
            info._store(fmt, (columns, len(block) // columns), block)
        else:
            info._store(fmt, (len(block),), block)
        _replace_child(parent, name, info)


def _create_value(parent: btkMetaData, label: str, value: Any, fmt: int) -> None:
    info = btkMetaDataInfo()
    if fmt == _CHAR:
        info._store(_CHAR, (len(value),), [value])
    else:
        info._store(fmt, (), [value])
    _replace_child(parent, label, info)


def _replace_child(parent: btkMetaData, label: str, info: btkMetaDataInfo) -> None:
    index = parent._find(label)
    if index >= 0:
        child = parent._children[index]
        child._description = ""
        child._info = info
        child._unlock = True
    else:
        parent._children.append(btkMetaData(label, info))


def _collapse(
    parent: btkMetaData | None, base: str, size: int = -1, blank: Any = None
) -> list[Any]:
    """BTK's ``MetaDataCollapseChildrenValues``: the values of ``base``, ``base2``, ...,
    strings trimmed, cut or completed (with ``blank`` + index for strings) to ``size``."""
    values: list[Any] = []
    if parent is not None:
        label, increment = base, 2
        while True:
            index = parent._find(label)
            if index < 0:
                break
            info = parent._children[index]._info
            found: list[Any] = []
            if info is not None:
                if isinstance(blank, str):
                    found = [_trim(v) for v in info.ToString()]
                elif isinstance(blank, float):
                    found = list(info.ToDouble())
                else:
                    found = list(info.ToInt())
            if found:
                if size != -1 and len(values) + len(found) >= size:
                    found = found[: size - len(values)]
                values.extend(found)
            if len(values) == size:
                break
            label = f"{base}{increment}"
            increment += 1
    if len(values) < size:
        for i in range(len(values), size):
            if isinstance(blank, str):
                values.append(f"{blank}{i + 1}")  # BTK numbers missing strings, even blank ones
            else:
                values.append(blank if blank is not None else 0)
    return values


def _group(root: btkMetaData, label: str) -> btkMetaData | None:
    index = root._find(label)
    return root._children[index] if index >= 0 else None


# --------------------------------------------------------------------------- data


class btkPoint:
    """A 3D trajectory: (frames, 3) values and (frames,) residuals (-1: invalid sample)."""

    Marker = 0
    Angle = 1
    Force = 2
    Moment = 3
    Power = 4
    Scalar = 5
    Reaction = 6

    def __init__(self, *args: Any) -> None:
        self._label = ""
        self._description = ""
        self._type = btkPoint.Marker
        frames = 0
        rest = list(args)
        if rest and isinstance(rest[0], str):
            self._label = rest.pop(0)
        if rest and _is_int(rest[0]) and len(rest) >= 1:
            # (label, frames[, type[, description]]) or (label, type, description)
            if len(rest) >= 2 and isinstance(rest[1], str) and self._label:
                self._type = int(rest.pop(0))
            else:
                frames = int(rest.pop(0))
        if rest and _is_int(rest[0]):
            self._type = int(rest.pop(0))
        if rest and isinstance(rest[0], str):
            self._description = rest.pop(0)
        self._values = np.zeros((frames, 3))
        self._residuals = np.zeros(frames)

    def GetLabel(self) -> str:
        return self._label

    def SetLabel(self, label: str) -> None:
        if label != self._label:
            self._label = str(label)
            _LABEL_EPOCH[0] += 1

    def GetDescription(self) -> str:
        return self._description

    def SetDescription(self, description: str) -> None:
        self._description = str(description)

    def GetType(self) -> int:
        return self._type

    def SetType(self, point_type: int) -> None:
        self._type = int(point_type)

    def GetFrameNumber(self) -> int:
        return int(self._values.shape[0])

    def SetFrameNumber(self, frames: int) -> None:
        if frames < 0:
            _error("Impossible to set a number of frames lower than 0.")
            return
        values = np.zeros((frames, 3))
        n = min(frames, self._values.shape[0])
        values[:n] = self._values[:n]
        residuals = np.zeros(frames)
        m = min(frames, self._residuals.shape[0])
        residuals[:m] = self._residuals[:m]
        self._values, self._residuals = values, residuals

    def GetValues(self) -> np.ndarray:
        return self._values.copy()

    def SetValues(self, values: Any) -> None:
        array = np.array(values, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 3:
            raise TypeError(
                f"btkPoint.SetValues: expected an (N, 3) array, got shape {array.shape}"
            )
        self._values = array

    def GetValue(self, frame: int, component: int) -> float:
        return float(self._values[frame, component])

    def SetValue(self, frame: int, component: int, value: float) -> None:
        self._values[frame, component] = value

    def GetResiduals(self) -> np.ndarray:
        return self._residuals.reshape(-1, 1).copy()

    def SetResiduals(self, residuals: Any) -> None:
        self._residuals = np.array(residuals, dtype=np.float64).reshape(-1)

    def GetResidual(self, frame: int) -> float:
        return float(self._residuals[frame])

    def SetResidual(self, frame: int, value: float) -> None:
        self._residuals[frame] = value

    def SetDataSlice(self, frame: int, x: float, y: float, z: float, residual: float = 0.0) -> None:
        self._values[frame] = (x, y, z)
        self._residuals[frame] = residual

    def Clone(self) -> btkPoint:
        return copy.deepcopy(self)


class btkAnalog:
    """An analog channel: (samples,) values; ``GetValues`` gives (samples, 1)."""

    Unknown = 0
    PlusMinus10 = 10000
    PlusMinus5 = 5000
    PlusMinus2Dot5 = 2500
    PlusMinus1Dot25 = 1250
    PlusMinus1 = 1000
    PlusMinus0Dot5 = 500
    PlusMinus0Dot25 = 250
    PlusMinus0Dot1 = 100
    PlusMinus0Dot05 = 50

    def __init__(self, *args: Any) -> None:
        self._label = ""
        self._description = ""
        self._unit = "V"
        self._gain = btkAnalog.Unknown
        self._scale = 1.0
        self._offset = 0.0
        frames = 0
        rest = list(args)
        if rest and isinstance(rest[0], str):
            self._label = rest.pop(0)
        if rest and _is_int(rest[0]):
            frames = int(rest.pop(0))
        if rest and _is_int(rest[0]):
            self._gain = int(rest.pop(0))
        if rest and isinstance(rest[0], str):
            self._description = rest.pop(0)
        self._values = np.zeros(frames)

    def GetLabel(self) -> str:
        return self._label

    def SetLabel(self, label: str) -> None:
        if label != self._label:
            self._label = str(label)
            _LABEL_EPOCH[0] += 1

    def GetDescription(self) -> str:
        return self._description

    def SetDescription(self, description: str) -> None:
        self._description = str(description)

    def GetUnit(self) -> str:
        return self._unit

    def SetUnit(self, unit: str) -> None:
        self._unit = str(unit)

    def GetGain(self) -> int:
        return self._gain

    def SetGain(self, gain: int) -> None:
        self._gain = int(gain)

    def GetScale(self) -> float:
        return self._scale

    def SetScale(self, scale: float) -> None:
        self._scale = float(scale)

    def GetOffset(self) -> float:
        return self._offset

    def SetOffset(self, offset: float) -> None:
        self._offset = float(offset)

    def GetFrameNumber(self) -> int:
        return int(self._values.shape[0])

    def SetFrameNumber(self, frames: int) -> None:
        values = np.zeros(frames)
        n = min(frames, self._values.shape[0])
        values[:n] = self._values[:n]
        self._values = values

    def GetValues(self) -> np.ndarray:
        return self._values.reshape(-1, 1).copy()

    def SetValues(self, values: Any) -> None:
        self._values = np.array(values, dtype=np.float64).reshape(-1)

    def GetValue(self, frame: int) -> float:
        return float(self._values[frame])

    def SetValue(self, frame: int, value: float) -> None:
        self._values[frame] = value

    def Clone(self) -> btkAnalog:
        return copy.deepcopy(self)


class btkEvent:
    """An event; its time (s) and frame are kept separately, as in BTK."""

    Unknown = 0
    Manual = 2
    Automatic = 4
    FromForcePlatform = 8

    def __init__(self, *args: Any) -> None:
        rest = list(args)
        self._label = str(rest.pop(0)) if rest else ""
        self._time, self._frame = -1.0, -1
        if rest and _is_int(rest[0]):
            self._frame = int(rest.pop(0))
        elif rest and isinstance(rest[0], (float, np.floating)):
            self._time = float(rest.pop(0))
            if rest and _is_int(rest[0]):
                self._frame = int(rest.pop(0))
        self._context = str(rest.pop(0)) if rest else ""
        self._flags = int(rest.pop(0)) if rest else btkEvent.Unknown
        self._subject = str(rest.pop(0)) if rest else ""
        self._description = str(rest.pop(0)) if rest else ""
        self._id = int(rest.pop(0)) if rest else 0

    def GetLabel(self) -> str:
        return self._label

    def SetLabel(self, label: str) -> None:
        self._label = str(label)

    def GetDescription(self) -> str:
        return self._description

    def SetDescription(self, description: str) -> None:
        self._description = str(description)

    def GetContext(self) -> str:
        return self._context

    def SetContext(self, context: str) -> None:
        self._context = str(context)

    def GetSubject(self) -> str:
        return self._subject

    def SetSubject(self, subject: str) -> None:
        self._subject = str(subject)

    def GetTime(self) -> float:
        return self._time

    def SetTime(self, time: float) -> None:
        self._time = float(time)

    def HasTime(self) -> bool:
        return self._time != -1.0

    def GetFrame(self) -> int:
        return self._frame

    def SetFrame(self, frame: int) -> None:
        self._frame = int(frame)

    def HasFrame(self) -> bool:
        return self._frame != -1

    def GetId(self) -> int:
        return self._id

    def SetId(self, event_id: int) -> None:
        self._id = int(event_id)

    def GetDetectionFlags(self) -> int:
        return self._flags

    def SetDetectionFlags(self, flags: int) -> None:
        self._flags = int(flags)

    def Clone(self) -> btkEvent:
        return copy.deepcopy(self)


class _CollectionIterator:
    def __init__(self, collection: _Collection, index: int) -> None:
        self._collection = collection
        self._index = index

    def value(self) -> Any:
        items = self._collection._items
        if not 0 <= self._index < len(items):
            raise RuntimeError("no item here (end of the collection); BTK would crash")
        return items[self._index]

    def incr(self) -> _CollectionIterator:
        self._index += 1
        return self

    def decr(self) -> _CollectionIterator:
        self._index -= 1
        return self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _CollectionIterator):
            return NotImplemented
        size = len(self._collection._items)
        return self._collection is other._collection and min(self._index, size) == min(
            other._index, size
        )

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    __hash__ = None  # type: ignore[assignment]


class _Collection:
    """BTK's ``Collection<T>``: an ordered list of shared items."""

    _name = "Collection"

    def __init__(self) -> None:
        self._items: list[Any] = []
        self._version = 0
        self._source: Any = None

    def _changed(self) -> None:
        self._version += 1

    def GetItemNumber(self) -> int:
        return len(self._items)

    def SetItemNumber(self, count: int) -> None:
        self._items = self._items[:count] + [None] * max(0, count - len(self._items))
        self._changed()

    def IsEmpty(self) -> bool:
        return not self._items

    def GetItem(self, index: int) -> Any:
        if not 0 <= int(index) < len(self._items):
            raise RuntimeError(f"{self._name}::GetItem")
        return self._items[int(index)]

    def SetItem(self, index: int, item: Any) -> bool:
        if not 0 <= int(index) < len(self._items):
            _error("Out of range.")
            return False
        self._items[int(index)] = item
        self._changed()
        return True

    def InsertItem(self, *args: Any) -> bool:
        if len(args) == 1:
            index, item = len(self._items), args[0]
        else:
            where, item = args
            index = where._index if isinstance(where, _CollectionIterator) else int(where)
        if item is None:
            return False
        self._items.insert(min(index, len(self._items)), item)
        self._changed()
        return True

    def RemoveItem(self, key: Any) -> None:
        index = key._index if isinstance(key, _CollectionIterator) else int(key)
        if 0 <= index < len(self._items):
            del self._items[index]
            self._changed()
        else:
            _warning("Out of range.")

    def TakeItem(self, key: Any) -> Any:
        index = key._index if isinstance(key, _CollectionIterator) else int(key)
        if 0 <= index < len(self._items):
            self._changed()
            return self._items.pop(index)
        return None

    def Clear(self) -> None:
        self._items = []
        self._changed()

    def Begin(self) -> _CollectionIterator:
        return _CollectionIterator(self, 0)

    def End(self) -> _CollectionIterator:
        return _CollectionIterator(self, len(self._items))

    def Clone(self) -> Any:
        clone = type(self)()
        clone._items = [item.Clone() if item is not None else None for item in self._items]
        return clone

    def Update(self) -> None:
        """Bring the output up to date by running the filter that produces it (if any)."""
        if self._source is not None:
            self._source.Update()

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Any]:
        return iter(list(self._items))


class btkPointCollection(_Collection):
    _name = "PointCollection"


class btkAnalogCollection(_Collection):
    _name = "AnalogCollection"


class btkEventCollection(_Collection):
    _name = "EventCollection"


class btkForcePlatformCollection(_Collection):
    _name = "ForcePlatformCollection"


class btkWrenchCollection(_Collection):
    _name = "WrenchCollection"


def Iterate(collection: Any) -> Iterator[Any]:
    """The items of a collection (or the children of a metadata entry), from a snapshot: the
    collection may be changed while iterating."""
    if isinstance(collection, _Collection):
        items = list(collection._items)
    elif isinstance(collection, btkMetaData):
        items = list(collection._children)
    else:
        items = []
        iterator, end = collection.Begin(), collection.End()
        while iterator != end:
            items.append(iterator.value())
            iterator.incr()
    yield from items


# --------------------------------------------------------------------------- acquisition


class btkAcquisition:
    """Points, analog channels, events and metadata of one trial."""

    def __init__(self) -> None:
        self._first_frame = 1
        self._point_rate = 0.0
        self._frames = 0
        self._samples_per_frame = 1
        self._units = list(_DEFAULT_UNITS)
        self._analog_resolution = 12
        self._max_interpolation_gap = 10
        self._points = btkPointCollection()
        self._analogs = btkAnalogCollection()
        self._events = btkEventCollection()
        self._metadata = btkMetaData("ROOT")
        self._point_lookup: tuple[Any, ...] = (None, -1, -1, {})
        self._analog_lookup: tuple[Any, ...] = (None, -1, -1, {})

    # -- size and timing
    def Init(self, points: int, frames: int, analogs: int = 0, samples_per_frame: int = 1) -> None:
        self.Resize(points, frames, analogs, samples_per_frame)
        for i, point in enumerate(self._points._items):
            point._label = f"uname*{i + 1}"
        for i, analog in enumerate(self._analogs._items):
            analog._label = f"uname*{i + 1}"
        _LABEL_EPOCH[0] += 1

    def Resize(
        self, points: int, frames: int, analogs: int = 0, samples_per_frame: int = 1
    ) -> None:
        if samples_per_frame <= 0:
            _warning(
                "Impossible to set the analog sample number to 0. The numbers of analog samples per point frame is now equals to 1."
            )
            samples_per_frame = 1
        self._samples_per_frame = int(samples_per_frame)
        self.ResizeFrameNumber(frames)
        self.ResizePointNumber(points)
        self.ResizeAnalogNumber(analogs)

    def ResizeFrameNumber(self, frames: int) -> None:
        self._frames = int(frames)
        for point in self._points._items:
            point.SetFrameNumber(self._frames)
        for analog in self._analogs._items:
            analog.SetFrameNumber(self._frames * self._samples_per_frame)

    def ResizePointNumber(self, points: int) -> None:
        items = self._points._items[:points]
        while len(items) < points:
            items.append(btkPoint(self._frames))
        self._points._items = items
        self._points._changed()

    def ResizeAnalogNumber(self, analogs: int) -> None:
        items = self._analogs._items[:analogs]
        while len(items) < analogs:
            items.append(btkAnalog(self._frames * self._samples_per_frame))
        self._analogs._items = items
        self._analogs._changed()

    def ResizeAnalogSampleNumberPerPointFrame(self, samples: int) -> None:
        self._samples_per_frame = max(1, int(samples))
        self.ResizeFrameNumber(self._frames)

    def GetFirstFrame(self) -> int:
        return self._first_frame

    def SetFirstFrame(self, frame: int, adapt_events: bool = False) -> None:
        if frame <= 0:
            _error("Impossible to set the first frame to 0 or lower.")
            return
        if adapt_events and self._point_rate:
            shift = frame - self._first_frame
            for event in self._events._items:
                event._frame += shift
                event._time += shift / self._point_rate
        self._first_frame = int(frame)

    def GetLastFrame(self) -> int:
        return self._first_frame + self._frames - 1

    def GetPointFrameNumber(self) -> int:
        return self._frames

    def GetAnalogFrameNumber(self) -> int:
        return self._frames * self._samples_per_frame

    def GetNumberAnalogSamplePerFrame(self) -> int:
        return self._samples_per_frame

    def GetPointFrequency(self) -> float:
        return self._point_rate

    def SetPointFrequency(self, rate: float) -> None:
        if rate == 0:
            _error("Impossible to set the point's frequency to 0.")
            return
        self._point_rate = float(rate)

    def GetAnalogFrequency(self) -> float:
        return self._point_rate * self._samples_per_frame

    def GetDuration(self) -> float:
        if not self._point_rate:
            _error("The acquisition's duration or the point's frequency is not set.")
            return 0.0
        return self._frames / self._point_rate

    def GetPointUnit(self, point_type: int = 0) -> str:
        return self._units[int(point_type)]

    def SetPointUnit(self, *args: Any) -> None:
        if len(args) == 1:
            self._units[btkPoint.Marker] = str(args[0])
        else:
            self._units[int(args[0])] = str(args[1])

    def GetPointUnits(self) -> tuple[str, ...]:
        return tuple(self._units)

    def SetPointUnits(self, units: Sequence[str]) -> None:
        self._units = [str(u) for u in units]

    def GetAnalogResolution(self) -> int:
        return self._analog_resolution

    def SetAnalogResolution(self, bits: int) -> None:
        self._analog_resolution = int(bits)

    def GetMaxInterpolationGap(self) -> int:
        return self._max_interpolation_gap

    def SetMaxInterpolationGap(self, gap: int) -> None:
        self._max_interpolation_gap = int(gap)

    # -- points
    def GetPoints(self) -> btkPointCollection:
        return self._points

    def SetPoints(self, points: btkPointCollection) -> None:
        self._points = points

    def GetPointNumber(self) -> int:
        return len(self._points._items)

    def IsEmptyPoint(self) -> bool:
        return not self._points._items

    def _lookup(self, collection: _Collection, cache_name: str) -> dict:
        cached = getattr(self, cache_name)
        if (
            cached[0] is collection
            and cached[1] == collection._version
            and cached[2] == _LABEL_EPOCH[0]
        ):
            return cached[3]
        lookup: dict = {}
        for i, item in enumerate(collection._items):
            if item is not None and item._label not in lookup:
                lookup[item._label] = i
        setattr(self, cache_name, (collection, collection._version, _LABEL_EPOCH[0], lookup))
        return lookup

    def _point_index(self, label: str) -> int:
        return self._lookup(self._points, "_point_lookup").get(label, -1)

    def GetPoint(self, key: Any) -> btkPoint:
        if isinstance(key, str):
            index = self._point_index(key)
            if index < 0:
                raise RuntimeError("Acquisition::GetPoint(string)")
            return self._points._items[index]
        if not 0 <= int(key) < len(self._points._items):
            raise RuntimeError("Acquisition::GetPoint(int)")
        return self._points._items[int(key)]

    def FindPoint(self, label: str) -> _CollectionIterator:
        index = self._point_index(label)
        return _CollectionIterator(self._points, index if index >= 0 else len(self._points._items))

    def BeginPoint(self) -> _CollectionIterator:
        return self._points.Begin()

    def EndPoint(self) -> _CollectionIterator:
        return self._points.End()

    def AppendPoint(self, point: btkPoint) -> None:
        if point is None:
            return
        if point.GetFrameNumber() != self._frames:
            _warning(
                "Point's frame number is different than acquisition's frame number. Point's frame number is resized."
            )
            point.SetFrameNumber(self._frames)
        self._points.InsertItem(point)

    def RemovePoint(self, key: Any) -> None:
        if isinstance(key, str):
            index = self._point_index(key)
            if index < 0:
                _warning(f"No point with label: '{key}'.")
                _warning("Out of range.")
                return
            self._points.RemoveItem(index)
        elif isinstance(key, _CollectionIterator):
            self._points.RemoveItem(key)
        else:
            self._points.RemoveItem(int(key))

    def ClearPoints(self) -> None:
        self._points.Clear()

    # -- analog channels
    def GetAnalogs(self) -> btkAnalogCollection:
        return self._analogs

    def SetAnalogs(self, analogs: btkAnalogCollection) -> None:
        self._analogs = analogs

    def GetAnalogNumber(self) -> int:
        return len(self._analogs._items)

    def IsEmptyAnalog(self) -> bool:
        return not self._analogs._items

    def _analog_index(self, label: str) -> int:
        return self._lookup(self._analogs, "_analog_lookup").get(label, -1)

    def GetAnalog(self, key: Any) -> btkAnalog:
        if isinstance(key, str):
            index = self._analog_index(key)
            if index < 0:
                raise RuntimeError("Acquisition::GetAnalog(string)")
            return self._analogs._items[index]
        if not 0 <= int(key) < len(self._analogs._items):
            raise RuntimeError("Acquisition::GetAnalog(int)")
        return self._analogs._items[int(key)]

    def FindAnalog(self, label: str) -> _CollectionIterator:
        index = self._analog_index(label)
        return _CollectionIterator(
            self._analogs, index if index >= 0 else len(self._analogs._items)
        )

    def BeginAnalog(self) -> _CollectionIterator:
        return self._analogs.Begin()

    def EndAnalog(self) -> _CollectionIterator:
        return self._analogs.End()

    def AppendAnalog(self, analog: btkAnalog) -> None:
        if analog is None:
            return
        frames = self.GetAnalogFrameNumber()
        if analog.GetFrameNumber() != frames:
            _warning(
                "Analog's frame number is different than acquisition's analog frame number. Analog's frame number is resized."
            )
            analog.SetFrameNumber(frames)
        self._analogs.InsertItem(analog)

    def RemoveAnalog(self, key: Any) -> None:
        if isinstance(key, str):
            index = self._analog_index(key)
            if index < 0:
                _warning(f"No analog channel with label: '{key}'.")
                return
            self._analogs.RemoveItem(index)
        else:
            self._analogs.RemoveItem(key)

    def ClearAnalogs(self) -> None:
        self._analogs.Clear()

    # -- events
    def GetEvents(self) -> btkEventCollection:
        return self._events

    def SetEvents(self, events: btkEventCollection) -> None:
        self._events = events

    def GetEventNumber(self) -> int:
        return len(self._events._items)

    def SetEventNumber(self, count: int) -> None:
        items = self._events._items[:count]
        while len(items) < count:
            items.append(btkEvent())
        self._events._items = items
        self._events._changed()

    def IsEmptyEvent(self) -> bool:
        return not self._events._items

    def GetEvent(self, index: int) -> btkEvent:
        if not 0 <= int(index) < len(self._events._items):
            raise RuntimeError("Acquisition::GetEvent")
        return self._events._items[int(index)]

    def AppendEvent(self, event: btkEvent) -> None:
        self._events.InsertItem(event)

    def RemoveEvent(self, key: Any) -> None:
        self._events.RemoveItem(key)

    def ClearEvents(self) -> None:
        self._events.Clear()

    def BeginEvent(self) -> _CollectionIterator:
        return self._events.Begin()

    def EndEvent(self) -> _CollectionIterator:
        return self._events.End()

    # -- metadata
    def GetMetaData(self) -> btkMetaData:
        return self._metadata

    def SetMetaData(self, metadata: btkMetaData) -> None:
        self._metadata = metadata

    def Clone(self) -> btkAcquisition:
        clone = copy.deepcopy(self)
        clone._point_lookup = (None, -1, -1, {})
        clone._analog_lookup = (None, -1, -1, {})
        return clone

    def Reset(self) -> None:
        self.__init__()  # type: ignore[misc]


# --------------------------------------------------------------------------- C3D files


class btkAcquisitionFileReader:
    """Reads a C3D file (with ezc3d) into a ``btkAcquisition``, as BTK's C3DFileIO does."""

    def __init__(self) -> None:
        self._filename = ""
        self._output = btkAcquisition()

    def SetFilename(self, filename: str) -> None:
        self._filename = str(filename)

    def GetFilename(self) -> str:
        return self._filename

    def GetOutput(self) -> btkAcquisition:
        return self._output

    def Update(self) -> None:
        if not self._filename:
            raise RuntimeError("Filename must be specified")
        if not os.path.isfile(self._filename):
            raise RuntimeError(f"File doesn't exist\nFilename: {self._filename}")
        if not self._filename.lower().endswith(".c3d"):
            raise RuntimeError(f"btk_compat reads C3D files only: {self._filename}")
        acquisition = _read_c3d(self._filename)
        self._output.__dict__.update(acquisition.__dict__)


class btkAcquisitionFileWriter:
    """Writes a ``btkAcquisition`` to a C3D file (with ezc3d), as BTK's C3DFileIO does, or to
    a TRC file (a name ending with ``.trc``), as BTK's TRCFileIO does."""

    def __init__(self) -> None:
        self._filename = ""
        self._input: btkAcquisition | None = None

    def SetFilename(self, filename: str) -> None:
        self._filename = str(filename)

    def GetFilename(self) -> str:
        return self._filename

    def SetInput(self, acquisition: btkAcquisition) -> None:
        self._input = acquisition

    def GetInput(self) -> btkAcquisition | None:
        return self._input

    def Update(self) -> None:
        if not self._filename:
            raise RuntimeError("Filename must be specified")
        if self._input is None:
            raise RuntimeError("Impossible to write a null input into a file.")
        if self._filename.lower().endswith(".trc"):
            _write_trc(self._input, self._filename)
        else:
            _write_c3d(self._input, self._filename)


def _write_trc(acq: btkAcquisition, path: str) -> None:
    """The markers of ``acq`` as a TRC file (OpenSim's marker format), written as BTK's
    TRCFileIO::Write writes it: pyCGM2 hands OpenSim its trials this way (CGM2.2 to 2.5)."""
    frames = acq._frames
    markers = []
    for point in acq._points._items:
        if point._type != btkPoint.Marker:
            continue
        values, residuals = point._values, point._residuals
        if values.shape[0] != frames:  # BTK resizes a clone, padding with zeros
            _warning(
                f"Marker '{point._label}' was cloned and its number of frames is resized to "
                "the general number of frames."
            )
            values = _resized(values, frames)
            residuals = _resized(residuals, frames)
        markers.append((point._label, values, residuals))
    rate = float(acq._point_rate)
    frequency = rate if rate != 0 else 100.0
    step = 1.0 / frequency
    separator = "\\" if os.name == "nt" else "/"
    lines = [
        f"PathFileType\t4\t(X/Y/Z)\t{path[path.rfind(separator) + 1 :]}\t",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\t"
        "OrigDataStartFrame\tOrigNumFrames\t",
        f"{rate:.2f}\t{rate:.2f}\t{frames}\t{len(markers)}\t{acq.GetPointUnit()}\t"
        f"{frequency:.2f}\t{acq._first_frame}\t{frames}\t",
        "Frame#\tTime\t" + "".join(f"{label}\t\t\t" for label, _, _ in markers),
        "\t\t" + "".join(f"X{i}\tY{i}\tZ{i}\t" for i in range(1, len(markers) + 1)),
    ]
    time = 0.0
    for frame in range(frames):
        row = [f"{frame + 1}\t{time:.3f}"]
        for _, values, residuals in markers:
            x, y, z = values[frame]
            if x == 0 and y == 0 and z == 0 and residuals[frame] == -1:
                row.append("\t\t\t")
            else:
                row.append(f"\t{x:.5f}\t{y:.5f}\t{z:.5f}")
        row.append(" ")
        lines.append("".join(row))
        time += step
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="latin-1", errors="replace") as f:
        f.write("\n".join(lines[:5]) + "\n" + "".join("\n" + line for line in lines[5:]) + "\n")


def _resized(array: np.ndarray, frames: int) -> np.ndarray:
    out = np.zeros((frames, *array.shape[1:]))
    n = min(frames, array.shape[0])
    out[:n] = array[:n]
    return out


def _parameter_scan(path: str) -> tuple[set, set, set] | None:
    """What the file's parameter section holds: its group names, its (group, parameter)
    pairs, and the pairs stored without dimensions (ezc3d adds parameters it requires and
    reports dimensionless ones as one-element arrays); None if the section can't be read."""
    try:
        with open(path, "rb") as f:
            header = f.read(512)
            if len(header) < 512 or header[1] != 0x50:
                return None
            f.seek((header[0] - 1) * 512)
            start = f.read(4)
            if len(start) < 4:
                return None
            data = f.read(max(0, start[2] * 512 - 4))
        order = ">" if start[3] == 86 else "<"
        groups: dict = {}
        entries = []
        position = 0
        while position + 2 <= len(data):
            length, identifier = struct.unpack_from("bb", data, position)
            if length == 0:
                break
            name = data[position + 2 : position + 2 + abs(length)].decode("latin-1").strip()
            cursor = position + 2 + abs(length)
            if cursor + 2 > len(data):
                break
            (step,) = struct.unpack_from(order + "h", data, cursor)
            if identifier < 0:
                groups[-identifier] = name
            elif cursor + 4 <= len(data):
                entries.append((identifier, name, struct.unpack_from("b", data, cursor + 3)[0]))
            if step <= 0:
                break
            position = cursor + step
        present = {(groups.get(g, ""), name) for g, name, _ in entries}
        scalars = {(groups.get(g, ""), name) for g, name, dims in entries if dims == 0}
        return set(groups.values()), present, scalars
    except (OSError, struct.error, ValueError):
        return None


def _raw_points(path: str, c: Any, frames: int) -> tuple[np.ndarray, np.ndarray] | None:
    """(points, frames, 3) coordinates and (points, frames) residuals decoded from the file's
    data section the way BTK does, or None if it can't be read (ezc3d's are used then).

    ezc3d gives NaN for invalid samples (BTK gives what the file stores) and, in ezc3d 1.7,
    reads the residual byte of the 4th word as the camera mask; BTK follows the C3D standard
    (high byte: cameras, sign: validity; low byte: residual in units of |POINT:SCALE|)."""
    header = c.c3d_swig.header()
    n_points = int(header.nb3dPoints())
    if n_points == 0 or frames == 0:
        return np.zeros((n_points, frames, 3)), np.zeros((n_points, frames))
    scale = float(header.scaleFactor())
    processor = int(c.c3d_swig.parameters().processorType())
    integer = scale > 0
    values_per_frame = 4 * n_points + int(header.nbAnalogsMeasurement())
    count = values_per_frame * frames
    size = 2 if integer else 4
    offset = (int(header.dataStart()) - 1) * 512
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read(count * size)
    except OSError:
        return None
    if len(data) < count * size or offset < 0:
        return None
    if integer:
        raw = np.frombuffer(data, dtype=">i2" if processor == 86 else "<i2").astype(np.float64)
    elif processor == 85:  # DEC: swap the 16-bit halves, then divide by 4
        halves = np.frombuffer(data, dtype="<u2").reshape(-1, 2)[:, ::-1]
        raw = np.ascontiguousarray(halves).view("<f4").ravel().astype(np.float64) / 4.0
    else:
        raw = np.frombuffer(data, dtype=">f4" if processor == 86 else "<f4").astype(np.float64)
    block = raw.reshape(frames, values_per_frame)[:, : 4 * n_points].reshape(frames, n_points, 4)
    xyz = block[:, :, :3].transpose(1, 0, 2).copy()
    if integer:
        xyz *= abs(scale)
        words = block[:, :, 3].T.astype(np.int64)
    else:
        with np.errstate(invalid="ignore"):
            words = np.nan_to_num(np.trunc(block[:, :, 3].T), nan=0.0).astype(np.int64)
    words = (words + 32768) % 65536 - 32768  # the 16-bit residual word
    low = (words & 0xFF).astype(np.int64)
    low = np.where(low > 127, low - 256, low)  # BTK reads it as a signed byte
    residuals = low * abs(scale)
    if not integer:
        residuals = np.abs(residuals)
    residuals = np.where(words < 0, -1.0, residuals)
    return xyz, residuals


def _metadata_from_ezc3d(c: Any, scan: tuple[set, set, set] | None = None) -> btkMetaData:
    root = btkMetaData("ROOT")
    parameters = c.c3d_swig.parameters()
    scalars = scan[2] if scan is not None else None
    for g in range(parameters.nbGroups()):
        group = parameters.group(g)
        if scan is not None and group.name() not in scan[0]:
            continue  # added by ezc3d
        node = btkMetaData(group.name())
        node._description = group.description()
        node._unlock = not group.isLocked()
        for p in range(group.nbParameters()):
            parameter = group.parameter(p)
            name = parameter.name()
            if scan is not None and (group.name(), name) not in scan[1]:
                continue  # added by ezc3d
            dims = [int(d) for d in parameter.dimension()]
            kind = int(parameter.type())
            info = btkMetaDataInfo()
            if kind == _CHAR:
                strings = [str(s) for s in parameter.valuesAsString()]
                if not dims:
                    dims = [max((len(s) for s in strings), default=0)]
                info._store(_CHAR, dims, strings)
            else:
                if kind in (_BYTE, _INTEGER):
                    values: list[Any] = [int(v) for v in parameter.valuesAsInt()]
                else:
                    values = [float(v) for v in parameter.valuesAsDouble()]
                fmt = kind if kind in (_BYTE, _INTEGER, _REAL) else _REAL
                if dims == [1] and (group.name(), name) in (
                    _SCALARS if scalars is None else scalars
                ):
                    dims = []
                info._store(fmt, dims, values)
            entry = btkMetaData(name, info)
            entry._description = parameter.description()
            entry._unlock = not parameter.isLocked()
            node._children.append(entry)
        root._children.append(node)
    return root


def _read_c3d(path: str) -> btkAcquisition:
    c = ezc3d.c3d(path, extract_forceplat_data=False)
    header = c["header"]
    first = int(header["points"]["first_frame"]) + 1
    last = int(header["points"]["last_frame"]) + 1
    rate = float(header["points"]["frame_rate"])
    root = _metadata_from_ezc3d(c, _parameter_scan(path))
    point_group, analog_group = _group(root, "POINT"), _group(root, "ANALOG")

    points = np.asarray(c["data"]["points"], dtype=np.float64)
    residuals = np.asarray(c["data"]["meta_points"]["residuals"], dtype=np.float64)
    analog_data = np.asarray(c["data"]["analogs"], dtype=np.float64)
    n_points, frames = points.shape[1], points.shape[2]
    if frames == 0 and analog_data.size == 0:
        frames = max(0, last - first + 1)
    n_analogs = analog_data.shape[1] if analog_data.ndim == 3 else 0
    analog_frames = analog_data.shape[2] if analog_data.ndim == 3 else 0
    if frames:
        samples = (
            max(1, analog_frames // frames)
            if n_analogs
            else max(1, round(float(header["analogs"]["frame_rate"]) / rate) if rate else 1)
        )
    else:
        samples = 1

    acq = btkAcquisition()
    acq._metadata = root
    acq._first_frame = first
    if rate:
        acq._point_rate = rate
    acq._frames = frames
    acq._samples_per_frame = samples
    acq._max_interpolation_gap = int(c.c3d_swig.header().nbMaxInterpGap())

    # Motion Analysis Corp. software keeps the labels in POINT:DESCRIPTIONS and marks
    # occluded markers with coordinates of 9999999 (BTK's special case)
    motion_analysis = False
    manufacturer = _group(root, "MANUFACTURER")
    if manufacturer is not None:
        company = _child_info(manufacturer, "Company")
        if (
            company is not None
            and company.ToString()
            and company.ToString(0) == "Motion Analysis Corp."
        ):
            motion_analysis = True
            root.RemoveChild("MANUFACTURER")
    if motion_analysis:
        labels = _collapse(point_group, "DESCRIPTIONS", n_points, "uname*")
        descriptions = [""] * n_points
    else:
        labels = _collapse(point_group, "LABELS", n_points, "uname*")
        descriptions = _collapse(point_group, "DESCRIPTIONS", n_points, "")
    raw = _raw_points(path, c, frames)
    items = []
    for k in range(n_points):
        point = btkPoint(labels[k], 0)
        if raw is not None:
            values, r = raw[0][k], raw[1][k]
        else:  # ezc3d's: NaN where invalid (the files of Nexus and BTK store zeros there)
            values = points[:3, k, :].T.copy()
            r = residuals[0, k, :].copy() if residuals.size else np.zeros(frames)
            invalid = (r < 0) | np.isnan(values).any(axis=1)
            values[invalid] = 0.0
            r[invalid] = -1.0
        if motion_analysis:
            occluded = np.abs(values.sum(axis=1) / 3.0 - 9999999.0) < np.finfo(np.float32).eps
            values[occluded] = 0.0
            r[occluded] = -1.0
        point._values = values
        point._residuals = r
        point._description = descriptions[k]
        items.append(point)
    acq._points._items = items
    acq._points._changed()
    if point_group is not None:
        # BTK takes the first value of POINT:UNITS and <TYPE>_UNITS when they exist ("" if empty)
        info = _child_info(point_group, "UNITS")
        if info is not None:
            acq._units[btkPoint.Marker] = info.ToString(0) if info.ToString() else ""
        for i, name in enumerate(_TYPE_NAMES):
            info = _child_info(point_group, f"{name}_UNITS")
            if info is not None:
                acq._units[i + 1] = info.ToString(0) if info.ToString() else ""
        for i, name in enumerate(_TYPE_NAMES):
            for label in _collapse(point_group, f"{name}S", -1, ""):
                index = acq._point_index(label)
                if index >= 0:
                    acq._points._items[index]._type = i + 1

    # analog channels: ezc3d gives (raw - offset) * scale * gen_scale, as BTK does
    analog_labels = _collapse(analog_group, "LABELS", n_analogs, "uname*")
    analog_descriptions = _collapse(analog_group, "DESCRIPTIONS", n_analogs, "")
    analog_units = _collapse(analog_group, "UNITS", n_analogs, "")
    gains = _collapse(analog_group, "GAIN", -1, 0)
    scales = _collapse(analog_group, "SCALE", n_analogs, 1.0)
    offsets = _collapse(analog_group, "OFFSET", n_analogs, 0.0)
    general_scale = 1.0
    unsigned = False
    if analog_group is not None:
        info = _child_info(analog_group, "GEN_SCALE")
        if info is not None and info.ToDouble():
            general_scale = float(info.ToDouble(0))
            if general_scale == 0.0:
                _warning(
                    "Analog universal scaling factor error. Value zero (0) replaced by one (1)."
                )
                general_scale = 1.0
        info = _child_info(analog_group, "FORMAT")
        if info is not None and info.ToString():
            unsigned = info.ToString(0).strip() == "UNSIGNED"
        info = _child_info(analog_group, "BITS")
        if info is not None:
            bits = int(info.ToInt(0)) if info.ToInt() else 0
            if bits in (8, 10, 12, 14, 16):
                acq._analog_resolution = bits
            else:
                _warning("Unknown analog resolution. Default resolution (12 bits) is used.")
    analogs = []
    for k in range(n_analogs):
        analog = btkAnalog(analog_labels[k], 0)
        analog._values = analog_data[0, k, :].copy()
        analog._description = analog_descriptions[k]
        analog._unit = analog_units[k] if k < len(analog_units) else ""
        analog._gain = _GAIN_FROM_CODE.get(int(gains[k]), 0) if k < len(gains) else 0
        offset = float(offsets[k])
        analog._offset = float(int(offset) % 65536) if unsigned else offset
        analog._scale = float(scales[k]) * general_scale
        analogs.append(analog)
    acq._analogs._items = analogs
    acq._analogs._changed()

    # events: those of the header first (flagged), then those of the EVENT group
    events = []
    header_events = int(c.c3d_swig.header().nbEvents())
    if header_events:
        times = list(c.c3d_swig.header().eventsTime())
        names = list(c.c3d_swig.header().eventsLabel())
        for k in range(header_events):
            time = _to_float32(times[k])
            event = btkEvent(_trim(names[k]) if k < len(names) else "", time)
            event._frame = _c_int(time * rate) + 1
            event._flags = _HEADER_EVENT_FLAG
            events.append(event)
    event_group = _group(root, "EVENT")
    if event_group is None:
        event_group = _group(root, "EVENTS")
        if event_group is not None:
            _warning(
                "EVENTS group found instead of EVENT. The EVENTS group is used to extract events."
            )
    if event_group is not None and event_group._find("USED") >= 0:
        used_info = event_group._children[event_group._find("USED")]._info
        count = int(used_info.ToInt(0)) if used_info is not None and used_info.ToInt() else 0
        event_labels = _collapse(event_group, "LABELS", count, "uname*")
        times = _collapse(event_group, "TIMES", -1, 0.0)
        if len(times) < 2 * count:
            _warning(
                "The EVENT:TIMES doesn't contain the appropriate number of values. The extracted times could be corrupted."
            )
        times = (times + [0.0] * (2 * count))[: 2 * count]
        contexts = (_collapse(event_group, "CONTEXTS", -1, "") + [""] * count)[:count]
        subjects = (_collapse(event_group, "SUBJECTS", -1, "") + [""] * count)[:count]
        descriptions = (_collapse(event_group, "DESCRIPTIONS", -1, "") + [""] * count)[:count]
        icons = (_collapse(event_group, "ICON_IDS", -1, 0) + [0] * count)[:count]
        for k in range(count):
            time = times[2 * k] * 60 + times[2 * k + 1]
            event = btkEvent(
                event_labels[k],
                float(time),
                contexts[k],
                btkEvent.Unknown,
                subjects[k],
                descriptions[k],
                int(icons[k]),
            )
            event._frame = _c_int(math.floor(time * rate + 1.5) if math.isfinite(time) else time)
            events.append(event)
    acq._events._items = events
    acq._events._changed()
    return acq


def _blank_descriptions(acq: btkAcquisition) -> tuple[list[str], list[str]]:
    """BTK writes four blanks for empty descriptions (to stay compatible with Vicon)."""
    blank = " " * 4
    points = [p._description if p._description else blank for p in acq._points._items]
    analogs = [a._description if a._description else blank for a in acq._analogs._items]
    return points, analogs


def _metadata_for_writing(
    acq: btkAcquisition,
) -> tuple[btkMetaData, float, list[float], list[float], float]:
    """The metadata BTK's C3D writer produces: the acquisition's, updated from its data."""
    root = acq._metadata.Clone()
    point_descriptions, analog_descriptions = _blank_descriptions(acq)
    # ANALYSIS (Vicon compatibility)
    analysis = _group(root, "ANALYSIS")
    if analysis is not None:
        number = 0
        used = _child_info(analysis, "USED")
        if used is not None and used.GetDimensionsProduct() != 0 and used.ToInt():
            number = int(used.ToInt(0))
        for name in ("DESCRIPTIONS", "SUBJECTS"):
            info = _child_info(analysis, name)
            if info is not None and info.GetDimensionsProduct() == 0:
                info._store(_CHAR, (4, number), [" " * 4] * number)

    # point scale, from the data (float storage: negative)
    point_scale = 0.1
    largest = 0.0
    for p in acq._points._items:
        if p._values.size:
            largest = max(largest, float(np.abs(p._values).max()))
    current = int(point_scale * 32000)
    if (largest > current or largest <= current / 2) and largest > np.finfo(float).eps:
        point_scale = largest / 32000.0
    # analog scales and offsets, from the channels
    channel_scales = [a._scale for a in acq._analogs._items]
    offsets = [a._offset for a in acq._analogs._items]
    general_scale = 1.0
    smallest = min([abs(s) for s in channel_scales] + [1.0])
    if smallest < 1.0e-5:
        while smallest < 1.0e-3:
            general_scale *= 0.1
            smallest *= 10.0
        channel_scales = [s / general_scale for s in channel_scales]
    unsigned = False
    analog = _group(root, "ANALOG")
    if analog is not None:
        info = _child_info(analog, "FORMAT")
        if info is not None and info.ToString():
            unsigned = info.ToString(0) == "UNSIGNED"

    # POINT
    point = btkMetaDataCreateChild(root, "POINT")
    _create_value(point, "USED", len(acq._points._items), _INTEGER)
    _create_value(point, "SCALE", -point_scale, _REAL)
    _create_value(point, "RATE", acq._point_rate, _REAL)
    _create_value(point, "FRAMES", min(acq._frames, 65535), _INTEGER)
    _create_list(point, "LABELS", [p._label for p in acq._points._items], _CHAR)
    _create_list(point, "DESCRIPTIONS", point_descriptions, _CHAR)
    _create_value(point, "UNITS", acq._units[btkPoint.Marker], _CHAR)
    groups: list[str] = []
    for kind, name in (
        (btkPoint.Angle, "ANGLE"),
        (btkPoint.Scalar, "SCALAR"),
        (btkPoint.Power, "POWER"),
        (btkPoint.Force, "FORCE"),
        (btkPoint.Moment, "MOMENT"),
    ):
        labels = [p._label for p in acq._points._items if p._type == kind]
        if labels:
            _create_list(point, f"{name}S", labels, _CHAR)
            _create_value(point, f"{name}_UNITS", acq._units[kind], _CHAR)
            groups += [f"{name}S", name]
    if groups:
        width = max(len(g) for g in groups)
        info = btkMetaDataInfo()
        info._store(_CHAR, (width, 2, len(groups) // 2), groups)
        index = point._find("TYPE_GROUPS")
        if index >= 0 and point._children[index]._info is not None:
            point._children[index]._info = info
        else:
            point._children.append(btkMetaData("TYPE_GROUPS", info))

    # ANALOG
    analog = btkMetaDataCreateChild(root, "ANALOG")
    analogs = acq._analogs._items
    _create_value(analog, "USED", len(analogs), _INTEGER)
    _create_list(analog, "LABELS", [a._label for a in analogs], _CHAR)
    _create_list(analog, "DESCRIPTIONS", analog_descriptions, _CHAR)
    _create_list(analog, "UNITS", [a._unit for a in analogs], _CHAR)
    _create_list(analog, "GAIN", [_GAIN_TO_CODE.get(a._gain, 0) for a in analogs], _INTEGER)
    _create_list(analog, "SCALE", [_to_float32(s) for s in channel_scales], _REAL)
    if any(abs(math.modf(o)[0]) > 1e-5 for o in offsets):
        _create_list(analog, "OFFSET", [_to_float32(o) for o in offsets], _REAL)
    else:
        _create_list(analog, "OFFSET", [_to_int16(o) for o in offsets], _INTEGER)
    _create_value(analog, "GEN_SCALE", general_scale, _REAL)
    _create_value(analog, "RATE", acq._point_rate * acq._samples_per_frame, _REAL)
    _create_value(analog, "BITS", acq._analog_resolution, _INTEGER)
    _create_value(analog, "FORMAT", "UNSIGNED" if unsigned else "SIGNED", _CHAR)

    # FORCE_PLATFORM (an empty group when there is none)
    if _group(root, "FORCE_PLATFORM") is None:
        plates = btkMetaDataCreateChild(root, "FORCE_PLATFORM")
        _create_value(plates, "USED", 0, _INTEGER)
        _create_list(plates, "ZERO", [1, 0], _INTEGER)
        for name, dims in (
            ("TYPE", (0,)),
            ("CORNERS", (3, 4, 0)),
            ("ORIGIN", (3, 0)),
            ("CHANNEL", (6, 0)),
        ):
            info = btkMetaDataInfo()
            info._store(_REAL if name in ("CORNERS", "ORIGIN") else _INTEGER, dims, [])
            _replace_child(plates, name, info)

    # TRIAL
    trial = btkMetaDataCreateChild(root, "TRIAL")
    for name, frame in (
        ("ACTUAL_START_FIELD", acq._first_frame),
        ("ACTUAL_END_FIELD", acq._first_frame + acq._frames - 1),
    ):
        high = frame >> 16
        _create_list(trial, name, [_to_int16(frame - (high << 16)), _to_int16(high)], _INTEGER)

    # EVENT and EVENT_CONTEXT
    events = acq._events._items
    if events:
        event = btkMetaDataCreateChild(root, "EVENT")
        _create_value(event, "USED", len(events), _INTEGER)
        contexts, labels, descriptions, times, subjects, flags, icons = [], [], [], [], [], [], []
        unique: list[str] = []
        for e in events:
            contexts.append(e._context)
            if e._context.lower() == "general":
                flags.append(1)
            else:
                flags.append(0)
            if e._context and all(u.lower() != e._context.lower() for u in unique):
                unique.append(e._context)
            labels.append(e._label)
            descriptions.append(e._description)
            minutes = _to_float32(float(_c_int(e._time / 60)))
            times += [minutes, _to_float32(e._time - minutes * 60)]
            subjects.append(e._subject)
            icons.append(e._id)
        _create_list(event, "CONTEXTS", contexts, _CHAR)
        _create_list(event, "LABELS", labels, _CHAR)
        _create_list(event, "DESCRIPTIONS", descriptions, _CHAR)
        _create_list(event, "TIMES", times, _REAL, columns=2)
        _create_list(event, "SUBJECTS", subjects, _CHAR)
        _create_list(event, "GENERIC_FLAGS", flags, _BYTE)
        _create_list(event, "ICON_IDS", icons, _INTEGER)
        context_group = _group(root, "EVENT_CONTEXT")
        has_labels = context_group is not None and context_group._find("LABELS") >= 0
        if unique and not has_labels:
            context_group = btkMetaDataCreateChild(root, "EVENT_CONTEXT")
            _create_value(context_group, "USED", len(unique), _INTEGER)
            _create_list(context_group, "ICON_IDS", [0] * len(unique), _INTEGER)
            _create_list(context_group, "LABELS", unique, _CHAR)
            _create_list(context_group, "DESCRIPTIONS", [""] * len(unique), _CHAR)
            _create_list(context_group, "COLOURS", [0] * (3 * len(unique)), _INTEGER)
    else:
        root.RemoveChild("EVENT")
    return root, point_scale, channel_scales, offsets, general_scale


def _ezc3d_parameter(info: btkMetaData | None) -> Any:
    """A metadata entry as one of ezc3d's parameter dictionaries."""
    assert info is not None and info._info is not None
    data = info._info
    dims = list(data._dims)
    if data._format == _CHAR:
        value: Any = list(data._values)  # padded to the first dimension, as BTK writes them
        kind = _CHAR
    else:
        shape = dims if dims else [1]
        array = np.array(data._values, dtype=np.float64 if data._format == _REAL else np.int64)
        if array.size != _product(shape):
            array = np.resize(array, _product(shape)) if _product(shape) else np.zeros(0)
            shape = list(array.shape) if not dims else shape
        value = array.reshape(shape, order="F") if array.size else np.zeros(shape)
        kind = data._format
    return {
        "type": kind,
        "value": value,
        "description": info._description,
        "is_locked": not info._unlock,
    }


def _write_c3d(acq: btkAcquisition, path: str) -> None:
    root, point_scale, _, _, _ = _metadata_for_writing(acq)
    c = ezc3d.c3d()
    parameters: dict = {}
    for group in root._children:
        entries: dict = {
            "__METADATA__": {"DESCRIPTION": group._description, "IS_LOCKED": not group._unlock}
        }
        for child in group._children:
            if child._info is None or child._label == "DATA_START":
                continue
            entries[child._label] = _ezc3d_parameter(child)
        parameters[group._label] = entries
    for name in ("POINT", "ANALOG"):
        parameters.setdefault(name, {"__METADATA__": {"DESCRIPTION": "", "IS_LOCKED": False}})
    storage = c["parameters"]  # ezc3d's mapping: item assignment and deletion only
    for key in list(storage.keys()):
        del storage[key]
    for key, value in parameters.items():
        storage[key] = value

    frames = acq._frames
    n_points = len(acq._points._items)
    points = np.ones((4, n_points, frames))
    residuals = np.zeros((1, n_points, frames))
    for k, p in enumerate(acq._points._items):
        values = p._values
        r = p._residuals
        if values.shape[0] != frames:
            values = np.resize(values, (frames, 3)) if values.size else np.zeros((frames, 3))
        if r.shape[0] != frames:
            r = np.resize(r, frames) if r.size else np.zeros(frames)
        points[:3, k, :] = values.T
        residuals[0, k, :] = r
    c["data"]["points"] = points
    c["data"]["meta_points"]["residuals"] = residuals
    c["data"]["meta_points"]["camera_masks"] = np.zeros((7, n_points, frames), dtype=bool)
    analog_frames = frames * acq._samples_per_frame
    analogs = np.zeros((1, len(acq._analogs._items), analog_frames))
    for k, a in enumerate(acq._analogs._items):
        values = a._values
        if values.shape[0] != analog_frames:
            values = np.resize(values, analog_frames) if values.size else np.zeros(analog_frames)
        analogs[0, k, :] = values
    c["data"]["analogs"] = analogs
    c["header"]["points"]["first_frame"] = acq._first_frame - 1
    target = str(path)
    folder = os.path.dirname(os.path.abspath(target))
    os.makedirs(folder, exist_ok=True)
    try:  # keep the strings' padding (BTK writes four blanks for empty descriptions)
        c.write(target, keep_trailing_spaces=True)
    except TypeError:  # ezc3d older than 1.6
        c.write(target)
    _patch_header_scale(target, -point_scale, acq._max_interpolation_gap)
    _patch_points(target, acq, point_scale)


def _patch_points(path: str, acq: btkAcquisition, scale: float) -> None:
    """Rewrite the point block the way BTK writes it: coordinates as held (also for invalid
    samples) and the residual word of the C3D standard (-1 when invalid, else the residual in
    units of the point scale in its low byte). ezc3d 1.7 puts the residual in the high byte,
    where the standard keeps the camera mask, so other readers would misread it."""
    points = acq._points._items
    frames = acq._frames
    if not points or not frames:
        return
    per_frame = 4 * len(points) + len(acq._analogs._items) * acq._samples_per_frame
    block = np.zeros((frames, len(points), 4), dtype=np.float32)
    for k, point in enumerate(points):
        values = (
            np.resize(point._values, (frames, 3)) if point._values.size else np.zeros((frames, 3))
        )
        residuals = (
            np.resize(point._residuals, frames) if point._residuals.size else np.zeros(frames)
        )
        block[:, k, :3] = values
        with np.errstate(invalid="ignore", over="ignore"):
            steps = np.clip(np.nan_to_num(np.trunc(residuals / scale)), -(2**31), 2**31 - 1)
        low = ((steps.astype(np.int64) + 128) % 256 - 128) & 0xFF  # static_cast<int8_t>
        block[:, k, 3] = np.where(residuals >= 0, low, -1).astype(np.float32)
    with open(path, "r+b") as f:
        header = f.read(512)
        if len(header) < 512 or header[1] != 0x50:
            return
        (start,) = struct.unpack_from("<H", header, 16)
        f.seek((start - 1) * 512)
        data = f.read(frames * per_frame * 4)
        if len(data) != frames * per_frame * 4:
            _warning(
                "Unexpected layout of the written file: its residuals are left as ezc3d wrote them."
            )
            return
        values = np.frombuffer(data, dtype="<f4").reshape(frames, per_frame).copy()
        values[:, : 4 * len(points)] = block.reshape(frames, -1)
        f.seek((start - 1) * 512)
        f.write(values.astype("<f4").tobytes())


def _patch_header_scale(path: str, scale: float, max_gap: int) -> None:
    """Make the header's point scale match POINT:SCALE (ezc3d writes -1 there; readers that
    trust the header, BTK among them, would misread the residuals) and keep the acquisition's
    maximum interpolation gap (ezc3d writes 10)."""
    with open(path, "r+b") as f:
        header = f.read(512)
        if len(header) < 512 or header[1] != 0x50:
            return
        f.seek((header[0] - 1) * 512)
        parameter_header = f.read(4)
        if len(parameter_header) < 4:
            return
        processor = parameter_header[3]
        if processor == 84:
            fmt = "<f"
        elif processor == 86:
            fmt = ">f"
        else:
            return
        f.seek(12)
        f.write(struct.pack(fmt, scale))
        f.seek(10)  # word 6: the maximum interpolation gap, which BTK keeps
        f.write(struct.pack(fmt[0] + "H", max(0, min(int(max_gap), 65535))))


# --------------------------------------------------------------------------- force platforms

_PLATFORM_SHAPES = {1: (6, 6), 2: (6, 6), 3: (8, 8), 4: (6, 6), 5: (8, 6), 6: (12, 12)}
"""Calibration matrix rows and channels of each force platform type (BTK's)."""


class btkForcePlatform:
    """A force platform: type, origin, corners, calibration matrix and analog channels."""

    def __init__(self, platform_type: int = 0) -> None:
        self._type = int(platform_type)
        rows, channels = _PLATFORM_SHAPES.get(self._type, (0, 0))
        self._origin = np.zeros(3)
        self._corners = 250.0 * np.array(
            [[1.0, -1.0, -1.0, 1.0], [1.0, 1.0, -1.0, -1.0], [0.0, 0.0, 0.0, 0.0]]
        )
        self._cal_matrix = np.eye(rows, channels)
        self._channels = btkAnalogCollection()
        self._channels._items = [None] * channels

    def GetType(self) -> int:
        return self._type

    def GetOrigin(self) -> np.ndarray:
        return self._origin.reshape(3, 1).copy()

    def SetOrigin(self, *args: Any) -> None:
        values = args if len(args) == 3 else np.asarray(args[0], dtype=float).ravel()
        self._origin = np.array([float(v) for v in values])

    def GetCorners(self) -> np.ndarray:
        return self._corners.copy()

    def SetCorners(self, corners: Any) -> None:
        self._corners = np.array(corners, dtype=np.float64).reshape(3, 4)

    def GetCorner(self, index: int) -> np.ndarray:
        return self._corners[:, index].reshape(3, 1).copy()

    def SetCorner(self, *args: Any) -> None:
        if len(args) == 3:  # (row, column, value)
            self._corners[int(args[0]), int(args[1])] = float(args[2])
        elif len(args) == 4:  # (index, x, y, z)
            self._corners[:, int(args[0])] = [float(a) for a in args[1:]]
        else:
            self._corners[:, int(args[0])] = np.asarray(args[1], dtype=float).ravel()

    def GetCalMatrix(self) -> np.ndarray:
        return self._cal_matrix.copy()

    def SetCalMatrix(self, matrix: Any) -> None:
        self._cal_matrix = np.array(matrix, dtype=np.float64)

    def GetChannels(self) -> btkAnalogCollection:
        return self._channels

    def GetChannelNumber(self) -> int:
        return len(self._channels._items)

    def GetChannel(self, key: Any) -> btkAnalog:
        if isinstance(key, str):
            for channel in self._channels._items:
                if channel is not None and channel._label == key:
                    return channel
            raise RuntimeError("ForcePlatform::GetChannel(string)")
        if not 0 <= int(key) < len(self._channels._items):
            raise RuntimeError("ForcePlatform::GetChannel(int)")
        return self._channels._items[int(key)]

    def SetChannel(self, index: int, channel: btkAnalog) -> None:
        self._channels._items[int(index)] = channel
        self._channels._changed()

    def SetChannels(self, channels: btkAnalogCollection) -> None:
        self._channels = channels

    def Clone(self) -> btkForcePlatform:
        return copy.deepcopy(self)


class btkForcePlatformsExtractor:
    """The force platforms of an acquisition (FORCE_PLATFORM group and analog channels);
    types 4 and 5 have their channels multiplied by the calibration matrix."""

    def __init__(self) -> None:
        self._input: btkAcquisition | None = None
        self._output = btkForcePlatformCollection()
        self._output._source = self

    def SetInput(self, acquisition: btkAcquisition) -> None:
        self._input = acquisition

    def GetInput(self) -> btkAcquisition | None:
        return self._input

    def GetOutput(self) -> btkForcePlatformCollection:
        return self._output

    def Update(self) -> None:
        output = self._output
        acq = self._input
        group = _group(acq._metadata, "FORCE_PLATFORM") if acq is not None else None
        if acq is None or group is None:
            output._items = []
            output._changed()
            return
        info = _child_info(group, "USED")
        count = int(info.ToInt(0)) if info is not None and info.ToInt() else 0
        types = [1] * count
        info = _child_info(group, "TYPE")
        if info is not None:
            found = list(info.ToInt())
            if len(found) < count:
                _warning(
                    "FORCE_PLATFORM:USED and FORCE_PLATFORM:TYPE do not indicate the same number of force platforms. The lower is kept: FORCE_PLATFORM:TYPE"
                )
                count = len(found)
            elif len(found) > count:
                _warning(
                    "FORCE_PLATFORM:USED and FORCE_PLATFORM:TYPE do not indicate the same number of force platforms. The lower is kept: FORCE_PLATFORM:USED"
                )
            types = found[:count]
        channels_index: list[int] = []
        channel_step = 0
        info = _child_info(group, "CHANNEL")
        if group._find("CHANNEL") < 0:
            _warning(
                "No FORCE_PLATFORM::CHANNEL entry. Impossible to extract analog channels associated with the force platform(s). Force platforms' data are empty."
            )
            count = 0
        elif info is None or len(info.GetDimensions()) != 2:
            _warning(
                "Wrong format for the FORCE_PLATFORM::CHANNEL entry. Impossible to extract analog channels associated with the force platform(s). Force platforms' data are empty."
            )
            count = 0
        else:
            channels_index = list(info.ToInt())
            channel_step = info.GetDimension(0)
        origin = _child_info(group, "ORIGIN")
        if origin is None:
            _warning("No FORCE_PLATFORM::ORIGIN entry. Default values are used.")
        corners = _child_info(group, "CORNERS")
        if corners is None:
            _warning("No FORCE_PLATFORM::CORNERS entry. Default values are used.")
        calibration = _child_info(group, "CAL_MATRIX")
        calibration_step = 0
        if calibration is None:
            if any(t > 3 for t in types):
                _warning(
                    "No FORCE_PLATFORM::CAL_MATRIX entry. Force platform which requires a calibration matrix to convert volts in newtons will not be scaled."
                )
        else:
            dims = calibration.GetDimensions()
            calibration_step = (dims[0] if dims else 0) * (dims[1] if len(dims) > 1 else 0)
        analogs = acq._analogs._items
        platforms: list[Any] = []
        extracted, coefficients = 0, 0
        for i in range(count):
            kind = types[i]
            if kind not in (1, 2, 3, 4, 5):
                _error(
                    f"Force Platform type {kind} is not yet supported. Please, report this to the developers"
                    if kind in (6, 7, 11, 12, 21)
                    else "Unsupported force platform type. Impossible to extract corresponding data"
                )
                platform = btkForcePlatform(kind)
                platform._channels._items = []
                platforms.append(platform)
                extracted += channel_step
                coefficients += calibration_step
                continue
            platform = btkForcePlatform(kind)
            if origin is not None and len(origin._values) >= 3 * (i + 1):
                platform._origin = np.array([origin.ToDouble(3 * i + k) for k in range(3)])
            if corners is not None and len(corners._values) >= 12 * (i + 1):
                for c in range(4):
                    for r in range(3):
                        platform._corners[r, c] = corners.ToDouble(r + c * 3 + i * 12)
            if calibration is not None:
                rows, cols = platform._cal_matrix.shape
                if len(calibration._values) >= coefficients + rows * cols:
                    matrix = np.zeros((rows, cols))
                    for col in range(cols):
                        for row in range(rows):
                            matrix[row, col] = calibration.ToDouble(row + col * rows + coefficients)
                    platform._cal_matrix = matrix
            elif kind > 3:
                _warning(
                    f"No calibration matrix for force platform #{i}. Its data won't be scaled."
                )
            number = platform.GetChannelNumber()
            valid = number + extracted <= len(channels_index) and all(
                1 <= channels_index[extracted + k] <= len(analogs) for k in range(number)
            )
            if valid:
                if kind in (4, 5):
                    data = np.column_stack(
                        [analogs[channels_index[extracted + k] - 1]._values for k in range(number)]
                    )
                    data = data @ platform._cal_matrix.T
                    for k in range(number):
                        source = analogs[channels_index[extracted + k] - 1]
                        channel = btkAnalog(source._label, 0)
                        channel._description = source._description
                        channel._values = data[:, k].copy()
                        platform._channels._items[k] = channel
                else:
                    for k in range(number):
                        platform._channels._items[k] = analogs[
                            channels_index[extracted + k] - 1
                        ].Clone()
            else:
                _warning(
                    f"Error(s) occurred during channels extraction for force platform #{i + 1}. Replacement by vector of zeros."
                )
                for k in range(number):
                    platform._channels._items[k] = btkAnalog(
                        f"FP{i + 1}C{k + 1}", acq.GetAnalogFrameNumber()
                    )
            platforms.append(platform)
            extracted += channel_step
            coefficients += calibration_step
        output._items = platforms
        output._changed()


def _child_info(group: btkMetaData, label: str) -> btkMetaDataInfo | None:
    index = group._find(label)
    return group._children[index]._info if index >= 0 else None


class btkWrench:
    """A wrench: position, force and moment points ("label", "label.F", "label.M")."""

    def __init__(self, *args: Any) -> None:
        label = str(args[0]) if args and isinstance(args[0], str) else ""
        frames = int(args[-1]) if args and _is_int(args[-1]) else 0
        self._position = btkPoint(label, frames)
        self._force = btkPoint(label + ".F", frames, btkPoint.Force)
        self._moment = btkPoint(label + ".M", frames, btkPoint.Moment)

    def GetPosition(self) -> btkPoint:
        return self._position

    def SetPosition(self, point: btkPoint) -> None:
        self._position = point

    def GetForce(self) -> btkPoint:
        return self._force

    def SetForce(self, point: btkPoint) -> None:
        self._force = point

    def GetMoment(self) -> btkPoint:
        return self._moment

    def SetMoment(self, point: btkPoint) -> None:
        self._moment = point

    def GetFrameNumber(self) -> int:
        return self._position.GetFrameNumber()

    def SetFrameNumber(self, frames: int) -> None:
        if frames <= 0:
            _error("Impossible to set a number of frames lower or equal than 0.")
            return
        for point in (self._position, self._force, self._moment):
            point.SetFrameNumber(frames)

    def Clone(self) -> btkWrench:
        return copy.deepcopy(self)


class btkForcePlatformWrenchFilter:
    """Each platform's wrench at the centre of its working surface (in the global frame by
    default), from its channels. Port of BTK's ForcePlatformWrenchFilter."""

    _prefix = "FPW"

    def __init__(self) -> None:
        self._input: btkForcePlatformCollection | None = None
        self._output = btkWrenchCollection()
        self._output._source = self
        self._global = True

    def SetInput(self, platforms: Any) -> None:
        if isinstance(platforms, btkForcePlatform):
            collection = btkForcePlatformCollection()
            collection._items = [platforms]
            platforms = collection
        self._input = platforms

    def GetInput(self) -> btkForcePlatformCollection | None:
        return self._input

    def GetOutput(self) -> btkWrenchCollection:
        return self._output

    def SetTransformToGlobalFrame(self, activation: bool = False) -> None:
        self._global = bool(activation)

    def GetTransformToGlobalFrame(self) -> bool:
        return self._global

    def Update(self) -> None:
        platforms = self._input
        if platforms is None:
            return
        if platforms._source is not None:  # BTK's pipeline brings the input up to date first
            platforms._source.Update()
        output = self._output
        for number, platform in enumerate(platforms._items, start=1):
            if platform is None or platform.GetChannelNumber() == 0:
                _warning(f"Unexpected number of analog channels (0) for force platform #{number}")
                continue
            channels = [ch._values for ch in platform._channels._items]
            frames = channels[0].shape[0]
            if number <= len(output._items):
                wrench = output._items[number - 1]
                wrench.SetFrameNumber(frames)
            else:
                wrench = btkWrench(f"{self._prefix}{number}", frames)
                output._items.append(wrench)
            force = np.zeros((frames, 3))
            moment = np.zeros((frames, 3))
            position = np.zeros((frames, 3))
            kind = platform._type
            if kind == 1:
                force[:, 0], force[:, 1], force[:, 2] = channels[0], channels[1], channels[2]
                position[:, 0], position[:, 1] = channels[3], channels[4]
                moment[:, 2] = channels[5]
            elif kind in (2, 4, 5):
                for k in range(3):
                    force[:, k] = channels[k]
                    moment[:, k] = channels[3 + k]
            elif kind == 3:
                ox, oy = platform._origin[0], platform._origin[1]
                force[:, 0] = channels[0] + channels[1]
                force[:, 1] = channels[2] + channels[3]
                force[:, 2] = channels[4] + channels[5] + channels[6] + channels[7]
                moment[:, 0] = oy * (channels[4] + channels[5] - channels[6] - channels[7])
                moment[:, 1] = ox * (channels[5] + channels[6] - channels[4] - channels[7])
                moment[:, 2] = oy * (channels[1] - channels[0]) + ox * (channels[2] - channels[3])
            else:
                _error(
                    f"Force Platform type {kind} is not yet supported. Please, report this to the developers"
                )
            residual = np.zeros(frames)
            if kind == 1:
                self._finish_type1(force, moment, position, residual, platform, number)
            elif kind in (2, 4, 5):
                self._finish_amti(force, moment, position, residual, platform, number)
            elif kind == 3:
                self._finish_kistler(force, moment, position, residual, platform, number)
            if self._global:
                force, moment, position = _to_global(force, moment, position, platform._corners)
            wrench._force._values, wrench._moment._values, wrench._position._values = (
                force,
                moment,
                position,
            )
            wrench._force._residuals = np.zeros(frames)
            wrench._moment._residuals = np.zeros(frames)
            wrench._position._residuals = residual
        output._items = output._items[: len(platforms._items)]
        output._changed()

    def _finish_type1(
        self,
        force: np.ndarray,
        moment: np.ndarray,
        position: np.ndarray,
        residual: np.ndarray,
        platform: btkForcePlatform,
        number: int,
    ) -> None:
        fx, fy, fz = force[:, 0], force[:, 1], force[:, 2]
        px, py, pz = position[:, 0], position[:, 1], position[:, 2]
        moment[:, 0] -= fy * pz - py * fz
        moment[:, 1] -= fz * px - pz * fx
        moment[:, 2] -= fx * py - px * fy

    def _finish_amti(
        self,
        force: np.ndarray,
        moment: np.ndarray,
        position: np.ndarray,
        residual: np.ndarray,
        platform: btkForcePlatform,
        number: int,
    ) -> None:
        return None

    def _finish_kistler(
        self,
        force: np.ndarray,
        moment: np.ndarray,
        position: np.ndarray,
        residual: np.ndarray,
        platform: btkForcePlatform,
        number: int,
    ) -> None:
        return None


def _to_global(
    force: np.ndarray, moment: np.ndarray, position: np.ndarray, corners: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BTK's ``TransformToGlobal``: the platform frame from its corners (x from corner 2 to 1,
    z normal to the surface) and its origin at the middle of corners 1 and 3."""
    rotation = np.zeros((3, 3))
    rotation[:, 0] = corners[:, 0] - corners[:, 1]
    rotation[:, 0] /= np.linalg.norm(rotation[:, 0])
    rotation[:, 2] = np.cross(rotation[:, 0], corners[:, 0] - corners[:, 3])
    rotation[:, 2] /= np.linalg.norm(rotation[:, 2])
    rotation[:, 1] = np.cross(rotation[:, 2], rotation[:, 0])
    translation = (corners[:, 0] + corners[:, 2]) / 2
    return force @ rotation.T, moment @ rotation.T, position @ rotation.T + translation


class btkGroundReactionWrenchFilter(btkForcePlatformWrenchFilter):
    """Each platform's ground reaction wrench at its point of wrench application (PWA,
    Shimba 1984), in the global frame. Port of BTK's GroundReactionWrenchFilter: the PWA is set
    to 0 (residual -1) where the force is null or, with the threshold on, where |Fz| is at most
    the threshold."""

    _prefix = "GRW"

    def __init__(self) -> None:
        super().__init__()
        self._threshold_on = False
        self._threshold = 0.0

    def GetThresholdState(self) -> bool:
        return self._threshold_on

    def SetThresholdState(self, activated: bool = False) -> None:
        self._threshold_on = bool(activated)

    def GetThresholdValue(self) -> float:
        return self._threshold

    def SetThresholdValue(self, value: float) -> None:
        if value < 0.0:
            _warning(
                "Negative threshold has no effect on the algorithm because it compares the threshold value with the absolute value of Fz."
            )
        self._threshold = float(value)

    def _finish_type1(
        self,
        force: np.ndarray,
        moment: np.ndarray,
        position: np.ndarray,
        residual: np.ndarray,
        platform: btkForcePlatform,
        number: int,
    ) -> None:
        return None  # BTK leaves type-1 platforms as they are

    def _finish_amti(
        self,
        force: np.ndarray,
        moment: np.ndarray,
        position: np.ndarray,
        residual: np.ndarray,
        platform: btkForcePlatform,
        number: int,
    ) -> None:
        origin = platform._origin.copy()
        if origin[2] > 0:
            _warning(
                f"Origin for the force platform #{number} seems to be located from the center of the working surface instead of the inverse. Data are inverted to locate the center of the working surface from the platform's origin."
            )
            origin *= -1
        self._finish(force, moment, position, residual, origin)

    def _finish_kistler(
        self,
        force: np.ndarray,
        moment: np.ndarray,
        position: np.ndarray,
        residual: np.ndarray,
        platform: btkForcePlatform,
        number: int,
    ) -> None:
        origin = np.array([0.0, 0.0, platform._origin[2]])
        if origin[2] > 0:
            _warning(
                f"Vertical offset between the origin of the force platform #{number} and the center of the working surface seems to be misconfigured (positive value). The opposite of this offset is used."
            )
            origin[2] *= -1
        self._finish(force, moment, position, residual, origin)

    def _finish(
        self,
        force: np.ndarray,
        moment: np.ndarray,
        position: np.ndarray,
        residual: np.ndarray,
        origin: np.ndarray,
    ) -> None:
        fx, fy, fz = force[:, 0], force[:, 1], force[:, 2]
        mx, my, mz = moment[:, 0].copy(), moment[:, 1].copy(), moment[:, 2].copy()
        ox, oy, oz = origin
        norm = fx * fx + fy * fy + fz * fz
        mx += fy * oz - oy * fz
        my += fz * ox - oz * fx
        mz += fx * oy - ox * fy
        with np.errstate(divide="ignore", invalid="ignore"):
            px = (fy * mz - fz * my) / norm - (fx * fx * my - fx * (fy * mx)) / (norm * fz)
            py = (fz * mx - fx * mz) / norm - (fx * (fy * my) - fy * fy * mx) / (norm * fz)
        pz = np.zeros_like(px)
        off = norm == 0.0
        if self._threshold_on:
            off |= np.abs(fz) <= self._threshold
        px[off] = 0.0
        py[off] = 0.0
        residual[off] = -1.0
        mx += fy * pz - py * fz
        my += fz * px - pz * fx
        mz += fx * py - px * fy
        moment[:, 0], moment[:, 1], moment[:, 2] = mx, my, mz
        position[:, 0], position[:, 1], position[:, 2] = px, py, pz


# BTK's licence, for the conventions and computations ported here:
#
# The Biomechanical ToolKit
# Copyright (c) 2009-2014, Arnaud Barré
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without modification, are
# permitted provided that the following conditions are met:
#
#     * Redistributions of source code must retain the above copyright notice, this list of
#       conditions and the following disclaimer.
#     * Redistributions in binary form must reproduce the above copyright notice, this list
#       of conditions and the following disclaimer in the documentation and/or other
#       materials provided with the distribution.
#     * Neither the name(s) of the copyright holders nor the names of its contributors may
#       be used to endorse or promote products derived from this software without specific
#       prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS
# OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
# MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
# HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR
# TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
# EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
