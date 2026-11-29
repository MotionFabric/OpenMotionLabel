"""Vicon VSK (calibrated subject) and VST (template) files.

Both are XML: ``KinematicModel > Parameters / Skeleton > Segment (nested) / MarkerSet >
Markers / Sticks``. Marker ``POSITION`` values are in segment coordinates and may name
parameters (``"LASIx -ASISy LASIz"``), which are resolved here.

Real VSK files are not always well-formed: some saved Nexus subjects carry a truncated
attribute (``REQUIR56"/>``). When strict XML parsing fails, a tolerant tag scanner reads
every intact element and the problems are listed in :attr:`Vsk.warnings`.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openmotionlabel.markerset.schema import MarkerSet

__all__ = ["Vsk", "VskMarker", "VskSegment", "read_vsk"]


@dataclass(frozen=True)
class VskMarker:
    name: str
    segment: str | None
    """None when the file does not say (uncalibrated subject stubs)."""
    position: tuple[float, float, float]
    """Segment coordinates (mm); NaN where a parameter could not be resolved."""
    status: str = "required"
    rgb: tuple[int, int, int] | None = None
    radius: float | None = None


@dataclass(frozen=True)
class VskSegment:
    name: str
    parent: str | None
    joint: str | None = None
    """Joint type to the parent, e.g. ``JointBall``."""


@dataclass
class Vsk:
    model: str
    version: str
    parameters: dict[str, float]
    segments: list[VskSegment]
    markers: list[VskMarker]
    sticks: list[tuple[str, str]]
    warnings: list[str] = field(default_factory=list)

    def marker(self, name: str) -> VskMarker:
        for m in self.markers:
            if m.name == name:
                return m
        raise KeyError(name)

    def to_markerset(self, name: str | None = None) -> MarkerSet:
        """A marker set with this subject's segments, markers and sticks.

        Each segment's markers become a labeling cluster; left/right pairs are inferred.
        """
        known = {m.name for m in self.markers}
        clusters: dict[str, list[str]] = {}
        for m in self.markers:
            if m.segment is not None:
                clusters.setdefault(m.segment, []).append(m.name)
        return MarkerSet.model_validate(
            {
                "name": name or f"{self.model or 'VSK'} subject",
                "description": f"Imported from a Vicon {self.model} {self.version} VSK/VST file.",
                "segments": [{"name": s.name, "parent": s.parent} for s in self.segments],
                "markers": [
                    {
                        "name": m.name,
                        "segment": m.segment,
                        "optional": m.status.lower() != "required",
                    }
                    for m in self.markers
                ],
                "clusters": [
                    {"name": segment, "markers": names}
                    for segment, names in clusters.items()
                    if len(names) >= 2
                ],
                "sticks": [list(s) for s in self.sticks if s[0] in known and s[1] in known],
            }
        )


# --------------------------------------------------------------------------- parsing

_TAG = re.compile(r"<(/?)([A-Za-z_][\w.\-]*)([^<>]*?)(/?)>", re.DOTALL)
_ATTR = re.compile(r'([A-Za-z_][\w.\-]*)\s*=\s*"([^"]*)"')


@dataclass
class _Element:
    tag: str
    attrs: dict[str, str]
    ancestors: list[tuple[str, dict[str, str]]]


def _strict_elements(root: ET.Element) -> Iterator[_Element]:
    def walk(node: ET.Element, ancestors: list[tuple[str, dict[str, str]]]) -> Iterator[_Element]:
        yield _Element(node.tag, dict(node.attrib), ancestors)
        for child in node:
            yield from walk(child, [*ancestors, (node.tag, dict(node.attrib))])

    yield from walk(root, [])


def _tolerant_elements(text: str, warnings: list[str]) -> Iterator[_Element]:
    stack: list[tuple[str, dict[str, str]]] = []
    for match in _TAG.finditer(text):
        closing, tag, body, self_closing = match.groups()
        if closing:
            while stack:
                if stack.pop()[0] == tag:
                    break
            continue
        attrs = dict(_ATTR.findall(body))
        leftover = _ATTR.sub("", body).strip().rstrip("/").strip()
        if leftover:
            line = text.count("\n", 0, match.start()) + 1
            label = attrs.get("NAME", tag)
            warnings.append(
                f"line {line}: damaged attributes in <{tag}> {label!r} ({leftover!r} ignored)"
            )
        yield _Element(tag, attrs, list(stack))
        if not self_closing:
            stack.append((tag, attrs))


def read_vsk(path: str | Path) -> Vsk:
    """Read a VSK or VST file."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    warnings: list[str] = []
    try:
        elements = list(_strict_elements(ET.fromstring(text)))
    except ET.ParseError as error:
        warnings.append(f"not well-formed XML ({error}); read in tolerant mode")
        elements = list(_tolerant_elements(text, warnings))
    return _build(elements, warnings)


def _build(elements: list[_Element], warnings: list[str]) -> Vsk:
    model = version = ""
    parameters: dict[str, float] = {}
    segments: dict[str, VskSegment] = {}
    raw_markers: list[dict[str, str]] = []
    sticks: list[tuple[str, str]] = []

    for el in elements:
        if el.tag == "KinematicModel":
            model, version = el.attrs.get("MODEL", ""), el.attrs.get("VERSION", "")
        elif el.tag in ("StaticParameter", "Parameter"):
            name = el.attrs.get("NAME")
            if not name:
                continue
            raw = el.attrs.get("VALUE", el.attrs.get("PRIOR"))
            if "VALUE" not in el.attrs and raw is not None:
                warnings.append(f"parameter {name}: no VALUE, used PRIOR {raw}")
            value = _to_float(raw)
            if value is not None:
                parameters[name] = value
        elif el.tag == "Segment" and el.attrs.get("NAME"):
            parent = next(
                (a.get("NAME") for t, a in reversed(el.ancestors) if t == "Segment"), None
            )
            segments[el.attrs["NAME"]] = VskSegment(el.attrs["NAME"], parent)
        elif el.tag.startswith("Joint") and el.ancestors and el.ancestors[-1][0] == "Segment":
            owner = el.ancestors[-1][1].get("NAME")
            if owner in segments:
                segments[owner] = VskSegment(owner, segments[owner].parent, el.tag)
        elif el.tag == "Marker" and el.attrs.get("NAME"):
            raw_markers.append(el.attrs)
        elif el.tag == "Stick" and "MARKER1" in el.attrs and "MARKER2" in el.attrs:
            sticks.append((el.attrs["MARKER1"], el.attrs["MARKER2"]))

    markers = [
        VskMarker(
            name=attrs["NAME"],
            segment=attrs.get("SEGMENT") or None,
            position=_resolve_position(
                attrs.get("POSITION", ""), parameters, attrs["NAME"], warnings
            ),
            status=attrs.get("STATUS", "required"),
            rgb=_to_rgb(attrs.get("RGB")),
            radius=_to_float(attrs.get("RADIUS")),
        )
        for attrs in raw_markers
    ]
    unplaced = [m.name for m in markers if m.segment is None]
    if unplaced:
        warnings.append(
            f"{len(unplaced)} markers have no segment or position (uncalibrated subject?)"
        )
    return Vsk(model, version, parameters, list(segments.values()), markers, sticks, warnings)


def _to_float(text: Any) -> float | None:
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


def _to_rgb(text: str | None) -> tuple[int, int, int] | None:
    if not text:
        return None
    parts = text.split()
    if len(parts) != 3:
        return None
    try:
        return int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None


def _resolve_position(
    text: str, parameters: dict[str, float], marker: str, warnings: list[str]
) -> tuple[float, float, float]:
    tokens = text.split()
    if not tokens:
        return math.nan, math.nan, math.nan
    values: list[float] = []
    for token in tokens[:3]:
        number = _to_float(token)
        if number is None:
            sign, name = (-1.0, token[1:]) if token.startswith("-") else (1.0, token.lstrip("+"))
            number = sign * parameters[name] if name in parameters else math.nan
            if math.isnan(number):
                warnings.append(f"marker {marker}: cannot resolve position term {token!r}")
        values.append(number)
    values += [math.nan] * (3 - len(values))
    return values[0], values[1], values[2]
