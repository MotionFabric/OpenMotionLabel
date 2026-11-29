"""Vicon MKR (marker list) and MP (subject measurement) files.

MKR files come in two layouts (both ``!MKR#2``)::

    [Autolabel]                 [Display]
    LASI    Left ASIS           LFHD
    # comments are ignored      RFHD
    [Angles]                    <blank line>
    LHipAngles  Left hip        LFHD,RFHD     <- stick between two markers

MP::

    $Bodymass = 56
    $Height = 1620
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["Mkr", "mkr_marker_names", "read_mkr", "read_mp"]

_MARKER_SECTIONS = ("Autolabel", "Display")


@dataclass
class Mkr:
    sections: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    """``{section: [(name, description), ...]}`` in file order."""
    sticks: list[tuple[str, str]] = field(default_factory=list)

    def marker_names(self, section: str | None = None) -> list[str]:
        """Names in ``section``, or in the marker section (``Autolabel`` or ``Display``)."""
        if section is None:
            section = next((s for s in _MARKER_SECTIONS if self.sections.get(s)), None)
            if section is None:
                section = next(iter(self.sections), "")
        return [name for name, _ in self.sections.get(section, [])]


def _lines(path: str | Path) -> list[str]:
    return Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()


def read_mkr(path: str | Path) -> Mkr:
    """Read an MKR file (either layout)."""
    mkr = Mkr()
    current = ""
    for raw in _lines(path):
        line = raw.strip()
        if not line or line.startswith(("#", "!")):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            mkr.sections.setdefault(current, [])
            continue
        if "," in line and " " not in line and "\t" not in line:
            first, _, second = line.partition(",")
            if first and second:
                mkr.sticks.append((first, second))
            continue
        parts = line.split(None, 1)
        mkr.sections.setdefault(current, []).append(
            (parts[0], parts[1].strip() if len(parts) > 1 else "")
        )
    return mkr


def mkr_marker_names(path: str | Path, section: str | None = None) -> list[str]:
    """Marker names of an MKR file (see :meth:`Mkr.marker_names`)."""
    return read_mkr(path).marker_names(section)


def read_mp(path: str | Path) -> dict[str, float]:
    """Numeric ``$Name = value`` entries of an MP file."""
    values: dict[str, float] = {}
    for raw in _lines(path):
        line = raw.strip()
        if not line.startswith("$") or "=" not in line:
            continue
        key, _, value = line[1:].partition("=")
        try:
            values[key.strip()] = float(value.strip())
        except ValueError:
            continue
    return values
