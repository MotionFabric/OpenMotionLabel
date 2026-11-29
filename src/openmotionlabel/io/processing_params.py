"""Subject measurements from the C3D PROCESSING group, Vicon MP files and VSK parameters.

The three sources name the same quantity differently (``LLegLength`` in PROCESSING and MP
files, ``LeftLegLength`` in VSK files). :func:`anthropometrics` maps any of them to one set of
canonical names, so the labeling engine and the pyCGM2 bridge do not care where they came from.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from openmotionlabel.io.c3d_io import Trial

__all__ = ["ANTHROPOMETRIC_ALIASES", "anthropometrics", "processing_parameters", "subject_height"]

_SIDED = (
    "LegLength",
    "KneeWidth",
    "AnkleWidth",
    "SoleDelta",
    "TibialTorsion",
    "ThighRotation",
    "ShankRotation",
    "ShoulderOffset",
    "ElbowWidth",
    "WristWidth",
    "HandThickness",
    "AsisTrocanterDistance",
)

#: Canonical name -> accepted spellings, in order of preference.
ANTHROPOMETRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "Bodymass": ("Bodymass", "BodyMass", "Mass"),
    "Height": ("Height",),
    "InterAsisDistance": ("InterAsisDistance",),
    **{
        f"{side_long}{quantity}": (f"{side_long}{quantity}", f"{side_short}{quantity}")
        for quantity in _SIDED
        for side_long, side_short in (("Left", "L"), ("Right", "R"))
    },
}


def processing_parameters(trial: Trial) -> dict[str, float]:
    """Numeric values of the trial's PROCESSING group (first element of each parameter)."""
    out: dict[str, float] = {}
    for name, value in trial.parameters.get("PROCESSING", {}).items():
        number = _first_number(value)
        if number is not None:
            out[name] = number
    return out


def anthropometrics(parameters: Mapping[str, float]) -> dict[str, float]:
    """Canonical subject measurements found in ``parameters`` (any of the three sources)."""
    out: dict[str, float] = {}
    for canonical, spellings in ANTHROPOMETRIC_ALIASES.items():
        for spelling in spellings:
            if spelling in parameters:
                out[canonical] = float(parameters[spelling])
                break
    return out


def subject_height(parameters: Mapping[str, float]) -> float | None:
    """Body height in mm, if a positive value is available."""
    height = anthropometrics(parameters).get("Height")
    return height if height is not None and height > 0 else None


def _first_number(value: Any) -> float | None:
    try:
        items = (
            list(value.ravel())
            if hasattr(value, "ravel")
            else list(value)
            if isinstance(value, (list, tuple))
            else [value]
        )
        return float(items[0]) if items else None
    except (TypeError, ValueError):
        return None
