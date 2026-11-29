"""A synthetic C3D for the BTK layer's tests (numpy and ezc3d only, so the reference values in
``test_btk_compat.py`` can be regenerated with BTK itself, in an environment without
OpenMotionLabel): three markers (one with a gap), two type-2 force platforms (one with its
ORIGIN given the "wrong" way up, one rotated by 90 degrees), three events and a scalar
parameter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ezc3d
import numpy as np
from ezc3d import ezc3d as swig

RATE = 100.0
SAMPLES = 10
FRAMES = 40
GAP = (10, 14)
"""Frames where LHEE is missing."""


def _set(c: Any, group: str, name: str, value: Any, kind: int) -> None:
    c.add_parameter(group, name, [0.0])
    entry = c["parameters"][group][name]
    entry["type"] = kind
    entry["value"] = np.asarray(value, dtype=int if kind == swig.INT else float)


def plate_signals(t: np.ndarray, start: float, stop: float, shift: float) -> np.ndarray:
    """(6, samples) Fx Fy Fz Mx My Mz of one contact (N, N·mm), zero outside it."""
    phase = np.clip((t - start) / (stop - start), 0.0, 1.0)
    load = np.where((t > start) & (t < stop), np.sin(np.pi * phase), 0.0)
    fz = -650.0 * load
    fx = 35.0 * load * np.cos(np.pi * phase)
    fy = -15.0 * load * np.sin(2 * np.pi * phase)
    cop_x = -120.0 + 240.0 * phase + shift
    cop_y = 20.0 * np.sin(np.pi * phase)
    mx = fz * cop_y
    my = -fz * cop_x
    mz = 900.0 * load * np.cos(3 * np.pi * phase)
    return np.vstack([fx, fy, fz, mx, my, mz])


def write_synthetic_c3d(path: str | Path) -> Path:
    path = Path(path)
    t_point = np.arange(FRAMES) / RATE
    t_analog = np.arange(FRAMES * SAMPLES) / (RATE * SAMPLES)
    c = ezc3d.c3d()
    c["parameters"]["POINT"]["RATE"]["value"] = [RATE]
    c["parameters"]["POINT"]["UNITS"]["value"] = ["mm"]
    labels = ["LASI", "RASI", "LHEE"]
    points = np.ones((4, len(labels), FRAMES))
    for k in range(len(labels)):
        points[0, k] = 100.0 * k + 800.0 * t_point
        points[1, k] = 50.0 * np.sin(2 * np.pi * t_point + k)
        points[2, k] = 900.0 - 300.0 * k + 5.0 * np.cos(4 * np.pi * t_point)
    residuals = np.zeros((1, len(labels), FRAMES))
    points[:3, 2, GAP[0] : GAP[1]] = np.nan
    residuals[0, 2, GAP[0] : GAP[1]] = -1.0
    c["parameters"]["POINT"]["LABELS"]["value"] = labels
    c["data"]["points"] = points
    c["data"]["meta_points"]["residuals"] = residuals
    analog_labels = [f"{n}{p}" for p in (1, 2) for n in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")]
    analogs = np.vstack(
        [plate_signals(t_analog, 0.05, 0.25, 0.0), plate_signals(t_analog, 0.15, 0.35, 30.0)]
    )
    c["parameters"]["ANALOG"]["RATE"]["value"] = [RATE * SAMPLES]
    c["parameters"]["ANALOG"]["LABELS"]["value"] = analog_labels
    c["parameters"]["ANALOG"]["UNITS"]["value"] = ["N", "N", "N", "Nmm", "Nmm", "Nmm"] * 2
    c["data"]["analogs"] = analogs[np.newaxis]
    corners = np.array(
        [
            [[500.0, 0.0, 0.0, 500.0], [600.0, 600.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            [[1100.0, 1100.0, 500.0, 500.0], [600.0, 0.0, 0.0, 600.0], [0.0, 0.0, 0.0, 0.0]],
        ]
    ).transpose(1, 2, 0)
    _set(c, "FORCE_PLATFORM", "USED", [2], swig.INT)
    _set(c, "FORCE_PLATFORM", "TYPE", [2, 2], swig.INT)
    _set(c, "FORCE_PLATFORM", "ZERO", [1, 0], swig.INT)
    c["parameters"]["FORCE_PLATFORM"]["CORNERS"]["value"] = corners
    c["parameters"]["FORCE_PLATFORM"]["ORIGIN"]["value"] = np.array(
        [[1.0, -0.5], [-2.0, 1.5], [-40.0, 38.0]]
    )
    c["parameters"]["FORCE_PLATFORM"]["CHANNEL"]["value"] = np.arange(1, 13).reshape(2, 6).T
    c["parameters"]["FORCE_PLATFORM"]["CHANNEL"]["type"] = swig.INT
    c.add_parameter("EVENT", "LABELS", ["Foot Strike", "Foot Off", "Foot Strike"])
    c.add_parameter("EVENT", "CONTEXTS", ["Left", "Left", "Right"])
    c.add_parameter("EVENT", "DESCRIPTIONS", ["heel", "toe", "heel"])
    c.add_parameter("EVENT", "SUBJECTS", ["S01", "S01", "S01"])
    c.add_parameter("EVENT", "TIMES", np.array([[0.0, 0.0, 0.0], [0.105, 0.333, 0.201]]))
    _set(c, "EVENT", "ICON_IDS", [1, 2, 1], swig.INT)
    _set(c, "EVENT", "USED", [3], swig.INT)
    c.add_parameter("PROCESSING", "Bodymass", 72.5)
    c.add_parameter("SUBJECTS", "NAMES", ["S01"])
    c.write(str(path))
    return path
