"""Force plates: ground reaction force, moments and centre of pressure from C3D analogs.

Types 2 and 4 (six channels Fx Fy Fz Mx My Mz in plate coordinates; type 4 through a 6x6
calibration matrix) are computed here with numpy, because ezc3d's Python wrapper loops over
every analog sample (3.7 s instead of 0.1 s on a 3-minute trial). The result matches ezc3d's
to floating-point precision on the reference files (see the tests). Types 1 and 3 are read
through ezc3d; other types only get their outline.

Conventions (C3D standard, as implemented by ezc3d):

* plate axes come from the corners (corner 1 in the +x+y quadrant, then counter-clockwise);
* FORCE_PLATFORM:ORIGIN is the vector from the surface centre to the sensor origin, in plate
  coordinates; the sensor lies below the surface, so an ORIGIN with a negative z is reversed, as
  BTK and ezc3d do;
* forces and moments are rotated into the lab frame; the COP lies on the plate surface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import ezc3d
import numpy as np
from numpy.typing import NDArray

from openmotionlabel.io.c3d_io import Trial

__all__ = ["ForcePlate", "ForcePlates", "compute_force_plates"]

CONTACT_THRESHOLD = 20.0
"""Newtons of normal force below which the centre of pressure is undefined."""


@dataclass
class ForcePlate:
    index: int
    type: int
    corners: NDArray[np.float64]
    """(4, 3) lab coordinates (mm)."""
    center: NDArray[np.float64]
    rotation: NDArray[np.float64]
    """(3, 3) columns are the plate's x, y, z axes in the lab frame."""
    force: NDArray[np.float64] | None = None
    """(N, 3) at the analog rate, lab frame (N)."""
    moment: NDArray[np.float64] | None = None
    """(N, 3) moment about the centre of the plate surface, lab frame (N·mm). It equals ezc3d's
    ``moment`` output, also for an ORIGIN with a negative z and for plates turned in the lab or
    with z pointing down (see the tests)."""
    cop: NDArray[np.float64] | None = None
    """(N, 3) on the plate surface (mm); NaN while the normal force is below the threshold."""
    free_moment: NDArray[np.float64] | None = None
    """(N,) moment about the plate normal at the COP."""
    display_sign: int = 1
    """Multiply ``force`` by this to draw arrows pointing up out of the plate."""

    @property
    def has_data(self) -> bool:
        return self.force is not None


@dataclass
class ForcePlates:
    plates: list[ForcePlate]
    analog_rate: float
    point_rate: float
    threshold: float = CONTACT_THRESHOLD
    warnings: list[str] = field(default_factory=list)

    def at_point_rate(self, n_frames: int) -> NDArray[np.float32]:
        """(plates, frames, 10): Fx Fy Fz Mx My Mz COPx COPy COPz Tz at each point frame.

        Each frame takes the analog sample recorded at the same time (the first subframe).
        """
        out = np.full((len(self.plates), n_frames, 10), np.nan, dtype=np.float32)
        ratio = max(1, round(self.analog_rate / self.point_rate)) if self.point_rate else 1
        for p, plate in enumerate(self.plates):
            if (
                plate.force is None
                or plate.moment is None
                or plate.cop is None
                or plate.free_moment is None
            ):
                continue
            index = np.minimum(np.arange(n_frames) * ratio, len(plate.force) - 1)
            out[p, :, 0:3] = plate.force[index]
            out[p, :, 3:6] = plate.moment[index]
            out[p, :, 6:9] = plate.cop[index]
            out[p, :, 9] = plate.free_moment[index]
        return out


def _column(
    params: dict[str, Any], name: str, rows: int, n_plates: int
) -> NDArray[np.float64] | None:
    if name not in params:
        return None
    values = np.asarray(params[name], dtype=np.float64)
    if values.size < rows * n_plates:
        return None
    return (
        values.reshape(rows, -1, order="F")[:, :n_plates]
        if values.ndim < 2
        else values.reshape(rows, -1)[:, :n_plates]
    )


def _geometry(corners: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    c1, c2, c3, c4 = corners
    x = (c1 + c4) / 2 - (c2 + c3) / 2
    x /= np.linalg.norm(x)
    y = (c1 + c2) / 2 - (c3 + c4) / 2
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    return corners.mean(axis=0), np.column_stack([x, y, np.cross(x, y)])


def _six_channel_wrench(
    plate: ForcePlate, local: NDArray[np.float64], origin: NDArray[np.float64], threshold: float
) -> None:
    """Fill ``plate`` from (6, N) local Fx Fy Fz Mx My Mz about the sensor origin.

    As in BTK and ezc3d, the sensor origin is taken to lie below the surface: an ORIGIN with a
    negative z is reversed (Vicon writes AMTI plates with a positive z, e.g. 40.5 mm).
    """
    force, moment = local[:3], local[3:]
    offset = origin if origin[2] >= 0 else -origin  # surface centre -> sensor origin
    about_center = moment + np.cross(offset[None, :], force.T).T
    with np.errstate(divide="ignore", invalid="ignore"):  # unloaded samples are masked below
        px = -about_center[1] / force[2]
        py = about_center[0] / force[2]
        tz = about_center[2] - (px * force[1] - py * force[0])
    contact = np.abs(force[2]) >= threshold
    px[~contact], py[~contact], tz[~contact] = np.nan, np.nan, np.nan
    rotation = plate.rotation
    plate.force = (rotation @ force).T
    plate.moment = (rotation @ about_center).T
    plate.cop = (plate.center[:, None] + rotation @ np.vstack([px, py, np.zeros_like(px)])).T
    plate.free_moment = tz


def compute_force_plates(trial: Trial, *, threshold: float = CONTACT_THRESHOLD) -> ForcePlates:
    """Ground reaction wrenches for every plate listed in FORCE_PLATFORM."""
    params = trial.parameters.get("FORCE_PLATFORM", {})
    used = int(np.asarray(params.get("USED", [0])).ravel()[0]) if "USED" in params else 0
    result = ForcePlates([], trial.analog_rate, trial.point_rate, threshold)
    if used <= 0:
        return result
    corners_all = np.asarray(params.get("CORNERS", []), dtype=np.float64)
    if corners_all.size < 12 * used:
        result.warnings.append("FORCE_PLATFORM:CORNERS is missing or incomplete")
        return result
    corners_all = corners_all.reshape(3, 4, -1, order="F") if corners_all.ndim < 3 else corners_all
    types = [int(t) for t in np.asarray(params.get("TYPE", [2] * used)).ravel()[:used]]
    origins = _column(params, "ORIGIN", 3, used)
    channels = np.asarray(params.get("CHANNEL", []), dtype=np.int64)
    calibration = np.asarray(params.get("CAL_MATRIX", []), dtype=np.float64)
    fallback: list[Any] | None = None

    for p in range(used):
        corners = corners_all[:, :, p].T
        center, rotation = _geometry(corners)
        plate = ForcePlate(p, types[p] if p < len(types) else 0, corners, center, rotation)
        result.plates.append(plate)
        if plate.type in (2, 4) and channels.size >= 6 * used and trial.analogs.shape[0]:
            index = (
                channels.reshape(-1, used, order="F")[:6, p] - 1
                if channels.ndim < 2
                else channels[:6, p] - 1
            )
            if index.min() < 0 or index.max() >= trial.analogs.shape[0]:
                result.warnings.append(f"plate {p + 1}: analog channels out of range")
                continue
            local = trial.analogs[index]
            if plate.type == 4:
                if calibration.size < 36 * used:
                    result.warnings.append(f"plate {p + 1}: type 4 without CAL_MATRIX")
                    continue
                matrix = (
                    calibration.reshape(6, 6, -1, order="F")[:, :, p]
                    if calibration.ndim < 3
                    else calibration[:, :, p]
                )
                local = matrix @ local
            origin = origins[:, p] if origins is not None else np.zeros(3)
            _six_channel_wrench(plate, local, origin, threshold)
        elif plate.type in (1, 3):
            if fallback is None:
                fallback = _ezc3d_platforms(trial, result.warnings)
            if fallback is not None and p < len(fallback):
                _from_ezc3d(plate, fallback[p], threshold)
        else:
            result.warnings.append(
                f"plate {p + 1}: type {plate.type} is not supported; outline only"
            )

    for plate in result.plates:
        if plate.force is not None:
            normal = plate.force @ plate.rotation[:, 2]
            vertical = plate.force[:, 2][np.abs(normal) >= threshold]
            plate.display_sign = -1 if vertical.size and float(np.median(vertical)) < 0 else 1
    return result


def _ezc3d_platforms(trial: Trial, warnings: list[str]) -> list[Any] | None:
    if trial.source is None or not trial.source.exists():
        warnings.append("plate types 1 and 3 need the source file")
        return None
    try:
        return list(ezc3d.c3d(str(trial.source), extract_forceplat_data=True)["data"]["platform"])
    except Exception as error:  # ezc3d raises for unsupported layouts
        warnings.append(f"ezc3d could not compute the plates: {error}")
        return None


def _from_ezc3d(plate: ForcePlate, data: Any, threshold: float) -> None:
    plate.force = np.asarray(data["force"], dtype=np.float64).T
    plate.moment = np.asarray(data["moment"], dtype=np.float64).T
    cop = np.asarray(data["center_of_pressure"], dtype=np.float64).T
    normal = np.abs(plate.force @ plate.rotation[:, 2])
    cop[normal < threshold] = np.nan
    plate.cop = cop
    tz = np.asarray(data["Tz"], dtype=np.float64).T @ plate.rotation[:, 2]
    tz[normal < threshold] = np.nan
    plate.free_moment = tz
