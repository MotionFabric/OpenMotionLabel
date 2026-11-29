"""Gait events: foot strikes and foot offs, from the force plates and from the markers.

* **Force plates.** A contact starts where the plate's normal force rises above a threshold
  (20 N) and ends where it falls below it again; contacts shorter than 0.1 s are ignored.
  The contact belongs to the foot whose markers are over the plate. It is *clean* when the
  foot's heel is on the plate at the strike, its toe at the foot off, and no other foot
  steps on the plate meanwhile. Only clean contacts give events, as in Nexus.
* **Markers**, after Zeni et al. (2008, Gait & Posture 27:710): relative to the pelvis (SACR,
  or the midpoint of the PSIs) and along the walking direction, the toe is furthest back at
  foot off. The heel is furthest forward just before foot strike; the strike itself is where
  the heel then stops coming down (its lowest point in the next 0.15 s). On labeled gait
  trials both agree with the force plates to within 3 frames (at 100 Hz) for 9 contacts out
  of 10, with no bias, so cycles that start at a plate event and end at a marker event keep
  their length. The walking direction is taken from the pelvis's own movement, so turns and
  walking back are handled; on a treadmill, where the pelvis stays put, it is the way the
  feet swing.
* **Both.** A plate event replaces the marker event of the same foot next to it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from openmotionlabel.filters import runs
from openmotionlabel.forceplates import ForcePlate, ForcePlates
from openmotionlabel.io.c3d_io import Event, Trial

__all__ = [
    "EVENT_INFO",
    "FOOT_OFF",
    "FOOT_STRIKE",
    "SIDES",
    "Contact",
    "EventDetection",
    "EventOptions",
    "GaitEvent",
    "detect_events",
    "make_event",
    "marker_events",
    "plate_contacts",
]

FOOT_STRIKE = "Foot Strike"
FOOT_OFF = "Foot Off"
SIDES = ("Left", "Right")
EVENT_INFO: dict[str, tuple[int, str]] = {
    FOOT_STRIKE: (1, "The instant the heel strikes the ground"),
    FOOT_OFF: (2, "The instant the toe leaves the ground"),
}
"""Icon id and description Nexus gives each gait event."""

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class EventOptions:
    threshold: float = 20.0
    """Normal force (N) above which a foot is on a plate."""
    min_contact: float = 0.1
    """Shortest contact (s); shorter loads are noise or a brush."""
    prominence: float = 20.0
    """How far (mm) the heel or toe must move between two events."""
    min_step: float = 0.25
    """Least time (s) between two strikes (or offs) of one foot."""
    landing: float = 0.15
    """Time (s) after the heel's furthest-forward point within which it lands."""
    window: float = 0.15
    """A plate event replaces a marker event of the same foot this close (s)."""


@dataclass(frozen=True)
class Contact:
    """One foot (or something) on one plate."""

    plate: int
    start: float
    """Frame index (with analog precision) where the force rose above the threshold; NaN
    when it was already above it when the trial began."""
    stop: float
    """Frame index where it fell below it again; NaN when the trial ended first."""
    side: str | None
    """``Left`` or ``Right``; None when no foot was over the plate."""
    clean: bool
    reason: str = ""
    """Why the contact gives no events."""


@dataclass(frozen=True)
class GaitEvent:
    label: str
    """:data:`FOOT_STRIKE` or :data:`FOOT_OFF`."""
    context: str
    """``Left`` or ``Right``."""
    frame: int
    """Frame index (0 = the trial's first frame)."""
    source: str
    """``plate`` or ``markers``."""
    plate: int | None = None


@dataclass
class EventDetection:
    events: list[GaitEvent]
    contacts: list[Contact]
    warnings: list[str] = field(default_factory=list)

    def report(self) -> dict[str, Any]:
        """JSON-friendly summary."""
        return {
            "plate": sum(e.source == "plate" for e in self.events),
            "markers": sum(e.source == "markers" for e in self.events),
            "contacts": [
                {
                    "plate": c.plate,
                    "side": c.side,
                    "start": None if math.isnan(c.start) else round(c.start, 2),
                    "stop": None if math.isnan(c.stop) else round(c.stop, 2),
                    "clean": c.clean,
                    "reason": c.reason,
                }
                for c in self.contacts
            ],
            "warnings": self.warnings,
        }


def _nearest(x: float) -> int:
    return math.floor(x + 0.5)


def _foot(positions: Mapping[str, NDArray[np.floating]], side: str, name: str) -> FloatArray | None:
    values = positions.get(side[0] + name)
    return None if values is None else np.asarray(values, dtype=np.float64)


# --------------------------------------------------------------------------- force plates


def _plate_frame(plate: ForcePlate) -> tuple[FloatArray, FloatArray]:
    """Half sizes of the plate along its x and y axes, and its surface height (lab z)."""
    local = (plate.corners - plate.center) @ plate.rotation
    return np.abs(local[:, :2]).max(axis=0), np.asarray(plate.center[2])


def _over(plate: ForcePlate, points: FloatArray, margin: float = 0.0) -> NDArray[np.bool_]:
    """Whether each point (n × 3) lies over the plate (False where it is missing)."""
    half, _ = _plate_frame(plate)
    local = (points - plate.center) @ plate.rotation
    with np.errstate(invalid="ignore"):
        inside = (np.abs(local[:, 0]) <= half[0] + margin) & (
            np.abs(local[:, 1]) <= half[1] + margin
        )
    return inside & ~np.isnan(points[:, 0])


_LOW = 80.0
"""A marker this close to the plate surface (mm) can be standing on it."""
_STILL = 300.0
"""A marker slower than this (mm/s) can be standing on a plate."""
_EDGE = 20.0
"""How far (mm) a heel or toe marker may lie beyond the plate's edge: the marker sits
behind (or in front of) the part of the foot that touches the ground."""


def plate_contacts(
    plates: ForcePlates,
    positions: Mapping[str, NDArray[np.floating]],
    n_frames: int,
    options: EventOptions | None = None,
) -> list[Contact]:
    """Every contact on every plate with data, with its foot and whether it is clean."""
    options = options or EventOptions()
    rate = plates.point_rate
    ratio = plates.analog_rate / rate if rate and plates.analog_rate else 1.0
    contacts: list[Contact] = []
    for plate in plates.plates:
        if plate.force is None:
            continue
        normal = np.abs(plate.force @ plate.rotation[:, 2])
        loaded = normal >= options.threshold
        stretches = runs(loaded)
        # bridge dips shorter than 10 ms (noise on the way up or down)
        merged: list[list[int]] = []
        for s0, s1 in stretches:
            if merged and s0 - merged[-1][1] < 0.01 * plates.analog_rate:
                merged[-1][1] = s1
            else:
                merged.append([s0, s1])
        _, surface = _plate_frame(plate)
        for s0, s1 in merged:
            if (s1 - s0) < options.min_contact * plates.analog_rate:
                continue
            start = s0 / ratio if s0 > 0 else math.nan
            stop = s1 / ratio if s1 < len(normal) else math.nan
            first = max(0, min(n_frames - 1, math.ceil(s0 / ratio)))
            last = max(first, min(n_frames - 1, math.floor((s1 - 1) / ratio)))
            frames = np.arange(first, last + 1)
            share: dict[str, float] = {}
            planted: dict[str, bool] = {}
            for side in SIDES:
                markers = [_foot(positions, side, n) for n in ("HEE", "TOE", "ANK")]
                present = [m for m in markers if m is not None]
                if not present:
                    continue
                over = np.zeros(len(frames), dtype=bool)
                standing = np.zeros(len(frames), dtype=bool)
                for m in present:
                    on_plate = _over(plate, m[frames])
                    over |= on_plate
                    speed = np.linalg.norm(np.gradient(m, axis=0), axis=1)[frames] * rate
                    with np.errstate(invalid="ignore"):
                        standing |= on_plate & (m[frames, 2] - surface < _LOW) & (speed < _STILL)
                share[side] = float(over.mean())
                # a foot standing on the plate (not one swinging low over it)
                planted[side] = int(standing.sum()) >= max(3, round(0.03 * rate))
            if not share or max(share.values()) < 0.5:
                contacts.append(
                    Contact(plate.index, start, stop, None, False, "no foot over the plate")
                )
                continue
            side = max(share, key=lambda s: share[s])
            other = SIDES[1 - SIDES.index(side)]
            if planted.get(other, False):
                contacts.append(
                    Contact(plate.index, start, stop, side, False, "both feet on the plate")
                )
                continue
            heel, toe = _foot(positions, side, "HEE"), _foot(positions, side, "TOE")
            reason = ""
            if heel is not None and not math.isnan(start):
                at = min(n_frames - 1, _nearest(start))
                if not _over(plate, heel[at : at + 1], _EDGE)[0]:
                    reason = "the heel landed off the plate"
            if not reason and toe is not None and not math.isnan(stop):
                at = max(0, min(n_frames - 1, _nearest(stop) - 1))
                if not _over(plate, toe[at : at + 1], _EDGE)[0]:
                    reason = "the toe left from off the plate"
            contacts.append(Contact(plate.index, start, stop, side, not reason, reason))
    return contacts


# --------------------------------------------------------------------------- markers


def _interpolated(x: FloatArray, longest: int) -> FloatArray:
    """``x`` (n,) with gaps of up to ``longest`` samples filled linearly; longer stay NaN."""
    out = x.copy()
    missing = np.isnan(out)
    if not missing.any() or missing.all():
        return out
    known = np.flatnonzero(~missing)
    for s0, s1 in runs(missing):
        if s1 - s0 <= longest and s0 > 0 and s1 < len(out):
            out[s0:s1] = np.interp(np.arange(s0, s1), known, out[known])
    return out


def _pelvis(positions: Mapping[str, NDArray[np.floating]]) -> FloatArray | None:
    sacrum = positions.get("SACR")
    if sacrum is not None and float(np.mean(~np.isnan(np.asarray(sacrum)[:, 0]))) >= 0.5:
        return np.asarray(sacrum, dtype=np.float64)
    pairs = (("LPSI", "RPSI"), ("LASI", "RASI"))
    for a, b in pairs:
        if a in positions and b in positions:
            return (np.asarray(positions[a], np.float64) + np.asarray(positions[b], np.float64)) / 2
    return None


def _walking_direction(pelvis: FloatArray, rate: float) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Unit horizontal walking direction at each frame (n × 2), and where the pelvis moves
    at least 0.15 m/s (elsewhere the subject stands or turns on the spot)."""
    xy = np.column_stack([_interpolated(pelvis[:, k], len(pelvis)) for k in range(2)])
    velocity = np.gradient(xy, axis=0) * rate
    width = max(1, round(0.5 * rate))
    kernel = np.ones(width) / width
    smooth = np.column_stack([np.convolve(velocity[:, k], kernel, mode="same") for k in range(2)])
    speed = np.linalg.norm(smooth, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        direction = smooth / speed[:, None]
    return direction, speed >= 150.0


def _treadmill_direction(
    positions: Mapping[str, NDArray[np.floating]], pelvis: FloatArray, n: int
) -> FloatArray | None:
    """On a treadmill the pelvis stays put, so the walking direction comes from the feet: the
    axis along which the heels move most relative to the pelvis, pointing the way they move
    while lifted (in swing). None without heel markers."""
    moves, lifts = [], []
    for side in SIDES:
        heel = _foot(positions, side, "HEE")
        if heel is None:
            continue
        relative = heel[:, :2] - pelvis[:, :2]
        ok = ~np.isnan(relative).any(axis=1)
        if ok.sum() < 10:
            continue
        moves.append(relative[ok] - relative[ok].mean(axis=0))
        height = heel[ok, 2]
        lifts.append((np.gradient(relative[ok], axis=0), height > np.median(height) + 20.0))
    if not moves:
        return None
    axis = np.linalg.svd(np.concatenate(moves), full_matrices=False)[2][0]
    swing = [float((v[up] @ axis).mean()) for v, up in lifts if up.any()]
    if swing and float(np.mean(swing)) < 0:
        axis = -axis
    return np.tile(axis, (n, 1))


def marker_events(
    positions: Mapping[str, NDArray[np.floating]],
    rate: float,
    options: EventOptions | None = None,
) -> tuple[list[GaitEvent], list[str]]:
    """Foot strikes and foot offs from heel and toe markers (Zeni et al. 2008), and warnings."""
    options = options or EventOptions()
    warnings: list[str] = []
    pelvis = _pelvis(positions)
    if pelvis is None:
        return [], ["no pelvis markers (SACR, or LPSI and RPSI): no events from the markers"]
    direction, moving = _walking_direction(pelvis, rate)
    if moving.mean() < 0.1:  # the pelvis stays put: a treadmill
        treadmill = _treadmill_direction(positions, pelvis, len(pelvis))
        if treadmill is not None:
            direction, moving = treadmill, np.ones(len(pelvis), dtype=bool)
    reference = np.column_stack([_interpolated(pelvis[:, k], round(0.2 * rate)) for k in range(2)])
    events: list[GaitEvent] = []
    distance = max(1, round(options.min_step * rate))
    landing = max(1, round(options.landing * rate))
    for side in SIDES:
        heel_z = _foot(positions, side, "HEE")
        signals = {}
        for label, name, sign in ((FOOT_STRIKE, "HEE", 1.0), (FOOT_OFF, "TOE", -1.0)):
            marker = _foot(positions, side, name)
            if marker is None:
                warnings.append(f"no {side[0]}{name} marker: no {side.lower()} {label.lower()}s")
                continue
            xy = np.column_stack([_interpolated(marker[:, k], round(0.1 * rate)) for k in range(2)])
            forward = ((xy - reference) * direction).sum(axis=1)
            forward[~moving] = np.nan
            signals[label] = sign * forward
        for label, signal in signals.items():
            for s0, s1 in runs(~np.isnan(signal)):
                if s1 - s0 < 3:
                    continue
                peaks, _ = find_peaks(
                    signal[s0:s1], prominence=options.prominence, distance=distance
                )
                for p in peaks.tolist():
                    frame = s0 + p
                    if label == FOOT_STRIKE and heel_z is not None:
                        after = heel_z[frame : frame + landing + 1, 2]
                        if not np.isnan(after).all():
                            frame += int(np.nanargmin(after))  # where the heel stops coming down
                    events.append(GaitEvent(label, side, frame, "markers"))
    events.sort(key=lambda e: (e.frame, e.context, e.label))
    return events, warnings


# --------------------------------------------------------------------------- both


def detect_events(
    positions: Mapping[str, NDArray[np.floating]],
    rate: float,
    n_frames: int,
    *,
    plates: ForcePlates | None = None,
    options: EventOptions | None = None,
) -> EventDetection:
    """Gait events of a trial from its labeled markers (``positions``: label → frames × 3,
    NaN where missing) and its force plates."""
    options = options or EventOptions()
    found, warnings = marker_events(positions, rate, options)
    contacts = plate_contacts(plates, positions, n_frames, options) if plates else []
    plate_events: list[GaitEvent] = []
    for c in contacts:
        if not c.clean or c.side is None:
            continue
        if not math.isnan(c.start):
            plate_events.append(GaitEvent(FOOT_STRIKE, c.side, _nearest(c.start), "plate", c.plate))
        if not math.isnan(c.stop):
            stop = min(n_frames - 1, _nearest(c.stop))
            plate_events.append(GaitEvent(FOOT_OFF, c.side, stop, "plate", c.plate))
    window = max(1, round(options.window * rate))

    def partner(event: GaitEvent, pool: Sequence[GaitEvent]) -> GaitEvent | None:
        near = [
            e
            for e in pool
            if e.label == event.label
            and e.context == event.context
            and abs(e.frame - event.frame) <= window
        ]
        return min(near, key=lambda e: abs(e.frame - event.frame)) if near else None

    replaced = {id(m) for p in plate_events if (m := partner(p, found)) is not None}
    events = [e for e in found if id(e) not in replaced] + plate_events
    events.sort(key=lambda e: (e.frame, e.context, e.label))
    return EventDetection(events, contacts, warnings)


def make_event(trial: Trial, label: str, context: str, frame: int) -> Event:
    """A C3D event at frame index ``frame``, written the way Nexus writes gait events."""
    icon, description = EVENT_INFO.get(label, (0, ""))
    return Event(
        label=label,
        context=context,
        time=(frame + trial.first_frame - 1) / trial.point_rate,
        subject=trial.subject_names[0] if trial.subject_names else "",
        description=description,
        icon_id=icon,
        generic_flag=0,
    )
