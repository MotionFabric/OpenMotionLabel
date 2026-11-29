"""Synthetic subjects built from a static template, standing or walking (for tests and demos;
no recordings involved)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from openmotionlabel.io.c3d_io import Trial, classify_labels
from openmotionlabel.labeling.template import StaticTemplate

__all__ = ["synthetic_static", "synthetic_walk"]


def synthetic_static(
    template: StaticTemplate,
    *,
    height: float = 1700.0,
    heading: float = 0.0,
    variant: int = 0,
    position: tuple[float, float] = (0.0, 0.0),
    subject_spread: float = 0.01,
    marker_spread: float = 0.003,
    segments: dict[str, str] | None = None,
    frames: int = 120,
    rate: float = 100.0,
    jitter: float = 0.05,
    sway: float = 3.0,
    leave_out: Sequence[str] = (),
    seed: int = 0,
) -> Trial:
    """A labeled static trial of a made-up subject.

    Each marker sits at the template mean of ``variant``, moved like a real subject differs from
    the average: every body segment by its own offset (normal, ``subject_spread`` of height per
    axis, shared by the segment's markers; ``segments`` maps marker -> segment) and every marker by
    a small one of its own (``marker_spread``). The subject is ``height`` mm tall, facing
    ``heading`` degrees from the lab's +X axis at ``position``. Samples get ``jitter`` mm of
    noise and the body sways slowly by ``sway`` mm. Optional markers and ``leave_out`` are left out.
    """
    rng = np.random.default_rng(seed)
    names, body = _body(template, variant, subject_spread, marker_spread, segments, leave_out, rng)
    c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    lab = height * body @ rotation.T + np.array([position[0], position[1], 0.0])
    t = np.arange(frames) / rate
    drift = np.stack(
        [sway * np.sin(2 * np.pi * 0.3 * t), sway * np.cos(2 * np.pi * 0.2 * t), np.zeros(frames)],
        axis=1,
    )
    points = (
        lab[None, :, :] + drift[:, None, :] + rng.normal(0.0, jitter, size=(frames, len(names), 3))
    )
    return _trial(points, names, rate, height)


def _body(
    template: StaticTemplate,
    variant: int,
    subject_spread: float,
    marker_spread: float,
    segments: dict[str, str] | None,
    leave_out: Sequence[str],
    rng: np.random.Generator,
) -> tuple[list[str], NDArray[np.float64]]:
    """A made-up subject's marker positions in the template frame (units of height)."""
    names = [n for n in template.markers if n not in template.optional and n not in leave_out]
    index = [template.index(n) for n in names]
    mean = template.variants[variant].mean[index]
    groups = [segments.get(n, n) if segments else n for n in names]
    offset = {g: rng.normal(0.0, subject_spread, size=3) for g in dict.fromkeys(groups)}
    body = (
        mean
        + np.asarray([offset[g] for g in groups])
        + rng.normal(0.0, marker_spread, size=mean.shape)
    )
    body[:, 2] = np.maximum(body[:, 2], 0.012)  # nothing below the floor
    return names, np.asarray(body, dtype=np.float64)


def _trial(points: NDArray[np.float64], names: list[str], rate: float, height: float) -> Trial:
    frames, n = points.shape[:2]
    return Trial(
        points=points.astype(np.float32),
        residuals=np.zeros((frames, n), dtype=np.float32),
        camera_masks=np.full((frames, n), 3, dtype=np.uint8),
        labels=list(names),
        descriptions=[""] * n,
        kinds=classify_labels(names),
        point_rate=rate,
        parameters={"PROCESSING": {"Height": [height]}},
    )


def _turn(angle: NDArray[np.float64]) -> NDArray[np.float64]:
    """(F, 3, 3) rotations about the left (y) axis; a positive angle tips +z towards +x."""
    c, s = np.cos(angle), np.sin(angle)
    out = np.zeros((len(angle), 3, 3))
    out[:, 0, 0], out[:, 0, 2], out[:, 1, 1], out[:, 2, 0], out[:, 2, 2] = c, s, 1.0, -s, c
    return out


def synthetic_walk(
    template: StaticTemplate,
    *,
    height: float = 1700.0,
    heading: float = 0.0,
    position: tuple[float, float] = (-2000.0, 0.0),
    speed: float = 1.2,
    stride: float = 1.0,
    subject_spread: float = 0.01,
    marker_spread: float = 0.003,
    segments: dict[str, str] | None = None,
    frames: int = 400,
    rate: float = 100.0,
    jitter: float = 0.3,
    leave_out: Sequence[str] = (),
    seed: int = 0,
) -> Trial:
    """A labeled walking trial of the made-up subject that ``synthetic_static`` (same
    ``template``, ``subject_spread``, ``marker_spread``, ``segments``, ``leave_out`` and
    ``seed``) makes stand: the same marker placement, moving.

    The subject walks at ``speed`` m/s from ``position`` towards ``heading`` degrees, one
    stride per ``stride`` seconds: hips, knees and ankles bend in the sagittal plane, the arms
    swing against the legs, the pelvis bobs and turns a little. Simple, but every rigid
    segment stays rigid, as the labeler expects.
    """
    rng = np.random.default_rng(seed)
    names, body = _body(template, 0, subject_spread, marker_spread, segments, leave_out, rng)
    where = {n: j for j, n in enumerate(names)}
    t = np.arange(frames) / rate
    phase = 2 * np.pi * t / stride
    out = np.repeat(body[None], frames, axis=0)

    def joint(name: str, toward_midline: float, down: float = 0.0) -> NDArray[np.float64]:
        p = body[where[name]].copy()
        p[1] -= np.sign(p[1]) * toward_midline
        p[2] -= down
        return p

    for side, shift in (("L", 0.0), ("R", np.pi)):
        cycle = phase + shift
        hip = np.radians(20.0 * np.sin(cycle) + 5.0)
        knee = np.radians(30.0 * (1.0 - np.cos(cycle - 0.6)))
        ankle = np.radians(10.0 * np.sin(cycle + 1.0))
        if f"{side}ASI" in where and f"{side}KNE" in where and f"{side}ANK" in where:
            asi = body[where[f"{side}ASI"]]
            hip_centre = asi + np.array([-0.04, -np.sign(asi[1]) * 0.03, -0.05])
            knee_centre = joint(f"{side}KNE", 0.03)
            ankle_centre = joint(f"{side}ANK", 0.02)
            thigh, shank, foot = _turn(-hip), _turn(-hip + knee), _turn(-hip + knee - ankle)
            knee_now = hip_centre + np.einsum("fij,j->fi", thigh, knee_centre - hip_centre)
            ankle_now = knee_now + np.einsum("fij,j->fi", shank, ankle_centre - knee_centre)
            for part, centre, now, turn in (
                (("THI", "KNE", "THAP", "THAD", "KNM"), hip_centre, None, thigh),
                (("TIB", "ANK", "TIAP", "TIAD", "MED"), knee_centre, knee_now, shank),
                (("HEE", "TOE", "FMH", "VMH", "SMH"), ankle_centre, ankle_now, foot),
            ):
                origin = hip_centre[None] if now is None else now
                for core in part:
                    if f"{side}{core}" in where:
                        j = where[f"{side}{core}"]
                        out[:, j] = origin + np.einsum("fij,j->fi", turn, body[j] - centre)
        if f"{side}SHO" in where and f"{side}ELB" in where:
            shoulder = joint(f"{side}SHO", 0.0, 0.03)
            elbow_centre = joint(f"{side}ELB", 0.015)
            swing = np.radians(-15.0 * np.sin(cycle))
            bend = np.radians(20.0 + 10.0 * (1.0 + np.sin(cycle)))
            upper, lower = _turn(-swing), _turn(-swing - bend)
            elbow_now = shoulder + np.einsum("fij,j->fi", upper, elbow_centre - shoulder)
            for core in ("UPA", "ELB"):
                if f"{side}{core}" in where:
                    j = where[f"{side}{core}"]
                    out[:, j] = shoulder + np.einsum("fij,j->fi", upper, body[j] - shoulder)
            for core in ("FRM", "WRA", "WRB", "FIN"):
                if f"{side}{core}" in where:
                    j = where[f"{side}{core}"]
                    out[:, j] = elbow_now + np.einsum("fij,j->fi", lower, body[j] - elbow_centre)
    # The whole body: forward along the heading, bobbing and turning a little.
    yaw = np.radians(heading + 4.0 * np.sin(phase))
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.zeros((frames, 3, 3))
    rotation[:, 0, 0], rotation[:, 0, 1], rotation[:, 1, 0], rotation[:, 1, 1] = c, -s, s, c
    rotation[:, 2, 2] = 1.0
    lab = height * np.einsum("fij,fnj->fni", rotation, out)
    direction = np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading)), 0.0])
    travel = 1000.0 * speed * t[:, None] * direction[None]
    bob = np.zeros((frames, 3))
    bob[:, 2] = 15.0 * np.cos(2 * phase)
    lab += (travel + bob + np.array([position[0], position[1], 0.0]))[:, None, :]
    lab += rng.normal(0.0, jitter, size=lab.shape)
    return _trial(lab, names, rate, height)
