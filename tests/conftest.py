"""Shared fixtures. Synthetic C3D files are generated on the fly, so CI needs no real data."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import ezc3d
import numpy as np
import pytest
from ezc3d import ezc3d as swig

from openmotionlabel.io import Trial, classify_labels, write_c3d

DEFAULT_LABELS = (
    "LASI", "RASI", "LPSI", "RPSI", "LTHI", "LKNE", "LTIB", "LANK",
    "*0", "*1",
    "PELO", "PELA", "PELL", "PELP",
    "LKneeAngles",
)  # fmt: skip
DEFAULT_EVENTS = (
    ("Foot Strike", "Left", 0.25),
    ("Foot Off", "Left", 0.80),
    ("Foot Strike", "Right", 0.55),
)


def _set_int(c: Any, group: str, name: str, value: Any) -> None:
    c.add_parameter(group, name, [0.0])
    entry = c["parameters"][group][name]
    entry["type"] = swig.INT
    entry["value"] = np.asarray(value, dtype=int)


def build_c3d(
    path: Path,
    *,
    labels: Sequence[str] = DEFAULT_LABELS,
    n_frames: int = 120,
    rate: float = 100.0,
    analog_ratio: int = 10,
    gaps: Mapping[int, Sequence[tuple[int, int]]] | None = None,
    prefix: str | None = None,
    subject: str = "SUBJ01",
    angle_outputs: Sequence[str] = ("LKneeAngles",),
    events: Sequence[tuple[str, str, float]] = DEFAULT_EVENTS,
    first_frame: int = 1,
    processing: Mapping[str, float] | None = None,
    seed: int = 0,
) -> Path:
    """Write a small but realistic Vicon-style C3D file and return its path."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    t = np.arange(n_frames) / rate
    base = np.column_stack(
        [rng.uniform(-300, 300, n), rng.uniform(-200, 200, n), rng.uniform(50, 1500, n)]
    )
    xyz = base[:, :, None] + np.zeros((n, 3, n_frames))
    xyz[:, 0, :] += 1200.0 * t  # walking along +x at 1.2 m/s
    phase = rng.uniform(0, 2 * np.pi, n)
    xyz[:, 2, :] += 20.0 * np.sin(2 * np.pi * t[None, :] + phase[:, None])  # vertical bounce
    points = np.ones((4, n, n_frames))
    points[:3] = xyz.transpose(1, 0, 2)
    residuals = rng.integers(1, 5, size=(1, n, n_frames)).astype(float)
    masks = rng.random((7, n, n_frames)) < 0.5
    for channel, spans in (gaps or {}).items():
        for start, stop in spans:
            points[:3, channel, start:stop] = 0.0
            residuals[0, channel, start:stop] = -1.0
            masks[:, channel, start:stop] = False

    c = ezc3d.c3d()
    c["header"]["points"]["first_frame"] = first_frame - 1
    c["parameters"]["POINT"]["RATE"]["value"] = [rate]
    raw = [f"{prefix}{lab}" if prefix and not lab.startswith("*") else lab for lab in labels]
    c["parameters"]["POINT"]["LABELS"]["value"] = raw
    descriptions = [f"desc {lab}" for lab in labels]
    for block, start in enumerate(
        range(0, len(descriptions), 255), start=1
    ):  # C3D max 255 per parameter
        c.add_parameter(
            "POINT",
            "DESCRIPTIONS" if block == 1 else f"DESCRIPTIONS{block}",
            descriptions[start : start + 255],
        )
    c.add_parameter("POINT", "UNITS", ["mm"])
    if angle_outputs:
        c.add_parameter("POINT", "ANGLES", [f"{prefix or ''}{lab}" for lab in angle_outputs])
    c["data"]["points"] = points
    c["data"]["meta_points"]["residuals"] = residuals
    c["data"]["meta_points"]["camera_masks"] = masks

    analog_labels = ["Fx1", "Fy1", "Fz1", "Mx1", "My1", "Mz1"]
    n_analog = n_frames * analog_ratio
    ta = np.arange(n_analog) / (rate * analog_ratio)
    analogs = np.stack([100 * np.sin(2 * np.pi * (k + 1) * ta) for k in range(len(analog_labels))])
    c["parameters"]["ANALOG"]["RATE"]["value"] = [rate * analog_ratio]
    c["parameters"]["ANALOG"]["LABELS"]["value"] = analog_labels
    c["data"]["analogs"] = analogs[np.newaxis]

    _set_int(c, "FORCE_PLATFORM", "USED", [1])
    _set_int(c, "FORCE_PLATFORM", "TYPE", [2])
    _set_int(c, "FORCE_PLATFORM", "CHANNEL", np.arange(1, 7).reshape(6, 1))
    corners = np.array([[0, 0, 0], [500, 0, 0], [500, 400, 0], [0, 400, 0]], dtype=float).T
    c.add_parameter("FORCE_PLATFORM", "CORNERS", corners.reshape(3, 4, 1))
    c.add_parameter("FORCE_PLATFORM", "ORIGIN", np.array([[1.0], [2.0], [-40.0]]))

    _set_int(c, "TRIAL", "ACTUAL_START_FIELD", [first_frame, 0])
    _set_int(c, "TRIAL", "ACTUAL_END_FIELD", [first_frame + n_frames - 1, 0])
    _set_int(c, "SUBJECTS", "USED", [1])
    c.add_parameter("SUBJECTS", "NAMES", [subject])
    c.add_parameter("SUBJECTS", "LABEL_PREFIXES", [prefix or ""])
    _set_int(c, "SUBJECTS", "USES_PREFIXES", [1 if prefix else 0])
    for name, value in (processing or {"Height": 1750.0, "Bodymass": 72.0}).items():
        c.add_parameter("PROCESSING", name, [float(value)])

    if events:
        _set_int(c, "EVENT", "USED", [len(events)])
        c.add_parameter("EVENT", "LABELS", [e[0] for e in events])
        c.add_parameter("EVENT", "CONTEXTS", [e[1] for e in events])
        c.add_parameter("EVENT", "DESCRIPTIONS", ["" for _ in events])
        c.add_parameter("EVENT", "SUBJECTS", [subject for _ in events])
        _set_int(c, "EVENT", "ICON_IDS", [1 for _ in events])
        _set_int(c, "EVENT", "GENERIC_FLAGS", [0 for _ in events])
        c.add_parameter("EVENT", "TIMES", np.array([[0.0] * len(events), [e[2] for e in events]]))

    path.parent.mkdir(parents=True, exist_ok=True)
    c.write(str(path))
    return path


def make_trial(valid: np.ndarray, labels: Sequence[str], *, seed: int = 0) -> Trial:
    """An in-memory trial: random positions where ``valid`` (frames, channels) is True."""
    rng = np.random.default_rng(seed)
    n_frames, n_channels = valid.shape
    points = rng.uniform(-1000, 1000, size=(n_frames, n_channels, 3)).astype(np.float32)
    points[~valid] = np.nan
    labels = list(labels)
    return Trial(
        points=points,
        residuals=np.where(valid, 0.0, -1.0).astype(np.float32),
        camera_masks=np.where(valid, 3, 0).astype(np.uint8),
        labels=labels,
        descriptions=[""] * n_channels,
        kinds=classify_labels(labels),
        point_rate=100.0,
    )


@pytest.fixture
def make_c3d(tmp_path: Path) -> Callable[..., Path]:
    """Factory: ``make_c3d(name="trial.c3d", **build_c3d_options) -> Path``."""

    def factory(name: str = "trial.c3d", **options: Any) -> Path:
        return build_c3d(tmp_path / name, **options)

    return factory


@pytest.fixture
def trial_factory() -> Callable[..., Trial]:
    """Factory: ``trial_factory(valid, labels, seed=0) -> Trial`` (no file involved)."""
    return make_trial


@pytest.fixture
def c3d_file(make_c3d: Callable[..., Path]) -> Path:
    """A default synthetic trial with a gap in channel 0 (frames 30-39)."""
    return make_c3d(gaps={0: [(30, 40)]})


def write_static(
    path: Path,
    *,
    labeled: bool = False,
    key: str = "pig_full",
    seed: int = 0,
    heading: float = 30.0,
) -> Path:
    """A made-up standing subject (``synthetic_static``) written as a C3D: labeled, or with
    its markers turned into shuffled ``*N`` channels."""
    from openmotionlabel.eval.bodies import synthetic_static
    from openmotionlabel.eval.synth import SynthConfig, unlabel
    from openmotionlabel.labeling import default_template
    from openmotionlabel.markerset import load_markerset

    markerset = load_markerset(key)
    trial = synthetic_static(
        default_template(markerset, key),
        heading=heading,
        segments={m.name: m.segment or m.name for m in markerset.markers},
        subject_spread=0.007,
        seed=seed,
    )
    if not labeled:
        trial = unlabel(trial, SynthConfig.for_level(0, seed=seed)).trial
    path.parent.mkdir(parents=True, exist_ok=True)
    write_c3d(trial, path)
    return path


@pytest.fixture
def static_c3d(tmp_path: Path) -> Path:
    """An unlabeled synthetic static trial (35 Plug-in Gait markers as ``*N`` channels)."""
    return write_static(tmp_path / "statics" / "static.c3d")


def write_session(
    root: Path, *, seed: int = 0, labeled_walk: bool = False, name: str = "S01"
) -> tuple[Path, Path]:
    """A Nexus-like session of a made-up subject: ``<name>/Calibration/<name> Cal 01.c3d`` (a
    labeled static) and ``<name>/gait/walk01.c3d`` (a walking trial, unlabeled unless
    ``labeled_walk``)."""
    from openmotionlabel.eval.bodies import synthetic_static, synthetic_walk
    from openmotionlabel.eval.synth import SynthConfig, unlabel
    from openmotionlabel.labeling import default_template
    from openmotionlabel.markerset import load_markerset

    markerset = load_markerset("pig_full")
    template = default_template(markerset, "pig_full")
    segments = {m.name: m.segment or m.name for m in markerset.markers}
    static = synthetic_static(
        template, heading=30.0, segments=segments, subject_spread=0.007, seed=seed
    )
    walk = synthetic_walk(template, segments=segments, subject_spread=0.007, seed=seed)
    if not labeled_walk:
        walk = unlabel(walk, SynthConfig.for_level(1, seed=seed)).trial
    static_path = root / name / "Calibration" / f"{name} Cal 01.c3d"
    walk_path = root / name / "gait" / "walk01.c3d"
    for path, trial in ((static_path, static), (walk_path, walk)):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_c3d(trial, path)
    return static_path, walk_path
