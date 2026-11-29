from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path

import c3d as pyc3d
import ezc3d
import numpy as np
import pytest

from openmotionlabel.io import (
    ChannelKind,
    Event,
    classify_labels,
    diff_trials,
    read_c3d,
    strip_prefix,
    write_c3d,
)


def test_read_classifies_channels(c3d_file: Path) -> None:
    trial = read_c3d(c3d_file)
    kinds = dict(zip(trial.labels, trial.kinds, strict=True))
    assert kinds["LASI"] == ChannelKind.MARKER
    assert kinds["*0"] == ChannelKind.UNLABELED
    assert kinds["PELO"] == ChannelKind.MODEL_OUTPUT  # Plug-in Gait bone quartet
    assert kinds["LKneeAngles"] == ChannelKind.MODEL_OUTPUT  # listed in POINT:ANGLES
    assert trial.point_rate == 100.0 and trial.analog_rate == 1000.0
    assert trial.points.shape == (120, 15, 3) and trial.points.dtype == np.float32
    assert trial.analogs.shape == (6, 1200)
    assert trial.parameters["PROCESSING"]["Height"][0] == pytest.approx(1750.0)


def test_gaps_become_nan_with_negative_residual(c3d_file: Path) -> None:
    trial = read_c3d(c3d_file)
    assert np.isnan(trial.points[30:40, 0]).all()
    assert (trial.residuals[30:40, 0] == -1).all()
    assert (trial.camera_masks[30:40, 0] == 0).all()
    assert trial.valid[:30, 0].all() and trial.valid[40:, 0].all()
    assert (trial.residuals[trial.valid] >= 0).all()


def test_zero_coordinates_count_as_missing(make_c3d: Callable[..., Path], tmp_path: Path) -> None:
    path = make_c3d()
    c = ezc3d.c3d(str(path))
    pts = c["data"]["points"]
    pts[:3, 2, 5] = 0.0  # Vicon-style missing sample with a non-negative residual
    c["data"]["points"] = pts
    c.write(str(tmp_path / "zeros.c3d"))
    trial = read_c3d(tmp_path / "zeros.c3d")
    assert np.isnan(trial.points[5, 2]).all() and trial.residuals[5, 2] == -1


def test_unchanged_roundtrip_is_lossless(c3d_file: Path, tmp_path: Path) -> None:
    trial = read_c3d(c3d_file)
    again = read_c3d(write_c3d(trial, tmp_path / "out.c3d"))
    assert diff_trials(trial, again) == []


def test_roundtrip_more_than_255_points(make_c3d: Callable[..., Path], tmp_path: Path) -> None:
    labels = [f"M{i:03d}" for i in range(300)]
    trial = read_c3d(make_c3d(labels=labels, angle_outputs=(), n_frames=20))
    assert trial.labels == labels and trial.descriptions[299] == "desc M299"
    again = read_c3d(write_c3d(trial, tmp_path / "many.c3d"))
    assert diff_trials(trial, again) == []
    assert "LABELS2" in again.parameters["POINT"]


def test_prefixes_are_stripped_and_reapplied(make_c3d: Callable[..., Path], tmp_path: Path) -> None:
    trial = read_c3d(make_c3d(prefix="SUBJ01:"))
    assert trial.labels[0] == "LASI" and trial.uses_prefixes
    assert trial.kinds[trial.labels.index("LKneeAngles")] == ChannelKind.MODEL_OUTPUT
    out = write_c3d(trial, tmp_path / "prefixed.c3d")
    raw = ezc3d.c3d(str(out))["parameters"]["POINT"]["LABELS"]["value"]
    assert raw[0] == "SUBJ01:LASI" and "*0" in raw
    assert diff_trials(trial, read_c3d(out)) == []


def test_prefix_mode_none_writes_bare_labels(make_c3d: Callable[..., Path], tmp_path: Path) -> None:
    trial = read_c3d(make_c3d(prefix="SUBJ01:"))
    out = write_c3d(trial, tmp_path / "bare.c3d", prefixes="none")
    params = ezc3d.c3d(str(out))["parameters"]
    assert params["POINT"]["LABELS"]["value"][0] == "LASI"
    assert int(params["SUBJECTS"]["USES_PREFIXES"]["value"][0]) == 0


def test_relabel_and_drop_channels_keeps_everything_else(c3d_file: Path, tmp_path: Path) -> None:
    trial = read_c3d(c3d_file)
    keep = [i for i, kind in enumerate(trial.kinds) if kind != ChannelKind.MODEL_OUTPUT]
    labels = [trial.labels[i] for i in keep]
    labels[labels.index("*0")] = "LHEE"  # label an unlabeled trajectory
    edited = trial.replace_points(
        trial.points[:, keep],
        labels,
        residuals=trial.residuals[:, keep],
        camera_masks=trial.camera_masks[:, keep],
        descriptions=[trial.descriptions[i] for i in keep],
    )
    again = read_c3d(write_c3d(edited, tmp_path / "edited.c3d"))
    assert again.labels == labels
    assert ChannelKind.MODEL_OUTPUT not in set(again.kinds.tolist())
    np.testing.assert_allclose(again.points, edited.points, atol=1e-4)
    np.testing.assert_array_equal(again.camera_masks, edited.camera_masks)
    np.testing.assert_allclose(again.analogs, trial.analogs, rtol=1e-6, atol=1e-4)
    assert again.events == trial.events
    for name in ("TYPE", "CORNERS", "ORIGIN", "CHANNEL"):
        np.testing.assert_array_equal(
            again.parameters["FORCE_PLATFORM"][name], trial.parameters["FORCE_PLATFORM"][name]
        )
    # The model-output list no longer names a channel that was dropped.
    assert "ANGLES" not in again.parameters["POINT"]


def test_events_are_rewritten_when_changed(c3d_file: Path, tmp_path: Path) -> None:
    trial = read_c3d(c3d_file)
    trial.events = [*trial.events, Event("Foot Off", "Right", 1.05, subject="SUBJ01")]
    again = read_c3d(write_c3d(trial, tmp_path / "events.c3d"))
    assert [(e.label, e.context) for e in again.events][-1] == ("Foot Off", "Right")
    assert again.events[-1].time == pytest.approx(1.05, abs=1e-5)
    used = ezc3d.c3d(str(tmp_path / "events.c3d"))["parameters"]["EVENT"]["USED"]
    assert used["value"].dtype.kind == "i"  # stored as INT, as Vicon does


def test_frame_offset_and_event_frames(make_c3d: Callable[..., Path], tmp_path: Path) -> None:
    trial = read_c3d(make_c3d(first_frame=204, events=(("Foot Strike", "Left", 2.53),)))
    assert (trial.first_frame, trial.last_frame) == (204, 323)
    event = trial.events[0]
    assert event.frame(trial.point_rate) == 254  # time = (frame - 1) / rate
    assert trial.event_index(event) == 50
    assert read_c3d(write_c3d(trial, tmp_path / "offset.c3d")).first_frame == 204


def test_trial_without_source_can_be_written(c3d_file: Path, tmp_path: Path) -> None:
    trial = read_c3d(c3d_file)
    trial.source, trial._template = None, None
    again = read_c3d(write_c3d(trial, tmp_path / "fresh.c3d"))
    assert again.labels == trial.labels and again.first_frame == trial.first_frame
    np.testing.assert_allclose(again.points, trial.points, atol=1e-4)
    np.testing.assert_allclose(again.analogs, trial.analogs, rtol=1e-6, atol=1e-4)
    assert [(e.label, e.context) for e in again.events] == [
        (e.label, e.context) for e in trial.events
    ]


def test_written_file_opens_in_an_independent_reader(c3d_file: Path, tmp_path: Path) -> None:
    trial = read_c3d(c3d_file)
    out = write_c3d(trial, tmp_path / "interop.c3d")
    with open(out, "rb") as handle, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reader = pyc3d.Reader(handle)
        assert [label.strip() for label in reader.point_labels] == trial.labels
        assert reader.first_frame == trial.first_frame
        frames = [points for _, points, _ in reader.read_frames()]
    xyz = np.stack([f[:, :3] for f in frames])
    residual = np.stack([f[:, 3] for f in frames])
    present = residual >= 0
    np.testing.assert_array_equal(present, trial.valid)
    np.testing.assert_allclose(xyz[present], trial.points[present], atol=1e-3)


def test_header_scale_matches_point_scale_and_residuals_keep_precision(
    c3d_file: Path, tmp_path: Path
) -> None:
    source = ezc3d.c3d(str(c3d_file))
    source["parameters"]["POINT"]["SCALE"]["value"] = np.array([-0.01])  # Vicon-style resolution
    residuals = source["data"]["meta_points"]["residuals"]
    residuals[residuals >= 0] = 0.37
    source["data"]["meta_points"]["residuals"] = residuals
    source.write(str(tmp_path / "scaled.c3d"))

    trial = read_c3d(tmp_path / "scaled.c3d")
    out = write_c3d(trial, tmp_path / "rewritten.c3d")
    again = read_c3d(out)
    np.testing.assert_allclose(again.residuals[again.valid], 0.37, atol=1e-6)
    with open(out, "rb") as handle, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reader = pyc3d.Reader(handle)  # asserts header scale == POINT:SCALE
        assert reader.header.scale_factor == pytest.approx(-0.01)


def test_classify_labels_rules() -> None:
    labels = [
        "LASI",
        "*3",
        "",
        "PELO",
        "PELA",
        "PELL",
        "PELP",
        "LFEO",
        "CentreOfMass",
        "LKneeAngles",
    ]
    kinds = classify_labels(labels, model_outputs={"LKneeAngles"})
    assert list(kinds) == [
        ChannelKind.MARKER,
        ChannelKind.UNLABELED,
        ChannelKind.UNLABELED,
        *[ChannelKind.MODEL_OUTPUT] * 4,
        ChannelKind.MARKER,  # LFEO alone is not a complete quartet
        ChannelKind.MODEL_OUTPUT,
        ChannelKind.MODEL_OUTPUT,
    ]


def test_strip_prefix() -> None:
    assert strip_prefix("S073:LASI", ["S073:"]) == "LASI"
    assert strip_prefix("Other:RASI") == "RASI"
    assert strip_prefix(" *12 ") == "*12"


def test_replace_points_validates_shapes(c3d_file: Path) -> None:
    trial = read_c3d(c3d_file)
    with pytest.raises(ValueError):
        trial.replace_points(trial.points, trial.labels[:-1])
