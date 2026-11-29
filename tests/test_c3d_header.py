from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from openmotionlabel.io import read_c3d
from openmotionlabel.io.c3d_header import C3DFormatError, read_c3d_info


def assert_matches_full_read(path: Path) -> None:
    info, trial = read_c3d_info(path), read_c3d(path)
    assert info.labels == trial.labels
    assert info.kinds == trial.kinds.tolist()
    assert (info.first_frame, info.last_frame, info.frames) == (
        trial.first_frame,
        trial.last_frame,
        trial.n_frames,
    )
    assert info.point_rate == pytest.approx(trial.point_rate)
    assert info.analog_channels == len(trial.analog_labels)
    assert info.analog_rate == pytest.approx(trial.analog_rate) or not trial.analog_labels
    assert info.events == len(trial.events)
    assert info.subjects == trial.subject_names


def test_header_reader_matches_the_full_reader(c3d_file: Path) -> None:
    assert_matches_full_read(c3d_file)
    info = read_c3d_info(c3d_file)
    assert info.status == "partial" and info.n_unlabeled == 2 and info.n_model_outputs == 5
    assert info.force_plates == 1 and info.force_plate_types == [2]
    assert info.event_summary == {"Left Foot Strike": 1, "Left Foot Off": 1, "Right Foot Strike": 1}
    assert info.processor == "intel"


@pytest.mark.parametrize(
    "options",
    [
        {
            "labels": [f"M{i:03d}" for i in range(300)],
            "angle_outputs": (),
            "n_frames": 20,
        },  # LABELS2
        {"prefix": "SUBJ01:"},
        {"first_frame": 204},
        {"labels": ["*0", "*1", "*2"], "angle_outputs": (), "events": ()},
    ],
)
def test_header_reader_variants(make_c3d: Callable[..., Path], options: dict[str, object]) -> None:
    path = make_c3d(**options)
    assert_matches_full_read(path)


def test_status_values(make_c3d: Callable[..., Path]) -> None:
    assert (
        read_c3d_info(make_c3d("u.c3d", labels=["*0", "*1"], angle_outputs=())).status
        == "unlabeled"
    )
    assert (
        read_c3d_info(make_c3d("l.c3d", labels=["LASI", "RASI"], angle_outputs=())).status
        == "labeled"
    )


def test_rejects_non_c3d_files(tmp_path: Path) -> None:
    bogus = tmp_path / "notes.c3d"
    bogus.write_bytes(b"not a c3d file" * 100)
    with pytest.raises(C3DFormatError):
        read_c3d_info(bogus)
