"""The patient-data guard used by pre-commit and CI."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "tools" / "check_no_patient_data.py"
_spec = importlib.util.spec_from_file_location("check_no_patient_data", _PATH)
assert _spec and _spec.loader
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


@pytest.mark.parametrize(
    "path",
    [
        "Test_data/Static.c3d",
        "Test_data/notes.txt",
        "data/S001/gait01.c3d",
        "gait01.C3D",
        "subject/S001.vsk",
        "subject/S001.mp",
        "session/Session.enf",
        "video/trial.avi",
        "Test_data\\Kop01.c3d",
        "Recordings/2026-11-03/Motor.c3d.orig",
        "Recordings/2026-11-03/Motor.oml.jsonl",
        "data/gait01.oml.jsonl.stale",
    ],
)
def test_blocks_private_files(path: str) -> None:
    assert guard.problem(path) is not None


@pytest.mark.parametrize(
    "path",
    [
        "tests/data/synthetic_walk.c3d",
        "tests/data/public/gait.c3d",
        "src/openmotionlabel/io/c3d_io.py",
        "PlugInGait.mkr",
    ],
)
def test_allows_code_and_shareable_data(path: str) -> None:
    assert guard.problem(path) is None


def test_main_reports_and_fails(capsys: pytest.CaptureFixture[str]) -> None:
    assert guard.main(["README.md", "Test_data/Static.c3d"]) == 1
    assert "BLOCKED Test_data/Static.c3d" in capsys.readouterr().err
    assert guard.main(["README.md"]) == 0
