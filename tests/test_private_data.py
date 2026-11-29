"""Checks on real recordings that must never enter the repository (opt-in: ``pytest -m private``).

Files come from ``Test_data/`` in the repository root and, when ``OML_PRIVATE_CORPUS`` points
at a folder, from a random sample of its C3D files (``OML_PRIVATE_SAMPLE``, default 25).
"""

from __future__ import annotations

import os
import random
import warnings
from pathlib import Path

import c3d as pyc3d
import ezc3d
import numpy as np
import pytest

from openmotionlabel.forceplates import compute_force_plates
from openmotionlabel.io import ChannelKind, diff_trials, read_c3d, write_c3d
from openmotionlabel.io.c3d_header import read_c3d_info
from openmotionlabel.io.mkr_mp import mkr_marker_names, read_mp
from openmotionlabel.io.processing_params import (
    processing_parameters,
    subject_height,
)
from openmotionlabel.io.vsk import read_vsk
from openmotionlabel.markerset import load_markerset

ROOT = Path(__file__).resolve().parents[1]
CORPUS = Path(os.environ["OML_PRIVATE_CORPUS"]) if os.environ.get("OML_PRIVATE_CORPUS") else None


def _private_files() -> list[Path]:
    files = sorted((ROOT / "Test_data").glob("*.c3d"))
    corpus = os.environ.get("OML_PRIVATE_CORPUS")
    if corpus:
        everything = sorted(Path(corpus).rglob("*.c3d"))
        sample = int(os.environ.get("OML_PRIVATE_SAMPLE", "25"))
        files += random.Random(0).sample(everything, min(sample, len(everything)))
    return files


FILES = _private_files()
pytestmark = pytest.mark.private


@pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
def test_unchanged_roundtrip(path: Path, tmp_path: Path) -> None:
    trial = read_c3d(path)
    again = read_c3d(write_c3d(trial, tmp_path / "out.c3d"))
    assert diff_trials(trial, again) == []


@pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
def test_markers_only_export(path: Path, tmp_path: Path) -> None:
    trial = read_c3d(path)
    keep = trial.channels_of(ChannelKind.MARKER)
    edited = trial.replace_points(
        trial.points[:, keep],
        [trial.labels[i] for i in keep],
        residuals=trial.residuals[:, keep],
        camera_masks=trial.camera_masks[:, keep],
        descriptions=[trial.descriptions[i] for i in keep],
    )
    out = write_c3d(edited, tmp_path / "markers.c3d")
    again = read_c3d(out)
    assert again.labels == edited.labels
    np.testing.assert_array_equal(again.valid, edited.valid)
    np.testing.assert_allclose(again.points[again.valid], edited.points[edited.valid], atol=1e-4)
    np.testing.assert_allclose(again.analogs, trial.analogs, rtol=1e-6, atol=1e-4)
    assert again.events == trial.events
    if len(edited.labels) <= 255:
        with open(out, "rb") as handle, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reader = pyc3d.Reader(handle)
            assert [label.strip() for label in reader.point_labels] == edited.labels
            assert reader.first_frame == trial.first_frame


def _marker_set_for(trial_labels: list[str], declared: str) -> str:
    if "CGM24" in declared:
        return "cgm24_full"
    return "pig_full" if "LFHD" in trial_labels else "pig_lower"


@pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
def test_templates_cover_real_labels(path: Path) -> None:
    trial = read_c3d(path)
    markers = [trial.labels[i] for i in trial.channels_of(ChannelKind.MARKER)]
    declared = " ".join(str(v) for v in trial.parameters.get("SUBJECTS", {}).get("MARKER_SETS", []))
    coverage = load_markerset(_marker_set_for(markers, declared)).coverage(markers, static=True)
    assert coverage.extra == [], f"labels the template does not know: {coverage.extra}"


def test_all_corpus_vsk_mkr_mp_files_parse() -> None:
    if CORPUS is None:
        pytest.skip("set OML_PRIVATE_CORPUS to check every VSK/MKR/MP file of the corpus")
    vsks = sorted(CORPUS.rglob("*.vsk"))
    damaged = 0
    for path in vsks:
        vsk = read_vsk(path)
        assert vsk.markers and vsk.segments, path.name
        damaged += any("tolerant" in w for w in vsk.warnings)
        ms = vsk.to_markerset()
        assert len(ms.marker_names) == len(vsk.markers)
        assert subject_height(vsk.parameters) is not None
    for path in sorted(CORPUS.rglob("*.mkr")):
        assert "LASI" in mkr_marker_names(path)
    for path in sorted(CORPUS.rglob("*.mp")):
        assert "Height" in read_mp(path)
    print(f"{len(vsks)} VSK files, {damaged} read in tolerant mode")


@pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
def test_processing_group_height_is_plausible_or_absent(path: Path) -> None:
    # Vicon writes zeros when nothing was entered; subject_height() reports those as None.
    height = subject_height(processing_parameters(read_c3d(path)))
    assert height is None or 1000 < height < 2300


@pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
def test_header_reader_agrees_with_full_reader(path: Path) -> None:
    info, trial = read_c3d_info(path), read_c3d(path)
    assert info.labels == trial.labels and info.kinds == trial.kinds.tolist()
    assert (info.first_frame, info.frames) == (trial.first_frame, trial.n_frames)
    assert info.events == len(trial.events)


@pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
def test_force_plates_agree_with_ezc3d(path: Path) -> None:
    trial = read_c3d(path)
    plates = compute_force_plates(trial)
    if not plates.plates or any(p.type not in (2, 4) for p in plates.plates):
        pytest.skip("no type 2/4 force plates")
    reference = ezc3d.c3d(str(path), extract_forceplat_data=True)["data"]["platform"]
    for ours, ref in zip(plates.plates, reference, strict=True):
        np.testing.assert_allclose(ours.force, ref["force"].T, atol=1e-3)
        contact = ~np.isnan(ours.cop[:, 0])
        np.testing.assert_allclose(
            ours.cop[contact], ref["center_of_pressure"].T[contact], atol=1e-2
        )


# ---------------------------------------------------------------- static auto-labeling


@pytest.fixture
def no_learned_templates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OML_TEMPLATE_DIR", str(tmp_path / "templates"))


def _relabel_static_c3d() -> tuple[object, object, dict]:
    from openmotionlabel.core import History, LabelingState
    from openmotionlabel.labeling import autolabel_static, load_template

    trial = read_c3d(ROOT / "Test_data" / "Static.c3d")
    markerset = load_markerset("cgm24_full")
    state = LabelingState.from_trial(trial, markerset.marker_names, keep_file_labels=False)
    result = autolabel_static(
        state,
        markerset,
        load_template(markerset, "cgm24_full"),
        mode="relabel",
        height=subject_height(processing_parameters(trial)),
    )
    History(state).execute(result.command)
    return trial, state, result.report


@pytest.mark.usefixtures("no_learned_templates")
def test_static_c3d_flags_a_pose_the_templates_do_not_cover() -> None:
    """Static.c3d is a half squat with the arms held forward: a standing template cannot fit
    it, and the report must say so instead of looking confident."""
    if not (ROOT / "Test_data" / "Static.c3d").exists():
        pytest.skip("Test_data/Static.c3d is not available")
    _, _, report = _relabel_static_c3d()
    assert any("pelvis was not found" in w for w in report["warnings"])
    assert report["uncertain"]


@pytest.mark.usefixtures("no_learned_templates")
@pytest.mark.xfail(reason="needs an articulated (joint-by-joint) template fit", strict=True)
def test_static_c3d_matches_its_labels_before_the_swap() -> None:
    """Phase 3 acceptance: Static.c3d labeled like its own first nine frames (before the
    file's whole-body left/right swap)."""
    if not (ROOT / "Test_data" / "Static.c3d").exists():
        pytest.skip("Test_data/Static.c3d is not available")
    trial, state, _ = _relabel_static_c3d()
    matrix = state.label_matrix()
    agree = total = 0
    for c in trial.channels_of(ChannelKind.MARKER).tolist():
        for f in range(9):
            if np.isnan(trial.points[f, c, 0]):
                continue
            column = int(np.flatnonzero(state.channels == c)[0])
            label = matrix[f, column]
            total += 1
            agree += label >= 0 and state.labels.name(int(label)) == trial.labels[c]
    assert agree >= 0.95 * total


@pytest.mark.skipif(CORPUS is None, reason="set OML_PRIVATE_CORPUS to a folder of labeled trials")
def test_static_benchmark_on_corpus_statics() -> None:
    """A small cross-validated run of the static benchmark (oml eval-static runs the full one)."""
    from openmotionlabel.eval.static_bench import load_cases, run_static_benchmark

    assert CORPUS is not None
    markerset = load_markerset("pig_full")
    paths = [
        p
        for p in sorted(CORPUS.rglob("*.c3d"))
        if "calibration" in str(p.parent).lower() and read_c3d_info(p).as_dict()["markers"] >= 30
    ]
    if len(paths) < 20:
        pytest.skip("fewer than 20 labeled statics in the corpus")
    cases = load_cases(paths[:: max(1, len(paths) // 80)][:80], markerset)
    rows = run_static_benchmark(
        cases, markerset, "pig_full", templates=("learned",), levels=(1,), folds=4, pins=0
    )
    correct = sum(r.correct for r in rows) / len(rows)
    assert correct >= 0.65, f"{correct:.0%} fully correct"


@pytest.mark.skipif(CORPUS is None, reason="set OML_PRIVATE_CORPUS to a folder of labeled trials")
@pytest.mark.usefixtures("no_learned_templates")
def test_dynamic_benchmark_on_corpus_gait_trials() -> None:
    """A small run of the dynamic benchmark (oml eval-dynamic runs the full one): gait trials
    unlabeled at level 1, labeled with their session's static."""
    from openmotionlabel.eval.dynamic_bench import run_dynamic_benchmark, summarize

    assert CORPUS is not None
    paths = [
        p
        for p in sorted(CORPUS.rglob("*.c3d"))
        if "gait" in p.parent.name.lower() and read_c3d_info(p).as_dict()["markers"] >= 30
    ]
    if len(paths) < 20:
        pytest.skip("fewer than 20 labeled gait trials in the corpus")
    rows = run_dynamic_benchmark(paths[:: len(paths) // 24][:24], "pig_full", levels=(1,), jobs=4)
    summary = summarize(rows)
    assert summary["trials"] >= 12, summary
    assert summary["body_wrong"] <= 0.001 and summary["body_unlabeled"] <= 0.01, summary
    assert summary["wrong"] <= 0.02 and summary["unlabeled"] <= 0.03, summary
    assert summary["switches_per_minute"] <= 0.5, summary


@pytest.mark.skipif(CORPUS is None, reason="set OML_PRIVATE_CORPUS to a folder of labeled trials")
def test_fill_benchmark_on_corpus_gait_trials() -> None:
    """A small run of the gap-filling benchmark (oml eval-fill runs the full one): stretches of
    5-50 frames hidden in labeled gait trials, filled the best way."""
    from openmotionlabel.eval.fill_bench import run_fill_benchmark, summarize_fill

    assert CORPUS is not None
    paths = [
        p
        for p in sorted(CORPUS.rglob("*.c3d"))
        if "gait" in p.parent.name.lower() and read_c3d_info(p).as_dict()["markers"] >= 30
    ]
    if len(paths) < 20:
        pytest.skip("fewer than 20 labeled gait trials in the corpus")
    cases = run_fill_benchmark(paths[:: len(paths) // 24][:24], "pig_full", per_trial=20, jobs=4)
    summary = summarize_fill(cases)
    assert summary["cases"] >= 400, summary
    auto, spline = summary["methods"]["auto"], summary["methods"]["spline"]
    assert all(auto[str(n)]["mean"] <= 2.5 for n in (5, 10, 20, 30, 50)), auto
    assert spline["5"]["mean"] <= 5.0 and spline["10"]["mean"] <= 5.0, spline
    assert summary["estimate"]["within_2x"] >= 0.95, summary["estimate"]


@pytest.mark.skipif(CORPUS is None, reason="set OML_PRIVATE_CORPUS to a folder of labeled trials")
def test_event_benchmark_on_corpus_gait_trials() -> None:
    """A small run of the event benchmark (oml eval-events runs the full one): the foot on a
    plate is the one the file says, and marker events agree with the plates."""
    from openmotionlabel.eval.event_bench import run_event_benchmark, summarize_events

    assert CORPUS is not None
    paths = [p for p in sorted(CORPUS.rglob("*.c3d")) if "gait" in p.parent.name.lower()]
    if len(paths) < 20:
        pytest.skip("fewer than 20 gait trials in the corpus")
    summary = summarize_events(run_event_benchmark(paths[:: len(paths) // 120][:120], jobs=4))
    assert summary["sides_checked"] >= 50 and summary["sides_agree"] >= 0.99, summary
    for label in ("Foot Strike", "Foot Off"):
        stats = summary["vs_plates"][label]
        assert abs(stats["median"]) <= 1 and stats["within_3"] >= 0.88, (label, stats)
