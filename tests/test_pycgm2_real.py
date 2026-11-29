"""The bridge against a real pyCGM2 (opt-in: ``pytest -m pycgm2``).

The ``pyCGM2 bridge`` CI job sets pyCGM2 up on Windows, macOS and Linux, with ezc3d instead of
BTK (the worker gives pyCGM2 OpenMotionLabel's BTK layer); set ``OML_PYCGM2_BTK=btk`` to run
them on BTK itself where it is installed. They skip, with the reason, wherever pyCGM2 is not
found.
"""

from __future__ import annotations

import os

import pytest

from openmotionlabel.bridges.pycgm2 import PyCGM2Bridge
from openmotionlabel.bridges.pycgm2.service import CGMSession
from openmotionlabel.core import History, LabelingState
from openmotionlabel.eval.bodies import synthetic_static, synthetic_walk
from openmotionlabel.labeling import default_template
from openmotionlabel.markerset import load_markerset

pytestmark = pytest.mark.pycgm2

MARKERSET = load_markerset("pig_full")
CGM24 = load_markerset("cgm24_full")
MEASURES = {
    "Bodymass": 72.0,
    "Height": 1750.0,
    "LeftLegLength": 900.0,
    "RightLegLength": 900.0,
    "LeftKneeWidth": 105.0,
    "RightKneeWidth": 105.0,
    "LeftAnkleWidth": 70.0,
    "RightAnkleWidth": 70.0,
}


@pytest.fixture(scope="module")
def cgm():
    bridge = PyCGM2Bridge()
    status = bridge.status()
    if not status["available"]:
        bridge.close()
        pytest.skip(f"pyCGM2 is not available: {status['reason']}")
    session = CGMSession(bridge)
    yield session
    session.close()
    bridge.close()


def trials(markerset=MARKERSET, key="pig_full", frames=400):
    template = default_template(markerset, key)
    segments = {m.name: m.segment or m.name for m in markerset.markers}
    static = synthetic_static(
        template, heading=0.0, segments=segments, subject_spread=0.007, seed=3
    )
    walk = synthetic_walk(template, segments=segments, subject_spread=0.007, seed=3, frames=frames)
    return static, walk


def test_a_tested_pycgm2(cgm: CGMSession) -> None:
    status = cgm.bridge.status()
    assert status["tested"], status["info"]
    assert all(entry["exists"] for entry in status["info"]["data"].values()), status["info"]["data"]
    expected = os.environ.get("OML_PYCGM2_BTK", "auto")
    implementation = status["info"]["btk"]["implementation"]
    assert implementation == ("btk" if expected == "btk" else "ezc3d"), status["info"]["btk"]


@pytest.mark.parametrize("model", ["CGM1.0", "CGM1.1"])
def test_calibrate_and_fit(cgm: CGMSession, model: str) -> None:
    static, walk = trials()
    report = cgm.check(walk, static=static, model=model, mp=MEASURES)
    names = {o["name"] for o in report["outputs"]}
    assert {"LKneeAngles", "RKneeAngles", "LHipAngles"} <= names, names


@pytest.mark.parametrize("model", ["CGM2.4", "CGM2.5"])
def test_calibrate_and_fit_with_opensim(cgm: CGMSession, model: str) -> None:
    """CGM2.4 and 2.5 run OpenSim's inverse kinematics (EnableIK in their settings). pyCGM2
    logs "IK solver fails" and carries on without it when OpenSim fails, so no error may be
    reported."""
    if not cgm.bridge.status()["info"]["packages"].get("opensim"):
        pytest.skip("OpenSim is not installed in the pyCGM2 environment")
    static, walk = trials(CGM24, "cgm24_full", frames=150)
    report = cgm.check(walk, static=static, model=model, mp=MEASURES)
    names = {o["name"] for o in report["outputs"]}
    assert {"LKneeAngles", "RKneeAngles", "LHipAngles", "LFootProgressAngles"} <= names, names
    assert report["calibration"]["errors"] == [] and report["fit"]["errors"] == [], report


def test_the_example_session_checks_with_the_cgm(cgm: CGMSession, tmp_path) -> None:
    """The documentation's quick start: ``oml example``, auto-label the static, then the walk,
    then Check with CGM (CGM1.1)."""
    from openmotionlabel.core import History
    from openmotionlabel.eval.example import MEASUREMENTS, example_trials
    from openmotionlabel.io import read_c3d, write_c3d
    from openmotionlabel.labeling.autolabel import autolabel

    labeled = []
    for item in example_trials()[:2]:
        path = write_c3d(item.unlabeled.trial, tmp_path / item.name, prefixes="none")
        state = LabelingState.from_trial(read_c3d(path), MARKERSET.marker_names)
        History(state).execute(autolabel(state, MARKERSET, "pig_full", path=path).command)
        labeled.append(state.to_trial(unlabeled="drop"))
        if len(labeled) == 1:
            write_c3d(labeled[0], path, prefixes="none")
    report = cgm.check(labeled[1], static=labeled[0], model="CGM1.1", mp=MEASUREMENTS)
    assert {"LKneeAngles", "RKneeAngles"} <= {o["name"] for o in report["outputs"]}
    # the synthetic subject's simple feet may draw pyCGM2's anomaly notice on the fit
    assert report["calibration"]["errors"] == [], report


@pytest.mark.parametrize("method", ["kalman", "pca"])
def test_gap_filling(cgm: CGMSession, method: str) -> None:
    _, walk = trials()
    knee = walk.labels.index("LKNE")
    walk.points[150:170, knee] = float("nan")
    walk.residuals[150:170, knee] = -1
    state = LabelingState.from_trial(walk, MARKERSET.marker_names)
    command = cgm.fill(state, method)
    assert command is not None and "LKNE" in command.label
    History(state).execute(command)
    assert state.filled_samples() >= 20


@pytest.mark.parametrize("method", ["oconnor", "zeni", "intellevent"])
def test_events(cgm: CGMSession, method: str) -> None:
    _, walk = trials()
    events = cgm.events(walk, method)
    assert {e.context for e in events} == {"Left", "Right"}
