"""The pyCGM2 bridge, run against a stand-in for pyCGM2 (``tests/pycgm2_standin``): the real
worker process, protocol, discovery, timeouts, the server's CGM endpoints and the CLI. With no
pyCGM2 at all, OpenMotionLabel must keep working and say why CGM features are unavailable."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from openmotionlabel.bridges.pycgm2 import (
    WORKER,
    BridgeError,
    BridgeTimeout,
    BridgeUnavailable,
    PyCGM2Bridge,
    WorkerFailed,
    discover,
    setup_instructions,
)
from openmotionlabel.bridges.pycgm2.client import btk_choice
from openmotionlabel.bridges.pycgm2.discovery import env_python
from openmotionlabel.bridges.pycgm2.service import CGMSession, subject_mp
from openmotionlabel.cli import app as cli
from openmotionlabel.config import get_setting, set_setting
from openmotionlabel.core import CommandRejected, History, LabelingState, SetSubject
from openmotionlabel.eval.bodies import synthetic_static, synthetic_walk
from openmotionlabel.io import read_c3d, write_c3d
from openmotionlabel.labeling import default_template
from openmotionlabel.markerset import load_markerset
from openmotionlabel.server import Session, create_app

STANDIN = Path(__file__).resolve().parent / "pycgm2_standin"
MARKERSET = load_markerset("pig_full")
MEASURES = {"Bodymass": 72.0, "Height": 1750.0, "LeftLegLength": 900.0, "RightLegLength": 900.0}


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No user settings, no conda environments, no OML_PYCGM2_PYTHON from the outside."""
    monkeypatch.setenv("OML_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.delenv("OML_PYCGM2_PYTHON", raising=False)
    monkeypatch.delenv("CONDA_EXE", raising=False)
    monkeypatch.setenv(
        "PATH",
        os.pathsep.join(
            p for p in os.environ.get("PATH", "").split(os.pathsep) if "conda" not in p
        ),
    )


@pytest.fixture
def standin(monkeypatch: pytest.MonkeyPatch) -> PyCGM2Bridge:
    """A bridge whose worker imports the stand-in pyCGM2."""
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(STANDIN), os.environ.get("PYTHONPATH", "")])
    )
    bridge = PyCGM2Bridge(command=[sys.executable], start_timeout=60)
    yield bridge
    bridge.close()


def subject_trials() -> tuple:
    template = default_template(MARKERSET, "pig_full")
    segments = {m.name: m.segment or m.name for m in MARKERSET.markers}
    static = synthetic_static(
        template, heading=30.0, segments=segments, subject_spread=0.007, seed=2
    )
    walk = synthetic_walk(template, segments=segments, subject_spread=0.007, seed=2, frames=300)
    return static, walk


# ---------------------------------------------------------------- worker and protocol


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 9))
    return {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }


def test_the_worker_stays_python_39_and_self_contained() -> None:
    stdlib = {"__future__", "ast", "collections", "contextlib", "copy", "importlib", "inspect"}
    stdlib |= {"json", "logging", "math", "os", "platform", "re", "struct", "sys", "traceback"}
    stdlib |= {"typing"}
    assert _imports(WORKER) <= stdlib
    # the BTK layer it gives pyCGM2 runs in the pyCGM2 environment too
    assert _imports(WORKER.with_name("btk_compat.py")) <= stdlib | {"numpy", "ezc3d"}


def test_status_info_and_path_fixes(standin: PyCGM2Bridge) -> None:
    status = standin.status()
    assert status["available"] and status["tested"], status
    info = status["info"]
    assert info["pycgm2"] == "4.4rc2" and info["error"] is None
    assert info["btk"]["implementation"] == "ezc3d"  # ezc3d is there; BTK is not needed
    assert info["packages"]["btk"] == info["btk"]["version"]
    assert info["data"]["PYCGM2_SETTINGS_FOLDER"]["exists"]
    if os.sep != "\\":  # pyCGM2's Windows-style paths, rewritten for this system
        assert "PYCGM2_SETTINGS_FOLDER" in info["path_fixes"]
    assert standin.call("models")["models"][0] == "CGM1.0"


def test_stray_output_does_not_break_the_protocol(standin: PyCGM2Bridge, tmp_path: Path) -> None:
    static, _ = subject_trials()
    write_c3d(static, tmp_path / "static.c3d")
    # the stand-in prints to stdout while reading, as BTK's C code may
    result = standin.call(
        "events", {"folder": str(tmp_path), "trial": "static.c3d", "method": "oconnor"}
    )
    assert result["output"].endswith("static-oml-events.c3d")
    assert "must not reach the protocol" in standin.log_tail()


def test_errors_come_back_as_worker_failures(standin: PyCGM2Bridge, tmp_path: Path) -> None:
    with pytest.raises(WorkerFailed, match="unknown method"):
        standin.call("nonsense")
    with pytest.raises(WorkerFailed, match="no folder"):
        standin.call("calibrate", {"folder": str(tmp_path / "missing"), "static": "x.c3d"})
    with pytest.raises(WorkerFailed, match="unknown model"):
        standin.call("calibrate", {"model": "CGM9", "folder": str(tmp_path), "static": "x.c3d"})
    assert standin.call("info")["pycgm2"] == "4.4rc2"  # the worker is still there


def test_a_slow_call_is_stopped_and_the_next_one_restarts_the_worker(standin: PyCGM2Bridge) -> None:
    with pytest.raises(BridgeTimeout):
        standin.call("info", timeout=0.0)
    assert not standin.running
    assert standin.call("info")["pycgm2"] == "4.4rc2"


def test_unavailable_pycgm2_is_explained(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    status = PyCGM2Bridge().status()
    assert not status["available"] and "not found" in status["reason"]
    assert "oml pycgm2 doctor" in status["setup"]
    with pytest.raises(BridgeUnavailable):
        PyCGM2Bridge().call("info")
    # a Python that cannot import pyCGM2 (here: a missing BTK)
    monkeypatch.setenv("PYTHONPATH", str(STANDIN))
    monkeypatch.setenv("STANDIN_FAIL_IMPORT", "1")
    failing = PyCGM2Bridge(command=[sys.executable])
    status = failing.status()
    failing.close()
    assert not status["available"] and "btk" in status["reason"]
    # an interpreter that does not exist
    missing = PyCGM2Bridge(command=[str(tmp_path / "no-python")])
    assert "cannot start" in missing.status()["reason"]
    # one that never answers
    silent = PyCGM2Bridge(
        command=[sys.executable, "-c", "import time; time.sleep(30)"], start_timeout=1
    )
    with pytest.raises(BridgeError):
        silent.call("info")
    silent.close()


def test_setup_instructions_per_system() -> None:
    for system in ("win32", "darwin", "linux"):
        text = setup_instructions(system)
        assert "conda create -n pycgm2" in text and "pip install ezc3d" in text
        assert "opensim=4.5" in text and " btk " not in text
        assert "works without it" in text and "oml pycgm2 doctor" in text
    assert "prompt" in setup_instructions("win32") and "terminal" in setup_instructions("linux")


def _worker_module() -> Any:
    spec = importlib.util.spec_from_file_location("oml_pycgm2_worker", WORKER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(os.sep == "\\", reason="pyCGM2's own separators are right on Windows")
def test_pycgm2_opensim_modules_load_with_slashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pyCGM2 4.4 joins its OpenSim paths with backslashes; on macOS and Linux the worker loads
    its CGM and OpenSim modules with "/" instead, in memory, and leaves the others alone."""
    worker = _worker_module()
    root = tmp_path / "pyCGM2"
    for folder in ("", "Lib", "Lib/CGM", "Model", "Model/Opensim", "Tools"):
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / "__init__.py").write_text("")
    (root / "Lib" / "CGM" / "cgm2_4.py").write_text(
        'OSIM = "models\\\\osim\\\\lowerLimb_ballsJoints.osim"\n'
    )
    (root / "Model" / "Opensim" / "opensimFilters.py").write_text(
        'def output_folder(d):\n    return d if d[-1:] == "\\\\" else d + "\\\\"\n'
    )
    (root / "Tools" / "other.py").write_text('SEPARATOR = "\\\\"\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    finders = list(sys.meta_path)
    try:
        assert worker.install_portable_paths() == ["pyCGM2.Lib.CGM*", "pyCGM2.Model.Opensim*"]
        worker.install_portable_paths()
        assert sum(isinstance(f, worker.PortablePaths) for f in sys.meta_path) == 1
        cgm = importlib.import_module("pyCGM2.Lib.CGM.cgm2_4")
        assert cgm.OSIM == "models/osim/lowerLimb_ballsJoints.osim"
        filters = importlib.import_module("pyCGM2.Model.Opensim.opensimFilters")
        assert filters.output_folder("/data") == filters.output_folder("/data/") == "/data/"
        assert importlib.import_module("pyCGM2.Tools.other").SEPARATOR == "\\"
        assert not list((root / "Lib" / "CGM").rglob("cgm2_4*.pyc"))  # nothing written
        assert (root / "Lib" / "CGM" / "cgm2_4.py").read_text().count("\\") == 4
    finally:
        sys.meta_path[:] = finders
        for name in [n for n in sys.modules if n == "pyCGM2" or n.startswith("pyCGM2.")]:
            del sys.modules[name]


def test_errors_pycgm2_logs_and_carries_on_after_are_reported() -> None:
    worker = _worker_module()
    logger = logging.getLogger("pyCGM2")
    with worker.pycgm2_errors() as errors:
        logger.warning("[pyCGM2] - the IK targeted marker [LPAT] is not labelled")
        logger.error("[pyCGM2] - IK solver fails")
        logger.error("[pyCGM2] - IK solver fails")
        logging.getLogger("elsewhere").error("not from pyCGM2")
    logger.error("[pyCGM2] - after the request")
    assert errors == ["IK solver fails"]


def test_choosing_what_pycgm2_uses_as_btk(
    standin: PyCGM2Bridge, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert btk_choice() == "auto"
    monkeypatch.setenv("OML_PYCGM2_BTK", "BTK")
    assert btk_choice() == "btk"
    set_setting("pycgm2.btk", "ezc3d")  # the setting wins over the environment
    assert btk_choice() == "ezc3d"
    assert standin.status()["info"]["btk"]["implementation"] == "ezc3d"
    standin.close()
    set_setting("pycgm2.btk", "btk")  # BTK itself is not installed here
    status = standin.status(refresh=True)
    assert not status["available"] and "ezc3d" in status["reason"], status
    set_setting("pycgm2.btk", "something")
    status = standin.status(refresh=True)
    assert not status["available"] and "unknown BTK choice" in status["reason"], status


# ---------------------------------------------------------------- discovery


def test_discovery_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    prefix = tmp_path / "envs" / "pyCGM2-310"
    python = env_python(prefix)
    python.parent.mkdir(parents=True)
    python.write_text("")
    (tmp_path / "home" / ".conda").mkdir(parents=True)
    (tmp_path / "home" / ".conda" / "environments.txt").write_text(
        f"{tmp_path / 'envs' / 'base'}\n{prefix}\n"
    )
    found = discover()
    assert found.command == [str(python)] and "pyCGM2-310" in found.source
    other = tmp_path / "custom-python"
    other.write_text("")
    monkeypatch.setenv("OML_PYCGM2_PYTHON", str(other))
    assert discover().command == [str(other)]
    set_setting("pycgm2.python", str(python))
    assert discover().source == "setting pycgm2.python"
    set_setting("pycgm2.command", ["docker", "run", "pycgm2", "python"])
    assert discover().command == ["docker", "run", "pycgm2", "python"]
    assert env_python(prefix).name == ("python.exe" if os.name == "nt" else "python")


# ---------------------------------------------------------------- CGM work


def test_check_fill_and_events_through_the_service(standin: PyCGM2Bridge) -> None:
    static, walk = subject_trials()
    cgm = CGMSession(standin)
    try:
        report = cgm.check(walk, static=static, model="CGM1.1", mp=MEASURES)
        assert report["calibration"]["anomalies"]["Calibration"]["warnings"]
        assert report["fit"]["anomalies"]["Fitting"]["projection"].endswith("Distal")
        assert [o["name"] for o in report["outputs"]] == ["CentreOfMass"]
        with pytest.raises(WorkerFailed, match="Bodymass"):
            cgm.check(walk, static=static, mp={})
        state = LabelingState.from_trial(walk, MARKERSET.marker_names)
        lknee = walk.labels.index("LKNE")
        state.points[100:120, lknee] = np.nan  # a gap (straight from the points: no command)
        state.tk_of[100:120, lknee] = -1
        k = int(np.flatnonzero(state.table.channel == lknee)[0])
        state.table.f1[k] = 100
        state.table.append(lknee, 120, walk.n_frames, label=state.labels.id("LKNE"), source=3)
        state.tk_of[120:, lknee] = len(state.table) - 1
        assert state.check_invariants() == []
        command = cgm.fill(state, "kalman")
        assert command is not None and command.label == ("LKNE",) and command.method == ("kalman",)
        History(state).execute(command)
        assert state.filled_samples() == 20
        events = cgm.events(walk, "oconnor")
        assert [(e.label, e.context) for e in events][:2] == [
            ("Foot Strike", "Left"),
            ("Foot Off", "Left"),
        ]
    finally:
        cgm.close()
    assert not cgm.folder.exists()


def test_subject_mp_and_set_subject() -> None:
    mp = subject_mp({"Bodymass": 70, "LeftKneeWidth": 100, "InterAsisDistance": 240})
    assert mp["required"]["Bodymass"] == 70 and mp["required"]["RightKneeWidth"] == 0
    assert mp["optional"]["InterAsisDistance"] == 240
    _, walk = subject_trials()
    state = LabelingState.from_trial(walk, MARKERSET.marker_names)
    history = History(state)
    history.execute(SetSubject(MEASURES, "Measured"))
    assert state.subject == MEASURES
    with pytest.raises(CommandRejected):
        history.execute(SetSubject(MEASURES))
    with pytest.raises(ValueError, match="unknown measurement"):
        SetSubject({"ShoeSize": 42})
    history.undo()
    assert state.subject != MEASURES


# ---------------------------------------------------------------- server and CLI


SESSIONS: list[Session] = []


@pytest.fixture(autouse=True)
def shut_down_sessions() -> None:
    yield
    while SESSIONS:
        SESSIONS.pop().shutdown()


def serve(root: Path, bridge: PyCGM2Bridge | None) -> TestClient:
    session = Session(root, bridge=bridge)
    SESSIONS.append(session)
    client = TestClient(create_app(session, "t", web_dir=None), base_url="http://127.0.0.1:1")
    assert client.post("/api/auth", json={"token": "t"}).status_code == 204
    return client


def session_folder(root: Path) -> None:
    static, walk = subject_trials()
    write_c3d(static, root / "S01" / "Calibration" / "S01 Cal 01.c3d")
    write_c3d(walk, root / "S01" / "gait" / "walk01.c3d")
    (root / "S01" / "S01.mp").write_text("$Bodymass = 72\n$Height = 1750\n$LLegLength = 900\n")


def test_cgm_endpoints_with_pycgm2(standin: PyCGM2Bridge, tmp_path: Path) -> None:
    root = tmp_path / "root"
    session_folder(root)
    client = serve(root, standin)
    assert client.get("/api/pycgm2").json()["available"]
    trial = client.post(
        "/api/trials", json={"path": "S01/gait/walk01.c3d", "markerset": "pig_full"}
    ).json()
    base = f"/api/trials/{trial['id']}"
    subject = client.get(f"{base}/subject").json()
    assert any(s["kind"] == "mp" and s["values"]["Bodymass"] == 72 for s in subject["sources"])
    values = next(s["values"] for s in subject["sources"] if s["kind"] == "mp")
    edit = client.post(
        f"{base}/commands", json={"command": {"type": "SetSubject", "values": values}}
    )
    assert edit.status_code == 200 and edit.json()["subject"]["Bodymass"] == 72
    check = client.post(f"{base}/cgm/check", json={"model": "CGM1.1"})
    assert check.status_code == 200, check.text
    assert check.json()["static"] == "S01 Cal 01.c3d" and check.json()["moving"]
    events = client.post(f"{base}/cgm/events", json={"method": "intellevent"})
    assert events.status_code == 200, events.text
    assert events.json()["history"]["undo"] == "Detect events (intellevent, pyCGM2)"
    fill = client.post(f"{base}/cgm/fill", json={"method": "pca"})
    assert fill.status_code == 200 and fill.json()["fill_report"]["filled"] == 0  # no gaps


def test_without_pycgm2_the_app_works_and_explains(tmp_path: Path) -> None:
    root = tmp_path / "root"
    session_folder(root)
    client = serve(root, None)
    status = client.get("/api/pycgm2").json()
    assert not status["available"] and status["setup"]
    trial = client.post("/api/trials", json={"path": "S01/gait/walk01.c3d"}).json()
    base = f"/api/trials/{trial['id']}"
    for path, body in (("check", {}), ("fill", {"method": "kalman"}), ("events", {})):
        response = client.post(f"{base}/cgm/{path}", json=body)
        assert (
            response.status_code == 503 and "pyCGM2 is not available" in response.json()["detail"]
        )
    assert client.post(f"{base}/events/detect", json={}).status_code == 200  # the rest works


def test_doctor_config_and_label_with_cgm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = CliRunner()
    missing = runner.invoke(cli, ["pycgm2", "doctor"])
    assert (
        missing.exit_code == 1
        and "not available" in missing.output
        and "Looked for pyCGM2" in missing.output
    )
    assert runner.invoke(cli, ["config", "set", "pycgm2.timeout", "30"]).exit_code == 0
    assert get_setting("pycgm2.timeout") == 30
    assert runner.invoke(cli, ["config", "set", "colour", "red"]).exit_code != 0
    assert (
        runner.invoke(cli, ["config", "unset", "pycgm2.timeout"]).output.strip()
        == "pycgm2.timeout removed"
    )
    root = tmp_path / "root"
    session_folder(root)
    walk = root / "S01" / "gait" / "walk01.c3d"
    out = tmp_path / "labeled.c3d"
    skipped = runner.invoke(cli, ["label", str(walk), "--out", str(out), "--cgm", "CGM1.1"])
    assert skipped.exit_code == 0 and "CGM check skipped" in skipped.output
    monkeypatch.setenv("PYTHONPATH", str(STANDIN))
    monkeypatch.setenv("OML_PYCGM2_PYTHON", sys.executable)
    found = runner.invoke(cli, ["pycgm2", "doctor"])
    assert found.exit_code == 0 and "pyCGM2 4.4rc2" in found.output, found.output
    checked = runner.invoke(cli, ["label", str(walk), "--out", str(out), "--cgm", "CGM1.1"])
    assert checked.exit_code == 0, checked.output
    assert "CGM1.1 through pyCGM2: 1 model outputs" in checked.output, checked.output
    assert json.loads(json.dumps(read_c3d(out).labels))  # the labeled file was written either way
