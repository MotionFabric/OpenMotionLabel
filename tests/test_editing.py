"""Labeling edits through the server: commands, undo/redo, edit log, saving and replay."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from conftest import write_session
from openmotionlabel.cli import app as cli
from openmotionlabel.core import Assign, Delete, Split, SwapLabels, Target
from openmotionlabel.core.project import ProjectLog
from openmotionlabel.io import ChannelKind, read_c3d
from openmotionlabel.server import Session, create_app

TOKEN = "t"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def root(make_c3d: Callable[..., Path], tmp_path: Path) -> Path:
    make_c3d("root/trial.c3d", gaps={0: [(30, 40)]})
    return tmp_path / "root"


def connect(root: Path) -> TestClient:
    client = TestClient(
        create_app(Session(root), TOKEN, web_dir=None), base_url="http://127.0.0.1:8765"
    )
    assert client.post("/api/auth", json={"token": TOKEN}).status_code == 204
    return client


@pytest.fixture
def client(root: Path) -> TestClient:
    return connect(root)


def open_trial(client: TestClient) -> dict[str, Any]:
    return client.post("/api/trials", json={"path": "trial.c3d"}).json()


def channel_of(meta: dict[str, Any], label: str) -> int:
    return next(c["index"] for c in meta["channels"] if c["label"] == label)


def command(client: TestClient, trial_id: str, cmd: Any) -> Any:
    return client.post(f"/api/trials/{trial_id}/commands", json={"command": cmd.to_dict()})


def label_star0(client: TestClient, meta: dict[str, Any], label: str = "LHEE") -> dict[str, Any]:
    star0 = channel_of(meta, "*0")
    response = command(
        client,
        meta["id"],
        Assign(label, Target(channel=star0, f0=0, f1=meta["frames"], extent="range")),
    )
    assert response.status_code == 200, response.text
    return response.json()


# ---------------------------------------------------------------- commands and undo


def test_command_undo_redo_and_autosaved_log(client: TestClient, root: Path) -> None:
    meta = open_trial(client)
    state = client.get(f"/api/trials/{meta['id']}/state").json()
    assert state["version"] == 0 and not state["history"]["can_undo"]

    payload = label_star0(client, meta)
    lhee = payload["labels"].index("LHEE")
    star0 = channel_of(meta, "*0")
    assert all(
        lab == lhee
        for ch, lab in zip(
            payload["tracklets"]["channel"], payload["tracklets"]["label"], strict=True
        )
        if ch == star0
    )
    assert payload["history"] == {
        "can_undo": True,
        "can_redo": False,
        "undo": "Label LHEE",
        "redo": None,
        "edits": 1,
        "dirty": True,
    }

    log = ProjectLog.read(root / "trial.oml.jsonl")
    assert log.source == "trial.c3d" and log.sha256 == sha(root / "trial.c3d") and not log.saved
    assert [c.to_dict()["type"] for c in log.commands] == ["Assign"]

    undone = client.post(f"/api/trials/{meta['id']}/undo").json()
    assert undone["history"]["can_redo"] and not undone["history"]["can_undo"]
    assert not undone["history"]["dirty"]  # back to the file as opened
    assert lhee not in undone["tracklets"]["label"]
    assert ProjectLog.read(root / "trial.oml.jsonl").commands == []
    redone = client.post(f"/api/trials/{meta['id']}/redo").json()
    assert redone["tracklets"] == payload["tracklets"]


def test_rejected_and_invalid_commands(client: TestClient) -> None:
    meta = open_trial(client)
    label_star0(client, meta)
    star1 = channel_of(meta, "*1")
    rejected = command(
        client, meta["id"], Assign("LHEE", Target(channel=star1, frame=0), on_conflict="reject")
    )
    assert rejected.status_code == 409 and "already used" in rejected.json()["detail"]
    unknown = client.post(f"/api/trials/{meta['id']}/commands", json={"command": {"type": "Nope"}})
    assert unknown.status_code == 400
    missing_label = command(client, meta["id"], SwapLabels("LHEE", "NOT_A_LABEL"))
    assert missing_label.status_code == 400
    assert client.get(f"/api/trials/{meta['id']}/state").json()["history"]["edits"] == 1


def test_clear_label_through_the_server(client: TestClient) -> None:
    meta = open_trial(client)
    label_star0(client, meta)
    cleared = client.post(
        f"/api/trials/{meta['id']}/commands",
        json={"command": {"type": "ClearLabel", "label": "LHEE"}},
    )
    assert cleared.status_code == 200, cleared.text
    payload = cleared.json()
    lhee = payload["labels"].index("LHEE")
    assert lhee not in payload["tracklets"]["label"]
    assert payload["history"]["undo"] == "Unlabel LHEE everywhere"
    again = client.post(
        f"/api/trials/{meta['id']}/commands",
        json={"command": {"type": "ClearLabel", "label": "LHEE"}},
    )
    assert again.status_code == 409 and "no samples" in again.json()["detail"]
    unknown = client.post(
        f"/api/trials/{meta['id']}/commands",
        json={"command": {"type": "ClearLabel", "label": "NOPE"}},
    )
    assert unknown.status_code == 400


# ---------------------------------------------------------------- saving


def test_overwrite_save_keeps_a_backup_of_the_original(client: TestClient, root: Path) -> None:
    original = sha(root / "trial.c3d")
    meta = open_trial(client)
    label_star0(client, meta)
    save_url = f"/api/trials/{meta['id']}/save"
    assert client.post(save_url, json={}).status_code == 409  # overwriting needs confirmation
    result = client.post(f"/api/trials/{meta['id']}/save", json={"overwrite": True}).json()
    assert result["path"] == "trial.c3d" and result["backup"] == "trial.c3d.orig"
    assert sha(root / "trial.c3d.orig") == original
    state = client.get(f"/api/trials/{meta['id']}/state").json()
    assert not state["history"]["dirty"] and state["project"]["base"] == "trial.c3d.orig"

    saved = read_c3d(root / "trial.c3d")
    source = read_c3d(root / "trial.c3d.orig")
    np.testing.assert_allclose(
        saved.points[:, saved.labels.index("LHEE")],
        source.points[:, source.labels.index("*0")],
        atol=1e-4,
    )
    log = ProjectLog.read(root / "trial.oml.jsonl")
    assert log.saved and log.sha256 == original
    assert log.saved_to == "trial.c3d" and log.saved_sha256 == sha(root / "trial.c3d")

    # A second overwrite keeps the very first original.
    command(client, meta["id"], Delete(Target(channel=channel_of(meta, "*1"), frame=0)))
    client.post(f"/api/trials/{meta['id']}/save", json={"overwrite": True})
    assert sha(root / "trial.c3d.orig") == original
    assert "*1" not in read_c3d(root / "trial.c3d").labels


def test_save_as_with_options(client: TestClient, root: Path) -> None:
    meta = open_trial(client)
    label_star0(client, meta)
    body = {
        "path": "labeled/trial_oml.c3d",
        "unlabeled": "drop",
        "model_outputs": "drop",
        "prefixes": "none",
    }
    result = client.post(f"/api/trials/{meta['id']}/save", json=body).json()
    assert result["path"] == "labeled/trial_oml.c3d" and result["backup"] is None
    saved = read_c3d(root / "labeled" / "trial_oml.c3d")
    assert "LHEE" in saved.labels
    assert set(saved.kinds.tolist()) == {ChannelKind.MARKER}
    assert not (root / "trial.c3d.orig").exists()
    again = client.post(f"/api/trials/{meta['id']}/save", json={"path": "labeled/trial_oml.c3d"})
    assert again.status_code == 409  # exists
    assert (
        client.post(f"/api/trials/{meta['id']}/save", json={"path": "../escape.c3d"}).status_code
        == 403
    )
    assert (
        client.post(f"/api/trials/{meta['id']}/save", json={"path": "notes.txt"}).status_code == 400
    )


# ---------------------------------------------------------------- resuming a session


def test_unsaved_edits_can_be_restored_after_a_restart(root: Path) -> None:
    first = connect(root)
    meta = open_trial(first)
    expected = label_star0(first, meta)["tracklets"]

    second = connect(root)  # a new `oml serve`
    meta2 = open_trial(second)
    assert meta2["project"]["pending"] == 1
    blocked = command(
        second, meta2["id"], Assign("LTOE", Target(channel=channel_of(meta2, "*1"), frame=0))
    )
    assert blocked.status_code == 409 and "unsaved edits" in blocked.json()["detail"]
    restored = second.post(f"/api/trials/{meta2['id']}/project/restore").json()
    assert restored["tracklets"] == expected and restored["project"]["pending"] == 0


def test_a_restore_that_fails_changes_nothing(root: Path) -> None:
    first = connect(root)
    meta = open_trial(first)
    label_star0(first, meta)
    command(first, meta["id"], SwapLabels("LASI", "RASI", f0=60))
    log = ProjectLog.read(root / "trial.oml.jsonl")
    log.commands.append(Split(channel=channel_of(meta, "*1"), frame=0))  # cannot apply
    log.write(root / "trial.oml.jsonl")

    second = connect(root)
    meta2 = open_trial(second)
    before = second.get(f"/api/trials/{meta2['id']}/state").json()
    failed = second.post(f"/api/trials/{meta2['id']}/project/restore")
    assert failed.status_code == 409
    after = second.get(f"/api/trials/{meta2['id']}/state").json()
    assert after["tracklets"] == before["tracklets"] and after["project"]["pending"] == 3
    discarded = second.post(f"/api/trials/{meta2['id']}/project/discard").json()
    assert discarded["project"]["pending"] == 0


def test_unsaved_edits_can_be_discarded(root: Path) -> None:
    first = connect(root)
    label_star0(first, open_trial(first))
    second = connect(root)
    meta = open_trial(second)
    discarded = second.post(f"/api/trials/{meta['id']}/project/discard").json()
    assert discarded["project"]["pending"] == 0 and not (root / "trial.oml.jsonl").exists()
    assert not discarded["history"]["can_undo"]


def test_reopening_a_trial_saved_over_carries_on_from_the_original(root: Path) -> None:
    first = connect(root)
    meta = open_trial(first)
    expected = label_star0(first, meta)["tracklets"]
    first.post(f"/api/trials/{meta['id']}/save", json={"overwrite": True})

    second = connect(root)
    meta2 = open_trial(second)
    state = second.get(f"/api/trials/{meta2['id']}/state").json()
    assert state["project"] == {
        "log": "trial.oml.jsonl",
        "base": "trial.c3d.orig",
        "pending": 0,
        "autosave_error": None,
    }
    assert state["tracklets"] == expected  # the saved labels, with their history
    assert state["history"]["undo"] == "Label LHEE" and not state["history"]["dirty"]
    undone = second.post(f"/api/trials/{meta2['id']}/undo").json()
    assert "LHEE" not in [undone["labels"][i] for i in undone["tracklets"]["label"] if i >= 0]
    assert undone["history"]["dirty"]


def test_edits_after_a_save_over_the_trial_can_be_restored(root: Path) -> None:
    first = connect(root)
    meta = open_trial(first)
    label_star0(first, meta)
    first.post(f"/api/trials/{meta['id']}/save", json={"overwrite": True})
    star1 = channel_of(meta, "*1")
    expected = command(first, meta["id"], Delete(Target(channel=star1, frame=0))).json()

    second = connect(root)  # the server stopped before that edit was saved
    meta2 = open_trial(second)
    assert meta2["project"]["pending"] == 1  # the label was saved, the deletion was not
    assert "LHEE" in [c["label"] for c in meta2["channels"]]  # the file as it is on disk...
    restored = second.post(f"/api/trials/{meta2['id']}/project/restore").json()
    # ...until the edits are restored on the original they started from.
    assert restored["project"]["base"] == "trial.c3d.orig"
    assert restored["tracklets"] == expected["tracklets"] and restored["history"]["dirty"]
    reopened = open_trial(second)
    assert [c["label"] for c in reopened["channels"]] == [c["label"] for c in meta["channels"]]

    result = second.post(f"/api/trials/{meta2['id']}/save", json={"overwrite": True})
    assert result.status_code == 200, result.text
    saved = read_c3d(root / "trial.c3d")
    assert "LHEE" in saved.labels and "*1" not in saved.labels
    log = ProjectLog.read(root / "trial.oml.jsonl")
    assert sha(root / "trial.c3d.orig") == log.sha256 and log.saved and log.saved_edits == 2


def test_discarding_edits_after_a_save_over_the_trial_keeps_that_save(root: Path) -> None:
    first = connect(root)
    meta = open_trial(first)
    saved_state = label_star0(first, meta)["tracklets"]
    first.post(f"/api/trials/{meta['id']}/save", json={"overwrite": True})
    command(first, meta["id"], Delete(Target(channel=channel_of(meta, "*1"), frame=0)))

    second = connect(root)
    meta2 = open_trial(second)
    discarded = second.post(f"/api/trials/{meta2['id']}/project/discard").json()
    assert discarded["project"]["base"] == "trial.c3d.orig" and discarded["project"]["pending"] == 0
    assert discarded["tracklets"] == saved_state and not discarded["history"]["dirty"]
    assert discarded["history"]["undo"] == "Label LHEE"
    log = ProjectLog.read(root / "trial.oml.jsonl")
    assert log.saved and len(log.commands) == 1


def test_a_log_for_another_version_of_the_trial_is_set_aside(
    root: Path, make_c3d: Callable[..., Path]
) -> None:
    first = connect(root)
    label_star0(first, open_trial(first))
    make_c3d("root/trial.c3d", seed=7)  # another program rewrote the trial

    meta = open_trial(connect(root))
    assert meta["project"]["pending"] == 0
    assert (root / "trial.oml.jsonl.stale").is_file() and not (root / "trial.oml.jsonl").exists()


def test_saving_over_a_file_another_program_changed_is_refused(
    client: TestClient, root: Path, make_c3d: Callable[..., Path]
) -> None:
    meta = open_trial(client)
    label_star0(client, meta)
    make_c3d("root/trial.c3d", seed=7)
    refused = client.post(f"/api/trials/{meta['id']}/save", json={"overwrite": True})
    assert refused.status_code == 409 and "another program" in refused.json()["detail"]
    assert client.post(f"/api/trials/{meta['id']}/save", json={"path": "copy.c3d"}).is_success


def test_saved_sessions_are_not_offered_again(root: Path) -> None:
    first = connect(root)
    meta = open_trial(first)
    label_star0(first, meta)
    first.post(f"/api/trials/{meta['id']}/save", json={"path": "copy.c3d"})
    assert open_trial(connect(root))["project"]["pending"] == 0


# ---------------------------------------------------------------- replay


def test_oml_apply_reproduces_the_saved_file(
    client: TestClient, root: Path, tmp_path: Path
) -> None:
    meta = open_trial(client)
    label_star0(client, meta)
    command(client, meta["id"], SwapLabels("LASI", "RASI", f0=60))
    # After an overwrite save the log's source lives on as trial.c3d.orig.
    client.post(f"/api/trials/{meta['id']}/save", json={"overwrite": True})

    out = tmp_path / "replayed.c3d"
    result = CliRunner().invoke(cli, ["apply", str(root / "trial.oml.jsonl"), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "replayed 2 edits" in result.output and "trial.c3d.orig" in result.output
    replayed, saved = read_c3d(out), read_c3d(root / "trial.c3d")
    assert replayed.labels == saved.labels
    np.testing.assert_allclose(replayed.points, saved.points, atol=1e-4)


def test_apply_refuses_a_different_source(
    client: TestClient, root: Path, make_c3d: Callable[..., Path], tmp_path: Path
) -> None:
    label_star0(client, open_trial(client))
    other = make_c3d("other.c3d", seed=99)
    result = CliRunner().invoke(
        cli,
        [
            "apply",
            str(root / "trial.oml.jsonl"),
            "--source",
            str(other),
            "--out",
            str(tmp_path / "x.c3d"),
        ],
    )
    assert result.exit_code == 1 and "SHA-256" in result.output


def test_project_log_round_trip_and_format_checks(tmp_path: Path) -> None:
    log = ProjectLog(
        "a.c3d", "abc", "pig_full", commands=[Assign("LASI", Target(channel=0, frame=3))]
    )
    path = tmp_path / "a.oml.jsonl"
    log.write(path)
    assert ProjectLog.read(path) == log
    bad = tmp_path / "bad.oml.jsonl"
    bad.write_text(json.dumps({"format": "something-else"}) + "\n")
    with pytest.raises(ValueError, match="not an OpenMotionLabel log"):
        ProjectLog.read(bad)
    newer = tmp_path / "newer.oml.jsonl"
    newer.write_text(json.dumps({**log.header(), "version": 99}) + "\n")
    with pytest.raises(ValueError, match="newer"):
        ProjectLog.read(newer)


# ---------------------------------------------------------------- auto-labeling


def test_autolabel_a_static_trial(static_c3d: Path) -> None:
    client = connect(static_c3d.parent)
    meta = client.post("/api/trials", json={"path": static_c3d.name}).json()
    result = client.post(f"/api/trials/{meta['id']}/autolabel", json={})
    assert result.status_code == 200, result.text
    payload = result.json()
    report = payload["report"]
    assert report["markers"] == report["expected"] == 35 and not report["missing"]
    assert report["template"] == "default" and report["mode"] == "keep"
    labeled = {payload["labels"][lab] for lab in payload["tracklets"]["label"] if lab >= 0}
    assert {"LASI", "RFIN", "C7"} <= labeled
    assert any(c is not None for c in payload["tracklets"]["conf"])
    assert payload["history"]["undo"] == "Auto-label static (35 markers)"
    undone = client.post(f"/api/trials/{meta['id']}/undo").json()
    assert all(lab < 0 for lab in undone["tracklets"]["label"])


def test_autolabel_a_walking_trial_with_the_subjects_static(tmp_path: Path) -> None:
    static_path, _ = write_session(tmp_path)
    client = connect(tmp_path)
    meta = client.post("/api/trials", json={"path": "S01/gait/walk01.c3d"}).json()
    result = client.post(f"/api/trials/{meta['id']}/autolabel", json={"mode": "relabel"})
    assert result.status_code == 200, result.text
    payload = result.json()
    report = payload["report"]
    assert report["kind"] == "dynamic" and report["static"] == static_path.name
    assert report["static_rel"] == "S01/Calibration/S01 Cal 01.c3d" and "static_path" not in report
    labeled = {payload["labels"][lab] for lab in payload["tracklets"]["label"] if lab >= 0}
    assert len(labeled) >= 30
    assert payload["history"]["undo"].startswith("Auto-label")
    # The subject's static can be named; it must be inside the data folder and be a static.
    named = client.post(
        f"/api/trials/{meta['id']}/autolabel",
        json={"mode": "relabel", "static": "S01/Calibration/S01 Cal 01.c3d"},
    )
    assert named.status_code == 200 and named.json()["report"]["static"] == static_path.name
    outside = client.post(f"/api/trials/{meta['id']}/autolabel", json={"static": "../x.c3d"})
    assert outside.status_code == 403
    walking = client.post(
        f"/api/trials/{meta['id']}/autolabel", json={"static": "S01/gait/walk01.c3d"}
    )
    assert walking.status_code == 409 and "not a labeled static" in walking.json()["detail"]


def test_autolabel_a_trial_without_body_markers_is_refused(client: TestClient) -> None:
    meta = open_trial(client)  # a few markers walking along +x: no body to recognize
    refused = client.post(f"/api/trials/{meta['id']}/autolabel", json={"mode": "relabel"})
    assert refused.status_code == 409 and "no marker" in refused.json()["detail"]
