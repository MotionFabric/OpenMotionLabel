"""Gait events: from force plates and from markers, the SetEvents edit, the server and the CLI."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from openmotionlabel.cli import app as cli
from openmotionlabel.core import CommandRejected, History, LabelingState, SetEvents
from openmotionlabel.core.project import ProjectLog, replay
from openmotionlabel.eval.bodies import synthetic_walk
from openmotionlabel.events import (
    FOOT_OFF,
    FOOT_STRIKE,
    EventOptions,
    detect_events,
    make_event,
    marker_events,
    plate_contacts,
)
from openmotionlabel.forceplates import ForcePlate, ForcePlates
from openmotionlabel.io import Event, read_c3d, write_c3d
from openmotionlabel.labeling import default_template
from openmotionlabel.markerset import load_markerset
from openmotionlabel.server import Session, create_app

RATE = 100.0
SPEED = 1200.0  # mm/s
CYCLE = 1.0  # s
STANCE = 0.6  # share of the cycle


def walk(frames: int = 600) -> tuple[dict[str, np.ndarray], dict[str, list[tuple[int, int]]]]:
    """Pelvis and feet of a made-up walk along +x: each foot stands still from its strike to
    its foot off, then swings forward. Returns the markers and each side's (strike, off)."""
    t = np.arange(frames) / RATE
    pelvis = np.column_stack([SPEED * t, np.zeros(frames), np.full(frames, 900.0)])
    markers = {"SACR": pelvis - [100.0, 0, 0]}
    steps: dict[str, list[tuple[int, int]]] = {}
    for side, y, first in (("L", 100.0, 0.05), ("R", -100.0, 0.55)):
        heel = np.full((frames, 3), np.nan)
        strikes = np.arange(first, t[-1], CYCLE)
        steps[side] = []
        for k, strike_time in enumerate(strikes):
            strike = round(strike_time * RATE)
            off = round((strike_time + STANCE * CYCLE) * RATE)
            nxt = round((strike_time + CYCLE) * RATE)
            x = SPEED * strike_time + 150.0  # the heel lands a little ahead of the pelvis
            heel[strike : min(off, frames)] = [x, y, 40.0]
            swing = np.arange(off, min(nxt, frames))
            u = (swing - off) / max(1, nxt - off)
            heel[swing, 0] = x + SPEED * CYCLE * (1 - np.cos(np.pi * u)) / 2
            heel[swing, 1] = y
            heel[swing, 2] = 40.0 + 120.0 * np.sin(np.pi * u)
            if k == 0:  # before the first strike: swinging in
                before = np.arange(0, strike)
                v = 1 - (strike - before) / (nxt - off)
                heel[before, 0] = x - SPEED * CYCLE * (1 - (1 - np.cos(np.pi * v)) / 2)
                heel[before, 1] = y
                heel[before, 2] = 40.0 + 120.0 * np.sin(np.pi * np.clip(v, 0, 1))
            steps[side].append((strike, off))
        markers[f"{side}HEE"] = heel
        markers[f"{side}TOE"] = heel + np.array([180.0, 0.0, -10.0])
        markers[f"{side}ANK"] = heel + np.array([40.0, 10.0, 40.0])
    return markers, steps


def plate_under(
    markers: dict[str, np.ndarray],
    side: str,
    step: tuple[int, int],
    *,
    load: float = 700.0,
    shift: float = 0.0,
    size: tuple[float, float] = (500.0, 300.0),
) -> ForcePlates:
    """A force plate under one stance of one foot (10 analog samples per frame)."""
    strike, off = step
    centre = markers[f"{side}HEE"][strike] + [90.0 + shift, 0.0, -40.0]
    hx, hy = size[0] / 2, size[1] / 2
    corners = centre + np.array([[hx, hy, 0], [-hx, hy, 0], [-hx, -hy, 0], [hx, -hy, 0]])
    n = len(markers["SACR"]) * 10
    force = np.zeros((n, 3))
    force[strike * 10 : off * 10, 2] = -load
    plate = ForcePlate(0, 2, corners, centre, np.eye(3), force=force)
    return ForcePlates([plate], 1000.0, RATE)


def by(events: list, label: str, context: str) -> list[int]:
    return [e.frame for e in events if e.label == label and e.context == context]


# ---------------------------------------------------------------- detection


def test_marker_events_follow_the_steps() -> None:
    markers, steps = walk()
    events, warnings = marker_events(markers, RATE)
    assert warnings == []
    for side, context in (("L", "Left"), ("R", "Right")):
        strikes = by(events, FOOT_STRIKE, context)
        offs = by(events, FOOT_OFF, context)
        truth = [s for s, _ in steps[side] if 20 < s < 580]
        assert len(strikes) >= len(truth) - 1
        for s in strikes:  # the heel lands where it stops coming down
            assert min(abs(s - t) for t in truth) <= 1
        # the foot off before each foot's first strike counts too (the walk starts mid-swing)
        swing = round((1 - STANCE) * CYCLE * RATE)
        truth_offs = [off for _, off in steps[side]] + [steps[side][0][0] - swing]
        assert len(offs) >= 4 and all(min(abs(o - t) for t in truth_offs) <= 5 for o in offs)


def test_marker_events_need_a_pelvis_and_feet() -> None:
    markers, _ = walk()
    del markers["SACR"]
    events, warnings = marker_events(markers, RATE)
    assert events == [] and "pelvis" in warnings[0]
    markers, _ = walk()
    del markers["RTOE"]
    events, warnings = marker_events(markers, RATE)
    assert not by(events, FOOT_OFF, "Right") and by(events, FOOT_STRIKE, "Right")
    assert any("RTOE" in w for w in warnings)


def test_a_clean_plate_contact_gives_exact_events() -> None:
    markers, steps = walk()
    step = steps["L"][2]
    plates = plate_under(markers, "L", step)
    (contact,) = plate_contacts(plates, markers, 600)
    assert contact.clean and contact.side == "Left"
    assert contact.start == step[0] and contact.stop == step[1]
    found = detect_events(markers, RATE, 600, plates=plates)
    plate_events = [e for e in found.events if e.source == "plate"]
    assert [(e.label, e.frame) for e in plate_events] == [
        (FOOT_STRIKE, step[0]),
        (FOOT_OFF, step[1]),
    ]
    # the marker events next to them were replaced, not doubled
    assert by(found.events, FOOT_STRIKE, "Left").count(step[0]) == 1
    assert sum(abs(f - step[1]) <= 15 for f in by(found.events, FOOT_OFF, "Left")) == 1
    report = found.report()
    assert report["plate"] == 2 and report["contacts"][0]["clean"]


def test_contacts_that_give_no_events() -> None:
    markers, steps = walk()
    step = steps["L"][2]
    # the heel lands outside the plate
    plates = plate_under(markers, "L", step, shift=330.0)
    (contact,) = plate_contacts(plates, markers, 600)
    assert not contact.clean and "heel" in contact.reason
    # the other foot stands on the plate too: a wide plate under both feet, the right foot
    # planted there while the left one lands
    right = next(s for s in steps["R"] if s[0] < step[0] < s[1])
    wide = plate_under(markers, "L", step, size=(1200.0, 600.0))
    wide.plates[0].force[right[0] * 10 : right[1] * 10, 2] = -700.0
    contacts = plate_contacts(wide, markers, 600)
    assert any(not c.clean and "both feet" in c.reason for c in contacts)
    # a brush shorter than the shortest contact is no contact
    brush = plate_under(markers, "L", (step[0], step[0] + 5))
    assert plate_contacts(brush, markers, 600) == []
    # below the threshold is no contact either
    light = plate_under(markers, "L", step, load=15.0)
    assert plate_contacts(light, markers, 600, EventOptions(threshold=20.0)) == []


def test_make_event_writes_nexus_conventions() -> None:
    trial = synthetic_trial()
    event = make_event(trial, FOOT_STRIKE, "Left", 9)
    assert event.icon_id == 1 and event.description.startswith("The instant the heel")
    assert event.time == pytest.approx((9 + trial.first_frame - 1) / trial.point_rate)
    assert trial.event_index(event) == 9


# ---------------------------------------------------------------- editing


def synthetic_trial():
    markerset = load_markerset("pig_full")
    template = default_template(markerset, "pig_full")
    segments = {m.name: m.segment or m.name for m in markerset.markers}
    return synthetic_walk(template, segments=segments, subject_spread=0.007, seed=1, frames=500)


def test_set_events_undo_redo_replay_and_export(tmp_path: Path) -> None:
    trial = synthetic_trial()
    state = LabelingState.from_trial(trial, load_markerset("pig_full").marker_names)
    history = History(state)
    events = [make_event(trial, FOOT_OFF, "Right", 40), make_event(trial, FOOT_STRIKE, "Left", 10)]
    history.execute(SetEvents.of(events, "Add two"))
    assert [e.label for e in state.events] == [FOOT_STRIKE, FOOT_OFF]  # by time
    with pytest.raises(CommandRejected, match="already"):
        history.execute(SetEvents.of(events))
    log = ProjectLog("walk.c3d", "0" * 64, "pig_full", commands=history.applied_commands())
    log.write(tmp_path / "walk.oml.jsonl")
    again = LabelingState.from_trial(trial, load_markerset("pig_full").marker_names)
    replay(ProjectLog.read(tmp_path / "walk.oml.jsonl"), again)
    assert again.events == state.events
    write_c3d(state.to_trial(), tmp_path / "out.c3d")
    written = read_c3d(tmp_path / "out.c3d").events
    assert [(e.label, e.context, e.icon_id) for e in written] == [
        (FOOT_STRIKE, "Left", 1),
        (FOOT_OFF, "Right", 2),
    ]
    history.undo()
    assert state.events == list(trial.events)
    with pytest.raises(ValueError, match="time"):
        SetEvents(({"label": "Foot Strike", "context": "Left"},))
    with pytest.raises(ValueError, match="unknown event field"):
        SetEvents(({"label": "x", "time": 0.1, "colour": "red"},))


# ---------------------------------------------------------------- server and CLI


def test_detect_and_edit_events_through_the_server(tmp_path: Path) -> None:
    root = tmp_path / "root"
    trial = synthetic_trial()
    trial.events = [Event("General", "General", 0.5)]
    write_c3d(trial, root / "walk.c3d")
    client = TestClient(create_app(Session(root), "t", web_dir=None), base_url="http://127.0.0.1:1")
    assert client.post("/api/auth", json={"token": "t"}).status_code == 204
    meta = client.post("/api/trials", json={"path": "walk.c3d", "markerset": "pig_full"}).json()
    assert [e["label"] for e in meta["events"]] == ["General"]
    base = f"/api/trials/{meta['id']}"
    detected = client.post(f"{base}/events/detect", json={})
    assert detected.status_code == 200, detected.text
    body = detected.json()
    labels = [e["label"] for e in body["events"]]
    assert "General" in labels and FOOT_STRIKE in labels and FOOT_OFF in labels
    assert body["event_report"]["kept"] == 1 and body["event_report"]["markers"] > 4
    assert body["history"]["undo"] == "Detect events"
    first = body["events"][0]
    assert {"frame", "index", "subject", "icon_id"} <= set(first)
    # move one event through the generic command endpoint
    moved = [dict(e) for e in body["events"]]
    for e in moved:
        for key in ("frame", "index"):
            e.pop(key)
    moved[0]["time"] += 0.03
    edit = client.post(
        f"{base}/commands",
        json={"command": {"type": "SetEvents", "events": moved, "description": "Move"}},
    )
    assert edit.status_code == 200, edit.text
    assert edit.json()["events"][0]["index"] == first["index"] + 3
    saved = client.post(f"{base}/save", json={"path": "walk_events.c3d"})
    assert saved.status_code == 200, saved.text
    written = read_c3d(root / "walk_events.c3d").events
    assert len(written) == len(moved)
    assert client.post(f"{base}/undo").json()["events"][0]["index"] == first["index"]
    # a trial without a walking body: nothing to detect
    empty = trial.replace_points(trial.points[:, :0], [])
    write_c3d(empty, root / "empty.c3d")
    other = client.post("/api/trials", json={"path": "empty.c3d", "markerset": "pig_full"}).json()
    refused = client.post(f"/api/trials/{other['id']}/events/detect", json={})
    assert refused.status_code == 409 and "no foot strike" in refused.json()["detail"]


def test_oml_events_and_eval_events(tmp_path: Path) -> None:
    trial = synthetic_trial()
    source = tmp_path / "S01" / "gait" / "walk01.c3d"
    write_c3d(trial, source)
    out = tmp_path / "S01" / "gait" / "walk01_events.c3d"
    runner = CliRunner()
    result = runner.invoke(cli, ["events", str(source), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "from the markers" in result.output
    written = read_c3d(out).events
    assert {e.label for e in written} == {FOOT_STRIKE, FOOT_OFF}
    assert all(not math.isnan(e.time) and e.subject == "" for e in written)
    as_json = runner.invoke(cli, ["events", str(source), "--out", str(out), "--json"])
    assert as_json.exit_code == 0 and '"markers"' in as_json.output
    source.unlink()  # keep only the trial with events for the benchmark
    bench = runner.invoke(cli, ["eval-events", str(tmp_path), "--csv", str(tmp_path / "e.csv")])
    assert bench.exit_code == 0, bench.output
    assert "1 trials" in bench.output and "against the files' events" in bench.output
    assert "markers Foot Strike" in bench.output
    assert (tmp_path / "e.csv").read_text().count("\n") == 2


def test_marker_events_on_a_treadmill() -> None:
    markers, steps = walk()
    t = np.arange(600) / RATE
    belt = np.column_stack([SPEED * t, np.zeros(600), np.zeros(600)])
    still = {
        name: values - belt for name, values in markers.items()
    }  # the belt carries the feet back
    events, _ = marker_events(still, RATE)
    strikes = by(events, FOOT_STRIKE, "Left")
    truth = [s for s, _ in steps["L"] if 20 < s < 580]
    assert len(strikes) >= len(truth) - 1
    assert all(min(abs(s - x) for x in truth) <= 1 for s in strikes)
