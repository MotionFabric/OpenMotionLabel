"""Gap filling: the methods, choosing between them, the fill commands and the export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.spatial.transform import Rotation
from typer.testing import CliRunner

from openmotionlabel.cli import app as cli
from openmotionlabel.core import (
    Assign,
    ClearLabel,
    CommandRejected,
    Delete,
    FillGaps,
    History,
    LabelingState,
    RemoveFills,
    SetFilter,
    SwapLabels,
    Target,
    command_from_dict,
)
from openmotionlabel.core.project import ProjectLog, replay
from openmotionlabel.core.state import FILL_CODES
from openmotionlabel.eval.bodies import synthetic_walk
from openmotionlabel.filters import butterworth
from openmotionlabel.gapfill import (
    METHODS,
    Gap,
    fill_pattern,
    fill_regression,
    fill_rigid,
    fill_spline,
    fill_woltring,
    find_gaps,
    kabsch,
    plan_fill,
)
from openmotionlabel.gapfill.fill import fill_all, fill_one, open_gaps
from openmotionlabel.io import Trial, read_c3d, write_c3d
from openmotionlabel.labeling import default_template
from openmotionlabel.markerset import load_markerset
from openmotionlabel.server import Session, create_app

MARKERSET = load_markerset("pig_full")


def walk(seed: int = 0, frames: int = 500) -> Trial:
    template = default_template(MARKERSET, "pig_full")
    segments = {m.name: m.segment or m.name for m in MARKERSET.markers}
    return synthetic_walk(
        template, segments=segments, subject_spread=0.007, seed=seed, frames=frames
    )


def walk_state(seed: int = 0, frames: int = 500) -> LabelingState:
    return LabelingState.from_trial(walk(seed, frames), MARKERSET.marker_names)


def channel_of(state: LabelingState, name: str, frame: int) -> int:
    present = np.flatnonzero(state.label_matrix()[frame] == state.labels.id(name))
    return int(present[0])


def hide(history: History, name: str, f0: int, f1: int) -> np.ndarray:
    """Delete a label's samples in ``[f0, f1)``; returns what they were."""
    state = history.state
    channel = channel_of(state, name, f0)
    truth = state.points[f0:f1, channel].astype(np.float64).copy()
    history.execute(Delete(Target(channel=channel, f0=f0, f1=f1, extent="range")))
    return truth


def rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(((np.asarray(a) - np.asarray(b)) ** 2).sum(axis=1).mean()))


# ---------------------------------------------------------------- gaps


def test_find_gaps_kinds() -> None:
    present = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0], dtype=bool)
    assert find_gaps(present, 4) == [
        Gap(4, 0, 2, "start"),
        Gap(4, 4, 7, "inside"),
        Gap(4, 8, 9, "end"),
    ]
    assert find_gaps(np.zeros(5, dtype=bool)) == []
    assert find_gaps(np.ones(5, dtype=bool)) == []


def test_fill_codes_follow_the_methods() -> None:
    assert FILL_CODES[1 : 1 + len(METHODS)] == METHODS and FILL_CODES[0] == ""
    assert FILL_CODES[-3:] == ("kalman", "pca", "other")


# ---------------------------------------------------------------- methods


def gapped(x: np.ndarray, f0: int, f1: int) -> np.ndarray:
    out = np.array(x, dtype=float)
    out[f0:f1] = np.nan
    return out


def test_spline_reproduces_a_cubic() -> None:
    t = np.arange(100, dtype=float)
    x = np.column_stack([0.01 * t**3, -2 * t**2 + 5, 3 * t])
    assert np.allclose(fill_spline(gapped(x, 40, 52), 40, 52), x[40:52], atol=1e-6)
    assert fill_spline(gapped(x, 0, 10), 0, 10) is None  # nothing before the gap


def test_woltring_reproduces_a_parabola_and_fills_a_sine_closely() -> None:
    t = np.arange(120, dtype=float)
    parabola = np.column_stack([0.5 * t**2, 2 - t, 0.1 * t**2 + t])
    assert np.allclose(fill_woltring(gapped(parabola, 50, 70), 50, 70), parabola[50:70], atol=1e-4)
    sine = np.column_stack([100 * np.sin(t / 15), 50 * np.cos(t / 20), t])
    assert rms(fill_woltring(gapped(sine, 50, 65), 50, 65), sine[50:65]) < 0.5


def test_pattern_follows_the_donor_and_blends_the_offset() -> None:
    t = np.arange(80, dtype=float)
    donor = np.column_stack([np.sin(t / 7) * 80, np.cos(t / 9) * 60, t])
    offset = np.column_stack([10 + 0.2 * t, -5 + 0.1 * t, np.full_like(t, 30)])
    x = donor + offset
    assert np.allclose(fill_pattern(gapped(x, 30, 45), donor, 30, 45), x[30:45])
    donor_gap = gapped(donor, 35, 36)
    assert fill_pattern(gapped(x, 30, 45), donor_gap, 30, 45) is None


def rigid_body(frames: int, local: np.ndarray, seed: int = 0) -> np.ndarray:
    """Points ``local`` (k × 3) carried by a body that turns and moves (frames × k × 3)."""
    t = np.arange(frames) / 100
    angles = np.column_stack([0.8 * np.sin(2 * t), 0.5 * t, 0.3 * np.cos(3 * t)])
    rotations = Rotation.from_rotvec(angles).as_matrix()
    moves = np.column_stack([1200 * t, 30 * np.sin(5 * t), 900 + 20 * np.cos(4 * t)])
    return np.einsum("nij,kj->nki", rotations, local) + moves[:, None, :]


def test_rigid_fill_is_exact_for_a_rigid_body() -> None:
    local = np.array([[0, 0, 0], [120, 0, 0], [0, 90, 0], [30, 40, 70], [60, -20, 35.0]])
    points = rigid_body(200, local)
    x, donors = points[:, 4], points[:, :4]
    for f0, f1 in ((80, 130), (0, 30), (170, 200)):  # inside, at the start, at the end
        assert np.allclose(fill_rigid(gapped(x, f0, f1), donors, f0, f1), x[f0:f1], atol=1e-6)
    collinear = np.repeat(points[:, :1], 3, axis=1) + np.array([0.0, 50.0, 100.0])[:, None]
    assert fill_rigid(gapped(x, 80, 130), collinear, 80, 130) is None


def test_two_donors_follow_their_line_and_blend_the_turn_about_it() -> None:
    frames = 150
    t = np.arange(frames, dtype=float)
    swing = Rotation.from_rotvec(np.column_stack([0.6 * np.sin(t / 25), 0 * t, 0 * t]))
    local = np.array([[0, 0, 0], [0, 0, -400.0], [60, 20, -150.0]])  # line along z
    points = np.einsum("nij,kj->nki", swing.as_matrix(), local) + np.array([500.0, 0, 900])
    x = points[:, 2]
    assert np.allclose(fill_rigid(gapped(x, 50, 90), points[:, :2], 50, 90), x[50:90], atol=1e-6)
    # a turn about the line itself, growing steadily, is blended exactly
    twist = Rotation.from_rotvec(np.column_stack([0 * t, 0 * t, 0.01 * t])).as_matrix()
    turning = np.einsum("nij,kj->nki", twist, local)
    x = turning[:, 2]
    assert np.allclose(fill_rigid(gapped(x, 50, 90), turning[:, :2], 50, 90), x[50:90], atol=1e-6)


def test_regression_learns_how_the_marker_sits_among_its_neighbours() -> None:
    frames = 600
    t = np.arange(frames, dtype=float)
    # two pairs of markers moving against each other, the marker halfway between two of them
    a = np.column_stack([1000 * t / 100, 0 * t, 900 + 0 * t])
    b = a + np.column_stack([200 * np.cos(t / 15), 200 * np.sin(t / 15), 0 * t])
    c = a + np.column_stack([0 * t, 150 + 0 * t, -300 + 40 * np.sin(t / 11)])
    d = c + np.column_stack([80 + 0 * t, 0 * t, 0 * t])
    predictors = np.stack([a, b, c, d], axis=1)
    x = 0.5 * (b + d)
    filled = fill_regression(gapped(x, 300, 350), predictors, 300, 350)
    assert filled is not None and rms(filled, x[300:350]) < 0.05


def test_kabsch_recovers_a_rotation() -> None:
    shape = np.array([[0, 0, 0], [100, 0, 0], [0, 50, 0], [0, 0, 30.0]])
    rotation = Rotation.from_rotvec([0.3, -0.2, 1.1]).as_matrix()
    moved = (shape - shape.mean(axis=0)) @ rotation.T + [10, 20, 30]
    found, centroid = kabsch(shape, moved[None])
    assert np.allclose(found[0], rotation) and np.allclose(centroid[0], [10, 20, 30])


# ---------------------------------------------------------------- choosing a method


def test_auto_fills_a_walk_accurately_and_estimates_the_error() -> None:
    state = walk_state()
    history = History(state)
    truth = hide(history, "LKNE", 200, 230)
    traj = state.positions().astype(np.float64)
    label = state.labels.id("LKNE")
    plan = plan_fill(traj, Gap(label, 200, 230, "inside"))
    assert plan.choice is not None and plan.choice.error is not None
    assert {o.method for o in plan.options} == set(METHODS)
    assert rms(plan.choice.xyz, truth) < 2.0 and plan.choice.error < 4.0
    assert all(o.error is not None for o in plan.options if o.xyz is not None)


def test_gaps_at_the_ends_are_extrapolated_from_one_side() -> None:
    state = walk_state()
    history = History(state)
    truth = hide(history, "RASI", 0, 25)
    traj = state.positions().astype(np.float64)
    plan = plan_fill(traj, Gap(state.labels.id("RASI"), 0, 25, "start"))
    reasons = {o.method: o.reason for o in plan.options}
    assert "both sides" in reasons["spline"] and "both sides" in reasons["woltring"]
    assert plan.choice is not None and plan.choice.method in ("pattern", "rigid", "regression")
    assert rms(plan.choice.xyz, truth) < 3.0


def test_a_chosen_method_and_donors_are_used() -> None:
    state = walk_state()
    history = History(state)
    truth = hide(history, "LASI", 100, 120)
    traj = state.positions().astype(np.float64)
    ids = [state.labels.id(n) for n in ("RASI", "LPSI", "RPSI")]
    plan = plan_fill(
        traj, Gap(state.labels.id("LASI"), 100, 120, "inside"), method="rigid", donors=ids
    )
    assert plan.choice is not None and plan.choice.method == "rigid"
    assert plan.choice.donors == tuple(ids) and rms(plan.choice.xyz, truth) < 2.0
    with pytest.raises(ValueError, match="unknown fill method"):
        plan_fill(traj, Gap(0, 100, 120, "inside"), method="magic")


# ---------------------------------------------------------------- commands


def test_fill_all_undo_redo_and_export() -> None:
    state = walk_state()
    history = History(state)
    truths = {name: hide(history, name, 150, 175) for name in ("LKNE", "RTOE", "C7")}
    result = fill_all(state)
    assert result.command is not None and result.report["filled"] == 3
    assert result.report["frames"] == 75 and not result.report["skipped"]
    history.execute(result.command)
    assert state.check_invariants() == [] and state.filled_samples() == 75
    positions = state.positions()
    for name, truth in truths.items():
        assert rms(positions[150:175, state.labels.id(name)], truth) < 3.0
    exported = state.to_trial()
    for name in truths:
        c = exported.labels.index(name)
        assert not np.isnan(exported.points[:, c]).any()
        assert (exported.residuals[150:175, c] == 0).all()
        assert (exported.camera_masks[150:175, c] == 0).all()
    unfilled = state.to_trial(fills=False)
    assert np.isnan(unfilled.points[150:175, unfilled.labels.index("LKNE")]).all()
    history.undo()
    assert state.filled_samples() == 0 and not state.fills
    history.redo()
    assert state.filled_samples() == 75
    assert open_gaps(state) == []


def test_fills_replay_from_the_log_exactly(tmp_path: Path) -> None:
    state = walk_state()
    history = History(state)
    hide(history, "LANK", 300, 320)
    history.execute(fill_all(state).command)
    history.execute(SetFilter("butterworth", 8.0, 2))
    log = ProjectLog("walk.c3d", "0" * 64, "pig_full", commands=history.applied_commands())
    log.write(tmp_path / "walk.oml.jsonl")
    again = LabelingState.from_trial(state.trial, MARKERSET.marker_names)
    replay(ProjectLog.read(tmp_path / "walk.oml.jsonl"), again)
    assert np.allclose(again.positions(), state.positions(), equal_nan=True)
    assert again.recipe == state.recipe and again.recipe.method == "butterworth"


def test_a_sample_wins_over_a_fill() -> None:
    state = walk_state()
    history = History(state)
    hide(history, "LTOE", 100, 110)
    label = state.labels.id("LTOE")
    history.execute(
        FillGaps(("LTOE",), (100,), (110,), tuple(np.zeros(30).tolist()), ("spline",), (1.0,))
    )
    assert np.allclose(state.positions()[100:110, label], 0)
    # an unlabeled point labeled into the filled gap takes over
    k = state.tracklet_at(channel_of(state, "RTOE", 105), 105)
    history.execute(Assign("LTOE", Target(tracklet=k), on_conflict="steal"))
    real = state.label_present()[:, label]
    assert real[100:110].any() and not np.allclose(state.positions()[105, label], 0)
    with pytest.raises(CommandRejected, match="nothing to fill"):
        history.execute(FillGaps(("LTOE",), (0,), (2,), (1.0,) * 6, ("spline",)))


def test_swap_takes_the_fills_along_and_clear_label_removes_them() -> None:
    state = walk_state()
    history = History(state)
    hide(history, "LKNE", 200, 210)
    history.execute(fill_all(state).command)
    left, right = state.labels.id("LKNE"), state.labels.id("RKNE")
    filled = state.positions()[200:210, left].copy()
    history.execute(SwapLabels("LKNE", "RKNE", 150))
    assert np.allclose(state.positions()[200:210, right], filled)
    assert left not in state.fills and right in state.fills
    history.execute(ClearLabel("RKNE"))
    assert right not in state.fills and np.isnan(state.positions()[:, right]).all()
    history.undo()
    history.undo()
    assert np.allclose(state.positions()[200:210, left], filled)


def test_remove_fills() -> None:
    state = walk_state()
    history = History(state)
    hide(history, "LKNE", 200, 220)
    history.execute(fill_all(state).command)
    history.execute(RemoveFills("LKNE", 210, 220))
    assert state.filled_samples() == 10
    history.execute(RemoveFills())
    assert state.filled_samples() == 0
    with pytest.raises(CommandRejected):
        history.execute(RemoveFills())


def test_fill_gaps_checks_its_runs() -> None:
    with pytest.raises(ValueError, match="three values"):
        FillGaps(("LASI",), (0,), (2,), (1.0, 2.0))
    with pytest.raises(ValueError, match="unknown fill method"):
        FillGaps(("LASI",), (0,), (1,), (1.0, 2.0, 3.0), ("magic",))
    command = FillGaps(("LASI",), (3,), (4,), (1.0, 2.0, 3.0), ("rigid",), (0.5,))
    assert command_from_dict(command.to_dict()) == command
    state = walk_state()
    with pytest.raises(CommandRejected, match="no label"):
        History(state).execute(FillGaps(("XXXX",), (3,), (4,), (1.0, 2.0, 3.0)))


def test_fill_one_refills_a_filled_gap() -> None:
    state = walk_state()
    history = History(state)
    truth = hide(history, "RHEE", 250, 270)
    label = state.labels.id("RHEE")
    history.execute(FillGaps(("RHEE",), (250,), (270,), tuple(np.zeros(60).tolist()), ("spline",)))
    result, plan = fill_one(state, label, 250, 270, method="auto")
    assert plan.choice is not None and result.command is not None
    history.execute(result.command)
    assert rms(state.positions()[250:270, label], truth) < 3.0
    with pytest.raises(ValueError, match="has samples"):
        fill_one(state, label, 240, 260)


def test_set_filter_and_the_filtered_export() -> None:
    state = walk_state()
    history = History(state)
    with pytest.raises(CommandRejected, match="cutoff"):
        history.execute(SetFilter("butterworth", 80.0, 2))
    history.execute(SetFilter("butterworth", 6.0, 2))
    with pytest.raises(CommandRejected, match="already"):
        history.execute(SetFilter("butterworth", 6.0, 2))
    label = state.labels.id("LHEE")
    raw = state.positions()[:, label]
    exported = state.to_trial()
    expected = butterworth(raw, state.trial.point_rate, 6.0, 2)
    assert np.allclose(exported.points[:, exported.labels.index("LHEE")], expected, atol=1e-3)
    unfiltered = state.to_trial(filtered=False)
    assert np.allclose(unfiltered.points[:, unfiltered.labels.index("LHEE")], raw, equal_nan=True)
    history.undo()
    assert state.recipe.method == "none"


# ---------------------------------------------------------------- server and CLI


def labeled_walk_file(path: Path, *, hidden: dict[str, tuple[int, int]]) -> Path:
    trial = walk()
    for name, (f0, f1) in hidden.items():
        c = trial.labels.index(name)
        trial.points[f0:f1, c] = np.nan
        trial.residuals[f0:f1, c] = -1
        trial.camera_masks[f0:f1, c] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    write_c3d(trial, path)
    return path


def test_fill_and_filter_through_the_server(tmp_path: Path) -> None:
    root = tmp_path / "root"
    labeled_walk_file(root / "walk.c3d", hidden={"LKNE": (100, 130), "RASI": (200, 210)})
    client = TestClient(create_app(Session(root), "t", web_dir=None), base_url="http://127.0.0.1:1")
    assert client.post("/api/auth", json={"token": "t"}).status_code == 204
    trial = client.post("/api/trials", json={"path": "walk.c3d", "markerset": "pig_full"}).json()
    base = f"/api/trials/{trial['id']}"
    state = client.get(f"{base}/state").json()
    assert state["fills"]["samples"] == 0 and state["filter"]["method"] == "none"

    preview = client.post(f"{base}/fill/preview", json={"label": "LKNE", "f0": 100, "f1": 130})
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["kind"] == "inside" and body["choice"] in METHODS
    assert all(len(o["xyz"]) == 90 for o in body["options"] if o["xyz"] is not None)
    assert client.get(f"{base}/state").json()["fills"]["samples"] == 0  # nothing changed
    bad = client.post(f"{base}/fill/preview", json={"label": "LKNE", "f0": 90, "f1": 130})
    assert bad.status_code == 400

    one = client.post(
        f"{base}/fill", json={"label": "LKNE", "f0": 100, "f1": 130, "method": "rigid"}
    )
    assert one.status_code == 200, one.text
    assert one.json()["fills"]["samples"] == 30 and one.json()["fill_report"]["methods"] == {
        "rigid": 1
    }
    runs = client.get(f"{base}/fills").json()["runs"]
    assert [(r["f0"], r["f1"], r["method"]) for r in runs] == [(100, 130, "rigid")]
    assert len(runs[0]["xyz"]) == 90 and runs[0]["error"] is not None

    every = client.post(f"{base}/fill", json={})
    assert every.json()["fill_report"]["filled"] == 1 and every.json()["fills"]["samples"] == 40
    assert client.post(f"{base}/undo").json()["fills"]["samples"] == 30

    command = {"type": "SetFilter", "method": "butterworth", "cutoff": 6, "order": 2}
    assert client.post(f"{base}/commands", json={"command": command}).status_code == 200
    response = client.get(f"{base}/filtered", params={"label": "LKNE"})
    filtered = np.frombuffer(response.content, dtype="<f4").reshape(-1, 3)
    raw = client.get(f"{base}/filtered", params={"label": "LKNE", "method": "none"})
    assert not np.allclose(filtered, np.frombuffer(raw.content, dtype="<f4").reshape(-1, 3))
    assert client.get(f"{base}/filtered", params={"label": "nope"}).status_code == 404
    assert (
        client.get(
            f"{base}/filtered", params={"label": "LKNE", "method": "butterworth", "cutoff": 90}
        ).status_code
        == 400
    )

    saved = client.post(f"{base}/save", json={"path": "walk_filled.c3d"})
    assert saved.status_code == 200, saved.text
    out = read_c3d(root / "walk_filled.c3d")
    c = out.labels.index("LKNE")
    assert not np.isnan(out.points[100:130, c]).any() and (out.residuals[100:130, c] == 0).all()
    assert np.isnan(out.points[200:210, out.labels.index("RASI")]).all()  # that fill was undone
    log = ProjectLog.read(root / "walk.oml.jsonl")
    assert [c.kind for c in log.commands] == ["FillGaps", "SetFilter"]
    runner = CliRunner()
    again = runner.invoke(
        cli, ["apply", str(root / "walk.oml.jsonl"), "--out", str(tmp_path / "again.c3d")]
    )
    assert again.exit_code == 0, again.output
    assert np.allclose(
        read_c3d(tmp_path / "again.c3d").points, out.points, equal_nan=True, atol=1e-3
    )


def test_oml_fill(tmp_path: Path) -> None:
    source = labeled_walk_file(tmp_path / "walk.c3d", hidden={"LKNE": (100, 130), "LHEE": (0, 15)})
    out = tmp_path / "filled.c3d"
    runner = CliRunner()
    result = runner.invoke(cli, ["fill", str(source), "--out", str(out), "--filter", "butterworth"])
    assert result.exit_code == 0, result.output
    assert "filled 1 of 1 gaps" in result.output and "Butterworth 6 Hz" in result.output
    trial = read_c3d(out)
    assert not np.isnan(trial.points[100:130, trial.labels.index("LKNE")]).any()
    assert np.isnan(trial.points[:15, trial.labels.index("LHEE")]).all()  # an end gap
    edges = runner.invoke(cli, ["fill", str(source), "--out", str(out), "--edges", "--json"])
    assert edges.exit_code == 0, edges.output
    assert '"filled": 2' in edges.output
    bad = runner.invoke(cli, ["fill", str(source), "--out", str(out), "--method", "magic"])
    assert bad.exit_code != 0


def test_oml_eval_fill(tmp_path: Path) -> None:
    for seed in (1, 2):
        trial = walk(seed)
        write_c3d(trial, tmp_path / f"S0{seed}" / "gait" / "walk01.c3d")
    csv_path = tmp_path / "cases.csv"
    result = CliRunner().invoke(
        cli, ["eval-fill", str(tmp_path), "--per-trial", "5", "--csv", str(csv_path)]
    )
    assert result.exit_code == 0, result.output
    assert "2 trials, 10 hidden stretches" in result.output and "auto picked" in result.output
    assert csv_path.read_text().count("\n") == 11
