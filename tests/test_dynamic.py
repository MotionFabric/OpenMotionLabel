"""Dynamic auto-labeling: pieces, subject models, the labeler, finding the subject's static.

Everything here runs on made-up subjects (``synthetic_static`` and ``synthetic_walk``); no
recording is involved.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import write_session
from openmotionlabel.core import (
    ApplyLabels,
    Assign,
    History,
    LabelingState,
    Source,
    Target,
    command_from_dict,
)
from openmotionlabel.core.project import ProjectLog, log_path_for, sha256_file
from openmotionlabel.eval.bodies import synthetic_static, synthetic_walk
from openmotionlabel.eval.metrics import evaluate, map_labels, predicted_from_state
from openmotionlabel.eval.synth import SynthConfig, unlabel
from openmotionlabel.io.c3d_io import Trial, write_c3d
from openmotionlabel.labeling import default_template
from openmotionlabel.labeling.autolabel import (
    autolabel,
    find_subject_static,
    load_subject_static,
)
from openmotionlabel.labeling.dynamic_label import autolabel_dynamic
from openmotionlabel.labeling.pieces import build_pieces, jump_splits
from openmotionlabel.labeling.subject import (
    model_from_labels,
    model_from_static,
    to_pelvis_frame,
)
from openmotionlabel.labeling.template import static_sample, subject_template
from openmotionlabel.markerset import load_markerset

KEY = "pig_full"


def subject(seed: int, *, heading: float = 0.0, frames: int = 400) -> tuple[Trial, Trial]:
    """A made-up subject's labeled static and a walking trial of the same subject."""
    markerset = load_markerset(KEY)
    template = default_template(markerset, KEY)
    segments = {m.name: m.segment or m.name for m in markerset.markers}
    static = synthetic_static(
        template, heading=30.0, segments=segments, subject_spread=0.007, seed=seed
    )
    walk = synthetic_walk(
        template, heading=heading, segments=segments, subject_spread=0.007, seed=seed,
        frames=frames,
    )  # fmt: skip
    return static, walk


ARM = ("UPA", "ELB", "FRM", "WRA", "WRB", "FIN")


def label_walk(
    walk: Trial, static: Trial | None, level: int, seed: int = 0
) -> tuple[LabelingState, object, dict]:
    """Unlabel ``walk`` synthetically, auto-label it and score it (``metrics.body``: the same
    without arm markers)."""
    markerset = load_markerset(KEY)
    template = default_template(markerset, KEY)
    synthetic = unlabel(walk, SynthConfig.for_level(level, seed=seed))
    state = LabelingState.from_trial(synthetic.trial, markerset.marker_names)
    model = model_from_static(static, markerset) if static is not None else None
    sample = static_sample(static, markerset) if static is not None else None
    seeds = subject_template(template, sample) if sample is not None else template
    result = autolabel_dynamic(state, markerset, seeds, mode="relabel", model=model, height=1700.0)
    History(state).execute(result.command)
    predicted = predicted_from_state(state)
    metrics = evaluate(
        predicted,
        synthetic.truth,
        point_rate=walk.point_rate,
        predicted_names=state.labels.names,
        truth_names=synthetic.label_names,
    )
    arm = [i for i, n in enumerate(synthetic.label_names) if n[1:] in ARM]
    mapped = map_labels(predicted, state.labels.names, synthetic.label_names)
    keep = ~np.isin(synthetic.truth, arm)
    body = evaluate(
        np.where(keep, mapped, -1), np.where(keep, synthetic.truth, -1), point_rate=walk.point_rate
    )
    return state, (metrics, body), result.report


# ---------------------------------------------------------------- pieces


def test_a_channel_that_jumps_to_another_marker_is_split_there() -> None:
    t = np.arange(200)[:, None]
    a = np.hstack([10.0 * t, np.zeros_like(t), 900.0 + 0 * t]).astype(float)
    b = a + np.array([0.0, 60.0, 0.0])  # a marker walking 60 mm to the side
    channel = np.vstack([a[:120], b[120:]])  # Nexus links the two at frame 120
    assert jump_splits(channel) == [120]
    assert jump_splits(a) == []
    wild = a.copy()
    wild[50] += 40.0  # one wild sample becomes a piece of its own
    assert jump_splits(wild) == [50, 51]


def test_pieces_split_at_gaps_jumps_and_label_changes() -> None:
    frames = 100
    points = np.zeros((frames, 2, 3))
    points[:, :, 0] = np.arange(frames)[:, None] * 10.0
    points[60:, 0, 1] += 80.0  # channel 0 jumps at 60
    present = np.ones((frames, 2), dtype=bool)
    present[30:35, 1] = False  # channel 1 has a gap
    breaks = np.zeros((frames, 2), dtype=bool)
    breaks[80, 1] = True  # and a label change at 80
    pieces = build_pieces(points, present, breaks=breaks)
    spans = sorted(
        zip(pieces.channel.tolist(), pieces.f0.tolist(), pieces.f1.tolist(), strict=True)
    )
    assert spans == [(0, 0, 60), (0, 60, 100), (1, 0, 30), (1, 35, 80), (1, 80, 100)]
    assert (pieces.id_of[30:35, 1] == -1).all() and pieces.id_of[60, 0] == 1


# ---------------------------------------------------------------- subject models


def test_subject_model_from_a_static_and_from_labeled_frames() -> None:
    markerset = load_markerset(KEY)
    static, walk = subject(0)
    model = model_from_static(static, markerset)
    assert model is not None and {"LASI", "LKNE", "RFIN"} <= set(model.known)
    # Static places in the pelvis frame: left markers on the left, the forehead in front.
    place = {n: model.frame_position[model.index(n)] for n in ("LKNE", "RKNE", "LFHD", "LBHD")}
    assert place["LKNE"][1] > 50 > -50 > place["RKNE"][1]
    assert place["LFHD"][0] > place["LBHD"][0] + 60
    # The same cluster shapes from the walking trial's own labels.
    names = markerset.marker_names
    labels = np.asarray([[names.index(n) for n in walk.labels]] * walk.n_frames)
    learned = model_from_labels(walk.points, labels, markerset)
    pelvis = [model.cluster_names.index("pelvis"), learned.cluster_names.index("pelvis")]
    a, b = model.shapes[pelvis[0]], learned.shapes[pelvis[1]]
    da = np.linalg.norm(a[:, None] - a[None], axis=2)
    db = np.linalg.norm(b[:, None] - b[None], axis=2)
    ok = np.isfinite(da) & np.isfinite(db)
    assert np.abs(da[ok] - db[ok]).max() < 3.0  # rigid: the same distances, walking or not


def test_synthetic_walk_keeps_segments_rigid_and_walks_forward() -> None:
    _, walk = subject(1, heading=90.0)
    position = {n: walk.points[:, j] for j, n in enumerate(walk.labels)}
    shank = np.linalg.norm(position["LKNE"] - position["LANK"], axis=1)
    assert shank.std() < 1.0
    travel = position["LASI"][-1] - position["LASI"][0]
    assert travel[1] > 3000 and abs(travel[0]) < 300  # 1.2 m/s along +y for 4 s
    assert np.ptp(position["LANK"][:, 2]) > 50  # the feet lift


# ---------------------------------------------------------------- labeling


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_walking_trials_are_labeled_with_the_subjects_static(seed: int, level: int) -> None:
    """Nothing wrong; nothing left unlabeled but, now and then, a wrist bar whose two markers
    the elbow cannot tell apart (they are as far from it in these made-up arms)."""
    static, walk = subject(seed, heading=60.0 * seed)
    state, (metrics, body), report = label_walk(walk, static, level, seed=seed)  # type: ignore[misc]
    assert metrics.wrong == 0 and metrics.ghosts_labeled == 0
    assert body.unlabeled_rate < 0.005 and metrics.unlabeled_rate < 0.1
    assert report["model"].startswith("static")
    assert state.check_invariants() == []


def test_without_a_static_most_markers_are_still_labeled() -> None:
    _, walk = subject(2, heading=45.0)
    _, (metrics, _), report = label_walk(walk, None, 1, seed=2)  # type: ignore[misc]
    assert metrics.wrong_rate < 0.03
    assert metrics.unlabeled_rate < 0.3
    assert any("no labeled static" in w for w in report["warnings"])


def test_labels_set_by_hand_stay_and_the_result_is_one_undo_step() -> None:
    markerset = load_markerset(KEY)
    static, walk = subject(3)
    synthetic = unlabel(walk, SynthConfig.for_level(1, seed=3))
    state = LabelingState.from_trial(synthetic.trial, markerset.marker_names)
    history = History(state)
    lasi = synthetic.label_names.index("LASI")
    channel = int(np.flatnonzero((synthetic.truth == lasi).any(axis=0))[0])
    frame = int(np.flatnonzero(synthetic.truth[:, channel] == lasi)[0])
    history.execute(Assign("LTHI", Target(channel=channel, frame=frame, extent="whole")))
    before = state.label_matrix().copy()
    result = autolabel_dynamic(
        state,
        markerset,
        subject_template(default_template(markerset, KEY), static_sample(static, markerset)),  # type: ignore[arg-type]
        model=model_from_static(static, markerset),
        height=1700.0,
    )
    command = result.command
    again = command_from_dict(command.to_dict())
    assert isinstance(again, ApplyLabels) and again == command
    history.execute(command)
    k = state.tracklet_at(channel, frame)
    assert state.labels.name(int(state.table.label[k])) == "LTHI"  # a person's label wins
    assert state.table.source[k] == Source.MANUAL
    assert history.undo_description == command.description
    history.undo()
    np.testing.assert_array_equal(state.label_matrix(), before)


def test_report_lists_markers_coverage_and_warnings() -> None:
    static, walk = subject(4)
    _, _, report = label_walk(walk, static, 1, seed=4)
    assert report["kind"] == "dynamic"
    assert report["markers"] == report["expected"] and not report["missing"]
    assert all(0.9 <= c <= 1.0 for c in report["coverage"].values())
    assert report["seconds"] > 0 and report["pieces"] > report["markers"]


def test_pelvis_frame_coordinates() -> None:
    axis = np.array([[0.0, 1.0, 0.0]])  # pelvis facing +x
    origin = np.array([[100.0, 0.0, 900.0]])
    place = to_pelvis_frame(np.array([[150.0, 30.0, 950.0]]), axis, origin)
    np.testing.assert_allclose(place, [[50.0, 30.0, 50.0]])


# ---------------------------------------------------------------- the subject's static


def test_the_subjects_static_is_found_next_to_the_trial(tmp_path: Path) -> None:
    markerset = load_markerset(KEY)
    static_path, walk_path = write_session(tmp_path)
    found = find_subject_static(walk_path, markerset)
    assert found is not None and found.path == static_path and found.markers >= 30
    assert load_subject_static(walk_path, markerset) is None  # walking: not a static


def test_the_static_of_the_trials_own_session_folder_wins(tmp_path: Path) -> None:
    """In ``<subject>/<session>/`` folders the siblings are other sessions: a better labeled
    static there must not replace the session's own, and an unlabeled own static means none."""
    markerset = load_markerset(KEY)
    static, walk = subject(9)
    m0, m6 = tmp_path / "S01" / "M0", tmp_path / "S01" / "M6"
    walk_path = m0 / "walk01.c3d"
    own = m0 / "S01 Cal 01.c3d"
    other = m6 / "S01 Cal 01.c3d"
    fewer = static.replace_points(  # the session's own static, a few markers short
        static.points[:, 3:], static.labels[3:], kinds=static.kinds[3:]
    )
    for path, trial in ((walk_path, walk), (own, fewer), (other, static)):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_c3d(trial, path)
    found = find_subject_static(walk_path, markerset)
    assert found is not None and found.path == own
    write_c3d(unlabel(static, SynthConfig.for_level(0, seed=9)).trial, own)  # not labeled yet
    assert find_subject_static(walk_path, markerset) is None
    own.unlink()  # a session without a static of its own falls back to the siblings
    found = find_subject_static(walk_path, markerset)
    assert found is not None and found.path == other
    # a static not named like one: the trial's own folder still wins over a fuller sibling
    plain = m0 / "trial 00.c3d"
    write_c3d(fewer, plain)
    found = find_subject_static(walk_path, markerset)
    assert found is not None and found.path == plain


def test_a_static_labeled_here_but_not_saved_is_used(tmp_path: Path) -> None:
    """The static's labels come from its edit log when it was labeled in the app."""
    markerset = load_markerset(KEY)
    static, _ = subject(5)
    path = tmp_path / "static.c3d"
    unlabeled = unlabel(static, SynthConfig.for_level(0, seed=5)).trial
    write_c3d(unlabeled, path)
    assert load_subject_static(path, markerset) is None  # nothing labeled yet
    state = LabelingState.from_trial(unlabeled, markerset.marker_names)
    result = autolabel(state, markerset, KEY, mode="relabel")
    assert result.report["kind"] == "static"
    log = ProjectLog(source=path.name, sha256=sha256_file(path), markerset=KEY)
    log.commands.append(result.command)
    log.write(log_path_for(path))
    found = load_subject_static(path, markerset)
    assert found is not None and found.edits == 1 and found.markers >= 30


def test_autolabel_front_door_uses_the_static_found(tmp_path: Path) -> None:
    from openmotionlabel.io.c3d_io import read_c3d

    markerset = load_markerset(KEY)
    static_path, walk_path = write_session(tmp_path, seed=6)
    state = LabelingState.from_trial(read_c3d(walk_path), markerset.marker_names)
    result = autolabel(state, markerset, KEY, path=walk_path)
    assert result.report["kind"] == "dynamic"
    assert result.report["static"] == static_path.name
    History(state).execute(result.command)
    assert len({n for n in state.labels.names if (state.label_matrix() >= 0).any()}) > 30
    lonely = LabelingState.from_trial(read_c3d(walk_path), markerset.marker_names)
    alone = autolabel(lonely, markerset, KEY, path=walk_path, search=False)
    assert alone.report["static"] is None
    with pytest.raises(ValueError, match="not a labeled static"):
        autolabel(lonely, markerset, KEY, static=walk_path)


def test_another_subjects_static_is_not_used(tmp_path: Path) -> None:
    from openmotionlabel.io.c3d_io import read_c3d

    markerset = load_markerset(KEY)
    static, walk = subject(8)
    static.subject_names, walk.subject_names = ["SUBJ_A"], ["SUBJ_B"]
    walk = unlabel(walk, SynthConfig.for_level(1, seed=8)).trial
    static_path = tmp_path / "Calibration" / "A Cal 01.c3d"
    walk_path = tmp_path / "gait" / "walk01.c3d"
    for path, trial in ((static_path, static), (walk_path, walk)):
        path.parent.mkdir(parents=True)
        write_c3d(trial, path)
    assert find_subject_static(walk_path, markerset, subjects={"subj_b"}) is None
    assert find_subject_static(walk_path, markerset, subjects={"subj_a"}) is not None
    state = LabelingState.from_trial(read_c3d(walk_path), markerset.marker_names)
    assert autolabel(state, markerset, KEY, path=walk_path).report["static"] is None
