from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from openmotionlabel.core import (
    UNLABELED,
    AddLabel,
    Assign,
    ClearLabel,
    Command,
    CommandRejected,
    Delete,
    DeleteUnlabeled,
    History,
    LabelingState,
    Macro,
    RenameLabel,
    SetLocked,
    Source,
    Split,
    SwapLabels,
    Target,
    Unassign,
    command_from_dict,
)
from openmotionlabel.io import ChannelKind, Trial, read_c3d, write_c3d

TrialFactory = Callable[..., Trial]


def small_state(trial_factory: TrialFactory) -> LabelingState:
    """Channel 0: 'A' with a gap at 40-49. Channels 1-2: unlabeled. Channel 3: frames 10-29."""
    valid = np.ones((100, 4), dtype=bool)
    valid[40:50, 0] = False
    valid[:, 3] = False
    valid[10:30, 3] = True
    trial = trial_factory(valid, ["A", "*0", "*1", "*2"])
    return LabelingState.from_trial(trial, ["A", "B", "C"])


def snapshot(state: LabelingState) -> tuple[object, np.ndarray, list[str]]:
    return state.table.copy(), state.tk_of.copy(), state.labels.names


def same(state: LabelingState, snap: tuple[object, np.ndarray, list[str]]) -> bool:
    table, tk_of, names = snap
    return (
        state.table.equals(table)
        and np.array_equal(state.tk_of, tk_of)
        and state.labels.names == names
    )  # type: ignore[attr-defined]


def labels_of_channel(state: LabelingState, channel: int) -> list[int]:
    return state.label_matrix()[:, channel].tolist()


# ---------------------------------------------------------------- building


def test_tracklets_split_at_gaps_and_keep_file_labels(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    t = state.table
    assert len(t) == 5
    rows = sorted((int(t.channel[k]), int(t.f0[k]), int(t.f1[k])) for k in range(len(t)))
    assert rows == [(0, 0, 40), (0, 50, 100), (1, 0, 100), (2, 0, 100), (3, 10, 30)]
    a = state.labels.id("A")
    assert [state.table[k].source for k in state.tracklets_with_label(a)] == [Source.IMPORTED] * 2
    assert state.labels.names == ["A", "B", "C"]
    assert state.check_invariants() == []


def test_file_labels_missing_from_template_are_appended(trial_factory: TrialFactory) -> None:
    trial = trial_factory(np.ones((10, 2), dtype=bool), ["Z", "A"])
    state = LabelingState.from_trial(trial, ["A", "B"])
    assert state.labels.names == ["A", "B", "Z"]
    assert set(state.label_matrix()[0].tolist()) == {state.labels.id("Z"), state.labels.id("A")}


def test_relabel_all_mode_ignores_file_labels(trial_factory: TrialFactory) -> None:
    trial = trial_factory(np.ones((10, 2), dtype=bool), ["Z", "A"])
    state = LabelingState.from_trial(trial, ["A"], keep_file_labels=False)
    assert (state.label_matrix() == UNLABELED).all() and state.labels.names == ["A"]


def test_model_outputs_are_not_labeling_channels(trial_factory: TrialFactory) -> None:
    labels = ["LASI", "*0", "PELO", "PELA", "PELL", "PELP"]
    trial = trial_factory(np.ones((5, 6), dtype=bool), labels)
    state = LabelingState.from_trial(trial)
    assert state.channels.tolist() == [0, 1]
    exported = state.to_trial()
    assert exported.labels == ["LASI", "*0", "PELO", "PELA", "PELL", "PELP"]
    assert exported.kinds[2] == ChannelKind.MODEL_OUTPUT


# ---------------------------------------------------------------- assign / conflicts


def test_assign_whole_forward_backward_and_range(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state)
    b, c = state.labels.id("B"), state.labels.id("C")

    history.execute(Assign("B", Target(channel=1, frame=5)))
    assert set(labels_of_channel(state, 1)) == {b}
    assert state.table[state.tracklet_at(1, 5)].source == Source.MANUAL

    history.execute(Assign("C", Target(channel=2, frame=60, extent="forward")))
    assert labels_of_channel(state, 2) == [UNLABELED] * 60 + [c] * 40

    history.execute(Unassign(Target(channel=1, frame=20, extent="backward")))
    assert labels_of_channel(state, 1) == [UNLABELED] * 21 + [b] * 79

    history.execute(Assign("D", Target(channel=3, f0=0, f1=20, extent="range")))
    d = state.labels.id("D")  # a new label is created on the fly
    column = labels_of_channel(state, 3)
    assert column[10:20] == [d] * 10 and column[20:30] == [UNLABELED] * 10
    assert state.check_invariants() == []


def test_assign_a_single_frame(trial_factory: TrialFactory) -> None:
    """ "This frame only" in the UI: a one-frame range labels that sample alone, and undo
    joins the trajectory again."""
    state = small_state(trial_factory)
    history = History(state)
    before = len(state.table)
    history.execute(Assign("B", Target(channel=1, f0=42, f1=43, extent="range")))
    b = state.labels.id("B")
    column = labels_of_channel(state, 1)
    assert column[42] == b and column.count(b) == 1
    assert state.tracklet(state.tracklet_at(1, 42)).length == 1
    assert state.check_invariants() == []
    history.undo()
    assert len(state.table) == before and set(labels_of_channel(state, 1)) == {UNLABELED}


def test_conflict_steal_unlabels_the_other_samples(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state)
    history.execute(Assign("B", Target(channel=1, frame=0)))
    history.execute(Assign("B", Target(channel=2, f0=50, f1=80, extent="range")))
    b = state.labels.id("B")
    assert labels_of_channel(state, 1) == [b] * 50 + [UNLABELED] * 30 + [b] * 20
    assert labels_of_channel(state, 2)[50:80] == [b] * 30
    assert state.check_invariants() == []


def test_conflict_swap_gives_the_previous_label(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state)
    history.execute(Assign("B", Target(channel=1, frame=0)))
    history.execute(Assign("C", Target(channel=2, frame=0)))
    history.execute(Assign("B", Target(channel=2, frame=50, extent="forward"), on_conflict="swap"))
    b, c = state.labels.id("B"), state.labels.id("C")
    assert labels_of_channel(state, 1) == [b] * 50 + [c] * 50
    assert labels_of_channel(state, 2) == [c] * 50 + [b] * 50
    assert state.check_invariants() == []


def test_conflict_reject_changes_nothing(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state)
    history.execute(Assign("B", Target(channel=1, frame=0)))
    before = snapshot(state)
    with pytest.raises(CommandRejected):
        history.execute(Assign("B", Target(channel=2, frame=0), on_conflict="reject"))
    assert same(state, before)


def test_auto_labeler_never_overrides_people_or_the_file(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state)
    before = snapshot(state)
    with pytest.raises(CommandRejected):  # 'A' was read from the file
        history.execute(Assign("A", Target(channel=1, frame=0), source=Source.AUTO))
    with pytest.raises(CommandRejected):  # tracklet already labeled by the file
        history.execute(Assign("B", Target(channel=0, frame=0), source=Source.AUTO))
    assert same(state, before)
    history.execute(Assign("B", Target(channel=1, frame=0), source=Source.AUTO))
    assert state.table[state.tracklet_at(1, 0)].source == Source.AUTO


def test_swap_labels_from_a_frame(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state)
    history.execute(Assign("B", Target(channel=1, frame=0)))
    history.execute(SwapLabels("A", "B", f0=60))
    a, b = state.labels.id("A"), state.labels.id("B")
    ch0 = labels_of_channel(state, 0)
    assert ch0[:40] == [a] * 40 and ch0[40:50] == [UNLABELED] * 10 and ch0[50:60] == [a] * 10
    assert ch0[60:] == [b] * 40
    assert labels_of_channel(state, 1) == [b] * 60 + [a] * 40
    assert state.check_invariants() == []


def test_assign_ignores_deleted_samples(trial_factory: TrialFactory) -> None:
    # Regression: a swap used to hand a deleted tracklet's stale label to the other samples.
    state = small_state(trial_factory)
    history = History(state)
    history.execute(Assign("D", Target(channel=1, frame=0)))
    history.execute(Delete(Target(channel=1, frame=0)))
    history.execute(Assign("D", Target(channel=2, frame=0)))
    with pytest.raises(CommandRejected):
        history.execute(Assign("A", Target(channel=1, frame=0), on_conflict="swap"))
    history.execute(
        Assign("A", Target(channel=3, f0=0, f1=100, extent="range"), on_conflict="swap")
    )
    assert state.check_invariants() == []


def test_lock_marks_samples_as_protected(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state)
    history.execute(SetLocked("A"))
    assert {state.table[k].source for k in state.tracklets_with_label(0)} == {Source.LOCKED}


# ---------------------------------------------------------------- split / delete / labels


def test_split_then_undo_restores_exactly(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state)
    before = snapshot(state)
    history.execute(Split(channel=1, frame=30))
    assert len(state.table) == 6 and state.tracklet_at(1, 29) != state.tracklet_at(1, 30)
    history.undo()
    assert same(state, before)
    with pytest.raises(CommandRejected):
        history.execute(Split(channel=1, frame=0))  # already a boundary


def test_delete_unlabeled_and_export(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state)
    history.execute(Assign("B", Target(channel=1, frame=0)))
    history.execute(DeleteUnlabeled(max_length=25))
    assert state.table[state.tracklet_at(3, 10)].deleted  # 20 frames long
    assert not state.table[state.tracklet_at(2, 10)].deleted  # 100 frames long
    history.execute(DeleteUnlabeled())
    exported = state.to_trial()
    assert exported.labels == ["A", "B"]
    history.execute(Delete(Target(channel=1, f0=0, f1=10, extent="range")))
    assert np.isnan(state.to_trial().points[:10, 1]).all()


def test_add_and_rename_labels_undo(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state)
    history.execute(AddLabel("LHEE"))
    history.execute(RenameLabel("A", "LASI"))
    assert state.labels.names == ["LASI", "B", "C", "LHEE"]
    with pytest.raises(CommandRejected):
        history.execute(RenameLabel("B", "LASI"))
    history.undo()
    history.undo()
    assert state.labels.names == ["A", "B", "C"]


def test_descriptions_number_frames_like_the_trial(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state, first_frame=101)  # a trial whose first frame is 101
    history.execute(Assign("B", Target(channel=1, frame=0)))
    history.execute(Assign("C", Target(channel=2, frame=0)))
    history.execute(SwapLabels("B", "C", f0=4))
    assert history.undo_description == "Swap B and C from frame 105"
    history.execute(Split(channel=1, frame=20))
    assert history.undo_description == "Split at frame 121"
    history.undo()
    assert history.redo_description == "Split at frame 121"


def test_clear_label_unlabels_it_everywhere(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state)
    history.execute(Assign("B", Target(channel=1, f0=0, f1=40, extent="range")))
    history.execute(Assign("B", Target(channel=2, f0=60, f1=100, extent="range")))
    b = state.labels.id("B")
    before = snapshot(state)
    command = ClearLabel("B")
    history.execute(command)
    assert b not in state.label_matrix()
    assert labels_of_channel(state, 0)[0] == state.labels.id("A")  # other labels stay
    assert history.undo_description == "Unlabel B everywhere"
    assert command_from_dict(command.to_dict()) == command
    history.undo()
    assert same(state, before)
    with pytest.raises(CommandRejected, match="no samples"):
        history.execute(ClearLabel("C"))
    with pytest.raises(KeyError):
        history.execute(ClearLabel("NOPE"))
    assert state.check_invariants() == []


def test_macro_undoes_as_one(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state)
    before = snapshot(state)
    history.execute(
        Macro(
            (Assign("B", Target(channel=1, frame=0)), Assign("C", Target(channel=2, frame=0))),
            description="label two",
        )
    )
    assert history.undo_description == "label two"
    history.undo()
    assert same(state, before) and not history.can_undo and history.can_redo


def test_failed_macro_rolls_back_its_first_part(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    history = History(state)
    before = snapshot(state)
    with pytest.raises(CommandRejected):
        history.execute(
            Macro(
                (
                    Assign("B", Target(channel=1, frame=0)),
                    Assign("B", Target(channel=2, frame=0), on_conflict="reject"),
                )
            )
        )
    assert same(state, before) and not history.can_undo


# ---------------------------------------------------------------- trajectories / export


def test_trajectory_composes_tracklets(trial_factory: TrialFactory) -> None:
    state = small_state(trial_factory)
    trajectory = state.trajectory(state.labels.id("A"))
    np.testing.assert_array_equal(trajectory[:40], state.points[:40, 0])
    assert np.isnan(trajectory[40:50]).all()
    np.testing.assert_array_equal(trajectory[50:], state.points[50:, 0])


def test_labeling_survives_a_c3d_round_trip(c3d_file: Path, tmp_path: Path) -> None:
    trial = read_c3d(c3d_file)
    state = LabelingState.from_trial(trial)
    history = History(state)
    star0 = int(np.flatnonzero(state.channels == trial.labels.index("*0"))[0])
    history.execute(Assign("LHEE", Target(channel=star0, frame=0)))
    exported = state.to_trial()
    again = read_c3d(write_c3d(exported, tmp_path / "labeled.c3d"))
    column = again.labels.index("LHEE")
    np.testing.assert_allclose(
        again.points[:, column], trial.points[:, trial.labels.index("*0")], atol=1e-4
    )
    assert "*0" in again.labels  # the other unlabeled channel is renumbered to *0
    assert again.labels[-5:] == ["PELO", "PELA", "PELL", "PELP", "LKneeAngles"]
    np.testing.assert_allclose(again.analogs, trial.analogs, rtol=1e-6, atol=1e-4)


# ---------------------------------------------------------------- serialisation and replay


def test_commands_serialise_and_replay(trial_factory: TrialFactory) -> None:
    commands: list[Command] = [
        Assign("B", Target(channel=1, frame=5), on_conflict="swap"),
        Assign("C", Target(channel=2, frame=60, extent="forward"), source=Source.AUTO),
        SwapLabels("A", "B", f0=70),
        Split(channel=3, frame=20),
        Delete(Target(channel=3, f0=10, f1=15, extent="range")),
        Macro((AddLabel("X"), RenameLabel("X", "Y")), description="add Y"),
        DeleteUnlabeled(max_length=5),
    ]
    restored = [command_from_dict(json.loads(json.dumps(c.to_dict()))) for c in commands]
    assert restored == commands

    first, second = small_state(trial_factory), small_state(trial_factory)
    for command in commands:
        History(first).execute(command)
    for command in restored:
        History(second).execute(command)
    assert same(second, snapshot(first))


# ---------------------------------------------------------------- randomised check


def _random_command(rng: np.random.Generator, state: LabelingState) -> Command:
    channel = int(rng.integers(0, state.n_channels))
    frame = int(rng.integers(0, state.n_frames))
    label = str(rng.choice(["A", "B", "C", "D"]))
    conflict = str(rng.choice(["steal", "swap", "reject"]))
    choice = int(rng.integers(0, 9))
    if choice == 0:
        return Assign(label, Target(channel=channel, frame=frame), on_conflict=conflict)  # type: ignore[arg-type]
    if choice in (1, 2):
        extent = "forward" if choice == 1 else "backward"
        return Assign(
            label, Target(channel=channel, frame=frame, extent=extent), on_conflict=conflict
        )  # type: ignore[arg-type]
    if choice == 3:
        stop = frame + int(rng.integers(1, 30))
        return Assign(
            label, Target(channel=channel, f0=frame, f1=stop, extent="range"), on_conflict=conflict
        )  # type: ignore[arg-type]
    if choice == 4:
        return Unassign(Target(channel=channel, frame=frame))
    if choice == 5:
        a, b = rng.choice(state.labels.names, size=2, replace=False)
        return SwapLabels(str(a), str(b), f0=frame)
    if choice == 6:
        return Split(channel=channel, frame=frame)
    if choice == 7:
        return Delete(Target(channel=channel, f0=frame, f1=frame + 5, extent="range"))
    return DeleteUnlabeled(max_length=int(rng.integers(1, 20)))


@pytest.mark.parametrize("seed", range(5))
def test_random_edits_keep_invariants_and_undo_completely(
    trial_factory: TrialFactory, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    valid = rng.random((80, 6)) > 0.08  # many short gaps -> many tracklets
    state = LabelingState.from_trial(
        trial_factory(valid, ["A", "B", "*0", "*1", "*2", "*3"], seed=seed), ["A", "B", "C"]
    )
    history = History(state)
    initial = snapshot(state)
    applied = 0
    for _ in range(300):
        before = snapshot(state)
        try:
            history.execute(_random_command(rng, state))
            applied += 1
        except CommandRejected:
            assert same(state, before)
        assert state.check_invariants() == []
    final = snapshot(state)
    while history.can_undo:
        history.undo()
    assert same(state, initial)
    while history.can_redo:
        history.redo()
    assert same(state, final)
    assert applied > 100
