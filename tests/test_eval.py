from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from openmotionlabel.core import Assign, History, LabelingState, Target
from openmotionlabel.eval import (
    GT_DUPLICATE,
    GT_MISSING,
    SynthConfig,
    evaluate,
    load_truth,
    predicted_from_state,
    unlabel,
)
from openmotionlabel.io import ChannelKind, Trial, classify_labels, read_c3d, write_c3d

# A lower-body layout (mm, standing): several markers are 30-80 mm apart, as on a real body.
LAYOUT = {
    "LASI": (120, 120, 950), "RASI": (120, -120, 950), "LPSI": (-80, 50, 960), "RPSI": (-80, -50, 960),
    "LTHI": (60, 140, 700), "LKNE": (0, 140, 500), "LTIB": (40, 130, 300), "LANK": (0, 110, 80),
    "LHEE": (-60, 100, 50), "LTOE": (150, 100, 40),
    "RTHI": (60, -140, 650), "RKNE": (0, -140, 500), "RTIB": (40, -130, 260), "RANK": (0, -110, 80),
    "RHEE": (-60, -100, 50), "RTOE": (150, -100, 40),
}  # fmt: skip


def walking_trial(n_frames: int = 600, seed: int = 0) -> Trial:
    rng = np.random.default_rng(seed)
    names = list(LAYOUT)
    t = np.arange(n_frames) / 100.0
    base = np.array([LAYOUT[n] for n in names], dtype=float)
    points = np.repeat(base[None], n_frames, axis=0)
    points[:, :, 0] += 1200.0 * t[:, None]
    for i, name in enumerate(names):
        if name[1:] in ("THI", "KNE", "TIB", "ANK", "HEE", "TOE"):
            phase = 0.0 if name[0] == "L" else np.pi
            reach = (1000.0 - base[i, 2]) / 1000.0  # lower markers swing more
            points[:, i, 0] += 250.0 * reach * np.sin(2 * np.pi * 0.9 * t + phase)
    points += rng.normal(0.0, 0.3, size=points.shape)
    n = len(names)
    return Trial(
        points=points.astype(np.float32),
        residuals=np.zeros((n_frames, n), dtype=np.float32),
        camera_masks=np.zeros((n_frames, n), dtype=np.uint8),
        labels=names,
        descriptions=[""] * n,
        kinds=classify_labels(names),
        point_rate=100.0,
    )


def check_truth(
    result_points: np.ndarray, truth: np.ndarray, original: Trial, names: list[str]
) -> None:
    """Every marker sample sits exactly where the original says, at most once per frame."""
    index = [original.labels.index(n) for n in names]
    frames, channels = np.nonzero(truth >= 0)
    markers = truth[frames, channels]
    expected = original.points[frames, np.array(index)[markers]]
    np.testing.assert_array_equal(result_points[frames, channels], expected)
    per_frame = np.zeros((truth.shape[0], len(names)), dtype=int)
    np.add.at(per_frame, (frames, markers), 1)
    assert per_frame.max() <= 1
    assert (~np.isnan(result_points[..., 0]) == (truth != GT_MISSING)).all()


def test_level0_only_adds_gaps() -> None:
    trial = walking_trial()
    result = unlabel(trial, SynthConfig.for_level(0, seed=1))
    check_truth(result.trial.points, result.truth, trial, result.label_names)
    assert (result.truth >= GT_MISSING).all()  # no ghosts
    assert result.summary()["channels_with_several_markers"] == 0
    assert result.trial.labels == [f"*{j}" for j in range(result.trial.n_channels)]
    assert set(result.trial.kinds.tolist()) == {ChannelKind.UNLABELED}
    assert result.trial.n_channels > len(LAYOUT)  # trajectories were cut at the new gaps


def test_level1_adds_ghosts_and_mislinks() -> None:
    trial = walking_trial()
    lank, lhee = trial.labels.index("LANK"), trial.labels.index("LHEE")
    trial.points[100:, lank] = np.nan  # LANK disappears at frame 100 ...
    trial.points[:101, lhee] = np.nan  # ... and LHEE appears right next to it at frame 101
    config = SynthConfig.for_level(
        1, seed=2, gap_rate=0.0, mislink_probability=1.0, mislink_max_distance=150.0
    )
    result = unlabel(trial, config)
    check_truth(result.trial.points, result.truth, trial, result.label_names)
    assert (result.truth <= GT_DUPLICATE).any()
    ia, ib = result.label_names.index("LANK"), result.label_names.index("LHEE")
    mixed = [
        c for c in range(result.truth.shape[1]) if {ia, ib} <= set(result.truth[:, c].tolist())
    ]
    assert len(mixed) == 1  # one channel carries LANK, then LHEE: a Nexus-style mis-link


def test_level2_swaps_two_nearby_markers_mid_channel() -> None:
    trial = walking_trial()
    config = SynthConfig.for_level(2, seed=3, swap_rate=2.0, mislink_probability=0.0)
    result = unlabel(trial, config)
    check_truth(result.trial.points, result.truth, trial, result.label_names)
    truth, points = result.truth, result.trial.points
    jumps = []
    for c in range(truth.shape[1]):
        a, b = truth[:-1, c], truth[1:, c]
        for f in np.flatnonzero((a >= 0) & (b >= 0) & (a != b)).tolist():
            jumps.append(float(np.linalg.norm(points[f + 1, c] - points[f, c])))
    assert jumps, "expected at least one swap"
    assert min(jumps) > 20.0 and max(jumps) < 110.0  # 30-80 mm apart, plus one frame of motion


def test_same_seed_same_result_other_seed_differs() -> None:
    trial = walking_trial()
    a, b = (
        unlabel(trial, SynthConfig.for_level(2, seed=7)),
        unlabel(trial, SynthConfig.for_level(2, seed=7)),
    )
    np.testing.assert_array_equal(a.truth, b.truth)
    np.testing.assert_array_equal(a.trial.points, b.trial.points)
    c = unlabel(trial, SynthConfig.for_level(2, seed=8))
    assert a.truth.shape != c.truth.shape or not np.array_equal(a.truth, c.truth)


def test_unlabeled_trial_writes_to_c3d_with_truth(c3d_file: Path, tmp_path: Path) -> None:
    trial = read_c3d(c3d_file)
    result = unlabel(trial, SynthConfig.for_level(1, seed=0))
    again = read_c3d(write_c3d(result.trial, tmp_path / "unlabeled.c3d"))
    assert again.labels == result.trial.labels and set(again.kinds.tolist()) == {
        ChannelKind.UNLABELED
    }
    np.testing.assert_allclose(again.points, result.trial.points, atol=1e-3)
    np.testing.assert_allclose(again.analogs, trial.analogs, rtol=1e-6, atol=1e-4)
    path = result.save_truth(tmp_path / "unlabeled.gt.npz")
    truth, names, config = load_truth(path)
    np.testing.assert_array_equal(truth, result.truth)
    assert names == result.label_names and config == result.config
    assert "PELO" not in names and "*0" not in names  # only labeled markers become ground truth


# ---------------------------------------------------------------- metrics


def test_perfect_prediction_scores_perfectly() -> None:
    result = unlabel(walking_trial(), SynthConfig.for_level(2, seed=4))
    predicted = np.where(result.truth >= 0, result.truth, -1)
    m = evaluate(predicted, result.truth, point_rate=100.0)
    assert (m.wrong, m.unlabeled, m.ghosts_labeled, m.id_switches, m.edit_effort) == (0, 0, 0, 0, 0)
    assert m.purity == 1.0 and m.real_samples > 0 and m.ghost_samples > 0


def test_nothing_labeled() -> None:
    result = unlabel(walking_trial(), SynthConfig.for_level(0, seed=5))
    m = evaluate(np.full(result.truth.shape, -1), result.truth, point_rate=100.0)
    assert m.unlabeled_rate == 1.0 and m.wrong_rate == 0.0 and m.edit_effort > 0


def test_switches_runs_and_name_matching_on_a_hand_made_case() -> None:
    truth = np.array(
        [[0, 1], [0, 1], [0, 1], [0, 1], [0, GT_DUPLICATE], [0, GT_MISSING]], dtype=np.int16
    )
    predicted = np.array([[1, 0], [1, 0], [0, 0], [0, 0], [1, 0], [1, 0]], dtype=np.int16)
    # predicted ids name ["A", "B"]; truth ids name ["B", "A"]: predicted 1 ("B") == truth 0 ("B").
    m = evaluate(
        predicted, truth, point_rate=100.0, predicted_names=["A", "B"], truth_names=["B", "A"]
    )
    assert m.real_samples == 10 and m.ghost_samples == 1
    assert m.wrong == 2  # channel 0, frames 2-3
    assert m.ghosts_labeled == 1
    assert m.id_switches == 2  # marker "B": B, B, A, A, B, B
    assert m.runs == 4 and m.pure_runs == 3  # channel 1's single run is 80% marker "A"
    assert m.edit_effort == 1


def test_a_label_the_truth_does_not_have_counts_as_wrong() -> None:
    """Labeling T10 as RBAK in a trial without RBAK is a wrong label, not a missing one."""
    truth = np.array([[0, 1], [0, 1], [0, GT_DUPLICATE]], dtype=np.int16)
    predicted = np.array([[0, 2], [0, 2], [0, 2]], dtype=np.int16)  # 2 = "RBAK"
    m = evaluate(
        predicted,
        truth,
        point_rate=100.0,
        predicted_names=["SACR", "T10", "RBAK"],
        truth_names=["SACR", "T10"],
    )
    assert m.wrong == 2 and m.unlabeled == 0 and m.ghosts_labeled == 1


def test_oracle_labeling_through_commands(tmp_path: Path) -> None:
    trial = walking_trial()
    for level, expect_perfect in ((0, True), (2, False)):
        result = unlabel(
            trial, SynthConfig.for_level(level, seed=6, swap_rate=1.0 if level == 2 else 0.0)
        )
        state = LabelingState.from_trial(result.trial, result.label_names)
        history = History(state)
        t = state.table
        for k in range(len(t)):
            channel, f0, f1 = int(t.channel[k]), int(t.f0[k]), int(t.f1[k])
            values = result.truth[f0:f1, int(state.channels[channel])]
            values = values[values >= 0]
            if len(values):
                majority = int(np.bincount(values).argmax())
                history.execute(Assign(result.label_names[majority], Target(tracklet=k)))
        assert state.check_invariants() == []
        m = evaluate(
            predicted_from_state(state),
            result.truth,
            point_rate=trial.point_rate,
            predicted_names=state.labels.names,
            truth_names=result.label_names,
        )
        if expect_perfect:
            assert (m.wrong, m.unlabeled, m.ghosts_labeled) == (0, 0, 0)
        else:
            # Swaps inside a tracklet cannot be fixed without splitting: the harness sees that.
            assert m.wrong > 0 and m.purity < 1.0


@pytest.mark.parametrize("level", [0, 1, 2])
def test_levels_on_a_c3d_trial(make_c3d: Callable[..., Path], level: int) -> None:
    trial = read_c3d(make_c3d(n_frames=300))
    result = unlabel(trial, SynthConfig.for_level(level, seed=level))
    check_truth(result.trial.points, result.truth, trial, result.label_names)
