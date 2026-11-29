"""Static auto-labeling: templates, consensus clouds, template fits and the ApplyLabels command.

Everything here runs on made-up subjects (``synthetic_static``); no recording is involved.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from openmotionlabel.core import (
    ApplyLabels,
    Assign,
    History,
    LabelingState,
    Source,
    Target,
    command_from_dict,
)
from openmotionlabel.eval.bodies import synthetic_static
from openmotionlabel.eval.metrics import evaluate, predicted_from_state
from openmotionlabel.eval.synth import SynthConfig, unlabel
from openmotionlabel.io.c3d_io import Trial
from openmotionlabel.labeling import (
    StaticTemplate,
    autolabel_static,
    build_consensus,
    default_template,
    learn_template,
    load_template,
)
from openmotionlabel.labeling.template import static_sample
from openmotionlabel.markerset import load_markerset


def subject(
    key: str, *, seed: int = 0, heading: float = 30.0, variant: int = 1, height: float = 1700.0
) -> Trial:
    markerset = load_markerset(key)
    segments = {m.name: m.segment or m.name for m in markerset.markers}
    return synthetic_static(
        default_template(markerset, key),
        heading=heading,
        variant=variant,
        height=height,
        position=(500.0, -300.0),
        segments=segments,
        subject_spread=0.007,  # about 12 mm per segment; more stretches hands beyond real ones
        seed=seed,
    )


def label_synthetic(
    key: str, trial: Trial, level: int, seed: int = 0
) -> tuple[LabelingState, object, dict]:
    markerset = load_markerset(key)
    synthetic = unlabel(trial, SynthConfig.for_level(level, seed=seed))
    state = LabelingState.from_trial(synthetic.trial, markerset.marker_names)
    result = autolabel_static(
        state, markerset, default_template(markerset, key), mode="relabel", height=1700.0
    )
    History(state).execute(result.command)
    metrics = evaluate(
        predicted_from_state(state),
        synthetic.truth,
        point_rate=trial.point_rate,
        predicted_names=state.labels.names,
        truth_names=synthetic.label_names,
    )
    return state, metrics, result.report


# ---------------------------------------------------------------- templates


def test_default_template_has_consistent_geometry() -> None:
    markerset = load_markerset("pig_full")
    template = default_template(markerset, "pig_full")
    assert len(template.markers) == 35  # optional markers (SACR, LBAK, UPA, FRM) are left out
    assert not template.optional
    with_optional = default_template(markerset, "pig_full", include_optional=True)
    assert {"SACR", "LUPA", "RFRM"} <= set(with_optional.markers)
    for variant in template.variants:
        mean = dict(zip(template.markers, variant.mean, strict=True))
        np.testing.assert_allclose(mean["LASI"] * [1, -1, 1], mean["RASI"])
        assert np.linalg.eigvalsh(variant.joint_cov()).min() > 0
    # Arm marker distances do not depend on the pose.
    distances = [
        np.linalg.norm(v.mean[template.index("LWRA")] - v.mean[template.index("LFIN")])
        for v in template.variants
    ]
    assert max(distances) - min(distances) < 1e-3


def test_learned_template_round_trip_and_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    markerset = load_markerset("pig_full")
    samples = [
        s
        for seed in range(16)
        if (s := static_sample(subject("pig_full", seed=seed, height=1550 + 15 * seed), markerset))
        is not None
    ]
    template = learn_template(samples, markerset, key="pig_full")
    assert template.source == "learned" and template.trials == 16
    assert set(template.markers) == set(default_template(markerset).markers)
    default = default_template(markerset)
    np.testing.assert_allclose(
        template.variants[0].mean[template.index("C7")],
        default.variants[1].mean[default.index("C7")],
        atol=0.03,
    )
    path = template.save(tmp_path / "templates" / "pig_full.json")
    again = StaticTemplate.load(path)
    assert again.markers == template.markers and len(again.variants) == len(template.variants)
    np.testing.assert_allclose(again.variants[0].joint, template.variants[0].joint, atol=1e-7)

    monkeypatch.setenv("OML_TEMPLATE_DIR", str(tmp_path / "templates"))
    assert load_template(markerset, "pig_full").source == "learned"
    monkeypatch.setenv("OML_TEMPLATE_DIR", str(tmp_path / "nothing-here"))
    assert load_template(markerset, "pig_full").source == "default"


def test_learning_leaves_out_statics_with_left_and_right_swapped() -> None:
    markerset = load_markerset("pig_full")
    good = [static_sample(subject("pig_full", seed=s), markerset) for s in range(8)]
    swapped = subject("pig_full", seed=99)
    swapped.labels = [
        ("R" + n[1:]) if n[0] == "L" else ("L" + n[1:]) if n[0] == "R" else n
        for n in swapped.labels
    ]
    bad = static_sample(swapped, markerset)
    template = learn_template([*good, bad], markerset)  # type: ignore[list-item]
    assert template.trials == 8


# ---------------------------------------------------------------- consensus


def test_consensus_finds_markers_in_channels_that_jump() -> None:
    trial = subject("pig_full")
    points = trial.points.copy()
    # Channels 0 and 1 swap markers halfway, as Nexus sometimes links them.
    points[60:, [0, 1]] = points[60:, [1, 0]]
    consensus = build_consensus(points)
    assert consensus.n_clusters == trial.n_channels
    assert (
        len(set(consensus.member[:60, 0])) == 1
        and consensus.member[0, 0] == consensus.member[60, 1]
    )


# ---------------------------------------------------------------- fitting


@pytest.mark.parametrize("heading", [0.0, 95.0, 200.0, 290.0])
@pytest.mark.parametrize("key", ["pig_full", "cgm24_full"])
def test_static_trials_are_labeled(key: str, heading: float) -> None:
    trial = subject(key, heading=heading, variant=int(heading) % 3)
    state, metrics, report = label_synthetic(key, trial, level=0)
    assert metrics.wrong == 0 and metrics.unlabeled == 0  # type: ignore[attr-defined]
    assert report["markers"] == report["expected"] and not report["missing"]
    assert (
        min(abs(report["heading"] - heading) % 360, 360 - abs(report["heading"] - heading) % 360)
        < 10
    )
    assert state.check_invariants() == []


def test_ghosts_and_mislinked_channels() -> None:
    """Level 1 adds mis-linked channels and ghosts, among them extra markers rigidly attached
    50-100 mm from a real one: a true ambiguity that can cost a CGM2.4 trial now and then."""
    for key, required in (("pig_full", 8), ("cgm24_full", 6)):
        perfect = 0
        for seed in range(8):
            trial = subject(key, seed=seed, heading=40.0 * seed)
            _, metrics, report = label_synthetic(key, trial, level=1, seed=seed)
            perfect += metrics.wrong == 0 and metrics.unlabeled == 0 and metrics.ghosts_labeled == 0  # type: ignore[attr-defined]
            assert sum(report["ghosts"].values()) > 0
        assert perfect >= required, key


def test_labels_set_by_hand_stay_and_guide_the_fit() -> None:
    key = "pig_full"
    markerset = load_markerset(key)
    synthetic = unlabel(subject(key), SynthConfig.for_level(0))
    state = LabelingState.from_trial(synthetic.trial, markerset.marker_names)
    history = History(state)
    lasi = synthetic.label_names.index("LASI")
    channel = int(np.flatnonzero((synthetic.truth == lasi).any(axis=0))[0])
    wrong = "LKNE"  # a person's label wins, even a wrong one
    history.execute(Assign(wrong, Target(channel=channel, f0=0, f1=state.n_frames, extent="range")))
    result = autolabel_static(state, markerset, default_template(markerset, key), height=1700.0)
    history.execute(result.command)
    assert result.report["pins"] >= 1
    k = state.tracklet_at(channel, 0)
    assert (
        state.labels.name(int(state.table.label[k])) == wrong
        and state.table.source[k] == Source.MANUAL
    )
    assert state.check_invariants() == []


def test_relabel_replaces_labels_from_the_file() -> None:
    key = "pig_full"
    markerset = load_markerset(key)
    trial = subject(key)
    names = list(trial.labels)
    a, b = names.index("LASI"), names.index("RASI")
    names[a], names[b] = names[b], names[a]  # the file has LASI and RASI swapped
    trial.labels = names
    state = LabelingState.from_trial(trial, markerset.marker_names)
    History(state).execute(
        autolabel_static(
            state, markerset, default_template(markerset, key), mode="relabel", height=1700.0
        ).command
    )
    assert state.labels.name(int(state.table.label[state.tracklet_at(a, 0)])) == "LASI"
    kept = LabelingState.from_trial(trial, markerset.marker_names)
    History(kept).execute(
        autolabel_static(
            kept, markerset, default_template(markerset, key), mode="keep", height=1700.0
        ).command
    )
    assert kept.labels.name(int(kept.table.label[kept.tracklet_at(a, 0)])) == "RASI"


def test_apply_labels_is_one_undo_step_and_replays_from_json() -> None:
    key = "pig_full"
    markerset = load_markerset(key)
    synthetic = unlabel(subject(key), SynthConfig.for_level(1, seed=1))
    state = LabelingState.from_trial(synthetic.trial, markerset.marker_names)
    before = state.label_matrix().copy()
    result = autolabel_static(state, markerset, default_template(markerset, key), height=1700.0)
    command = result.command
    again = command_from_dict(command.to_dict())
    assert isinstance(again, ApplyLabels) and again == command
    history = History(state)
    history.execute(command)
    assert history.undo_description == command.description and command.description.startswith(
        "Auto-label"
    )
    labeled = state.label_matrix().copy()
    history.undo()
    np.testing.assert_array_equal(state.label_matrix(), before)
    replayed = LabelingState.from_trial(synthetic.trial, markerset.marker_names)
    History(replayed).execute(again)
    np.testing.assert_array_equal(replayed.label_matrix(), labeled)
    t = replayed.table
    auto = (t.label >= 0) & (t.source == Source.AUTO)
    assert auto.any() and np.isfinite(t.conf[auto]).all()
