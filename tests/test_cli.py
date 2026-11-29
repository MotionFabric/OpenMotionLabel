from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from openmotionlabel import __version__
from openmotionlabel.cli import app
from openmotionlabel.eval import load_truth
from openmotionlabel.io import ChannelKind, read_c3d

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0 and __version__ in result.output


def test_info_text_and_json(c3d_file: Path) -> None:
    result = runner.invoke(app, ["info", str(c3d_file)])
    assert result.exit_code == 0, result.output
    assert "120 frames at 100 Hz" in result.output and "LASI" in result.output
    data = json.loads(runner.invoke(app, ["info", str(c3d_file), "--json"]).output)
    assert data["unlabeled_channels"] == 2 and data["model_outputs"] == 5
    assert data["force_plates"] == {"used": 1, "types": [2]} and data["height_mm"] == 1750.0
    assert data["events"]["Left Foot Strike"] == 1


def test_check_io(c3d_file: Path) -> None:
    result = runner.invoke(app, ["check-io", str(c3d_file)])
    assert result.exit_code == 0, result.output
    assert "1/1 files are lossless" in result.output


def test_synth_writes_c3d_and_truth(c3d_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "unlabeled.c3d"
    result = runner.invoke(
        app, ["synth", str(c3d_file), str(out), "--level", "2", "--seed", "3", "--set", "pig_lower"]
    )
    assert result.exit_code == 0, result.output
    trial = read_c3d(out)
    assert set(trial.kinds.tolist()) == {ChannelKind.UNLABELED}
    truth, names, config = load_truth(tmp_path / "unlabeled.gt.npz")
    assert truth.shape == (trial.n_frames, trial.n_channels) and config.level == 2
    assert names == ["LASI", "RASI", "LPSI", "RPSI", "LTHI", "LKNE", "LTIB", "LANK"]


def test_markersets_list_and_show() -> None:
    listing = runner.invoke(app, ["markersets"])
    assert listing.exit_code == 0 and "cgm24_full" in listing.output
    shown = runner.invoke(app, ["markersets", "cgm24_full"])
    assert "LKNM[s]" in shown.output and "LeftFoot" in shown.output


def test_coverage(c3d_file: Path) -> None:
    result = runner.invoke(app, ["coverage", str(c3d_file), "--set", "pig_lower"])
    assert result.exit_code == 0, result.output
    assert "8 matched" in result.output
    line = next(row for row in result.output.splitlines() if row.startswith("missing (required)"))
    assert set(line.split(":")[1].split()) == {
        "RTHI",
        "RKNE",
        "RTIB",
        "RANK",
        "LHEE",
        "RHEE",
        "LTOE",
        "RTOE",
    }


def test_label_a_static_trial(static_c3d: Path, tmp_path: Path) -> None:
    out = tmp_path / "labeled.c3d"
    result = runner.invoke(app, ["label", str(static_c3d), "--out", str(out), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["markers"] == report["expected"] == 35 and report["markerset"] == "pig_full"
    labeled = read_c3d(out)
    assert len(labeled.channels_of(ChannelKind.MARKER)) == 35


def test_learn_a_template_from_labeled_statics(tmp_path: Path) -> None:
    from conftest import write_static
    from openmotionlabel.labeling import StaticTemplate

    corpus = tmp_path / "corpus"
    for seed in range(8):
        write_static(
            corpus / f"S{seed:03d}" / "Calibration" / f"S{seed:03d} Cal 01.c3d",
            labeled=True,
            seed=seed,
        )
    target = tmp_path / "pig_full.json"
    result = runner.invoke(app, ["learn", str(corpus), "--out", str(target)])
    assert result.exit_code == 0, result.output
    assert "from 8 statics" in result.output
    template = StaticTemplate.load(target)
    assert template.source == "learned" and len(template.markers) == 35


def test_label_a_walking_trial_with_the_subjects_static(tmp_path: Path) -> None:
    from conftest import write_session

    static_path, walk_path = write_session(tmp_path)
    out = tmp_path / "walk01_labeled.c3d"
    result = runner.invoke(app, ["label", str(walk_path), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "moving" in result.output and f"static {static_path.name}" in result.output
    assert len(read_c3d(out).channels_of(ChannelKind.MARKER)) >= 30
    alone = runner.invoke(
        app, ["label", str(walk_path), "--out", str(out), "--no-search", "--json"]
    )
    assert alone.exit_code == 0, alone.output
    report = json.loads(alone.output)
    assert report["kind"] == "dynamic" and report["static"] is None
    assert any("no labeled static" in w for w in report["warnings"])
    refused = runner.invoke(
        app, ["label", str(walk_path), "--out", str(out), "--static", str(walk_path)]
    )
    assert refused.exit_code == 1 and "not a labeled static" in refused.output


def test_eval_dynamic_on_a_small_made_up_corpus(tmp_path: Path) -> None:
    from conftest import write_session

    corpus = tmp_path / "corpus"
    for seed in range(2):
        write_session(corpus, seed=seed, labeled_walk=True, name=f"S{seed:02d}")
    csv_out = tmp_path / "rows.csv"
    result = runner.invoke(
        app, ["eval-dynamic", str(corpus), "--level", "1", "--csv", str(csv_out)]
    )
    assert result.exit_code == 0, result.output
    assert "level 1: 2 trials scored (0 skipped" in result.output
    assert "without arm markers: wrong 0.000%" in result.output
    assert len(csv_out.read_text().splitlines()) == 3


def test_example_session_through_the_whole_pipeline(tmp_path: Path) -> None:
    """``oml example`` writes an unlabeled session that labels, fills and gets its events."""
    folder = tmp_path / "example"
    result = runner.invoke(app, ["example", str(folder)])
    assert result.exit_code == 0, result.output
    session = folder / "S01" / "M0"
    static, walk = session / "S01 Cal 01.c3d", session / "walk01.c3d"
    assert sorted(p.name for p in session.iterdir()) == [
        "S01 Cal 01.c3d",
        "walk01.c3d",
        "walk02.c3d",
    ]
    trial = read_c3d(walk)
    assert all(label.startswith("*") for label in trial.labels)
    assert float(trial.parameters["PROCESSING"]["Bodymass"][0]) == 72.0
    again = runner.invoke(app, ["example", str(folder)])
    assert again.exit_code == 1 and "--force" in again.output

    labeled = runner.invoke(app, ["label", str(static), "--out", str(static), "--json"])
    assert labeled.exit_code == 0, labeled.output
    assert json.loads(labeled.output)["markers"] >= 35
    out = tmp_path / "walk01-labeled.c3d"
    moving = json.loads(
        runner.invoke(app, ["label", str(walk), "--out", str(out), "--json"]).output
    )
    assert moving["static"] == "S01 Cal 01.c3d" and moving["unlabeled_samples"] == 0
    filled = tmp_path / "walk01-filled.c3d"
    assert runner.invoke(app, ["fill", str(out), "--out", str(filled)]).exit_code == 0
    gaps = read_c3d(filled)
    markers = gaps.channels_of(ChannelKind.MARKER)
    assert gaps.points[:, markers].shape[1] >= 35
    final = tmp_path / "walk01-events.c3d"
    events = runner.invoke(app, ["events", str(filled), "--out", str(final)])
    assert events.exit_code == 0, events.output
    found = {(e.context, e.label) for e in read_c3d(final).events}
    assert {("Left", "Foot Strike"), ("Right", "Foot Strike")} <= found

    forced = runner.invoke(app, ["example", str(folder), "--force"])
    assert forced.exit_code == 0 and all(label.startswith("*") for label in read_c3d(static).labels)
