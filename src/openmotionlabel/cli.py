"""The ``oml`` command-line tool."""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import signal
import socket
import stat
import tempfile
import threading
import webbrowser
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import numpy as np
import typer

from openmotionlabel import __version__
from openmotionlabel.eval.synth import SynthConfig, unlabel
from openmotionlabel.io.c3d_io import ChannelKind, Trial, diff_trials, read_c3d, write_c3d
from openmotionlabel.io.processing_params import processing_parameters, subject_height
from openmotionlabel.markerset import list_library, load_markerset

app = typer.Typer(
    help="OpenMotionLabel: marker labeling for optical motion capture (C3D).",
    no_args_is_help=True,
    add_completion=False,
)
pycgm2_app = typer.Typer(help="The optional pyCGM2 bridge.", no_args_is_help=True)
config_app = typer.Typer(help="Your OpenMotionLabel settings.", no_args_is_help=True)
app.add_typer(pycgm2_app, name="pycgm2")
app.add_typer(config_app, name="config")


def _version(value: bool) -> None:
    if value:
        typer.echo(f"openmotionlabel {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show the version."
    ),
) -> None:
    """OpenMotionLabel command-line tool."""


def summarize(trial: Trial) -> dict[str, Any]:
    """A JSON-friendly overview of a trial."""
    markers = trial.channels_of(ChannelKind.MARKER)
    valid = trial.valid
    plates = trial.parameters.get("FORCE_PLATFORM", {})
    used = int(np.asarray(plates.get("USED", [0])).ravel()[0]) if "USED" in plates else 0
    types = [int(t) for t in np.asarray(plates.get("TYPE", [])).ravel()[:used]]
    events = Counter(f"{e.context} {e.label}".strip() for e in trial.events)
    return {
        "file": str(trial.source) if trial.source else None,
        "frames": trial.n_frames,
        "first_frame": trial.first_frame,
        "last_frame": trial.last_frame,
        "point_rate": trial.point_rate,
        "duration_s": round(trial.duration, 3),
        "markers": [trial.labels[i] for i in markers],
        "unlabeled_channels": len(trial.channels_of(ChannelKind.UNLABELED)),
        "model_outputs": len(trial.channels_of(ChannelKind.MODEL_OUTPUT)),
        "marker_samples_missing_pct": round(100.0 * float(1 - valid[:, markers].mean()), 2)
        if len(markers)
        else None,
        "analog_channels": len(trial.analog_labels),
        "analog_rate": trial.analog_rate,
        "force_plates": {"used": used, "types": types},
        "events": dict(events),
        "subjects": trial.subject_names,
        "marker_sets": [
            str(v) for v in trial.parameters.get("SUBJECTS", {}).get("MARKER_SETS", [])
        ],
        "height_mm": subject_height(processing_parameters(trial)),
    }


@app.command()
def info(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, help="C3D file."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """Summarize a C3D file."""
    summary = summarize(read_c3d(path))
    if as_json:
        typer.echo(json.dumps(summary, indent=2))
        return
    typer.echo(
        f"{path.name}: {summary['frames']} frames at {summary['point_rate']:g} Hz "
        f"({summary['duration_s']} s, frames {summary['first_frame']}-{summary['last_frame']})"
    )
    typer.echo(f"  markers ({len(summary['markers'])}): {' '.join(summary['markers'])}")
    typer.echo(
        f"  unlabeled channels: {summary['unlabeled_channels']}, model outputs: {summary['model_outputs']}"
    )
    if summary["marker_samples_missing_pct"] is not None:
        typer.echo(f"  missing marker samples: {summary['marker_samples_missing_pct']}%")
    typer.echo(
        f"  analogs: {summary['analog_channels']} at {summary['analog_rate']:g} Hz, "
        f"force plates: {summary['force_plates']['used']} {summary['force_plates']['types']}"
    )
    if summary["events"]:
        typer.echo("  events: " + ", ".join(f"{k} x{v}" for k, v in summary["events"].items()))
    if summary["marker_sets"]:
        typer.echo(f"  marker set (from file): {', '.join(summary['marker_sets'])}")
    if summary["height_mm"]:
        typer.echo(f"  height: {summary['height_mm']:g} mm")


@app.command("check-io")
def check_io(
    paths: list[Path] = typer.Argument(..., exists=True, dir_okay=False, help="C3D files."),
) -> None:
    """Check that files survive a read-write-read round trip without any change."""
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for path in paths:
            trial = read_c3d(path)
            again = read_c3d(write_c3d(trial, Path(tmp) / "roundtrip.c3d"))
            problems = diff_trials(trial, again)
            failed += bool(problems)
            typer.echo(f"{'OK  ' if not problems else 'FAIL'} {path}")
            for problem in problems:
                typer.echo(f"     {problem}")
    typer.echo(f"{len(paths) - failed}/{len(paths)} files are lossless")
    raise typer.Exit(1 if failed else 0)


@app.command()
def synth(
    source: Path = typer.Argument(..., exists=True, dir_okay=False, help="Labeled C3D file."),
    output: Path = typer.Argument(..., dir_okay=False, help="Unlabeled C3D file to write."),
    level: int = typer.Option(
        1, min=0, max=2, help="0: gaps only, 1: + mis-links and ghosts, 2: + swaps."
    ),
    seed: int = typer.Option(0, help="Random seed."),
    markerset: str | None = typer.Option(
        None, "--set", "-s", help="Only these markers count (built-in name or YAML)."
    ),
) -> None:
    """Make an unlabeled copy of a labeled trial, with ground truth (``<output>.gt.npz``)."""
    trial = read_c3d(source)
    markers = load_markerset(markerset).marker_names if markerset else None
    result = unlabel(trial, SynthConfig.for_level(level, seed=seed), markers=markers)
    write_c3d(result.trial, output)
    truth = result.save_truth(output.with_name(f"{output.stem}.gt.npz"))
    s = result.summary()
    typer.echo(
        f"wrote {output} ({s['channels']} channels from {s['markers']} markers, "
        f"{s['channels_with_several_markers']} mixed, {s['ghost_samples']} ghost samples)"
    )
    typer.echo(f"wrote {truth}")


@app.command()
def markersets(
    name: str | None = typer.Argument(None, help="Show one marker set (built-in name or YAML)."),
) -> None:
    """List the built-in marker sets, or show one."""
    if name is None:
        for item in list_library():
            ms = load_markerset(item)
            typer.echo(f"{item:16s} {len(ms.markers):3d} markers  {ms.name}")
        return
    ms = load_markerset(name)
    typer.echo(f"{ms.name}: {ms.description}")
    by_segment: dict[str, list[str]] = {}
    for m in ms.markers:
        flags = "".join(
            f for f, on in (("?", m.optional), ("s", m.static_only), ("*", m.asym)) if on
        )
        by_segment.setdefault(m.segment or "-", []).append(m.name + (f"[{flags}]" if flags else ""))
    for segment, names in by_segment.items():
        typer.echo(f"  {segment:22s} {' '.join(names)}")
    typer.echo("  [?] optional  [s] static only  [*] placed asymmetrically")


@app.command()
def coverage(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, help="C3D file."),
    markerset: str = typer.Option(..., "--set", "-s", help="Built-in name or YAML file."),
    static: bool = typer.Option(False, "--static", help="Treat the file as a static trial."),
) -> None:
    """Compare a file's marker labels with a marker set."""
    trial = read_c3d(path)
    labels = [trial.labels[i] for i in trial.channels_of(ChannelKind.MARKER)]
    result = load_markerset(markerset).coverage(labels, static=static)
    typer.echo(f"{len(result.matched)} matched")
    for title, items in (
        ("missing (required)", result.missing_required),
        ("missing (optional)", result.missing_optional),
        ("missing (static only)", result.missing_static_only),
        ("not in the marker set", result.extra),
    ):
        if items:
            typer.echo(f"{title}: {' '.join(items)}")
    if result.aliases_used:
        typer.echo("aliases: " + ", ".join(f"{k}->{v}" for k, v in result.aliases_used.items()))


@app.command()
def apply(
    log: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="Edit log (<name>.oml.jsonl)."
    ),
    output: Path = typer.Option(
        ..., "--out", "-o", dir_okay=False, help="Labeled C3D file to write."
    ),
    source: Path | None = typer.Option(
        None, "--source", dir_okay=False, help="Source C3D (default: the file named in the log)."
    ),
    drop_unlabeled: bool = typer.Option(
        False, "--drop-unlabeled", help="Leave out unlabeled trajectories."
    ),
    prefixes: str = typer.Option("auto", help="Subject prefixes: auto, none or subject."),
    filtered: bool = typer.Option(
        True, "--filter/--no-filter", help="Filter the markers as the log's filter edits say."
    ),
) -> None:
    """Replay an edit log on its source C3D and write the labeled result (with its gap fills
    and filter)."""
    from openmotionlabel.core.project import ProjectLog, find_source, replay
    from openmotionlabel.core.state import LabelingState

    if prefixes not in ("auto", "none", "subject"):
        raise typer.BadParameter("use auto, none or subject", param_hint="--prefixes")
    project = ProjectLog.read(log)
    try:
        source_file = find_source(project, log, source)
    except FileNotFoundError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    trial = read_c3d(source_file)
    markerset = load_markerset(project.markerset)
    state = LabelingState.from_trial(
        trial, markerset.marker_names, keep_file_labels=project.keep_file_labels
    )
    replay(project, state)
    exported = state.to_trial(unlabeled="drop" if drop_unlabeled else "keep", filtered=filtered)
    write_c3d(exported, output, prefixes=prefixes)  # type: ignore[arg-type]
    typer.echo(
        f"replayed {len(project.commands)} edits from {log.name} on {source_file.name}; wrote {output}"
    )


_STATIC_NAME = ("calibration", "static", " cal ", "cal0", "cal1")


def _looks_like_static_file(path: Path) -> bool:
    text = f" {path.as_posix().lower()} "
    return any(word in text for word in _STATIC_NAME)


def _marker_labels(trial: Trial) -> list[str]:
    return [trial.labels[c] for c in trial.channels_of(ChannelKind.MARKER).tolist()]


def _guess_markerset(trial: Trial) -> str:
    from openmotionlabel.markerset.match import best_markerset

    declared = [str(v) for v in trial.parameters.get("SUBJECTS", {}).get("MARKER_SETS", [])]
    return best_markerset(_marker_labels(trial), declared)


@app.command()
def label(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, help="C3D trial to label."),
    output: Path = typer.Option(..., "--out", "-o", dir_okay=False, help="Labeled C3D to write."),
    markerset: str | None = typer.Option(
        None, help="Marker set (default: guessed from the file's labels and declared set)."
    ),
    static: Path | None = typer.Option(
        None,
        exists=True,
        dir_okay=False,
        help="Moving trials: the subject's labeled static (default: looked for next to the trial).",
    ),
    search: bool = typer.Option(
        True, "--search/--no-search", help="Look for the subject's static next to the trial."
    ),
    relabel: bool = typer.Option(
        False, "--relabel", help="Replace labels read from the file instead of keeping them."
    ),
    template: Path | None = typer.Option(
        None, dir_okay=False, help="Static template JSON (default: a learned one, else defaults)."
    ),
    drop_unlabeled: bool = typer.Option(
        False, "--drop-unlabeled", help="Leave out trajectories that stay unlabeled."
    ),
    prefixes: str = typer.Option("auto", help="Subject prefixes: auto, none or subject."),
    as_json: bool = typer.Option(False, "--json", help="Print the report as JSON."),
    cgm: str | None = typer.Option(
        None,
        help="Then check the labels with this CGM (CGM1.0, CGM1.1, CGM2.1 to CGM2.5) through "
        "pyCGM2, when it is installed; the labeling never depends on it.",
    ),
) -> None:
    """Auto-label a trial (static or moving) and write the labeled C3D.

    A moving trial is labeled with the subject's labeled static of the same session; label
    the static first (``oml label`` on it, then check it).
    """
    from openmotionlabel.core.history import History
    from openmotionlabel.core.state import LabelingState
    from openmotionlabel.labeling import StaticTemplate
    from openmotionlabel.labeling.autolabel import autolabel

    if prefixes not in ("auto", "none", "subject"):
        raise typer.BadParameter("use auto, none or subject", param_hint="--prefixes")
    trial = read_c3d(path)
    key = markerset or _guess_markerset(trial)
    marker_set = load_markerset(key)
    state = LabelingState.from_trial(trial, marker_set.marker_names)
    try:
        result = autolabel(
            state,
            marker_set,
            key,
            mode="relabel" if relabel else "keep",
            path=path,
            static=static,
            search=search,
            template=StaticTemplate.load(template) if template else None,
        )
    except ValueError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    History(state).execute(result.command)
    exported = state.to_trial(unlabeled="drop" if drop_unlabeled else "keep")
    write_c3d(exported, output, prefixes=prefixes)  # type: ignore[arg-type]
    report = dict(result.report)
    report.pop("static_path", None)
    if as_json:
        typer.echo(json.dumps({"file": str(path), "markerset": key, **report}, indent=2))
        return
    if report["kind"] == "static":
        typer.echo(
            f"{path.name}: static, labeled {report['markers']} of {report['expected']} markers "
            f"({key}, {report['template']} template) in {report['seconds']:.2f} s; wrote {output}"
        )
    else:
        subject = f"static {report['static']}" if report["static"] else "no static"
        typer.echo(
            f"{path.name}: moving, labeled {report['markers']} of {report['expected']} markers "
            f"({key}, {subject}) in {report['seconds']:.2f} s; "
            f"{report['unlabeled_samples']} samples left unlabeled; wrote {output}"
        )
    if report["missing"]:
        typer.echo(f"  not found: {', '.join(report['missing'])}")
    if report["uncertain"]:
        typer.echo(f"  check: {', '.join(report['uncertain'])}")
    for warning in report["warnings"]:
        typer.echo(f"  warning: {warning}")
    if cgm:
        _cgm_check(state, path, marker_set, cgm, static, report["kind"] != "static")


def _cgm_check(
    state: Any, path: Path, marker_set: Any, model: str, static: Path | None, moving: bool
) -> None:
    """``oml label --cgm``: calibrate (and fit) the CGM through pyCGM2, if it is there."""
    from openmotionlabel.bridges.pycgm2 import BridgeError, PyCGM2Bridge
    from openmotionlabel.bridges.pycgm2.service import (
        CGMSession,
        labeled_trial,
        session_measurements,
    )
    from openmotionlabel.labeling.autolabel import find_subject_static

    bridge = PyCGM2Bridge()
    status = bridge.status()
    if not status["available"]:
        typer.echo(f"  CGM check skipped: pyCGM2 is not available ({status['reason']})")
        return
    session = CGMSession(bridge)
    try:
        static_trial = None
        if moving:
            found = static or (f.path if (f := find_subject_static(path, marker_set)) else None)
            if found is None:
                typer.echo("  CGM check skipped: no labeled static of this subject was found")
                return
            static_trial = labeled_trial(found, marker_set)
        trial = state.to_trial(unlabeled="drop", model_outputs="drop", filtered=False)
        measurements = session_measurements(state.subject, static=static_trial, trial_path=path)
        report = session.check(
            trial, static=static_trial, model=model, mp=measurements, moving=moving
        )
        typer.echo(f"  {model} through pyCGM2: {len(report['outputs'])} model outputs")
        for stage in ("calibration", "fit"):
            if report.get(stage) and report[stage].get("anomalies"):
                typer.echo(f"  pyCGM2 {stage}: {json.dumps(report[stage]['anomalies'])[:300]}")
            for error in (report.get(stage) or {}).get("errors") or []:
                typer.echo(f"  pyCGM2 {stage} error: {error}")
    except BridgeError as error:
        typer.echo(f"  CGM check failed: {error}")
    finally:
        session.close()
        bridge.close()


@app.command()
def learn(
    corpus: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Folder of labeled trials."
    ),
    markerset: str = typer.Option("pig_full", help="Marker set the statics are labeled with."),
    output: Path | None = typer.Option(
        None,
        "--out",
        "-o",
        dir_okay=False,
        help="Template file (default: the user template folder).",
    ),
    any_name: bool = typer.Option(
        False,
        "--any-name",
        help="Consider every C3D, not only files whose path names a calibration or static trial.",
    ),
    min_markers: int = typer.Option(20, help="Least labeled markers a static must have."),
) -> None:
    """Learn a static template from labeled static trials.

    The template holds only averages and spreads; it is written outside the repository (to
    ~/.openmotionlabel/templates, or $OML_TEMPLATE_DIR) unless --out says otherwise.
    """
    from openmotionlabel.io.c3d_header import read_c3d_info
    from openmotionlabel.labeling import learn_template, template_dir
    from openmotionlabel.labeling.static_label import STATIC_SPEED, typical_speed
    from openmotionlabel.labeling.template import static_sample

    marker_set = load_markerset(markerset)
    samples = []
    skipped = 0
    for path in sorted(corpus.rglob("*.c3d")):
        if not any_name and not _looks_like_static_file(path):
            continue
        try:
            info = read_c3d_info(path).as_dict()
            if info["markers"] < min_markers:
                continue
            trial = read_c3d(path)
        except (OSError, ValueError, RuntimeError):
            skipped += 1
            continue
        markers = trial.points[:, trial.channels_of(ChannelKind.MARKER)]
        if typical_speed(markers, trial.point_rate) > STATIC_SPEED:
            continue  # not a static trial
        sample = static_sample(trial, marker_set, path.name)
        if sample is not None and len(sample.positions) >= min_markers:
            samples.append(sample)
    try:
        tpl = learn_template(samples, marker_set, key=markerset)
    except ValueError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    target = output or template_dir() / f"{markerset}.json"
    tpl.save(target)
    typer.echo(
        f"learned a {markerset} template from {tpl.trials} statics ({len(samples)} found, "
        f"{skipped} unreadable): {len(tpl.markers)} markers, {len(tpl.variants)} pose variants; "
        f"wrote {target}"
    )


@app.command("eval-static")
def eval_static(
    corpus: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Folder of labeled trials."
    ),
    markerset: str = typer.Option("pig_full", help="Marker set the statics are labeled with."),
    template: str = typer.Option("both", help="default, learned (cross-validated) or both."),
    level: list[int] = typer.Option([1, 2], help="Synthetic unlabeling level(s): 0, 1 or 2."),
    folds: int = typer.Option(2, help="Cross-validation folds (by subject) for learned templates."),
    pins: int = typer.Option(2, help="Corrections to simulate when a trial is not fully correct."),
    limit: int | None = typer.Option(None, help="Use at most this many statics (evenly spread)."),
    csv_out: Path | None = typer.Option(
        None, "--csv", dir_okay=False, help="Write one row per run."
    ),
) -> None:
    """Benchmark the static auto-labeler on labeled statics, unlabeled synthetically."""
    import csv

    from openmotionlabel.eval.static_bench import load_cases, run_static_benchmark
    from openmotionlabel.io.c3d_header import read_c3d_info

    if template not in ("default", "learned", "both"):
        raise typer.BadParameter("use default, learned or both", param_hint="--template")
    chosen: tuple[Literal["default", "learned"], ...] = (
        ("default", "learned")
        if template == "both"
        else ("learned",)
        if template == "learned"
        else ("default",)
    )
    marker_set = load_markerset(markerset)
    paths = []
    for path in sorted(corpus.rglob("*.c3d")):
        if not _looks_like_static_file(path):
            continue
        try:
            if read_c3d_info(path).as_dict()["markers"] >= 20:
                paths.append(path)
        except (OSError, ValueError):
            continue
    if limit and len(paths) > limit:
        paths = paths[:: len(paths) // limit][:limit]
    cases = load_cases(paths, marker_set)
    if not cases:
        typer.echo("error: no labeled static trials found", err=True)
        raise typer.Exit(1)
    rows = run_static_benchmark(
        cases, marker_set, markerset, templates=chosen, levels=level, folds=folds, pins=pins
    )
    typer.echo(f"{len(cases)} statics of {len({c.subject for c in cases})} subjects")
    for name in chosen:
        for lev in level:
            mine = [r for r in rows if r.template == name and r.level == lev]
            if not mine:
                continue
            exact = sum(r.correct for r in mine)
            fixed = sum(r.pins_needed is not None for r in mine)
            typer.echo(
                f"  {name:8s} level {lev}: fully correct {exact}/{len(mine)} "
                f"({100 * exact / len(mine):.1f}%), with up to {pins} pins {fixed}/{len(mine)} "
                f"({100 * fixed / len(mine):.1f}%), median {np.median([r.seconds for r in mine]):.2f} s"
            )
    if csv_out:
        with open(csv_out, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "file",
                    "subject",
                    "level",
                    "template",
                    "correct",
                    "pins_needed",
                    "wrong",
                    "unlabeled",
                    "ghosts_labeled",
                    "seconds",
                ]
            )
            for r in rows:
                writer.writerow(
                    [
                        r.file,
                        r.subject,
                        r.level,
                        r.template,
                        r.correct,
                        r.pins_needed,
                        r.wrong,
                        r.unlabeled,
                        r.ghosts_labeled,
                        r.seconds,
                    ]
                )
        typer.echo(f"wrote {csv_out}")


@app.command("eval-dynamic")
def eval_dynamic(
    corpus: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Folder of labeled trials and their statics."
    ),
    markerset: str = typer.Option("pig_full", help="Marker set the trials are labeled with."),
    level: list[int] = typer.Option([1, 2], help="Synthetic unlabeling level(s): 0, 1 or 2."),
    static: bool = typer.Option(
        True, "--static/--no-static", help="Label with the subject's static (as in the app)."
    ),
    limit: int | None = typer.Option(None, help="Use at most this many trials (evenly spread)."),
    jobs: int = typer.Option(1, help="Trials labeled in parallel."),
    csv_out: Path | None = typer.Option(
        None, "--csv", dir_okay=False, help="Write one row per run."
    ),
) -> None:
    """Benchmark the dynamic auto-labeler on labeled moving trials, unlabeled synthetically.

    Trials whose labels disagree with their own static are skipped (counted, not scored).
    """
    import csv

    from openmotionlabel.eval.dynamic_bench import row_dict, run_dynamic_benchmark, summarize
    from openmotionlabel.io.c3d_header import read_c3d_info

    paths = []
    for path in sorted(corpus.rglob("*.c3d")):
        if _looks_like_static_file(path):
            continue
        try:
            if read_c3d_info(path).as_dict()["markers"] >= 20:
                paths.append(path)
        except (OSError, ValueError):
            continue
    if limit and len(paths) > limit:
        paths = paths[:: len(paths) // limit][:limit]
    if not paths:
        typer.echo("error: no labeled trials found", err=True)
        raise typer.Exit(1)
    rows = run_dynamic_benchmark(paths, markerset, levels=level, use_static=static, jobs=jobs)
    for lev in level:
        s = summarize([r for r in rows if r.level == lev])
        typer.echo(
            f"level {lev}: {s['trials']} trials scored ({s['skipped']} skipped: labels disagree "
            f"with their static; {s['errors']} not usable)\n"
            f"  wrong {100 * s['wrong']:.3f}%, unlabeled {100 * s['unlabeled']:.3f}%, ghosts "
            f"labeled {100 * s['ghosts_labeled']:.2f}%, ID switches {s['switches_per_minute']:.2f}"
            f"/min, trials without a wrong label {s['trials_without_wrong']}/{s['trials']}\n"
            f"  without arm markers: wrong {100 * s['body_wrong']:.3f}%, unlabeled "
            f"{100 * s['body_unlabeled']:.3f}%\n"
            f"  median corrections {s['median_effort']:.0f}, "
            f"{s['seconds_per_1000_frames']:.2f} s per 1000 frames"
        )
    if csv_out:
        with open(csv_out, "w", newline="", encoding="utf-8") as handle:
            records = [row_dict(r) for r in rows]
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            for record in records:
                record["skipped"] = " ".join(record["skipped"])
                writer.writerow(record)
        typer.echo(f"wrote {csv_out}")


@app.command()
def fill(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Labeled C3D trial."),
    output: Path = typer.Option(..., "--out", "-o", dir_okay=False, help="C3D file to write."),
    markerset: str | None = typer.Option(
        None, help="Marker set (default: guessed from the file's labels and declared set)."
    ),
    method: str = typer.Option(
        "auto",
        help="auto (the method expected to be most accurate per gap), spline, woltring, "
        "pattern, rigid or regression.",
    ),
    max_gap: int = typer.Option(50, help="Longest gap to fill (frames)."),
    max_error: float = typer.Option(
        5.0, help="Leave a gap open when its fill is expected to be off by more (mm)."
    ),
    edges: bool = typer.Option(
        False, "--edges", help="Also extrapolate gaps at the start and end of the trial."
    ),
    filter_method: str = typer.Option(
        "none", "--filter", help="Filter the markers: none, butterworth or spline (GCV)."
    ),
    cutoff: float = typer.Option(6.0, help="Butterworth cutoff (Hz)."),
    order: int = typer.Option(2, help="Butterworth order (zero lag doubles it)."),
    drop_unlabeled: bool = typer.Option(
        False, "--drop-unlabeled", help="Leave out unlabeled trajectories."
    ),
    prefixes: str = typer.Option("auto", help="Subject prefixes: auto, none or subject."),
    as_json: bool = typer.Option(False, "--json", help="Print the report as JSON."),
) -> None:
    """Fill the gaps of a labeled trial (and filter it) and write the result.

    Every gap is filled the way expected to be most accurate: each method is tried on
    stretches of the trial where the marker was seen. Gaps whose fill is expected to be off by
    more than --max-error stay open.
    """
    from openmotionlabel.core.commands import CommandRejected, SetFilter
    from openmotionlabel.core.history import History
    from openmotionlabel.core.state import LabelingState
    from openmotionlabel.gapfill.fill import fill_all

    if prefixes not in ("auto", "none", "subject"):
        raise typer.BadParameter("use auto, none or subject", param_hint="--prefixes")
    if method not in ("auto", "spline", "woltring", "pattern", "rigid", "regression"):
        raise typer.BadParameter(
            "use auto, spline, woltring, pattern, rigid or regression", param_hint="--method"
        )
    trial = read_c3d(path)
    key = markerset or _guess_markerset(trial)
    state = LabelingState.from_trial(trial, load_markerset(key).marker_names)
    history = History(state)
    if filter_method != "none":
        try:
            history.execute(SetFilter(filter_method, cutoff, order))
        except CommandRejected as error:
            raise typer.BadParameter(str(error), param_hint="--filter") from error
    result = fill_all(state, method=method, max_length=max_gap, max_error=max_error, edges=edges)
    if result.command is not None:
        history.execute(result.command)
    exported = state.to_trial(unlabeled="drop" if drop_unlabeled else "keep")
    write_c3d(exported, output, prefixes=prefixes)  # type: ignore[arg-type]
    report = result.report
    if as_json:
        typer.echo(
            json.dumps({"file": str(path), "filter": state.recipe.describe(), **report}, indent=2)
        )
        return
    methods = ", ".join(f"{n} {m}" for m, n in sorted(report["methods"].items())) or "none"
    typer.echo(
        f"{path.name}: filled {report['filled']} of {report['gaps']} gaps "
        f"({report['frames']} frames; {methods}) in {report['seconds']:.2f} s; "
        f"{state.recipe.describe()}; wrote {output}"
    )
    for skipped in report["skipped"]:
        first = trial.first_frame
        typer.echo(
            f"  open: {skipped['label']} frames {skipped['f0'] + first}-"
            f"{skipped['f1'] - 1 + first}: {skipped['reason']}"
        )


@app.command("eval-fill")
def eval_fill(
    corpus: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Folder of labeled trials."
    ),
    markerset: str = typer.Option("pig_full", help="Marker set the trials are labeled with."),
    per_trial: int = typer.Option(20, help="Stretches hidden per trial."),
    limit: int | None = typer.Option(None, help="Use at most this many trials (evenly spread)."),
    jobs: int = typer.Option(1, help="Trials run in parallel."),
    csv_out: Path | None = typer.Option(
        None, "--csv", dir_okay=False, help="Write one row per hidden stretch."
    ),
) -> None:
    """Benchmark gap filling: hide stretches of labeled markers (5-50 frames) and compare every
    method's fill with them."""
    import csv

    from openmotionlabel.eval.fill_bench import case_dict, run_fill_benchmark, summarize_fill
    from openmotionlabel.io.c3d_header import read_c3d_info

    paths = []
    for found in sorted(corpus.rglob("*.c3d")):
        if _looks_like_static_file(found):
            continue
        try:
            if read_c3d_info(found).as_dict()["markers"] >= 20:
                paths.append(found)
        except (OSError, ValueError):
            continue
    if limit and len(paths) > limit:
        paths = paths[:: len(paths) // limit][:limit]
    if not paths:
        typer.echo("error: no labeled trials found", err=True)
        raise typer.Exit(1)
    cases = run_fill_benchmark(paths, markerset, per_trial=per_trial, jobs=jobs)
    summary = summarize_fill(cases)
    typer.echo(
        f"{len(paths)} trials, {summary['cases']} hidden stretches "
        f"({summary['errors']} not usable), {1000 * summary['seconds_per_gap']:.0f} ms per gap"
    )
    typer.echo("RMS error (mm), mean / median / 90th percentile, by gap length (frames):")
    for name, row in summary["methods"].items():
        cells = [
            f"{length}: " + (f"{c['mean']:.2f}/{c['median']:.2f}/{c['p90']:.1f}" if c else "-")
            for length, c in row.items()
        ]
        typer.echo(f"  {name:10s} " + "  ".join(cells))
    picked = ", ".join(f"{m} {n}" for m, n in sorted(summary["auto_choices"].items()))
    typer.echo(f"auto picked: {picked}")
    if "estimate" in summary:
        typer.echo(
            f"expected vs actual error: median ratio {summary['estimate']['median_ratio']:.2f}, "
            f"{100 * summary['estimate']['within_2x']:.1f}% within twice the estimate (+0.5 mm)"
        )
    if csv_out:
        with open(csv_out, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            methods = list(summary["methods"])
            writer.writerow(
                ["file", "label", "segment", "length", "choice"]
                + [f"error_{m}" for m in methods]
                + [f"estimate_{m}" for m in methods]
            )
            for case in cases:
                record = case_dict(case)
                writer.writerow(
                    [record["file"], record["label"], record["segment"], record["length"]]
                    + [record["choice"]]
                    + [record["errors"].get(m) for m in methods]
                    + [record["estimates"].get(m) for m in methods]
                )
        typer.echo(f"wrote {csv_out}")


@app.command()
def events(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Labeled C3D trial."),
    output: Path = typer.Option(..., "--out", "-o", dir_okay=False, help="C3D file to write."),
    markerset: str | None = typer.Option(
        None, help="Marker set (default: guessed from the file's labels and declared set)."
    ),
    threshold: float = typer.Option(20.0, help="Force (N) above which a foot is on a plate."),
    min_contact: float = typer.Option(0.1, help="Shortest plate contact (s)."),
    as_json: bool = typer.Option(False, "--json", help="Print the report as JSON."),
) -> None:
    """Detect foot strikes and foot offs and write them into the trial's EVENT group.

    Clean force-plate contacts give their events; the other steps get events from the heel,
    toe and pelvis markers. Foot strikes and foot offs already in the file are replaced;
    other events stay.
    """
    from openmotionlabel.core.commands import CommandRejected, SetEvents
    from openmotionlabel.core.history import History
    from openmotionlabel.core.state import LabelingState
    from openmotionlabel.events import (
        FOOT_OFF,
        FOOT_STRIKE,
        EventOptions,
        detect_events,
        make_event,
    )
    from openmotionlabel.forceplates import compute_force_plates

    trial = read_c3d(path)
    key = markerset or _guess_markerset(trial)
    state = LabelingState.from_trial(trial, load_markerset(key).marker_names)
    positions = state.positions()
    named = {name: positions[:, i] for i, name in enumerate(state.labels)}
    found = detect_events(
        named,
        trial.point_rate,
        trial.n_frames,
        plates=compute_force_plates(trial, threshold=threshold),
        options=EventOptions(threshold=threshold, min_contact=min_contact),
    )
    kept = [e for e in state.events if e.label not in (FOOT_STRIKE, FOOT_OFF)]
    detected = [make_event(trial, e.label, e.context, e.frame) for e in found.events]
    with contextlib.suppress(CommandRejected):  # the file already has exactly these events
        History(state).execute(SetEvents.of(kept + detected, "Detect events"))
    write_c3d(state.to_trial(), output)
    report = found.report()
    if as_json:
        typer.echo(json.dumps({"file": str(path), **report, "kept": len(kept)}, indent=2))
        return
    typer.echo(
        f"{path.name}: {len(found.events)} events ({report['plate']} from force plates, "
        f"{report['markers']} from the markers); kept {len(kept)} other events; wrote {output}"
    )
    for contact in report["contacts"]:
        what = "clean" if contact["clean"] else contact["reason"]
        side = contact["side"] or "no foot"
        typer.echo(f"  plate {contact['plate'] + 1}: {side}, {what}")
    for warning in report["warnings"]:
        typer.echo(f"  warning: {warning}")


@app.command("eval-events")
def eval_events(
    corpus: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Folder of labeled trials with events."
    ),
    threshold: float = typer.Option(20.0, help="Force (N) above which a foot is on a plate."),
    limit: int | None = typer.Option(None, help="Use at most this many trials (evenly spread)."),
    jobs: int = typer.Option(1, help="Trials run in parallel."),
    csv_out: Path | None = typer.Option(
        None, "--csv", dir_okay=False, help="Write one row per trial."
    ),
) -> None:
    """Benchmark event detection: detect the events of labeled trials (ignoring the ones in
    the file) and compare them with the file's events and with the force plates."""
    import csv

    from openmotionlabel.eval.event_bench import (
        event_row_dict,
        run_event_benchmark,
        summarize_events,
    )

    paths = [p for p in sorted(corpus.rglob("*.c3d")) if not _looks_like_static_file(p)]
    if limit and len(paths) > limit:
        paths = paths[:: len(paths) // limit][:limit]
    if not paths:
        typer.echo("error: no trials found", err=True)
        raise typer.Exit(1)
    rows = run_event_benchmark(paths, threshold=threshold, jobs=jobs)
    s = summarize_events(rows)
    typer.echo(
        f"{s['trials']} trials ({s['errors']} not usable), {s['file_events']} events in the files; "
        f"{s['clean']} of {s['contacts']} plate contacts clean; foot side as in the files: "
        f"{100 * s['sides_agree']:.1f}% of {s['sides_checked']}"
    )
    for title, key in (
        ("against the files' events", "vs_file"),
        ("against the force plates", "vs_plates"),
    ):
        typer.echo(f"{title} (frames, ours minus theirs):")
        for name, st in s[key].items():
            if st:
                typer.echo(
                    f"  {name:20s} n={st['n']:5d}  median {st['median']:+.1f}  "
                    f"within 1 frame {100 * st['within_1']:5.1f}%  within 3 {100 * st['within_3']:5.1f}%"
                )
    typer.echo(f"file events not found: {s['missed']}; found but not in the files: {s['extra']}")
    if csv_out:
        with open(csv_out, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            columns = [
                "file",
                "frames",
                "file_events",
                "contacts",
                "clean",
                "plate_events",
                "marker_events",
                "error",
            ]
            writer.writerow(columns)
            for row in rows:
                record = event_row_dict(row)
                writer.writerow([record[name] for name in columns])
        typer.echo(f"wrote {csv_out}")


@pycgm2_app.command("doctor")
def pycgm2_doctor(
    refresh: bool = typer.Option(True, hidden=True),
) -> None:
    """Find pyCGM2, start it, and say what works (or why not and how to set it up)."""
    from openmotionlabel.bridges.pycgm2 import PyCGM2Bridge

    bridge = PyCGM2Bridge()
    try:
        status = bridge.status()
        typer.echo("Looked for pyCGM2 in:")
        for line in status["tried"]:
            typer.echo(f"  - {line}")
        if status["command"]:
            typer.echo(f"Using: {' '.join(status['command'])} ({status['source']})")
        info = status["info"] or {}
        if info:
            typer.echo(f"Python {info.get('python')} on {info.get('platform')}")
            packages = info.get("packages") or {}
            typer.echo(
                "Packages: "
                + ", ".join(f"{name} {version or 'missing'}" for name, version in packages.items())
            )
            btk = info.get("btk") or {}
            if btk.get("implementation") == "ezc3d":
                typer.echo(f"BTK: OpenMotionLabel's layer over ezc3d {btk.get('ezc3d')}")
            elif btk.get("implementation") == "btk":
                typer.echo(f"BTK: BTK {btk.get('version')}")
            if info.get("pycgm2"):
                typer.echo(f"pyCGM2 {info['pycgm2']} at {info.get('pycgm2_path')}")
            for name, data in (info.get("data") or {}).items():
                typer.echo(
                    f"  {name}: {data.get('path')} ({'found' if data.get('exists') else 'missing'})"
                )
            if info.get("path_fixes"):
                typer.echo(
                    f"  Windows-style paths fixed for this system: {', '.join(info['path_fixes'])}"
                )
        if status["available"]:
            tested = "" if status["tested"] else " (not a version the bridge was tested with)"
            typer.echo(f"pyCGM2 is available{tested}.")
            return
        typer.echo(f"pyCGM2 is not available: {status['reason']}")
        typer.echo(status["setup"])
        log = bridge.log_tail(10)
        if log:
            typer.echo("Worker log:\n" + log)
        raise typer.Exit(1)
    finally:
        bridge.close()


@config_app.command("list")
def config_list() -> None:
    """Show every setting, and the settings there are."""
    from openmotionlabel.config import KNOWN_KEYS, config_path, load_config

    values = load_config()
    typer.echo(f"{config_path()}:")
    for key, description in KNOWN_KEYS.items():
        shown = json.dumps(values[key]) if key in values else "(not set)"
        typer.echo(f"  {key} = {shown}   # {description}")
    for key in sorted(set(values) - set(KNOWN_KEYS)):
        typer.echo(f"  {key} = {json.dumps(values[key])}")


@config_app.command("get")
def config_get(key: str = typer.Argument(..., help="Setting name, e.g. pycgm2.python")) -> None:
    """Print one setting."""
    from openmotionlabel.config import get_setting

    value = get_setting(key)
    if value is None:
        raise typer.Exit(1)
    typer.echo(value if isinstance(value, str) else json.dumps(value))


@config_app.command("set")
def config_set(
    key: str = typer.Argument(..., help="Setting name, e.g. pycgm2.python"),
    value: str = typer.Argument(..., help="Its value (JSON for lists and numbers)."),
) -> None:
    """Change one setting."""
    from openmotionlabel.config import KNOWN_KEYS, set_setting

    if key not in KNOWN_KEYS:
        raise typer.BadParameter(
            f"unknown setting (one of {', '.join(KNOWN_KEYS)})", param_hint="key"
        )
    try:
        parsed = json.loads(value)
    except ValueError:
        parsed = value
    set_setting(key, parsed)
    typer.echo(f"{key} = {json.dumps(parsed)}")


@config_app.command("unset")
def config_unset(key: str = typer.Argument(..., help="Setting name")) -> None:
    """Remove one setting."""
    from openmotionlabel.config import unset_setting

    typer.echo(f"{key} removed" if unset_setting(key) else f"{key} was not set")


def _free_port(preferred: int) -> int:
    """``preferred`` if it is free on 127.0.0.1, otherwise a port the system picks."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name != "nt":
            # Like uvicorn's own bind: connections of a server that just stopped (TIME_WAIT)
            # do not make the port busy, so a restarted server keeps its address. (On Windows
            # this option would allow sharing a port that is really in use.)
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            probe.bind(("127.0.0.1", 0))
            return int(probe.getsockname()[1])


def _unix_socket(path: Path) -> tuple[socket.socket, int]:
    """A Unix socket bound at ``path`` that only this user may connect to (mode 0600), and the
    inode of its file, so that only that file is removed at exit. A socket file left by a
    server that is no longer running is replaced; anything else at ``path`` is an error."""

    def refuse(message: str) -> typer.BadParameter:
        return typer.BadParameter(message, param_hint="--uds")

    where = str(path)
    if len(os.fsencode(where)) > 103:  # sun_path holds 104 bytes on macOS, NUL included
        raise refuse("the path is too long for a Unix socket (at most 103 bytes)")
    if path.is_symlink() or path.exists():
        if not stat.S_ISSOCK(path.lstat().st_mode):
            raise refuse(f"{path} exists and is not a socket")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            try:
                probe.connect(where)
            except ConnectionRefusedError:  # nobody listens: left by a server that stopped
                try:
                    path.unlink()
                except OSError as error:
                    raise refuse(f"cannot remove the old socket {path}: {error.strerror}") from error
            except FileNotFoundError:
                pass
            except OSError as error:
                raise refuse(f"cannot use {path}: {error.strerror}") from error
            else:
                raise refuse(f"another server is listening on {path}")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    mask = os.umask(0o177)  # the file is created as 0600: never a moment open to others
    try:
        listener.bind(where)
    except OSError as error:
        listener.close()
        raise refuse(f"cannot create {path}: {error.strerror}") from error
    finally:
        os.umask(mask)
    return listener, path.lstat().st_ino


def _remove_socket(path: Path, inode: int) -> None:
    """Remove the socket file at exit, unless something else has taken its place since."""
    with contextlib.suppress(OSError):
        if path.lstat().st_ino == inode:
            path.unlink()


def _exit_on_sigterm(signum: int, frame: Any) -> None:
    """SIGTERM, which supervisors such as systemd send to stop a service, as a normal exit.
    uvicorn shuts down gracefully, then raises the signal again; with the default action the
    process would end before ``serve`` cleans up (the pyCGM2 worker, the socket file)."""
    raise SystemExit(0)


def _flag_setting(key: str) -> bool:
    """A true/false setting, true when unset: JSON true or false, or the words true/false,
    yes/no, on/off, 1/0."""
    from openmotionlabel.config import get_setting

    value = get_setting(key, True)
    if isinstance(value, bool):
        return value
    word = str(value).strip().lower()
    if word in ("true", "yes", "on", "1"):
        return True
    if word in ("false", "no", "off", "0"):
        return False
    raise typer.BadParameter(f"must be true or false, not {value!r}", param_hint=f"setting {key}")


@app.command()
def example(
    folder: Path = typer.Argument(
        Path("oml-example"), file_okay=False, help="Folder to write the example session into."
    ),
    force: bool = typer.Option(
        False, "--force", help="Overwrite the example files (and their edits) if they exist."
    ),
) -> None:
    """Write a small made-up session to try OpenMotionLabel on: a subject's unlabeled static
    and two unlabeled walking trials (synthetic, no recording involved)."""
    from openmotionlabel.core.project import backup_path_for, log_path_for
    from openmotionlabel.eval.example import EXAMPLE_FILES, SESSION, SUBJECT, write_example

    session = folder / SUBJECT / SESSION
    existing = [session / name for name in EXAMPLE_FILES if (session / name).exists()]
    if existing and not force:
        typer.echo(f"error: {existing[0]} exists (--force overwrites it)", err=True)
        raise typer.Exit(1)
    for path in existing:  # edits and backups of the old files no longer apply
        log_path_for(path).unlink(missing_ok=True)
        backup_path_for(path).unlink(missing_ok=True)
    for path in write_example(folder):
        typer.echo(f"wrote {path}")
    root = str(folder) if " " not in str(folder) else f'"{folder}"'
    typer.echo(
        f"\nNext: oml serve --root {root}\n"
        f"Open {SUBJECT}/{SESSION}, auto-label the static and save it, then auto-label the "
        "walking trials, fill their gaps, detect their events and save them."
    )


@app.command()
def serve(
    root: Path = typer.Option(
        Path("."),
        "--root",
        "-r",
        exists=True,
        file_okay=False,
        help="Folder with C3D files; the UI cannot leave it.",
    ),
    port: int | None = typer.Option(
        None, help="Port on 127.0.0.1 (default 8765; another one is chosen if it is busy)."
    ),
    uds: Path | None = typer.Option(
        None,
        "--uds",
        dir_okay=False,
        help="Listen on this Unix socket instead of a port, for a reverse proxy on the same "
        "computer. Only this user may connect, and no browser is opened. Not on Windows.",
    ),
    browser: bool = typer.Option(
        True, "--browser/--no-browser", help="Open the UI in the default browser."
    ),
    token: str | None = typer.Option(
        None,
        envvar="OML_TOKEN",
        help="Fixed access token, e.g. to keep a tunnel's link across restarts (default: random).",
    ),
    public_hosts: list[str] = typer.Option(
        [],
        "--public-host",
        help="Also answer for this host name, the one a tunnel such as Cloudflare Tunnel forwards "
        "to this port (repeat it for several; default: the server.public_hosts setting).",
    ),
    max_upload_mb: float | None = typer.Option(
        None,
        "--max-upload-mb",
        help="Largest C3D file an upload may send, in MB (default 100: Cloudflare's limit).",
    ),
) -> None:
    """Start the browser UI on this computer (http://127.0.0.1 and a tunnel's host names, or a
    Unix socket behind a reverse proxy)."""
    import uvicorn

    from openmotionlabel.config import get_setting
    from openmotionlabel.server import Session, create_app
    from openmotionlabel.server.app import frame_ancestor, public_host
    from openmotionlabel.server.uploads import DEFAULT_MAX_BYTES

    if uds is not None:
        if os.name == "nt" or not hasattr(socket, "AF_UNIX"):
            raise typer.BadParameter("Unix sockets are not available on Windows", param_hint="--uds")
        if port is not None:
            raise typer.BadParameter("give a port or a socket, not both", param_hint="--port")
    generated = token is None
    token = token or secrets.token_urlsafe(24)
    if not public_hosts:
        configured = get_setting("server.public_hosts", [])
        public_hosts = [configured] if isinstance(configured, str) else list(configured or [])
    hosts = [h for h in dict.fromkeys(public_host(str(h)) for h in public_hosts) if h]
    if max_upload_mb is None:
        max_upload_mb = float(get_setting("server.max_upload_mb", DEFAULT_MAX_BYTES / 1e6))
    if max_upload_mb <= 0:
        raise typer.BadParameter("must be more than 0", param_hint="--max-upload-mb")
    uploads, pycgm2 = _flag_setting("server.uploads"), _flag_setting("pycgm2.enabled")
    framing = get_setting("server.frame_ancestors", [])
    try:
        ancestors = [
            frame_ancestor(str(a))
            for a in ([framing] if isinstance(framing, str) else list(framing or []))
        ]
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="setting server.frame_ancestors") from error
    listener: socket.socket | None = None
    socket_file: tuple[Path, int] | None = None
    tcp_port = 0
    if uds is not None:
        listener, inode = _unix_socket(uds)
        socket_file = (uds, inode)
    else:
        tcp_port = _free_port(port or 8765)
    url = f"http://127.0.0.1:{tcp_port}/?token={token}"
    session = Session(root)
    previous_sigterm = (
        signal.signal(signal.SIGTERM, _exit_on_sigterm)
        if threading.current_thread() is threading.main_thread()
        else None
    )
    try:
        application = create_app(
            session,
            token,
            public_hosts=hosts,
            max_upload_bytes=int(max_upload_mb * 1e6),
            uploads=uploads,
            pycgm2=pycgm2,
            frame_ancestors=ancestors,
        )
        typer.echo(f"OpenMotionLabel {__version__}: data folder {root.resolve()}")
        off = [name for name, on in (("uploads", uploads), ("pyCGM2", pycgm2)) if not on]
        if off:
            typer.echo("Turned off in the settings: " + ", ".join(off))
        if ancestors:
            typer.echo("May be shown in frames by: " + " ".join(ancestors))
        if listener is not None:
            # The token is shown only if it was made here: a supervisor that set OML_TOKEN
            # can then keep these lines in its logs.
            typer.echo(f"Listening on the Unix socket {uds}   (Ctrl+C to stop)")
            if hosts:
                typer.echo("Also answers for: " + ", ".join(hosts))
            if generated:
                typer.echo(f"Token (a proxy sends it as Authorization: Bearer …): {token}")
            config = uvicorn.Config(application, log_level="warning")
            uvicorn.Server(config).run(sockets=[listener])
        else:
            typer.echo(f"Open {url}   (Ctrl+C to stop)")
            for host in hosts:
                typer.echo(f"Through the tunnel: https://{host}/?token={token}")
            if hosts:
                what = "read, change and upload" if uploads else "read and change"
                typer.echo(
                    f"Anyone with that link can {what} trials in this data folder: put "
                    "Cloudflare Access (or another login) in front of the tunnel (see the README)."
                )
            if browser:
                threading.Timer(1.0, webbrowser.open, args=(url,)).start()
            uvicorn.run(application, host="127.0.0.1", port=tcp_port, log_level="warning")
    finally:
        session.shutdown()  # stop the pyCGM2 worker, if it was started
        if listener is not None:
            listener.close()
        if socket_file is not None:
            _remove_socket(*socket_file)
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)
