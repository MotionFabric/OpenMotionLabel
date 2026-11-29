"""Benchmark of the dynamic auto-labeler on labeled moving trials.

Every labeled trial is unlabeled synthetically (:func:`~openmotionlabel.eval.synth.unlabel`),
auto-labeled with the subject's static from the same session (found next to the trial, as in
the app) and compared with the truth.

A clinical archive's labels are not all right, and the labeler follows the subject's static.
So a trial whose labels disagree with its own static (a marker on the other side of the
pelvis, a distance inside a rigid cluster far from the static's) is not scored: it is counted
as *skipped*, with the markers concerned. Wrist markers labeled the other way round than in
the static (common in archives: nothing in a gait model depends on them) are left out of the
score of their trial.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from openmotionlabel.core.history import History
from openmotionlabel.core.state import LabelingState
from openmotionlabel.eval.metrics import evaluate, map_labels, predicted_from_state
from openmotionlabel.eval.static_bench import subject_of
from openmotionlabel.eval.synth import SynthConfig, unlabel
from openmotionlabel.io.c3d_io import ChannelKind, Trial, read_c3d
from openmotionlabel.labeling.autolabel import autolabel, find_subject_static, subject_names
from openmotionlabel.labeling.dynamic_label import _kabsch_predict
from openmotionlabel.labeling.static_label import STATIC_SPEED, typical_speed
from openmotionlabel.labeling.subject import SubjectModel, pelvis_axes, to_pelvis_frame
from openmotionlabel.labeling.template import ARM_MARKERS
from openmotionlabel.markerset.schema import MarkerSet, load_markerset

__all__ = ["DynamicRow", "disagreements", "row_dict", "run_dynamic_benchmark", "summarize"]


@dataclass
class DynamicRow:
    file: str
    subject: str
    level: int
    static: str | None
    skipped: list[str] = field(default_factory=list)
    """Markers whose labels disagree with the static (the trial is then not scored)."""
    frames: int = 0
    seconds: float = 0.0
    real: int = 0
    labeled: int = 0
    wrong: int = 0
    unlabeled: int = 0
    ghosts: int = 0
    ghosts_labeled: int = 0
    switches: int = 0
    label_minutes: float = 0.0
    effort: int = 0
    body_real: int = 0
    """The same without arm markers (UPA, ELB, FRM, WRA, WRB, FIN)."""
    body_wrong: int = 0
    body_unlabeled: int = 0
    error: str = ""


def _median_distance(pos: np.ndarray, a: int, b: int) -> float:
    d = np.linalg.norm(pos[:, a] - pos[:, b], axis=1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) > 10 else float("nan")


def disagreements(trial: Trial, model: SubjectModel, markerset: MarkerSet) -> list[str]:
    """Markers of ``trial`` whose labels disagree with the subject's static (``model``): on
    the other side of the pelvis, a distance inside a rigid (non-arm) cluster more than
    15 mm (8%) off, more than 25 mm from where the rest of its cluster puts it, or a wrist pair
    the other way round (distances to the elbow)."""
    index = {n: j for j, n in enumerate(model.markers)}
    pos = np.full((trial.n_frames, len(model.markers), 3), np.nan)
    for c in trial.channels_of(ChannelKind.MARKER).tolist():
        name = markerset.resolve(trial.labels[c])
        if name in index:
            pos[:, index[name]] = trial.points[:, c]
    bad: set[str] = set()
    axis, origin = pelvis_axes(pos, model.pelvis_pairs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        place = np.nanmedian(to_pelvis_frame(pos, axis[:, None], origin[:, None]), axis=0)
    static = model.frame_position
    for j, name in enumerate(model.markers):
        if np.isfinite(place[j]).all() and np.isfinite(static[j]).all():
            here, there = place[j, 1], static[j, 1]
            if abs(here) > 60 and abs(there) > 60 and np.sign(here) != np.sign(there):
                bad.add(name)
    arm = {j for j, n in enumerate(model.markers) if n[1:] in ARM_MARKERS or n[1:] == "SHO"}
    distance = {}
    for (a, b), d in zip(model.pairs.tolist(), model.pair_dist.tolist(), strict=True):
        distance[(a, b)] = distance[(b, a)] = d
        if a in arm or b in arm:
            continue
        found = _median_distance(pos, a, b)
        if np.isfinite(found) and abs(found - d) > max(15.0, 0.08 * d):
            bad.update((model.markers[a], model.markers[b]))
    # Markers away from where their rigid cluster (pelvis, head, thorax) puts them.
    for idx, shape in zip(model.clusters, model.shapes, strict=True):
        rows = [
            r for r, j in enumerate(idx.tolist()) if j not in arm and np.isfinite(shape[r]).all()
        ]
        if len(rows) < 4:
            continue
        for r in rows:
            mates = [q for q in rows if q != r]
            where, _ = _kabsch_predict(shape[mates], shape[r], pos[:, idx[mates]], 0.0)
            off = np.linalg.norm(where - pos[:, idx[r]], axis=1)
            off = off[np.isfinite(off)]
            if len(off) >= 3 and float(np.median(off)) > 25.0:
                bad.add(model.markers[int(idx[r])])
            # Another marker's trajectory where this one belongs: the two are mixed up.
            near = np.linalg.norm(pos - where[:, None], axis=2)  # (F, M)
            for j in np.flatnonzero(np.isfinite(near).sum(0) >= 50).tolist():
                if j != int(idx[r]) and float(np.nanmedian(near[:, j])) < 15.0:
                    bad.update((model.markers[int(idx[r])], model.markers[j]))
    for side in "LR":
        names = [side + n for n in ("WRA", "WRB", "ELB")]
        if not all(n in index for n in names):
            continue
        a, b, e = (index[n] for n in names)
        if (e, a) not in distance or (e, b) not in distance:
            continue
        here = (_median_distance(pos, e, a), _median_distance(pos, e, b))
        there = (distance[(e, a)], distance[(e, b)])
        if np.isfinite(here).all() and abs(there[0] - there[1]) >= 8.0:
            same = abs(here[0] - there[0]) + abs(here[1] - there[1])
            swapped = abs(here[0] - there[1]) + abs(here[1] - there[0])
            if swapped + 5.0 < same:
                bad.update((names[0], names[1]))
    return sorted(bad)


def _one(task: tuple[str, str, int, bool, int]) -> DynamicRow:
    path_text, key, level, use_static, seed = task
    path = Path(path_text)
    markerset = load_markerset(key)
    row = DynamicRow(path.name, subject_of(path), level, None)
    warnings.simplefilter("ignore")
    try:
        trial = read_c3d(path)
        if typical_speed(trial.points, trial.point_rate) <= STATIC_SPEED:
            row.error = "a static trial"
            return row
        subject = find_subject_static(path, markerset, subjects=subject_names(trial))
        unscored: list[str] = []
        if subject is not None:
            row.static = subject.path.name
            disagree = disagreements(trial, subject.model, markerset)
            unscored = [n for n in disagree if n[1:] in ("WRA", "WRB")]
            row.skipped = [n for n in disagree if n not in unscored]
            if row.skipped:
                return row
        if use_static and subject is None:
            row.error = "no labeled static found"
            return row
        names = markerset.marker_names
        keep = [n for n in names if n in trial.labels]
        synthetic = unlabel(trial, SynthConfig.for_level(level, seed=seed), markers=keep)
        state = LabelingState.from_trial(synthetic.trial, names)
        started = time.perf_counter()
        result = autolabel(
            state,
            markerset,
            key,
            mode="relabel",
            static=subject.path if (use_static and subject is not None) else None,
            search=False,
        )
        row.seconds = time.perf_counter() - started
        History(state).execute(result.command)
        predicted = predicted_from_state(state)
        if unscored:  # wrist markers the trial labels the other way round than its static
            gone = np.isin(
                synthetic.truth,
                [synthetic.label_names.index(n) for n in unscored if n in synthetic.label_names],
            )
            synthetic.truth[gone] = -1
            predicted[gone] = -1
        m = evaluate(
            predicted,
            synthetic.truth,
            point_rate=trial.point_rate,
            predicted_names=state.labels.names,
            truth_names=synthetic.label_names,
        )
        row.frames = trial.n_frames
        row.real, row.labeled, row.wrong = m.real_samples, m.labeled_real, m.wrong
        row.unlabeled, row.ghosts, row.ghosts_labeled = (
            m.unlabeled,
            m.ghost_samples,
            m.ghosts_labeled,
        )
        row.switches, row.label_minutes, row.effort = m.id_switches, m.label_minutes, m.edit_effort
        arm = [i for i, n in enumerate(synthetic.label_names) if n[1:] in ARM_MARKERS]
        mapped = map_labels(predicted, state.labels.names, synthetic.label_names)
        body = (synthetic.truth >= 0) & ~np.isin(synthetic.truth, arm)
        row.body_real = int(body.sum())
        row.body_wrong = int((body & (mapped >= 0) & (mapped != synthetic.truth)).sum())
        row.body_unlabeled = int((body & (mapped < 0)).sum())
    except Exception as error:  # one bad file must not stop a long benchmark
        row.error = f"{type(error).__name__}: {error}"
    return row


def run_dynamic_benchmark(
    paths: Iterable[Path],
    key: str,
    *,
    levels: Sequence[int] = (1, 2),
    use_static: bool = True,
    jobs: int = 1,
    seed: int = 1,
    progress: Callable[[DynamicRow], None] | None = None,
) -> list[DynamicRow]:
    """Run every trial at every level; ``jobs`` > 1 runs trials in parallel processes."""
    tasks = [(str(p), key, lev, use_static, seed) for lev in levels for p in paths]
    rows: list[DynamicRow] = []
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for row in pool.map(_one, tasks):
                rows.append(row)
                if progress:
                    progress(row)
    else:
        for task in tasks:
            row = _one(task)
            rows.append(row)
            if progress:
                progress(row)
    return rows


def summarize(rows: Sequence[DynamicRow]) -> dict[str, Any]:
    """Pooled rates of the scored rows (not skipped, no error)."""
    scored = [r for r in rows if not r.skipped and not r.error]
    real = sum(r.real for r in scored)
    labeled = sum(r.labeled for r in scored)
    ghosts = sum(r.ghosts for r in scored)
    minutes = sum(r.label_minutes for r in scored)
    body = sum(r.body_real for r in scored)
    frames = sum(r.frames for r in scored)
    return {
        "trials": len(scored),
        "skipped": sum(1 for r in rows if r.skipped),
        "errors": sum(1 for r in rows if r.error),
        "wrong": sum(r.wrong for r in scored) / labeled if labeled else 0.0,
        "unlabeled": sum(r.unlabeled for r in scored) / real if real else 0.0,
        "ghosts_labeled": sum(r.ghosts_labeled for r in scored) / ghosts if ghosts else 0.0,
        "switches_per_minute": sum(r.switches for r in scored) / minutes if minutes else 0.0,
        "body_wrong": sum(r.body_wrong for r in scored) / body if body else 0.0,
        "body_unlabeled": sum(r.body_unlabeled for r in scored) / body if body else 0.0,
        "trials_without_wrong": sum(r.wrong == 0 for r in scored),
        "median_effort": float(np.median([r.effort for r in scored])) if scored else 0.0,
        "seconds_per_1000_frames": 1000 * sum(r.seconds for r in scored) / frames
        if frames
        else 0.0,
    }


def row_dict(row: DynamicRow) -> dict[str, Any]:
    return asdict(row)
