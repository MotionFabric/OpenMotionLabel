"""Benchmark of the static auto-labeler on labeled static trials.

Every labeled static is unlabeled synthetically (:func:`~openmotionlabel.eval.synth.unlabel`),
auto-labeled and compared with the truth. A trial is *fully correct* when every marker sample is
labeled with the right name and no ghost got a label. If it is not, up to ``pins`` corrections
are simulated: the cluster with the most wrong samples is pinned to its true marker and the
trial is labeled again.

With ``template="learned"`` the template is learned from the other subjects only
(``folds``-fold cross-validation by subject), so no trial is labeled with a template that saw it.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from openmotionlabel.core.history import History
from openmotionlabel.core.state import LabelingState
from openmotionlabel.eval.metrics import evaluate, predicted_from_state
from openmotionlabel.eval.synth import SynthConfig, unlabel
from openmotionlabel.io.c3d_io import Trial, read_c3d
from openmotionlabel.io.processing_params import processing_parameters, subject_height
from openmotionlabel.labeling.static_label import autolabel_static
from openmotionlabel.labeling.template import (
    StaticSample,
    StaticTemplate,
    complete_template,
    default_template,
    learn_template,
    static_sample,
)
from openmotionlabel.markerset.schema import MarkerSet

__all__ = ["StaticCase", "StaticRow", "run_static_benchmark", "subject_of"]

_SUBJECT = re.compile(r"^[A-Za-z]{2,4}\d{2,4}$")


def subject_of(path: Path) -> str:
    """The subject a file belongs to: the nearest folder named like a subject code
    (2 to 4 letters, then 2 to 4 digits: ``SUBJ07``), else the stem."""
    for part in reversed(path.parent.parts):
        if _SUBJECT.match(part):
            return part
    return path.stem


@dataclass
class StaticCase:
    path: Path
    subject: str
    trial: Trial
    sample: StaticSample


@dataclass
class StaticRow:
    file: str
    subject: str
    level: int
    template: str
    correct: bool
    pins_needed: int | None
    """Pins after which the trial was fully correct (0 = none needed), None if never."""
    wrong: int
    unlabeled: int
    ghosts_labeled: int
    seconds: float
    warnings: list[str] = field(default_factory=list)


def load_cases(
    paths: Iterable[Path], markerset: MarkerSet, *, min_markers: int = 20
) -> list[StaticCase]:
    cases = []
    for path in paths:
        try:
            trial = read_c3d(path)
        except (OSError, ValueError, RuntimeError):
            continue
        sample = static_sample(trial, markerset, path.name)
        if sample is None or len(sample.positions) < min_markers:
            continue
        cases.append(StaticCase(path, subject_of(path), trial, sample))
    return cases


def _one(
    case: StaticCase,
    markerset: MarkerSet,
    template: StaticTemplate,
    level: int,
    pins: int,
    seed: int,
    label: str,
) -> StaticRow:
    markers = [n for n in template.markers if n in case.trial.labels]
    synthetic = unlabel(case.trial, SynthConfig.for_level(level, seed=seed), markers=markers)
    height = subject_height(processing_parameters(case.trial))
    extra: dict[int, str] = {}
    needed: int | None = None
    started = time.perf_counter()
    for attempt in range(pins + 1):
        state = LabelingState.from_trial(synthetic.trial, markerset.marker_names)
        result = autolabel_static(
            state, markerset, template, mode="relabel", height=height, extra_pins=extra
        )
        History(state).execute(result.command)
        predicted = predicted_from_state(state)
        m = evaluate(
            predicted,
            synthetic.truth,
            point_rate=case.trial.point_rate,
            predicted_names=state.labels.names,
            truth_names=synthetic.label_names,
        )
        if attempt == 0:
            first, warnings = m, list(result.report["warnings"])
        if m.wrong == 0 and m.unlabeled == 0 and m.ghosts_labeled == 0:
            needed = attempt
            break
        if attempt == pins:
            break
        # Pin the cluster with the most wrong (or missing) samples to its true marker.
        member = result.consensus.member
        names = state.labels.names
        truth = synthetic.truth[:, state.channels]
        pred = predicted[:, state.channels]
        bad = np.zeros(result.consensus.n_clusters)
        true_of: dict[int, str] = {}
        for k in range(result.consensus.n_clusters):
            mine = member == k
            values = truth[mine]
            real = values[values >= 0]
            if not real.size:
                continue
            true_name = synthetic.label_names[int(np.bincount(real).argmax())]
            true_of[k] = true_name
            got = pred[mine]
            bad[k] = sum(1 for g in got.tolist() if g < 0 or names[g] != true_name)
        candidates = [
            k for k in np.argsort(-bad).tolist() if bad[k] > 0 and k in true_of and k not in extra
        ]
        if not candidates:
            break
        extra[candidates[0]] = true_of[candidates[0]]
    return StaticRow(
        file=case.path.name,
        subject=case.subject,
        level=level,
        template=label,
        correct=needed == 0,
        pins_needed=needed,
        wrong=first.wrong,
        unlabeled=first.unlabeled,
        ghosts_labeled=first.ghosts_labeled,
        seconds=round(time.perf_counter() - started, 3),
        warnings=warnings,
    )


def run_static_benchmark(
    cases: Sequence[StaticCase],
    markerset: MarkerSet,
    key: str,
    *,
    templates: Sequence[Literal["default", "learned"]] = ("default", "learned"),
    levels: Sequence[int] = (1, 2),
    folds: int = 2,
    pins: int = 2,
    progress: Callable[[int, int], None] | None = None,
) -> list[StaticRow]:
    subjects = sorted({c.subject for c in cases})
    fold_of = {s: i % folds for i, s in enumerate(subjects)}
    learned: dict[int, StaticTemplate] = {}
    if "learned" in templates:
        for f in range(folds):
            training = [c.sample for c in cases if fold_of[c.subject] != f]
            learned[f] = learn_template(training, markerset, key=key)
    fallback = default_template(markerset, key)
    full = default_template(markerset, key, include_optional=True)
    rows: list[StaticRow] = []
    total = len(cases) * len(levels) * len(templates)
    done = 0
    for i, case in enumerate(cases):
        for level in levels:
            for name in templates:
                template = (
                    complete_template(learned[fold_of[case.subject]], full, markerset)
                    if name == "learned"
                    else fallback
                )
                rows.append(_one(case, markerset, template, level, pins, seed=i, label=name))
                done += 1
                if progress:
                    progress(done, total)
    return rows
