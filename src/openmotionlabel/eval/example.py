"""A small made-up session to try OpenMotionLabel on (``oml example``).

One subject's static and two walking trials, unlabeled, as an optical system delivers them
before labeling: trajectories named ``*0``, ``*1``, ... with gaps, pieces of two markers joined
into one trajectory, and a few ghost markers. The subject is synthetic (made from the default
Plug-in Gait template), so the files can be shared, regenerated and used in screenshots; no
recording is involved.

    <folder>/S01/M0/S01 Cal 01.c3d   the static
    <folder>/S01/M0/walk01.c3d       walking towards +x
    <folder>/S01/M0/walk02.c3d       walking back
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from openmotionlabel.eval.bodies import synthetic_static, synthetic_walk
from openmotionlabel.eval.synth import SynthConfig, SynthResult, unlabel
from openmotionlabel.io.c3d_io import Trial, write_c3d
from openmotionlabel.labeling import default_template
from openmotionlabel.markerset import load_markerset

__all__ = ["EXAMPLE_FILES", "MEASUREMENTS", "ExampleTrial", "example_trials", "write_example"]

SUBJECT = "S01"
SESSION = "M0"
MARKERSET = "pig_full"
MEASUREMENTS: dict[str, float] = {
    "Bodymass": 72.0,
    "Height": 1750.0,
    "LeftLegLength": 905.0,
    "RightLegLength": 900.0,
    "LeftKneeWidth": 105.0,
    "RightKneeWidth": 104.0,
    "LeftAnkleWidth": 70.0,
    "RightAnkleWidth": 71.0,
}
"""The subject's measurements, in each file's PROCESSING group (as Vicon Nexus stores them)."""
EXAMPLE_FILES = ("S01 Cal 01.c3d", "walk01.c3d", "walk02.c3d")
_SEED = 7
"""One made-up subject: the same seed gives the same marker placement in every trial."""


@dataclass
class ExampleTrial:
    name: str
    labeled: Trial
    """The trial as made, every marker labeled (the ground truth)."""
    unlabeled: SynthResult
    """What ``oml example`` writes, with the true marker of every sample."""


def example_trials() -> list[ExampleTrial]:
    """The example session's trials, in memory."""
    markerset = load_markerset(MARKERSET)
    template = default_template(markerset, MARKERSET)
    segments = {m.name: m.segment or m.name for m in markerset.markers}
    body = {
        "height": MEASUREMENTS["Height"],
        "subject_spread": 0.007,
        "segments": segments,
        "seed": _SEED,
    }
    static = synthetic_static(template, heading=0.0, frames=150, **body)  # type: ignore[arg-type]
    walks = [
        synthetic_walk(template, heading=0.0, position=(-2400.0, -150.0), **body),  # type: ignore[arg-type]
        synthetic_walk(
            template,
            heading=180.0,
            position=(2400.0, 150.0),
            speed=1.1,
            **body,  # type: ignore[arg-type]
        ),
    ]
    out = []
    for k, (name, trial) in enumerate(zip(EXAMPLE_FILES, [static, *walks], strict=True)):
        trial.parameters["PROCESSING"] = {key: [value] for key, value in MEASUREMENTS.items()}
        trial.subject_names = [SUBJECT]
        # A static is short and still, so every marker is usually seen throughout (pyCGM2
        # refuses to calibrate on a static with gaps); the walking trials get gaps.
        extra = {"gap_rate": 0.0} if k == 0 else {}
        config = SynthConfig.for_level(1, seed=100 + k, **extra)
        out.append(ExampleTrial(name, trial, unlabel(trial, config)))
    return out


def write_example(folder: str | Path) -> list[Path]:
    """Write the example session into ``folder`` (created if needed); the files written."""
    session = Path(folder) / SUBJECT / SESSION
    session.mkdir(parents=True, exist_ok=True)
    return [
        write_c3d(trial.unlabeled.trial, session / trial.name, prefixes="none")
        for trial in example_trials()
    ]
