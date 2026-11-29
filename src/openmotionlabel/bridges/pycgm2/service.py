"""pyCGM2 work on OpenMotionLabel trials: CGM checks, Kalman and PCA gap fills, events.

Trials go to pyCGM2 as C3D files in a folder of their own (labeled markers only, no
subject prefixes, so BTK reads them), and its results come back the same way. What pyCGM2
computes becomes ordinary OpenMotionLabel edits (:class:`~openmotionlabel.core.commands.
FillGaps`, :class:`~openmotionlabel.core.commands.SetEvents`), one undo step each.
"""

from __future__ import annotations

import atexit
import math
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from openmotionlabel.bridges.pycgm2.client import PyCGM2Bridge
from openmotionlabel.core.commands import FillGaps
from openmotionlabel.core.project import ProjectLog, find_source, log_path_for, replay
from openmotionlabel.core.state import LabelingState
from openmotionlabel.events import FOOT_OFF, FOOT_STRIKE
from openmotionlabel.filters import runs
from openmotionlabel.io.c3d_io import ChannelKind, Event, Trial, read_c3d, write_c3d
from openmotionlabel.io.mkr_mp import read_mp
from openmotionlabel.io.processing_params import anthropometrics, processing_parameters
from openmotionlabel.io.vsk import read_vsk
from openmotionlabel.markerset.schema import MarkerSet

__all__ = [
    "OPTIONAL_MP",
    "REQUIRED_MP",
    "CGMSession",
    "labeled_trial",
    "session_measurements",
    "subject_mp",
]

REQUIRED_MP = (
    "Bodymass",
    "Height",
    "LeftLegLength",
    "RightLegLength",
    "LeftKneeWidth",
    "RightKneeWidth",
    "LeftAnkleWidth",
    "RightAnkleWidth",
    "LeftSoleDelta",
    "RightSoleDelta",
    "LeftShoulderOffset",
    "RightShoulderOffset",
    "LeftElbowWidth",
    "LeftWristWidth",
    "LeftHandThickness",
    "RightElbowWidth",
    "RightWristWidth",
    "RightHandThickness",
)
"""Subject measurements pyCGM2 requires (its ``required_mp``)."""
OPTIONAL_MP = (
    "InterAsisDistance",
    "LeftAsisTrocanterDistance",
    "RightAsisTrocanterDistance",
    "LeftTibialTorsion",
    "LeftThighRotation",
    "LeftShankRotation",
    "RightTibialTorsion",
    "RightThighRotation",
    "RightShankRotation",
)
"""Measurements pyCGM2 uses when given (its ``optional_mp``; 0 means "compute it")."""


def subject_mp(values: Mapping[str, float]) -> dict[str, dict[str, float]]:
    """pyCGM2's ``required_mp`` and ``optional_mp`` from canonical measurements."""
    return {
        "required": {k: float(values.get(k, 0.0)) for k in REQUIRED_MP},
        "optional": {k: float(values.get(k, 0.0)) for k in OPTIONAL_MP},
    }


def session_measurements(
    given: Mapping[str, float], *, static: Trial | None, trial_path: Path | None
) -> dict[str, float]:
    """The subject's measurements for pyCGM2: those ``given`` (the trial's own, possibly
    edited), completed from the static's PROCESSING group and from VSK or MP files in the
    trial's folder or the one above it."""
    found: dict[str, float] = {}
    if trial_path is not None:
        for folder in (trial_path.parent.parent, trial_path.parent):
            for path in sorted(folder.glob("*.vsk")) + sorted(folder.glob("*.mp")):
                try:
                    raw = read_vsk(path).parameters if path.suffix == ".vsk" else read_mp(path)
                except (OSError, ValueError):
                    continue
                found.update(anthropometrics(raw))
    if static is not None:
        found.update(anthropometrics(processing_parameters(static)))
    found.update({k: v for k, v in given.items() if v})
    return found


def labeled_trial(path: Path, markerset: MarkerSet) -> Trial:
    """A trial as labeled: from its edit log when it was labeled here, else the file itself."""
    log = log_path_for(path)
    if log.is_file():
        try:
            project = ProjectLog.read(log)
            source = find_source(project, log)
            trial = read_c3d(source)
            state = LabelingState.from_trial(
                trial, markerset.marker_names, keep_file_labels=project.keep_file_labels
            )
            replay(project, state)
            return state.to_trial(unlabeled="drop", model_outputs="drop", filtered=False)
        except (OSError, ValueError, KeyError, FileNotFoundError):
            pass
    return read_c3d(path)


def _markers_only(trial: Trial) -> Trial:
    keep = trial.channels_of(ChannelKind.MARKER)
    return trial.replace_points(
        trial.points[:, keep],
        [trial.labels[c] for c in keep.tolist()],
        residuals=trial.residuals[:, keep],
        camera_masks=trial.camera_masks[:, keep],
        descriptions=[trial.descriptions[c] for c in keep.tolist()],
        kinds=trial.kinds[keep],
    )


class CGMSession:
    """pyCGM2 work for one OpenMotionLabel process, in a folder both sides can read."""

    def __init__(self, bridge: PyCGM2Bridge) -> None:
        self.bridge = bridge
        self.folder = Path(tempfile.mkdtemp(prefix="oml-pycgm2-"))
        atexit.register(shutil.rmtree, self.folder, True)  # also when close() is never called

    def close(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)

    def _send(self, trial: Trial, name: str) -> str:
        write_c3d(_markers_only(trial), self.folder / name, prefixes="none")
        return name

    # ------------------------------------------------------------------ CGM

    def check(
        self,
        trial: Trial,
        *,
        static: Trial | None,
        model: str = "CGM1.1",
        mp: Mapping[str, float] | None = None,
        moving: bool = True,
    ) -> dict[str, Any]:
        """Calibrate ``model`` on the static (``trial`` itself when it is the static) and fit
        it to ``trial``; what pyCGM2 reported, and the range of each model output."""
        static_name = self._send(static if static is not None else trial, "static.c3d")
        calibration = self.bridge.call(
            "calibrate",
            {
                "model": model,
                "folder": str(self.folder),
                "static": static_name,
                "mp": subject_mp(mp or {}),
            },
        )
        report: dict[str, Any] = {
            "model": model,
            "calibration": {
                "anomalies": calibration.get("anomalies"),
                "errors": list(calibration.get("errors") or []),
            },
            "fit": None,
            "outputs": [],
        }
        try:
            if moving:
                trial_name = self._send(trial, "trial.c3d")
                fit = self.bridge.call(
                    "fit",
                    {
                        "model_id": calibration["model_id"],
                        "folder": str(self.folder),
                        "trial": trial_name,
                    },
                )
                report["fit"] = {
                    "anomalies": fit.get("anomalies"),
                    "errors": list(fit.get("errors") or []),
                }
                report["outputs"] = _output_ranges(read_c3d(fit["output"]))
            else:
                report["outputs"] = _output_ranges(read_c3d(calibration["output"]))
        finally:
            self.bridge.call("forget", {"model_id": calibration.get("model_id", "")})
        return report

    # ------------------------------------------------------------------ gap filling

    def fill(self, state: LabelingState, method: str) -> FillGaps | None:
        """Every open gap filled by pyCGM2 (``kalman``: Burke 2016; ``pca``: Gløersen 2016), as
        one command; None when pyCGM2 filled nothing."""
        trial = state.to_trial(unlabeled="drop", model_outputs="drop", filtered=False)
        name = self._send(trial, "gaps.c3d")
        result = self.bridge.call(
            "gapfill", {"folder": str(self.folder), "trial": name, "method": method}
        )
        filled = read_c3d(result["output"])
        positions = state.positions(fills=True)
        labels, starts, stops, values = [], [], [], []
        for c, label in enumerate(filled.labels):
            label_id = state.labels.get(label)
            if label_id is None or filled.kinds[c] != ChannelKind.MARKER:
                continue
            open_ = np.isnan(positions[:, label_id, 0]) & ~np.isnan(filled.points[:, c, 0])
            for f0, f1 in runs(open_):
                labels.append(label)
                starts.append(f0)
                stops.append(f1)
                values.append(np.round(filled.points[f0:f1, c].astype(np.float64), 3).ravel())
        if not labels:
            return None
        return FillGaps(
            label=tuple(labels),
            f0=tuple(starts),
            f1=tuple(stops),
            xyz=tuple(float(v) for v in np.concatenate(values)),
            method=(method,) * len(labels),
            description=f"Fill {len(labels)} gap{'s' if len(labels) != 1 else ''} ({method}, pyCGM2)",
        )

    # ------------------------------------------------------------------ events

    def events(self, trial: Trial, method: str) -> list[Event]:
        """Foot strikes and foot offs from one of pyCGM2's detectors."""
        name = self._send(trial, "events.c3d")
        result = self.bridge.call(
            "events", {"folder": str(self.folder), "trial": name, "method": method}
        )
        found = read_c3d(result["output"]).events
        return [e for e in found if e.label in (FOOT_STRIKE, FOOT_OFF) and math.isfinite(e.time)]


def _output_ranges(trial: Trial) -> list[dict[str, Any]]:
    """Each model output channel with its finite range per axis."""
    out = []
    for c in trial.channels_of(ChannelKind.MODEL_OUTPUT).tolist():
        values = trial.points[:, c].astype(np.float64)
        finite = ~np.isnan(values[:, 0])
        if not finite.any():
            continue
        out.append(
            {
                "name": trial.labels[c],
                "min": np.round(values[finite].min(axis=0), 2).tolist(),
                "max": np.round(values[finite].max(axis=0), 2).tolist(),
                "frames": int(finite.sum()),
            }
        )
    return out
