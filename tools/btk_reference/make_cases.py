"""Comparison cases: C3D files as OpenMotionLabel sends them to pyCGM2 (run in OpenMotionLabel's
environment).

    python make_cases.py CORPUS OUT [--sessions 4] [--trials 3]

CORPUS is a folder of sessions laid out as ``<subject>/<session>/{Calibration,gait}/*.c3d``
(at any depth), e.g. ``$OML_PRIVATE_CORPUS``. The first ``--sessions`` sessions, one per
subject, are taken in sorted order. For each one, OUT/case<N>/ gets:

- the static and the first ``--trials`` gait trials with a clean force-plate contact, written
  exactly as the bridge writes them (labeled markers, analogs, force plates, events; ezc3d);
- one trial with artificial gaps, for the Kalman and PCA fills;
- case.json: the file names, the removed gaps, and the subject's measurements as the app
  resolves them (from the static's PROCESSING group, or a VSK or MP file of the session).

The corpus is only read. The cases are derived from patient data, so OUT must be outside the
repository (the script refuses otherwise) and the cases must never be committed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from openmotionlabel.bridges.pycgm2.service import _markers_only, session_measurements, subject_mp
from openmotionlabel.events import plate_contacts
from openmotionlabel.forceplates import compute_force_plates
from openmotionlabel.io.c3d_io import Trial, read_c3d, write_c3d

REPOSITORY = Path(__file__).resolve().parents[2]
GAPS = [("LKNE", 0.30, 40), ("RTOE", 0.55, 25), ("LASI", 0.70, 12), ("RTIB", 0.20, 60)]
"""Gaps cut into the first trial: marker, where (fraction of the trial), length (frames)."""


def clean_contacts(trial: Trial) -> int:
    plates = compute_force_plates(trial)
    positions = {label: trial.points[:, c] for c, label in enumerate(trial.labels)}
    return sum(c.clean for c in plate_contacts(plates, positions, trial.n_frames))


def sessions_of(corpus: Path) -> list[Path]:
    """Session folders (with a Calibration and a gait folder holding C3D files), sorted."""
    found = []
    for calibration in sorted(corpus.rglob("Calibration")):
        session = calibration.parent
        if any(calibration.glob("*.c3d")) and any((session / "gait").glob("*.c3d")):
            found.append(session)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sessions", type=int, default=4)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    out = args.out.resolve()
    if out == REPOSITORY or REPOSITORY in out.parents:
        raise SystemExit("write the cases outside the repository: they come from patient data")
    out.mkdir(parents=True, exist_ok=True)
    subjects: set[str] = set()
    n = 0
    for session in sessions_of(args.corpus):
        if n == args.sessions:
            break
        if session.parent.name in subjects:
            continue
        static_path = sorted((session / "Calibration").glob("*.c3d"))[0]
        chosen = []
        for path in sorted((session / "gait").glob("*.c3d")):
            trial = read_c3d(path)
            if clean_contacts(trial) >= 1:
                chosen.append((path, trial))
            if len(chosen) == args.trials:
                break
        if len(chosen) < args.trials:
            continue
        subjects.add(session.parent.name)
        n += 1
        static = read_c3d(static_path)
        case = out / f"case{n}"
        case.mkdir(exist_ok=True)
        write_c3d(_markers_only(static), case / "static.c3d", prefixes="none")
        names = []
        for k, (_, trial) in enumerate(chosen, start=1):
            write_c3d(_markers_only(trial), case / f"trial{k}.c3d", prefixes="none")
            names.append(f"trial{k}.c3d")
        gappy = _markers_only(chosen[0][1])
        points, residuals = gappy.points.copy(), gappy.residuals.copy()
        removed = []
        for label, where, length in GAPS:
            if label not in gappy.labels:
                continue
            c = gappy.labels.index(label)
            f0 = int(where * gappy.n_frames)
            points[f0 : f0 + length, c] = np.nan
            residuals[f0 : f0 + length, c] = -1
            removed.append([label, f0, f0 + length])
        gappy = gappy.replace_points(points, list(gappy.labels), residuals=residuals)
        write_c3d(gappy, case / "gaps.c3d", prefixes="none")
        values = session_measurements({}, static=static, trial_path=chosen[0][0])
        info = {
            "static": "static.c3d",
            "trials": names,
            "gaps": "gaps.c3d",
            "removed": removed,
            "mp": subject_mp(values),
            "contacts": [clean_contacts(t) for _, t in chosen],
        }
        (case / "case.json").write_text(json.dumps(info, indent=1))
        print(f"{case.name}: {len(names)} trials, clean contacts {info['contacts']}")
    if n < args.sessions:
        print(f"only {n} sessions with {args.trials} usable trials found")


if __name__ == "__main__":
    main()
