"""The whole OpenMotionLabel pipeline on public recordings, scored against Vicon Nexus.

    python run_pipeline.py DATA_FOLDER WORK_FOLDER [--level 1] [--seed 0]

DATA_FOLDER holds subjects as ``fetch_van_criekinge.py`` writes them (``<SUBJ>/*.c3d``, labeled
and processed in Nexus: full-body Plug-in Gait, force plates, gait events). For each subject:

1. Every trial is unlabeled the way ``oml synth`` does it (gaps, pieces of two markers joined,
   ghost markers; ``--level``), keeping its analog channels and force plates.
2. The static is auto-labeled from scratch and scored sample by sample against the Nexus
   labels, then saved.
3. Each walking trial is auto-labeled with that static, and scored.
4. Its gaps are filled as ``oml fill`` does by default; the filled samples are compared with
   the positions Nexus had there.
5. Its foot strikes and foot offs are detected as ``oml events`` does (force plates, then
   markers) and compared with the Nexus events.
6. The result is written, read back with ezc3d and with py-c3d (an independent reader), and its
   labels, analog channels, force-plate parameters and events are checked against the
   original.

The work folder receives the unlabeled copies, the labeled statics and the results; it must be
outside the repository. Needs OpenMotionLabel (and ``c3d`` from its dev extras).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from openmotionlabel.core.commands import SetEvents
from openmotionlabel.core.history import History
from openmotionlabel.core.state import LabelingState
from openmotionlabel.eval.metrics import evaluate, predicted_from_state
from openmotionlabel.eval.synth import SynthConfig, unlabel
from openmotionlabel.events import FOOT_OFF, FOOT_STRIKE, EventOptions, detect_events, make_event
from openmotionlabel.forceplates import compute_force_plates
from openmotionlabel.gapfill.fill import fill_all
from openmotionlabel.io.c3d_io import ChannelKind, Trial, read_c3d, write_c3d
from openmotionlabel.labeling.autolabel import autolabel
from openmotionlabel.labeling.static_label import STATIC_SPEED, typical_speed
from openmotionlabel.markerset import load_markerset

REPO = Path(__file__).resolve().parents[2]
KEY = "pig_full"
PLATE_PARAMETERS = ("USED", "TYPE", "CORNERS", "ORIGIN", "CHANNEL")


def markers_of(trial: Trial) -> dict[str, np.ndarray]:
    return {
        trial.labels[c]: trial.points[:, c].astype(np.float64)
        for c in trial.channels_of(ChannelKind.MARKER).tolist()
    }


def is_static(trial: Trial) -> bool:
    return (
        typical_speed(trial.points[:, trial.channels_of(ChannelKind.MARKER)], trial.point_rate)
        <= STATIC_SPEED
    )


def labeling_score(state: LabelingState, result: Any, markerset: Any) -> dict[str, Any]:
    metrics = evaluate(
        predicted_from_state(state),
        result.truth,
        point_rate=state.trial.point_rate,
        predicted_names=markerset.marker_names,
        truth_names=result.label_names,
    )
    values = {**vars(metrics), **metrics.as_dict()}
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in values.items()}


def fill_score(
    before: np.ndarray, after: np.ndarray, names: list[str], original: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Errors (mm) of the filled samples, and of the labeled samples, against Nexus."""
    filled: list[float] = []
    labeled: list[float] = []
    clean: list[float] = []
    mislabeled: list[float] = []
    for j, name in enumerate(names):
        if name not in original:
            continue
        truth = original[name]
        was_open = np.isnan(before[:, j, 0]) & ~np.isnan(after[:, j, 0]) & ~np.isnan(truth[:, 0])
        seen = ~np.isnan(before[:, j, 0]) & ~np.isnan(truth[:, 0])
        errors = np.linalg.norm(after[was_open, j] - truth[was_open], axis=1).tolist()
        off = np.linalg.norm(before[seen, j] - truth[seen], axis=1)
        filled += errors
        labeled += off.tolist()
        # fills of markers labeled right everywhere, apart from those of mislabeled markers
        (mislabeled if (off > 1.0).any() else clean).extend(errors)
    filled_a, labeled_a = np.asarray(filled), np.asarray(labeled)

    def stats(values: list[float]) -> dict[str, Any]:
        a = np.asarray(values)
        if not a.size:
            return {"samples": 0}
        return {
            "samples": int(a.size),
            "median_mm": round(float(np.median(a)), 3),
            "p95_mm": round(float(np.percentile(a, 95)), 3),
            "max_mm": round(float(a.max()), 3),
        }

    return {
        "filled_samples": int(filled_a.size),
        "fill_median_mm": round(float(np.median(filled_a)), 3) if filled_a.size else None,
        "fill_p95_mm": round(float(np.percentile(filled_a, 95)), 3) if filled_a.size else None,
        "fill_max_mm": round(float(filled_a.max()), 3) if filled_a.size else None,
        "correctly_labeled_markers": stats(clean),
        "mislabeled_markers": stats(mislabeled),
        "labeled_samples_off_by_1mm": int((labeled_a > 1.0).sum()),
        "still_open_samples": int(np.isnan(after[:, :, 0]).sum()),
    }


def event_score(found: list[Any], original: Trial) -> dict[str, Any]:
    """Each Nexus foot strike and foot off matched to the nearest detected one (same side and
    kind, within 10 frames)."""
    nexus = [
        (e.label, e.context, e.frame(original.point_rate) - original.first_frame)
        for e in original.events
        if e.label in (FOOT_STRIKE, FOOT_OFF)
    ]
    differences: list[int] = []
    unmatched = 0
    by_source: dict[str, list[int]] = {"plate": [], "markers": []}
    used: set[int] = set()
    for label, context, frame in nexus:
        options = [
            (abs(g.frame - frame), k)
            for k, g in enumerate(found)
            if g.label == label and g.context == context and k not in used
        ]
        best = min(options, default=None)
        if best is None or best[0] > 10:
            unmatched += 1
            continue
        used.add(best[1])
        difference = found[best[1]].frame - frame
        differences.append(difference)
        by_source[found[best[1]].source].append(difference)
    d = np.abs(np.asarray(differences))
    return {
        "nexus_events": len(nexus),
        "detected": len(found),
        "matched": len(differences),
        "unmatched": unmatched,
        "extra": len(found) - len(used),
        "within_1_frame": int((d <= 1).sum()),
        "within_3_frames": int((d <= 3).sum()),
        "mean_abs_frames": round(float(d.mean()), 3) if d.size else None,
        "plate_differences": by_source["plate"],
        "marker_differences": by_source["markers"],
    }


def export_check(path: Path, original: Trial, labels: list[str]) -> dict[str, Any]:
    """The written file, read back by ezc3d (through OpenMotionLabel) and by py-c3d: every
    label written (``labels``) is there, and the original's frames, analog channels,
    force-plate parameters and first frame are kept."""
    import c3d  # py-c3d, an independent reader

    again = read_c3d(path)
    with open(path, "rb") as handle:
        reader = c3d.Reader(handle)
        py_labels = [label.strip() for label in reader.point_labels]
        py_frames = sum(1 for _ in reader.read_frames())
    plates_same = all(
        np.array_equal(
            np.asarray(original.parameters.get("FORCE_PLATFORM", {}).get(name)),
            np.asarray(again.parameters.get("FORCE_PLATFORM", {}).get(name)),
        )
        for name in PLATE_PARAMETERS
    )
    return {
        "labels_ezc3d": sorted(set(labels) - set(again.labels)) == [],
        "labels_py_c3d": sorted(set(labels) - set(py_labels)) == [],
        "frames_py_c3d": py_frames == original.n_frames,
        "analogs_equal": bool(
            again.analogs.shape == original.analogs.shape
            and np.allclose(again.analogs, original.analogs, atol=1e-4)
        ),
        "force_plate_parameters_equal": plates_same,
        "first_frame_kept": again.first_frame == original.first_frame,
        "events": len(again.events),
    }


def run_subject(folder: Path, work: Path, level: int, seed: int) -> list[dict[str, Any]]:
    markerset = load_markerset(KEY)
    trials = {p: read_c3d(p) for p in sorted(folder.glob("*.c3d"))}
    statics = [p for p, t in trials.items() if is_static(t)]
    if len(statics) != 1:
        raise RuntimeError(f"{folder.name}: expected one static, found {len(statics)}")
    out = work / folder.name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    order = statics + [p for p in trials if p not in statics]
    static_path: Path | None = None
    for k, path in enumerate(order):
        original = trials[path]
        began = time.perf_counter()
        made = unlabel(
            original, SynthConfig.for_level(level, seed=seed + k), markers=markerset.marker_names
        )
        unlabeled_path = write_c3d(made.trial, out / path.name, prefixes="none")
        state = LabelingState.from_trial(read_c3d(unlabeled_path), markerset.marker_names)
        result = autolabel(
            state, markerset, KEY, path=unlabeled_path, static=static_path, search=False
        )
        History(state).execute(result.command)
        row: dict[str, Any] = {
            "subject": folder.name,
            "trial": path.name,
            "kind": result.report["kind"],
            "frames": original.n_frames,
            "static_used": result.report.get("static"),
            "labeling": labeling_score(state, made, markerset),
        }
        if result.report["kind"] == "static":
            static_path = write_c3d(
                state.to_trial(unlabeled="drop"), out / path.name, prefixes="none"
            )
            row["seconds"] = round(time.perf_counter() - began, 2)
            rows.append(row)
            continue
        names = list(state.labels)
        before = np.asarray(state.positions(fills=True), dtype=np.float64)
        filled = fill_all(state)
        if filled.command is not None:
            History(state).execute(filled.command)
        after = np.asarray(state.positions(fills=True), dtype=np.float64)
        row["fill"] = fill_score(before, after, names, markers_of(original))
        named = {name: after[:, j] for j, name in enumerate(names)}
        trial = state.trial
        detection = detect_events(
            named,
            trial.point_rate,
            trial.n_frames,
            plates=compute_force_plates(trial),
            options=EventOptions(),
        )
        row["events"] = event_score(detection.events, original)
        kept = [e for e in state.events if e.label not in (FOOT_STRIKE, FOOT_OFF)]
        events = kept + [make_event(trial, e.label, e.context, e.frame) for e in detection.events]
        History(state).execute(SetEvents.of(events, "Detect events"))
        exported = state.to_trial(unlabeled="drop")
        final = write_c3d(exported, out / f"{path.stem} labeled.c3d", prefixes="none")
        row["export"] = export_check(final, original, list(markers_of(exported)))
        row["missing_vs_nexus"] = sorted(set(markers_of(original)) - set(markers_of(exported)))
        row["seconds"] = round(time.perf_counter() - began, 2)
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data", type=Path, help="folder with one subfolder per subject")
    parser.add_argument("work", type=Path, help="folder for the unlabeled copies and the results")
    parser.add_argument("--level", type=int, default=1, help="synthetic unlabeling level (0-2)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    work = args.work.resolve()
    if work == REPO or REPO in work.parents:
        print(f"refusing to write recordings inside the repository ({REPO})", file=sys.stderr)
        return 2
    subjects = sorted(p for p in args.data.rglob("*") if p.is_dir() and any(p.glob("*.c3d")))
    rows = []
    for folder in subjects:
        rows += run_subject(folder, work, args.level, args.seed)
    (work / "report.json").write_text(json.dumps(rows, indent=1))
    for row in rows:
        lab = row["labeling"]
        line = (
            f"{row['subject']:7s} {row['trial']:16s} {row['kind']:7s} wrong {lab['wrong_rate']:.4%} "
            f"unlabeled {lab['unlabeled_rate']:.4%}"
        )
        if "fill" in row:
            f, e, x = row["fill"], row["events"], row["export"]
            line += (
                f" | fill {f['filled_samples']} samples, median {f['fill_median_mm']} mm, max {f['fill_max_mm']} mm"
                f" | events {e['matched']}/{e['nexus_events']}, within 1 frame {e['within_1_frame']}"
                f" | export {'ok' if all(v for k, v in x.items() if k != 'events') else x}"
            )
        print(line + f" | {row['seconds']} s")
    print(f"wrote {work / 'report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
