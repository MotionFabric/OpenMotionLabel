"""Run OpenMotionLabel's pyCGM2 worker flows on the comparison cases, with BTK or the ezc3d layer.

    python run_cases.py --impl btk|shim --cases DIR --out DIR [--trace] [--models CGM1.0,CGM1.1]

Run it in the BTK reference environment (README.md); ``shim`` is OpenMotionLabel's layer,
``bridges/pycgm2/btk_compat.py``.

Each case folder is copied to OUT/<impl>/<case>/ and the unchanged worker (worker.py from the
OpenMotionLabel tree) calibrates, fits, fills gaps and detects events there. Every acquisition
pyCGM2 hands back is captured through the BTK API before it is written, into
OUT/<impl>/<case>.npz (arrays) and OUT/<impl>/<case>.json (events, computed parameters,
errors, timings). With --trace, every BTK call pyCGM2 makes is counted, with the calling
pyCGM2 module and the argument types, into OUT/<impl>/trace.json.
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import os
import shutil
import sys
import time
import traceback

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKER_DIR = os.path.join(REPO, "src", "openmotionlabel", "bridges", "pycgm2")

TRACE: collections.Counter = collections.Counter()
CALLERS: dict = collections.defaultdict(set)
TRACING = [False]


def load_btk(impl: str):
    if impl == "shim":
        sys.path.insert(0, WORKER_DIR)
        import btk_compat

        sys.modules["btk"] = btk_compat
    import btk

    if impl == "btk":
        # pyCGM2's btkTools.cleanAcq removes points from the collection it is iterating. With
        # BTK's lazy C++ iterator that reads a freed std::list node (undefined behaviour): it
        # happens to work on Windows and crashes on macOS. Iterating over a snapshot gives the
        # result Windows gets (every all-zero point removed, the others visited).
        def snapshot_iterate(collection):
            items = []
            i = collection.Begin()
            while i != collection.End():
                items.append(i.value())
                i.incr()
            yield from items

        btk.Iterate = snapshot_iterate
    return btk


def describe(value) -> str:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, np.integer)):
        return "int"
    if isinstance(value, (float, np.floating)):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, np.ndarray):
        return f"ndarray[{value.dtype},{value.ndim}d]"
    if isinstance(value, (list, tuple)):
        return type(value).__name__
    return type(value).__name__


def install_trace(btk) -> None:
    """Count every call to a BTK class method or module function made from outside btk.py."""

    def wrap(owner: str, name: str, function):
        @functools.wraps(function)
        def traced(*args, **kwargs):
            if TRACING[0]:
                caller = sys._getframe(1).f_globals.get("__name__", "?")
                if caller != btk.__name__:
                    if args and owner != "btk":
                        cls = type(args[0]).__name__ if name != "__init__" else owner
                        rest = args[1:]
                    else:
                        cls, rest = owner, args
                    key = f"{cls}.{name}({', '.join(describe(a) for a in rest)})"
                    TRACE[key] += 1
                    CALLERS[key].add(caller)
            return function(*args, **kwargs)

        return traced

    for name in dir(btk):
        obj = getattr(btk, name)
        if isinstance(obj, type) and name.startswith("btk"):
            for attribute, value in list(vars(obj).items()):
                if attribute == "__init__" or (
                    callable(value)
                    and not attribute.startswith("_")
                    and not isinstance(value, type)
                ):
                    setattr(obj, attribute, wrap(name, attribute, value))
        elif callable(obj) and not isinstance(obj, type) and not name.startswith("_"):
            setattr(btk, name, wrap("btk", name, obj))


def _safe(call, default=None):
    try:
        return call()
    except Exception:
        return default


def dump_acquisition(btk, acq, prefix: str, arrays: dict, info: dict) -> None:
    was = TRACING[0]
    TRACING[0] = False
    try:
        meta = {
            "first": _safe(acq.GetFirstFrame),
            "last": _safe(acq.GetLastFrame),
            "point_rate": _safe(acq.GetPointFrequency),
            "analog_rate": _safe(acq.GetAnalogFrequency),
            "frames": _safe(acq.GetPointFrameNumber),
            "analog_frames": _safe(acq.GetAnalogFrameNumber),
            "samples_per_frame": _safe(acq.GetNumberAnalogSamplePerFrame),
            "point_unit": _safe(acq.GetPointUnit),
            "points": [],
            "analogs": [],
            "events": [],
        }
        for point in btk.Iterate(acq.GetPoints()):
            label = point.GetLabel()
            meta["points"].append([label, _safe(point.GetType), _safe(point.GetDescription)])
            arrays[f"{prefix}|P|{label}"] = np.array(point.GetValues(), dtype=np.float64)
            arrays[f"{prefix}|R|{label}"] = np.array(point.GetResiduals(), dtype=np.float64)
        for analog in btk.Iterate(acq.GetAnalogs()):
            label = analog.GetLabel()
            meta["analogs"].append(
                [
                    label,
                    _safe(analog.GetUnit),
                    _safe(analog.GetScale),
                    _safe(analog.GetOffset),
                    _safe(analog.GetGain),
                ]
            )
            arrays[f"{prefix}|A|{label}"] = np.array(analog.GetValues(), dtype=np.float64)
        for event in btk.Iterate(acq.GetEvents()):
            meta["events"].append(
                [
                    event.GetLabel(),
                    event.GetContext(),
                    int(event.GetFrame()),
                    float(event.GetTime()),
                    _safe(event.GetSubject),
                    _safe(event.GetId),
                    _safe(event.GetDetectionFlags),
                    _safe(event.GetDescription),
                ]
            )
        info[prefix] = meta
    finally:
        TRACING[0] = was


def dump_plates(btk, acq, prefix: str, arrays: dict) -> None:
    """BTK's force-plate pipeline, as pyCGM2's kinetics use it."""
    was = TRACING[0]
    TRACING[0] = False
    try:
        extractor = btk.btkForcePlatformsExtractor()
        extractor.SetInput(acq)
        extractor.Update()
        for variant, configure in (
            ("default", lambda f: None),
            ("global", lambda f: f.SetTransformToGlobalFrame(True)),
        ):
            grw = btk.btkGroundReactionWrenchFilter()
            grw.SetInput(extractor.GetOutput())
            configure(grw)
            grw.Update()
            for i, wrench in enumerate(btk.Iterate(grw.GetOutput())):
                for part, getter in (
                    ("P", wrench.GetPosition),
                    ("F", wrench.GetForce),
                    ("M", wrench.GetMoment),
                ):
                    arrays[f"{prefix}|{variant}|{i}|{part}"] = np.array(
                        getter().GetValues(), dtype=np.float64
                    )
        fpw = btk.btkForcePlatformWrenchFilter()
        fpw.SetInput(extractor.GetOutput())
        fpw.Update()
        for i, wrench in enumerate(btk.Iterate(fpw.GetOutput())):
            for part, getter in (
                ("P", wrench.GetPosition),
                ("F", wrench.GetForce),
                ("M", wrench.GetMoment),
            ):
                arrays[f"{prefix}|platewrench|{i}|{part}"] = np.array(
                    getter().GetValues(), dtype=np.float64
                )
        for i, platform in enumerate(btk.Iterate(extractor.GetOutput())):
            arrays[f"{prefix}|corners|{i}"] = np.array(platform.GetCorners(), dtype=np.float64)
            arrays[f"{prefix}|origin|{i}"] = np.array(platform.GetOrigin(), dtype=np.float64)
            arrays[f"{prefix}|type|{i}"] = np.array([platform.GetType()], dtype=np.float64)
            for j, channel in enumerate(btk.Iterate(platform.GetChannels())):
                arrays[f"{prefix}|channel|{i}|{j}"] = np.array(
                    channel.GetValues(), dtype=np.float64
                )
    finally:
        TRACING[0] = was


def run_case(btk, worker_module, case_dir: str, out_dir: str, models: list, trace: bool) -> None:
    name = os.path.basename(case_dir.rstrip(os.sep))
    work = os.path.join(out_dir, name)
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(case_dir, work)
    with open(os.path.join(work, "case.json")) as handle:
        case = json.load(handle)
    arrays: dict = {}
    info: dict = {"errors": {}, "timings": {}, "results": {}}
    worker = worker_module.Worker()
    worker.load()
    info["btk"] = worker.btk
    expected = "btk" if os.environ["OML_PYCGM2_BTK"] == "btk" else "ezc3d"
    if (worker.btk or {}).get("implementation") != expected:
        raise SystemExit(f"the worker gave pyCGM2 {worker.btk}, not {expected}")
    tools = __import__("pyCGM2.Tools.btkTools", fromlist=["btkTools"])
    stage = ["?"]
    original_write = worker_module._write

    def capturing_write(acquisition, folder, file_name, suffix):
        dump_acquisition(btk, acquisition, stage[0], arrays, info)
        return original_write(acquisition, folder, file_name, suffix)

    worker_module._write = capturing_write

    def step(label: str, call):
        stage[0] = label
        TRACING[0] = trace
        start = time.perf_counter()
        try:
            result = call()
            info["results"][label] = result
            return result
        except Exception as error:
            info["errors"][label] = {
                "type": type(error).__name__,
                "message": str(error)[:500],
                "traceback": traceback.format_exc(limit=12),
            }
            return None
        finally:
            TRACING[0] = False
            info["timings"][label] = time.perf_counter() - start

    files = [case["static"], *case["trials"], case["gaps"]]
    if not trace:
        for file_name in files:
            acq = step(
                f"read:{file_name}", lambda f=file_name: tools.smartReader(os.path.join(work, f))
            )
            if acq is not None:
                dump_acquisition(btk, acq, f"read:{file_name}", arrays, info)
                if file_name != case["static"]:
                    step(
                        f"plates:{file_name}",
                        lambda a=acq, f=file_name: dump_plates(btk, a, f"plates:{f}", arrays),
                    )
                info["results"][f"read:{file_name}"] = "ok"
    folder = work
    for model in models:
        calibration = step(
            f"calibrate:{model}",
            lambda m=model: worker.calibrate(
                {"model": m, "folder": folder, "static": case["static"], "mp": case["mp"]}
            ),
        )
        if not calibration:
            continue
        entry = worker.models[calibration["model_id"]]
        info["results"][f"mp_computed:{model}"] = worker_module._jsonable(
            getattr(entry["model"], "mp_computed", None)
        )
        for trial in case["trials"]:
            step(
                f"fit:{model}:{trial}",
                lambda t=trial, mid=calibration["model_id"]: worker.fit(
                    {"model_id": mid, "folder": folder, "trial": t}
                ),
            )
        worker.forget({"model_id": calibration["model_id"]})
    for method in ("kalman", "pca"):
        step(
            f"gapfill:{method}",
            lambda m=method: worker.gapfill({"folder": folder, "trial": case["gaps"], "method": m}),
        )
    for method in ("zeni", "oconnor", "intellevent"):
        for trial in case["trials"]:
            step(
                f"events:{method}:{trial}",
                lambda m=method, t=trial: worker.events(
                    {"folder": folder, "trial": t, "method": m}
                ),
            )
    worker_module._write = original_write
    np.savez_compressed(os.path.join(out_dir, f"{name}.npz"), **arrays)
    with open(os.path.join(out_dir, f"{name}.json"), "w") as handle:
        json.dump(info, handle, indent=1, default=repr)
    failed = sorted(info["errors"])
    print(f"{name}: {len(arrays)} arrays, {len(failed)} errors {failed[:6]}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", choices=("btk", "shim"), required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--models", default="CGM1.0,CGM1.1,CGM2.1")
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    # the worker chooses what pyCGM2 gets as BTK (OML_PYCGM2_BTK); make it the one compared
    os.environ["OML_PYCGM2_BTK"] = "btk" if args.impl == "btk" else "ezc3d"
    btk = load_btk(args.impl)
    if args.trace:
        install_trace(btk)
    sys.path.insert(0, WORKER_DIR)
    import worker as worker_module

    out_dir = os.path.join(args.out, args.impl)
    os.makedirs(out_dir, exist_ok=True)
    cases = sorted(d for d in os.listdir(args.cases) if os.path.isdir(os.path.join(args.cases, d)))
    if args.only:
        cases = [c for c in cases if c in args.only.split(",")]
    models = [m for m in args.models.split(",") if m]
    started = time.perf_counter()
    for case in cases:
        run_case(btk, worker_module, os.path.join(args.cases, case), out_dir, models, args.trace)
    if args.trace:
        with open(os.path.join(out_dir, "trace.json"), "w") as handle:
            json.dump(
                {
                    key: {"calls": TRACE[key], "callers": sorted(CALLERS[key])}
                    for key in sorted(TRACE)
                },
                handle,
                indent=1,
            )
        print(f"trace: {len(TRACE)} distinct calls", flush=True)
    print(f"done in {time.perf_counter() - started:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
