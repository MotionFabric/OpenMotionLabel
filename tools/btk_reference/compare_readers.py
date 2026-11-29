"""Read C3D files with BTK and with btk_compat, and compare everything pyCGM2 can see.

    python compare_readers.py FILE_OR_FOLDER... [--max-per-folder N] [--show N]

Run it in the BTK reference environment (README.md). For each file: the acquisition
(points, residuals, analogs, events, every metadata entry) and the force-platform outputs
(extractor, ground reaction and plate wrenches, global and local frames, with and without a
threshold). Prints one line per file (OK, or the differences found) and a summary.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src", "openmotionlabel", "bridges", "pycgm2"))
import btk  # noqa: E402
import btk_compat  # noqa: E402

TOL = 1e-9
ADDED_BY_EZC3D = {"EZC3D", "ROTATION", "CAL_MATRIX"}


def encoding_only(line: str) -> bool:
    """Whether a reported difference is only ezc3d's encoding of the parameters (written files):
    DATA_START, POINT:TYPE_GROUPS, EVENT:GENERIC_FLAGS, dimensions of single-value and
    single-string parameters, or the order of groups and parameters (with ezc3d's own EZC3D
    and ROTATION groups and an empty CAL_MATRIX). Values are compared separately."""
    if any(key in line for key in ("DATA_START", "TYPE_GROUPS", "GENERIC_FLAGS", " dims ")):
        return True
    if ": params only btk " in line:
        left, right = line.split(": params only btk ", 1)[1].split(", only shim ")
        return set(ast.literal_eval(left)) | set(ast.literal_eval(right)) <= ADDED_BY_EZC3D
    for marker in (" children ", "groups "):
        if marker in line:
            left, right = line.split(marker, 1)[1].split(" vs ")
            ours, theirs = ast.literal_eval(left), ast.literal_eval(right)
            return set(ours) - ADDED_BY_EZC3D == set(theirs) - ADDED_BY_EZC3D
    return False


@contextlib.contextmanager
def quiet():
    """Silence C++ (BTK) and Python warnings on stderr."""
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def read(module, path):
    reader = module.btkAcquisitionFileReader()
    reader.SetFilename(path)
    reader.Update()
    return reader.GetOutput()


def same_array(a, b, tol=TOL):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return f"shape {a.shape} vs {b.shape}"
    same = (a == b) | (np.isnan(a) & np.isnan(b))  # equal infinities count as equal
    if (np.isnan(a) != np.isnan(b)).any() or (np.isinf(a) != np.isinf(b)).any():
        return "NaN/inf pattern differs"
    diff = np.abs(np.where(same, 0.0, a - b))
    worst = float(diff.max()) if diff.size else 0.0
    scale = max(1.0, float(np.nanmax(np.abs(a))) if a.size else 1.0)
    return None if worst <= tol * scale else f"max diff {worst:.3g}"


def compare_acquisitions(a, b, out, prefix=""):
    for name in (
        "GetFirstFrame",
        "GetLastFrame",
        "GetPointFrameNumber",
        "GetAnalogFrameNumber",
        "GetPointFrequency",
        "GetAnalogFrequency",
        "GetNumberAnalogSamplePerFrame",
        "GetPointNumber",
        "GetAnalogNumber",
        "GetEventNumber",
        "GetAnalogResolution",
        "GetMaxInterpolationGap",
    ):
        va, vb = getattr(a, name)(), getattr(b, name)()
        if va != vb:
            out.append(f"{prefix}{name}: {va!r} vs {vb!r}")
    for t in range(7):
        if a.GetPointUnit(t) != b.GetPointUnit(t):
            out.append(f"{prefix}unit[{t}]: {a.GetPointUnit(t)!r} vs {b.GetPointUnit(t)!r}")
    pa, pb = list(btk.Iterate(a.GetPoints())), list(btk_compat.Iterate(b.GetPoints()))
    for i, (x, y) in enumerate(zip(pa, pb, strict=False)):
        label = x.GetLabel()
        for name in ("GetLabel", "GetType", "GetDescription", "GetFrameNumber"):
            if getattr(x, name)() != getattr(y, name)():
                out.append(
                    f"{prefix}point {i} {label} {name}: {getattr(x, name)()!r} vs {getattr(y, name)()!r}"
                )
        d = same_array(x.GetValues(), y.GetValues())
        if d:
            out.append(f"{prefix}point {label} values: {d}")
        d = same_array(x.GetResiduals(), y.GetResiduals())
        if d:
            out.append(f"{prefix}point {label} residuals: {d}")
    aa, ab = list(btk.Iterate(a.GetAnalogs())), list(btk_compat.Iterate(b.GetAnalogs()))
    for i, (x, y) in enumerate(zip(aa, ab, strict=False)):
        label = x.GetLabel()
        for name in ("GetLabel", "GetDescription", "GetUnit", "GetGain", "GetScale", "GetOffset"):
            vx, vy = getattr(x, name)(), getattr(y, name)()
            if (isinstance(vx, float) and abs(vx - vy) > 1e-12 * max(1, abs(vx))) or (
                not isinstance(vx, float) and vx != vy
            ):
                out.append(f"{prefix}analog {i} {label} {name}: {vx!r} vs {vy!r}")
        d = same_array(x.GetValues(), y.GetValues())
        if d:
            out.append(f"{prefix}analog {label} values: {d}")
    ea, eb = list(btk.Iterate(a.GetEvents())), list(btk_compat.Iterate(b.GetEvents()))
    for i, (x, y) in enumerate(zip(ea, eb, strict=False)):
        fx = (
            x.GetLabel(),
            x.GetContext(),
            x.GetFrame(),
            x.GetId(),
            x.GetDetectionFlags(),
            x.GetSubject(),
            x.GetDescription(),
        )
        fy = (
            y.GetLabel(),
            y.GetContext(),
            y.GetFrame(),
            y.GetId(),
            y.GetDetectionFlags(),
            y.GetSubject(),
            y.GetDescription(),
        )
        if fx != fy or abs(x.GetTime() - y.GetTime()) > 1e-12:
            out.append(f"{prefix}event {i}: {(*fx, x.GetTime())} vs {(*fy, y.GetTime())}")
    compare_metadata(a.GetMetaData(), b.GetMetaData(), out, prefix + "md:")


def compare_metadata(x, y, out, path):
    if x.GetLabel() != y.GetLabel():
        out.append(f"{path} label {x.GetLabel()!r} vs {y.GetLabel()!r}")
        return
    here = f"{path}{x.GetLabel()}"
    if x.GetDescription() != y.GetDescription():
        out.append(f"{here} description {x.GetDescription()!r} vs {y.GetDescription()!r}")
    if x.GetUnlockState() != y.GetUnlockState():
        out.append(f"{here} unlock {x.GetUnlockState()} vs {y.GetUnlockState()}")
    if x.GetLabel() == "DATA_START":  # file layout
        return
    if x.HasInfo() != y.HasInfo():
        out.append(f"{here} has info {x.HasInfo()} vs {y.HasInfo()}")
    elif x.HasInfo():
        ix, iy = x.GetInfo(), y.GetInfo()
        if ix.GetFormatAsString() != iy.GetFormatAsString():
            out.append(f"{here} format {ix.GetFormatAsString()} vs {iy.GetFormatAsString()}")
        if tuple(ix.GetDimensions()) != tuple(iy.GetDimensions()):
            out.append(f"{here} dims {ix.GetDimensions()} vs {iy.GetDimensions()}")
        if tuple(ix.ToString()) != tuple(iy.ToString()):
            out.append(f"{here} strings {ix.ToString()[:3]} vs {iy.ToString()[:3]}")
        dx, dy = np.array(ix.ToDouble(), dtype=float), np.array(iy.ToDouble(), dtype=float)
        if dx.shape != dy.shape or not np.array_equal(dx, dy, equal_nan=True):
            out.append(f"{here} doubles differ")
        if tuple(ix.ToInt()) != tuple(iy.ToInt()):
            out.append(f"{here} ints differ {ix.ToInt()[:3]} vs {iy.ToInt()[:3]}")
    nx, ny = x.GetChildNumber(), y.GetChildNumber()
    lx = [x.GetChild(i).GetLabel() for i in range(nx)]
    ly = [y.GetChild(i).GetLabel() for i in range(ny)]
    if lx != ly:
        out.append(f"{here} children {lx} vs {ly}")
    for label in lx:
        if label in ly:
            compare_metadata(
                x.GetChild(lx.index(label)), y.GetChild(ly.index(label)), out, here + ":"
            )


def compare_plates(a, b, out):
    results = []
    for module, acq in ((btk, a), (btk_compat, b)):
        extractor = module.btkForcePlatformsExtractor()
        extractor.SetInput(acq)
        plates = extractor.GetOutput()
        found = {"plates": []}
        variants = {}
        for name in ("grw", "grw-threshold", "grw-local", "fpw", "fpw-local"):
            if name.startswith("grw"):
                f = module.btkGroundReactionWrenchFilter()
                if name == "grw-threshold":
                    f.SetThresholdState(True)
                    f.SetThresholdValue(20.0)
                if name == "grw-local":
                    f.SetTransformToGlobalFrame(False)
            else:
                f = module.btkForcePlatformWrenchFilter()
                if name == "fpw-local":
                    f.SetTransformToGlobalFrame(False)
            f.SetInput(plates)
            wrenches = f.GetOutput()
            wrenches.Update()  # as pyCGM2 does: the pipeline updates the extractor
            variants[name] = [
                (
                    w.GetPosition().GetLabel(),
                    w.GetForce().GetLabel(),
                    w.GetMoment().GetLabel(),
                    w.GetPosition().GetValues(),
                    w.GetForce().GetValues(),
                    w.GetMoment().GetValues(),
                    w.GetPosition().GetResiduals(),
                )
                for w in module.Iterate(wrenches)
            ]
        for p in module.Iterate(plates):
            found["plates"].append(
                (
                    p.GetType(),
                    p.GetOrigin(),
                    p.GetCorners(),
                    p.GetCalMatrix(),
                    [c.GetValues() for c in module.Iterate(p.GetChannels())],
                    [c.GetLabel() for c in module.Iterate(p.GetChannels())],
                )
            )
        found["variants"] = variants
        results.append(found)
    x, y = results
    if len(x["plates"]) != len(y["plates"]):
        out.append(f"plates {len(x['plates'])} vs {len(y['plates'])}")
        return
    for i, (px, py) in enumerate(zip(x["plates"], y["plates"], strict=False)):
        if px[0] != py[0]:
            out.append(f"plate {i} type {px[0]} vs {py[0]}")
        for k, name in ((1, "origin"), (2, "corners"), (3, "cal")):
            d = same_array(px[k], py[k])
            if d:
                out.append(f"plate {i} {name}: {d}")
        if px[5] != py[5]:
            out.append(f"plate {i} channel labels {px[5]} vs {py[5]}")
        for j, (cx, cy) in enumerate(zip(px[4], py[4], strict=False)):
            d = same_array(cx, cy)
            if d:
                out.append(f"plate {i} channel {j}: {d}")
    for name in x["variants"]:
        wx, wy = x["variants"][name], y["variants"][name]
        if len(wx) != len(wy):
            out.append(f"{name}: {len(wx)} vs {len(wy)} wrenches")
            continue
        for i, (u, v) in enumerate(zip(wx, wy, strict=False)):
            if u[:3] != v[:3]:
                out.append(f"{name} {i} labels {u[:3]} vs {v[:3]}")
            for k, part in ((3, "P"), (4, "F"), (5, "M"), (6, "Pres")):
                d = same_array(u[k], v[k], tol=1e-9)
                if d:
                    out.append(f"{name} {i} {part}: {d}")


def files_of(paths, limit):
    for path in paths:
        if os.path.isdir(path):
            count = 0
            for root, _, names in sorted(os.walk(path)):
                for name in sorted(names):
                    if name.lower().endswith(".c3d") and not name.startswith("."):
                        yield os.path.join(root, name)
                        count += 1
                        if limit and count >= limit:
                            break
                if limit and count >= limit:
                    break
        else:
            yield path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--max-per-folder", type=int, default=0)
    parser.add_argument("--show", type=int, default=6)
    args = parser.parse_args()
    total, failed = 0, 0
    for path in files_of(args.paths, args.max_per_folder):
        total += 1
        out = []
        try:
            with quiet():
                a = read(btk, path)
                b = read(btk_compat, path)
                compare_acquisitions(a, b, out)
                compare_plates(a, b, out)
        except Exception as error:
            out.append(f"EXCEPTION {type(error).__name__}: {error}")
        if out:
            failed += 1
            print(f"DIFF {path}: {len(out)} differences")
            for line in out[: args.show]:
                print(f"     {line}")
        else:
            print(f"OK   {path}")
        sys.stdout.flush()
    print(f"{total - failed}/{total} files identical")


if __name__ == "__main__":
    main()
