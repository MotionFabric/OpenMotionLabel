"""Compare the C3D files pyCGM2 wrote through BTK and through btk_compat (run_cases.py output).

    python compare_written.py RUNS_DIR

Each pair is read back with BTK (what pyCGM2 would see) and with ezc3d (what OpenMotionLabel
reads); differences are listed per file.
"""

from __future__ import annotations

import os
import sys

import ezc3d
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_readers import btk, compare_acquisitions, encoding_only, quiet, read

IGNORED = {("POINT", "DATA_START"), ("ROTATION", "DATA_START")}


def ezc3d_differences(path_a, path_b):
    out = []
    a, b = ezc3d.c3d(path_a), ezc3d.c3d(path_b)
    ga, gb = a["parameters"], b["parameters"]
    if list(ga) != list(gb):
        out.append(f"groups {list(ga)} vs {list(gb)}")
    for group in ga:
        if group not in gb:
            continue
        pa, pb = ga[group], gb[group]
        names = [n for n in pa if n != "__METADATA__"]
        others = [n for n in pb if n != "__METADATA__"]
        if sorted(names) != sorted(others):
            out.append(
                f"{group}: params only btk {sorted(set(names) - set(others))}, only shim {sorted(set(others) - set(names))}"
            )
        for name in names:
            if name not in pb or (group, name) in IGNORED:
                continue
            x, y = pa[name], pb[name]
            if x["type"] != y["type"]:
                out.append(f"{group}:{name} type {x['type']} vs {y['type']}")
            vx, vy = x["value"], y["value"]
            if isinstance(vx, np.ndarray) or isinstance(vy, np.ndarray):
                ax, ay = np.asarray(vx, dtype=float), np.asarray(vy, dtype=float)
                if ax.shape != ay.shape:
                    out.append(f"{group}:{name} shape {ax.shape} vs {ay.shape}")
                elif not np.allclose(ax, ay, rtol=1e-6, atol=1e-9, equal_nan=True):
                    out.append(f"{group}:{name} values {ax.ravel()[:4]} vs {ay.ravel()[:4]}")
            elif list(vx) != list(vy):
                out.append(f"{group}:{name} {list(vx)[:4]} vs {list(vy)[:4]}")
    for key in ("points",):
        x, y = a["data"][key], b["data"][key]
        if x.shape != y.shape or not np.allclose(x, y, rtol=1e-6, atol=1e-6, equal_nan=True):
            out.append(f"data {key} differ")
    ra, rb = a["data"]["meta_points"]["residuals"], b["data"]["meta_points"]["residuals"]
    if ra.shape != rb.shape or not np.allclose(ra, rb, atol=1e-6):
        out.append("residuals differ (ezc3d)")
    xa, xb = a["data"]["analogs"], b["data"]["analogs"]
    if xa.shape != xb.shape or not np.allclose(xa, xb, rtol=1e-6, atol=1e-6):
        out.append("analogs differ")
    if a["header"]["points"]["first_frame"] != b["header"]["points"]["first_frame"]:
        out.append("first frame differs")
    return out


def main(runs):
    pairs = []
    for case in sorted(os.listdir(os.path.join(runs, "btk"))):
        folder = os.path.join(runs, "btk", case)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if "-oml-" in name and name.endswith(".c3d"):
                pairs.append((os.path.join(folder, name), os.path.join(runs, "shim", case, name)))
    identical = 0
    for path_a, path_b in pairs:
        label = os.path.relpath(path_a, os.path.join(runs, "btk"))
        if not os.path.exists(path_b):
            print(f"MISSING shim {label}")
            continue
        out = []
        with quiet():
            a, b = read(btk, path_a), read(btk, path_b)
            compare_acquisitions(a, b, out, prefix="btk-read ")
        out += [f"ezc3d-read {line}" for line in ezc3d_differences(path_a, path_b)]
        content = [line for line in out if not encoding_only(line)]
        if content:
            print(f"DIFF {label}: {len(content)}")
            for line in content[:10]:
                print(f"     {line}")
        else:
            identical += 1
            print(f"OK   {label} ({len(out)} encoding-only differences)")
    print(f"{identical}/{len(pairs)} written files equivalent (data and parameter values)")


if __name__ == "__main__":
    main(sys.argv[1])
