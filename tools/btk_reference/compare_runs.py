"""Compare run_cases.py results: BTK (reference) against btk_compat, case by case.

python compare_runs.py RUNS_DIR
"""

from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np

TYPES = {0: "marker", 1: "angle", 2: "force", 3: "moment", 4: "power", 5: "scalar", 6: "reaction"}


def load(folder, case):
    arrays = np.load(os.path.join(folder, f"{case}.npz"))
    with open(os.path.join(folder, f"{case}.json")) as handle:
        info = json.load(handle)
    return arrays, info


def kind_of(info, stage, label):
    meta = info.get(stage)
    if not isinstance(meta, dict):
        return "plate"
    for name, t, _ in meta.get("points", []):
        if name == label:
            return TYPES.get(t, str(t))
    return "?"


def main(runs):
    cases = sorted(f[:-4] for f in os.listdir(os.path.join(runs, "btk")) if f.endswith(".npz"))
    worst = collections.defaultdict(
        lambda: (0.0, "", 0.0)
    )  # (category) -> (abs diff, where, scale)
    counts = collections.Counter()
    problems = []
    timing = {"btk": 0.0, "shim": 0.0}
    for case in cases:
        a, ia = load(os.path.join(runs, "btk"), case)
        b, ib = load(os.path.join(runs, "shim"), case)
        timing["btk"] += sum(ia["timings"].values())
        timing["shim"] += sum(ib["timings"].values())
        if sorted(ia["errors"]) != sorted(ib["errors"]):
            problems.append(
                f"{case}: errors differ: btk {sorted(ia['errors'])} shim {sorted(ib['errors'])}"
            )
        for stage, err in ib["errors"].items():
            if stage not in ia["errors"]:
                problems.append(
                    f"{case}: {stage} shim error {err['type']}: {err['message'][:200]}\n{err['traceback'][-1500:]}"
                )
        only_a = sorted(set(a.files) - set(b.files))
        only_b = sorted(set(b.files) - set(a.files))
        if only_a:
            problems.append(f"{case}: {len(only_a)} arrays only with btk, e.g. {only_a[:4]}")
        if only_b:
            problems.append(f"{case}: {len(only_b)} arrays only with shim, e.g. {only_b[:4]}")
        for key in sorted(set(a.files) & set(b.files)):
            x, y = a[key], b[key]
            stage, part, label = [*key.split("|", 2), "", ""][:3]
            phase = stage.split(":")[0]
            if phase == "plates":
                category = f"plates/{part}"
            else:
                category = f"{phase}/{ {'P': kind_of(ia, stage, label), 'R': 'residual', 'A': 'analog'}.get(part, part) }"
            counts[category] += 1
            if x.shape != y.shape:
                problems.append(f"{case}: {key} shape {x.shape} vs {y.shape}")
                continue
            both_nan = np.isnan(x) & np.isnan(y)
            if (np.isnan(x) != np.isnan(y)).any():
                problems.append(
                    f"{case}: {key} NaN pattern differs ({int((np.isnan(x) != np.isnan(y)).sum())} values)"
                )
            d = np.abs(np.where(both_nan, 0.0, x - y))
            d = np.nan_to_num(d, nan=0.0)
            m = float(d.max()) if d.size else 0.0
            scale = float(np.nanmax(np.abs(x))) if x.size and np.isfinite(x).any() else 0.0
            if m > worst[category][0]:
                worst[category] = (m, f"{case} {key}", scale)
        # events, subject parameters, results
        for stage, meta in ia.items():
            if isinstance(meta, dict) and "events" in meta and stage in ib:
                ea, eb = meta["events"], ib[stage]["events"]
                if len(ea) != len(eb):
                    problems.append(f"{case}: {stage} {len(ea)} vs {len(eb)} events")
                else:
                    for u, v in zip(ea, eb, strict=True):
                        if u[:3] != v[:3] or abs(u[3] - v[3]) > 1e-9 or u[4:] != v[4:]:
                            problems.append(f"{case}: {stage} event {u} vs {v}")
                            break
                pa = [p[:2] for p in meta["points"]]
                pb = [p[:2] for p in ib[stage]["points"]]
                if pa != pb:
                    problems.append(
                        f"{case}: {stage} point labels/types differ ({len(pa)} vs {len(pb)})"
                    )
        for key, value in ia["results"].items():
            if key.startswith("mp_computed"):
                other = ib["results"].get(key)
                for name, v in (value or {}).items():
                    w = (other or {}).get(name)
                    if isinstance(v, (int, float)) and isinstance(w, (int, float)):
                        diff = abs(v - w)
                        if diff > worst["calibrate/mp_computed"][0]:
                            worst["calibrate/mp_computed"] = (diff, f"{case} {key} {name}", abs(v))
                        counts["calibrate/mp_computed"] += 1
                    elif v != w:
                        problems.append(f"{case}: {key} {name}: {v!r} vs {w!r}")
            elif key.startswith("events:") or key.startswith("gapfill:"):
                ra, rb = value, ib["results"].get(key)
                sa = (ra or {}).get("state") if isinstance(ra, dict) else None
                sb = (rb or {}).get("state") if isinstance(rb, dict) else None
                if sa != sb:
                    problems.append(f"{case}: {key} state {sa!r} vs {sb!r}")
    print(f"{len(cases)} cases; total time btk {timing['btk']:.1f} s, shim {timing['shim']:.1f} s")
    print(f"{'category':28s} {'arrays':>7s} {'max |diff|':>12s} {'of values up to':>16s}  where")
    for category in sorted(counts):
        m, where, scale = worst[category]
        print(f"{category:28s} {counts[category]:7d} {m:12.3g} {scale:16.4g}  {where if m else ''}")
    print(f"\n{len(problems)} problems")
    for p in problems[:40]:
        print(" -", p)


if __name__ == "__main__":
    main(sys.argv[1])
