"""Compute ``tests/data/btk_reference.json`` with BTK itself (run in the BTK reference environment).

    python reference_values.py [--write]

Writes the synthetic C3D of ``tests/btk_synthetic.py`` to a temporary folder, reads it with BTK
and with OpenMotionLabel's layer (``btk_compat.py``), and prints whether they agree on what
``tests/test_btk_compat.py`` checks: frames, events, a gap, metadata, the ground reaction and
plate wrenches of both platforms, and the TRC file written from it (what pyCGM2 hands OpenSim).
With ``--write``, BTK's values replace the reference file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Any

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tests"))
sys.path.insert(0, os.path.join(REPO, "src", "openmotionlabel", "bridges", "pycgm2"))
import btk  # noqa: E402
import btk_compat  # noqa: E402

from btk_synthetic import write_synthetic_c3d  # noqa: E402

SAMPLES = [60, 130, 200, 260, 330]
OUTPUT = os.path.join(REPO, "tests", "data", "btk_reference.json")


def values(module: Any, path: str) -> dict[str, Any]:
    reader = module.btkAcquisitionFileReader()
    reader.SetFilename(path)
    reader.Update()
    acq = reader.GetOutput()
    out: dict[str, Any] = {
        "events": [
            [e.GetLabel(), e.GetContext(), e.GetFrame(), round(e.GetTime(), 9), e.GetId()]
            for e in module.Iterate(acq.GetEvents())
        ]
    }
    extractor = module.btkForcePlatformsExtractor()
    extractor.SetInput(acq)
    for name in ("grw", "grw_local", "fpw"):
        wrench_filter = (
            module.btkGroundReactionWrenchFilter()
            if name.startswith("grw")
            else module.btkForcePlatformWrenchFilter()
        )
        if name == "grw_local":
            wrench_filter.SetTransformToGlobalFrame(False)
        wrench_filter.SetInput(extractor.GetOutput())
        wrenches = wrench_filter.GetOutput()
        wrenches.Update()
        out[name] = [
            [
                w.GetPosition().GetValues()[SAMPLES].tolist(),
                w.GetForce().GetValues()[SAMPLES].tolist(),
                w.GetMoment().GetValues()[SAMPLES].tolist(),
                w.GetPosition().GetResiduals().ravel()[SAMPLES].tolist(),
            ]
            for w in module.Iterate(wrenches)
        ]
    lhee = acq.GetPoint("LHEE")
    out["lhee_gap"] = [lhee.GetValues()[11].tolist(), float(lhee.GetResiduals()[11, 0])]
    metadata = acq.GetMetaData()
    labels = metadata.FindChild("POINT").value().FindChild("LABELS").value().GetInfo()
    out["labels"] = list(labels.ToString())
    mass = metadata.FindChild("PROCESSING").value().FindChild("Bodymass").value().GetInfo()
    out["bodymass"] = [
        mass.GetFormatAsString(),
        list(mass.GetDimensions()),
        mass.ToDouble()[0],
        mass.ToString()[0],
    ]
    out["frames"] = [
        acq.GetFirstFrame(),
        acq.GetLastFrame(),
        acq.GetPointFrameNumber(),
        acq.GetAnalogFrameNumber(),
        acq.GetNumberAnalogSamplePerFrame(),
    ]
    trc = os.path.join(tempfile.mkdtemp(dir=os.path.dirname(path)), "synthetic.trc")
    writer = module.btkAcquisitionFileWriter()
    writer.SetInput(acq)
    writer.SetFilename(trc)
    writer.Update()
    with open(trc, encoding="latin-1") as handle:
        out["trc"] = handle.read()
    return out


def close(a: Any, b: Any) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a))
    return bool(a == b)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--write", action="store_true", help="replace the reference file")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        path = str(write_synthetic_c3d(os.path.join(folder, "synthetic.c3d")))
        reference = values(btk, path)
        layer = values(btk_compat, path)
    for key in reference:
        print(
            f"{key:10s} {'layer agrees with BTK' if close(reference[key], layer[key]) else 'DIFFERS'}"
        )
    if args.write:
        reference["_about"] = (
            "BTK 0.4dev (BTKCore d4c03aa with the conda-forge Python 3 patch) reading "
            "tests/btk_synthetic.py; wrench samples " + ", ".join(map(str, SAMPLES))
        )
        with open(OUTPUT, "w") as handle:
            json.dump(reference, handle, separators=(",", ":"))
        print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
