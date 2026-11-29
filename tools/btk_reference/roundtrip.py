"""Read and write C3D files with BTK and with btk_compat; read both results back.

    python roundtrip.py OUT_DIR FILE...

Run it in the BTK reference environment (README.md). Each file is read and written once by
BTK and once by OpenMotionLabel's layer; both results are then read with BTK, and the layer's
also with the layer. A file is reported OK when the only differences are in how ezc3d encodes
the parameters: DATA_START, POINT:TYPE_GROUPS, EVENT:GENERIC_FLAGS (Integer for Byte), the
dimensions of single-value and single-string parameters, and the order of groups and
parameters (with ezc3d's own EZC3D and ROTATION groups and an empty CAL_MATRIX). Set SHOW=N to
print more differences. OUT_DIR gets the written files: keep it outside the repository when
the inputs come from patient data.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_readers import btk, btk_compat, compare_acquisitions, encoding_only, quiet, read


def write(module, acq, path):
    writer = module.btkAcquisitionFileWriter()
    writer.SetInput(acq)
    writer.SetFilename(path)
    writer.Update()


def main(out_dir, paths):
    os.makedirs(out_dir, exist_ok=True)
    same = 0
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        a_path = os.path.join(out_dir, f"{name}-btk.c3d")
        b_path = os.path.join(out_dir, f"{name}-shim.c3d")
        out = []
        try:
            with quiet():
                write(btk, read(btk, path), a_path)
                write(btk_compat, read(btk_compat, path), b_path)
                compare_acquisitions(read(btk, a_path), read(btk, b_path), out, prefix="btk-read ")
                compare_acquisitions(
                    read(btk, a_path), read(btk_compat, b_path), out, prefix="shim-read "
                )
        except Exception as error:
            out.append(f"EXCEPTION {type(error).__name__}: {error}")
        interesting = [line for line in out if not encoding_only(line)]
        if interesting:
            print(f"DIFF {name}: {len(interesting)}")
            for line in interesting[: int(os.environ.get("SHOW", "8"))]:
                print(f"     {line}")
        else:
            same += 1
            print(f"OK   {name} ({len(out)} encoding-only differences)")
    print(f"{same}/{len(paths)} round trips equivalent")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2:])
