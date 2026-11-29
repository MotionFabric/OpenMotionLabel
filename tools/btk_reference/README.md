# BTK reference tools

These tools compare OpenMotionLabel's BTK layer with BTK itself, on the same C3D files.

- **The layer:** `src/openmotionlabel/bridges/pycgm2/btk_compat.py`. The pyCGM2 worker gives it to pyCGM2 in place of BTK.
- **What they produced:** the evidence in PLAN.md's "Workstream P notes" (25 Nov 2026).
- **When to use them again:**
  - whenever `btk_compat.py` changes;
  - for each fix sent to pyCGM2 (`c3d_io_fix.md`, §5);
  - to regenerate the unit tests' reference values.

BTK only ever runs here, in a separate environment built for comparisons. It never ships with OpenMotionLabel.

## Privacy

- The private corpus is only read.
- `make_cases.py`'s cases, and everything `run_cases.py`, `compare_written.py` and `roundtrip.py` write, are derived from patient data.
  - Keep them outside the repository. `make_cases.py` refuses an output folder inside it.
  - Never commit them.
- The scripts themselves contain no data and no subject identifiers.

## 1. Build the reference environment (once)

```bash
tools/btk_reference/build_reference_env.sh ~/btk-reference/env
```

**What it builds** (about 1.5 GB and 10 minutes): a conda environment with:
- Python 3.10, numpy 1.25 and ezc3d;
- BTK 0.4dev, built from BTKCore's last commit (d4c03aa, 2015) with conda-forge's Python 3 patch;
- pyCGM2 4.4rc2 (commit 83112a7), with its Data folder.

**Patches:** `patch_btk.py` makes BTK build with today's toolchain:
- ARM byte order;
- Python linking;
- CMake 3 and later;
- SWIG 4.1 and later;
- template includes for clang.

None of these changes BTK's computations.

**Re-running it** reuses the environment and the downloaded sources, and rebuilds BTK. Tested on macOS (Apple Silicon); Linux is untested.

## 2. Run the comparisons

The scripts run in the reference environment, except `make_cases.py`, which needs OpenMotionLabel's. Start with these settings:

```bash
REF=~/btk-reference/env/bin/python
OUT=~/btk-reference/work          # outside the repository
CORPUS=$OML_PRIVATE_CORPUS
```

**Cases.** Four sessions from four subjects (the static, three gait trials with clean plate contacts, and one trial with artificial gaps), written as the bridge sends them:

```bash
.venv/bin/python tools/btk_reference/make_cases.py "$CORPUS" "$OUT/cases"
```

**Every worker flow, once with BTK and once with the layer**, then the comparisons:

```bash
$REF -I tools/btk_reference/run_cases.py --impl btk --cases "$OUT/cases" --out "$OUT/runs"
```

```bash
$REF -I tools/btk_reference/run_cases.py --impl shim --cases "$OUT/cases" --out "$OUT/runs"
```

```bash
$REF -I tools/btk_reference/compare_runs.py "$OUT/runs"
```

```bash
$REF -I tools/btk_reference/compare_written.py "$OUT/runs"
```

- The flows are CGM1.0, 1.1 and 2.1 calibrate and fit, Kalman and PCA fills, and Zeni, O'Connor and intellEvent events.
- `compare_runs.py` reports each kind of output: markers, angles, forces, moments, powers, fills, events, computed parameters and plates.
- `compare_written.py` compares the files pyCGM2 wrote through each.

**Reading only**, on as many files as you like:

```bash
$REF -I tools/btk_reference/compare_readers.py Test_data "$OUT/cases" "$CORPUS"
```

**Read and write with each, then read back with both:**

```bash
$REF -I tools/btk_reference/roundtrip.py "$OUT/roundtrip" Test_data/*.c3d
```

**Which BTK calls pyCGM2 makes:** class, method, argument types and calling module, written to `trace.json`:

```bash
$REF -I tools/btk_reference/run_cases.py --impl btk --cases "$OUT/cases" --out "$OUT/trace" --trace
```

**BTK's API conventions** (array shapes, copies, enums, events, metadata) on one file:

```bash
$REF -I -u tools/btk_reference/probe_btk.py Test_data/gait01.c3d
```

**The unit tests' reference values.** This checks the layer against BTK on `tests/btk_synthetic.py`; add `--write` to refresh `tests/data/btk_reference.json`:

```bash
$REF -I tools/btk_reference/reference_values.py
```

## What to expect

- **Reading** (`compare_readers.py`): every file identical. Equal infinities count as equal; they occur in the ground reaction wrench where Fz is 0.
- **pyCGM2 runs** (`compare_runs.py`): "0 problems". Only floating-point rounding should remain:
  - about 1e-12 on moments;
  - about 1e-11 on plate wrenches of values up to 1e4–1e5.
- **Written files** (`compare_written.py`, `roundtrip.py`): only encoding differences. The data itself must match.
  - DATA_START, and group and parameter order;
  - POINT:TYPE_GROUPS flattened to 2D;
  - EVENT:GENERIC_FLAGS stored as Integer instead of Byte;
  - dimensions of empty or single-value parameters;
  - ezc3d's own EZC3D and ROTATION groups.
- **`run_cases.py --impl btk`** replaces `btk.Iterate` with snapshot iteration. pyCGM2's `btkTools.cleanAcq` removes points while iterating over them, and with BTK's own iterator that crashes on macOS (see PLAN.md). The worker does the same for the real BTK.
