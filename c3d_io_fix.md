# Plan: correct residuals in `c3d_io`, report the ezc3d bug, send fixes to pyCGM2

Status: plan only (25 Nov 2026). Nothing here is implemented yet.

- Every outward step needs your go-ahead first: the ezc3d issue, and the pyCGM2 issues and PRs.
- Commits and pushes stay yours.

Contents:

1. The problem
2. Fixing `io/c3d_io.py`
3. Small follow-up in the BTK layer
4. Reporting the bug to ezc3d
5. Sending fixes to pyCGM2
6. Order of work and checklist

---

## 1. The problem

### The C3D residual word

Every point sample in a C3D file has a 4th value next to x, y and z. It is a 16-bit word, stored as a float in float-format files. The C3D standard reads it like this:

| Part of the word | Meaning |
|---|---|
| Sign bit set (word < 0) | the sample is invalid (missing) |
| High byte, bits 8–14 | which of cameras 1–7 saw the marker |
| Low byte | the 3D residual, in units of \|POINT:SCALE\| |

### ezc3d 1.7.2 swaps the two bytes

ezc3d reads the low byte as the camera mask and the high byte as the residual. It writes them the same swapped way.

Two independent readers, BTK 0.4 and py-c3d 0.6, follow the standard. The table shows one example of each direction. Both were checked on this Mac in the session that built the BTK layer.

| Sample | Raw word | BTK and py-c3d read | ezc3d 1.7.2 reads |
|---|---|---|---|
| `Test_data/Static.c3d`, LFHD, frame 1 (POINT:SCALE −0.01) | 117.0: high byte 0, low byte 117 | residual 1.17 mm, no cameras | residual 0, cameras 1, 3, 5, 6, 7 |
| ezc3d asked to write residual 1.17 mm and camera 1 | 29697.0: high byte 116, low byte 1 | residual 0.01 mm, cameras 3, 5, 6, 7 | residual 1.16 mm, camera 1 |

The frame-to-frame values in `Static.c3d` (1.16, 1.17, 1.18 mm) only make sense as residuals. Read as camera masks, they would mean cameras switching on and off in a static trial.

### What it does to OpenMotionLabel today

**Reading Vicon files**
- `Trial.residuals` actually holds the camera byte × scale, which is 0 in most of our exports.
- `Trial.camera_masks` holds bits 0–6 of the real residual.
- So the Phase 0 finding that residuals are only 0 or −1 came from ezc3d. It appears in PLAN.md §3 (line 200) and §4.0 (line 216).
- In fact, some exports store a zero word, with no residual information, while `Static.c3d` stores real residuals of about 1.2 mm.

**Round trips**
- OpenMotionLabel writes back what it read, through the same swap, so the original words survive.
- The exception is a residual byte of 128 or more, i.e. 1.28 mm or more at a 0.01 scale. ezc3d keeps only 7 bits of it.

**Values OpenMotionLabel sets itself**
- Filled samples get residual 0 and no cameras, i.e. word 0. That is correct.
- Synthetic trials have their camera bits written into the residual byte. That matters for synthetic data only.

**What is not affected**
- Gap detection, because it uses the sign bit.
- Coordinates, analogs, events and metadata.
- Labeling and gap filling: no algorithm reads residual magnitudes. `core/state.py`, `eval/synth.py` and the pyCGM2 service only copy them along.
- pyCGM2's BTK layer (`bridges/pycgm2/btk_compat.py`): it already decodes and writes the point block the standard way.

---

## 2. Fixing `io/c3d_io.py`

**Goal:** OpenMotionLabel reads and writes the residual word the way the standard, BTK, py-c3d and Vicon define it. This must hold whichever ezc3d version is installed.

**Approach**
- Keep ezc3d for everything else.
- On read, decode the 4th words straight from the file's data block.
- On write, rewrite them after ezc3d has written the file.
- This is the technique `_patch_header_scale` already uses, and the one the BTK layer uses in `_raw_points` and `_patch_points`.

**Not this:** don't simply swap ezc3d's two fields back. That loses bit 7 of the residual, and it would silently break the day ezc3d fixes its bug.

### Steps

**1. Write the tests first.** They should fail today.

- **a. Decoding.** Make a synthetic file with known raw words: write it with ezc3d, then patch the words in place. Then check `Trial.residuals` and `Trial.camera_masks` for these cases:
  - word 117 at scale −0.01 → residual 1.17, no cameras;
  - `(0b101 << 8) | 40` → residual 0.40, cameras 1 and 3;
  - word 200 → 2.00 mm, a byte of 128 or more;
  - word −1 → missing.
- **b. Encoding.** Write a trial with residuals `[0, 0.37, 1.17, 2.0]` and some camera masks. Then:
  - read the raw words back from the file and check their layout;
  - cross-check with py-c3d, whose columns 3 and 4 are residual and cameras.

  py-c3d is already a test dependency, so CI checks against an independent reader without needing BTK.
- **c. Rewrite one existing test.** `tests/test_c3d_io.py::test_header_scale_matches_point_scale_and_residuals_keep_precision` (line 163) builds its input with ezc3d's swapped writer. Build it with the standard layout instead.
- **d. Fix the fixtures.** Make `build_c3d` in `tests/conftest.py` write standard-layout words (patch them after `c.write`), so the fixtures look like Vicon files.

**2. Add a decoding helper:** `_residual_words(path, c, n_frames)` in `c3d_io.py`.

- *Inputs:* use ezc3d's own view of the file, as `btk_compat._raw_points` does:
  - `c.c3d_swig.header()`: `dataStart()`, `nb3dPoints()`, `nbAnalogsMeasurement()` and `scaleFactor()`;
  - `c.c3d_swig.parameters().processorType()`: 84 Intel, 85 DEC, 86 MIPS.
- *Read:* frames × (4 × points + analog values) numbers in one `np.frombuffer` call:
  - float32 when the scale is negative, int16 when it is positive;
  - DEC floats: swap the 16-bit halves, then divide by 4.
- *Return:* the 4th word of each point as int16, with C semantics (truncate the float, wrap to 16 bits).
- *Fallback:* return `None` when the block is short or inconsistent, e.g. a truncated file. The reader then falls back to ezc3d's fields and records a warning.

**3. Use it in `_trial_from_ezc3d`** (`c3d_io.py:290`).

- Replace the residual and mask block (lines 299–305) with:
  - missing = `word < 0`;
  - residual = `(word & 0xFF) × |scale|`, i.e. the low byte read as unsigned, as in the standard and py-c3d. BTK reads it as signed; that is a BTK quirk and should not be copied;
  - camera mask = `(word >> 8) & 0x7F`.
- Keep the other missing-sample rules on line 307: coordinates that aren't finite, or all exactly zero.
- `read_c3d` (line 283) already has the path to pass along.

**4. Rewrite the words in `write_c3d`** (`c3d_io.py:459`).

- Where: after `c.write(tmp)` and `_patch_header_scale` (line 487), add `_patch_residual_words(tmp, ...)`.
- What each point's 4th value becomes, written as float32:
  - `-1` where the sample is missing;
  - otherwise `(mask & 0x7F) << 8 | clip(rint(residual / |scale|), 0, 255)`.
- Layout: take it from the written file's header and data shape. ezc3d always writes Intel float.
- `_write_points` (line 594) can keep handing ezc3d its arrays; the patch overwrites them.
- Residuals stay quantized to \|POINT:SCALE\|, which is 0.01 mm in Vicon files. Clip values above 255 steps, and warn.

**5. Tidy up.** Keep `_pack_masks` and `_unpack_masks` (lines 443–453) only if the fallback path still needs them.

**6. Update the documentation.**

- *`c3d_io` module docstring, lines 12–15:* describe the residual word. Say that some exports store a zero word while others store real residuals.
- *`Trial.residuals` docstring, line 104:* units are mm, quantized to \|POINT:SCALE\|, and 0 can mean interpolated or unknown.
- *PLAN.md:* correct §3 (line 200), §4.0 (line 216), and the Phase 0 note about residuals.

**7. Migration.** Nothing needs converting.

- Files OpenMotionLabel already wrote from Vicon data kept their original words (swapped twice), except residual bytes of 128 or more.
- Synthetic files from OpenMotionLabel's generators have camera bits in the residual byte. Tests generate theirs on the fly; regenerate any saved ones.
- Edit logs (`.oml.jsonl`) don't hold residuals.

**8. Verify.**

- *Test suite:* the full suite, with the new tests passing on all three systems in CI.
- *Private corpus:* opt-in, as a `pytest -m private` test or a script.
  - For every file, OpenMotionLabel's residuals and masks must equal py-c3d's. They must also equal the BTK layer's wherever the residual byte is under 128.
  - Read → write → read must keep every raw 4th word identical, compared byte for byte, for every file.
- *Timing:* `read_c3d` on `Test_data/Trial_1.c3d` (19k frames), before and after. The extra read should cost tens of milliseconds.
- *Pending:* no Windows or Nexus access. Later, open a file OpenMotionLabel wrote in Nexus and check the residuals and camera contributions.

**9. Effort.** About a day for the code and tests, plus half a day for the corpus checks and documentation.

---

## 3. Small follow-up in the BTK layer

I found this while writing the plan. It isn't fixed.

- **The gap:** in BTK, `btkAcquisition.RemovePoint(iterator)` returns an iterator to the next item. The same holds for `RemoveAnalog`, `RemoveEvent` and the collections' `RemoveItem`. In `btk_compat.py` they return `None`.
- **Who hits it:** pyCGM2's `btkTools.clearPoints` loops `i = acq.RemovePoint(i)`, so with the layer it would fail right after its first removal. Only pyCGM2's apps call `clearPoints`, not the flows the bridge uses. That is why the comparisons didn't catch it.
- **The fix:** return the iterator, as BTK does, and add a unit test in `tests/test_btk_compat.py` that runs the same loop.

---

## 4. Reporting the bug to ezc3d

Repository: `pyomeca/ezc3d`.

1. **Get your go-ahead.** The issue is public and goes out under your GitHub account.
2. **Check what already exists.** Search the issues and changelog for "residual", "camera mask" and "cameraMask". If a newer release fixes it, test that release and just record the version in OpenMotionLabel.
3. **Build a synthetic reproduction only.** Never attach Test_data or corpus files. The script should do two things:
   - write a one-point C3D with a residual word of 117 at POINT:SCALE −0.01, with raw bytes or py-c3d, and read it with ezc3d and with py-c3d;
   - do the reverse: let ezc3d write residual 1.17 and camera 1, and print the raw word (29697).
4. **Draft the issue.**
   - *Title:* "Residual and camera-mask bytes swapped in the point residual word".
   - *Versions:* ezc3d 1.7.2; Python 3.10 and 3.13; macOS arm64. Windows and Linux can come from CI.
   - *Expected:* the C3D User Guide's layout (high byte cameras, low byte residual × \|scale\|). Mention that BTK and py-c3d agree with it.
   - *Actual:* what ezc3d reads and writes, as in the table in §1.
   - *Impact:*
     - Vicon residuals read as 0;
     - residuals ezc3d writes land in the camera byte for other readers;
     - a residual of 1.28 mm or more at a 0.01 scale sets the sign bit, so other readers treat the sample as missing.
   - *Reproduction:* the script from step 3.
   - *Offer:* help with a fix.
5. **Optionally, a PR** to ezc3d's C++ point read and write code, but only if the maintainers want one.
6. **After their fix.** OpenMotionLabel's raw decoding (§2) stays correct with fixed and unfixed versions alike. Note the fixed version in the `c3d_io` docstring.

---

## 5. Sending fixes to pyCGM2

Upstream: `pyCGM2/pyCGM2`, master. The locations below are at commit 83112a7 (4.4rc2, 12 Nov 2026). Re-check them on current master first.

### 5.1 What to send, smallest and most important first

**1. Don't remove points while iterating over them**
- Where: `pyCGM2/Tools/btkTools.py`, three loops:
  - `smartReader`'s USERMO loop (lines 66–78);
  - `keepAndDeleteOtherPoints` (lines 350–352);
  - `cleanAcq` (lines 1459–1472).
- Why: with BTK, removing inside `btk.Iterate` reads freed memory. It works by luck on Windows and crashes on macOS. `cleanAcq` runs in every CGM calibration and fitting.
- Fix: collect the labels first, then remove.

**2. intellEvent model paths**
- Where: `pyCGM2/Lib/eventDetector.py`, lines 130–131.
- Why: the paths are joined with Windows separators inside the function, so intellEvent fails on macOS and Linux.
- Fix: use `os.path.join`.

**3. Package path constants**
- Where: `pyCGM2/__init__.py`, lines 27–74 (10 literals).
- Why: they only work on Windows. `"pyCGM2\Settings\\"` is also an invalid escape, which raises a SyntaxWarning since Python 3.12.
- Fix: use `os.path.join`.

**4. OpenSim paths for CGM2.2–2.5**
- Where:
  - `pyCGM2/Lib/CGM/cgm2_2.py` to `cgm2_5.py`: 6 literals each (e.g. `cgm2_4.py` lines 226–239 and 494–507);
  - `Lib/CGM/musculoskeletal/cgm2_2.py` and `cgm2_3.py`: 1 each;
  - `pyCGM2/Model/Opensim/**`: 55 literals in 10 files.
- Why: off Windows, CGM2.2–2.5 can't find their OpenSim models and setup files.
- Workaround in OpenMotionLabel (27 Nov 2026): the worker loads `pyCGM2.Lib.CGM.*` and `pyCGM2.Model.Opensim*` with `/` separators off Windows (`PortablePaths` in `worker.py`). Keep it for pyCGM2 versions without this fix.
- Related, to mention in the PR: `opensimFilters.opensimFittingFilter.run` is called inside a bare `try/except` in `cgm2_x.fitting`, so any OpenSim failure only logs "IK solver fails" and the angles silently come from the fit without IK. Re-raising, or returning the failure in the anomaly report, would make it visible.

**5. Remaining library paths**
- Where: `Utils/files.py` (13, its session-copy helpers), `Lib/analysis.py`, `Lib/plot.py`, `Report/normativeDatasets.py`, `normativeDataHelpers.py`, `EMG`, `IMU`, `Mek`, `Tools/uiTools.py`, `Tools/opensimTools.py`, `generatePipeline.py` and `flow`.
- Why: the same problem, outside the bridge's paths. There are 133 literals in 34 library files in total; the Nexus and QTM apps have more.

**6. Packaging**
- Where:
  - `recipe/meta.yaml`: `skip: true  # [not win]` (line 14), `xcopy` (lines 18–19);
  - the classifiers in `setup.py` (line 65);
  - the `Data` folder, which pip doesn't install.
- Why: the conda package is Windows-only, and a pip install needs the `Data` folder copied by hand.

**7. CI**
- Where: `.github/workflows`, which today only deploys the documentation.
- What: a smoke test on Windows, macOS and Linux: CGM1.1 calibrate and fit, Kalman fill and intellEvent.

**8. Discussion, not a PR: replacing BTK**
- Why: BTK has been unmaintained since 2015 and is Windows-only on conda-forge.
- What to share: the evidence in PLAN.md's "Workstream P notes".
- Two routes to propose:
  - pyCGM2 reads and writes through ezc3d directly;
  - pyCGM2 uses OpenMotionLabel's BTK layer, published as a standalone MIT package. Publishing it would be a separate decision of yours.

### 5.2 Step by step

1. **Go-ahead and account.**
   - Nothing public happens without your go-ahead.
   - Issues and PRs go out under your GitHub account.
   - You make the commits and pushes, as in OpenMotionLabel. I can prepare branches or patches locally when you ask.
2. **Re-check upstream.**
   - See what changed since the pinned commit: `git log 83112a7..origin/master`.
   - Re-run the searches behind §5.1, since line numbers will have moved.
   - Search open and closed issues and PRs for "macOS", "Linux", "BTK", "path", "intellEvent" and "cleanAcq", to avoid duplicates.
   - Read the README and any contributing notes.
3. **Open one issue first**, e.g. "Running pyCGM2 on macOS and Linux".
   - Summarize fixes 1–4, each with a reproduction.
   - Propose small PRs in the order of §5.1, and offer the CI job.
   - Ask how the maintainer likes PRs: target branch, style, Python range, tests.
   - Say that contributions are under CC-BY-SA-4.0, like the rest of pyCGM2.
4. **Fork and clone outside the OpenMotionLabel repository**, e.g. `gh repo fork pyCGM2/pyCGM2 --clone` in `~/Github/pyCGM2-fork`. pyCGM2's code never enters OpenMotionLabel.
5. **One branch per fix**, from upstream master: `fix/iterate-remove`, `fix/intellevent-paths`, `fix/init-paths`, `fix/opensim-paths`, `packaging/cross-platform`, `ci/smoke-tests`.
6. **Keep each change minimal.**
   - No reformatting; keep the existing style.
   - Use `os.path.join` or `pathlib`.
   - For fix 1, iterate over a list: `labels = [p.GetLabel() for p in btk.Iterate(acq.GetPoints())]`, then remove.
7. **Test each branch.**
   - Install the branch into a pyCGM2 environment (`pip install --no-deps <fork>`, with the `Data` folder copied).
   - Run OpenMotionLabel's real-pyCGM2 tests against it: `OML_PYCGM2_PYTHON=<env python> pytest -m pycgm2`.
     - Once with `OML_PYCGM2_BTK=ezc3d`.
     - Once with `btk` where BTK exists: Windows, or the scratch build on this Mac.
   - For fix 4: `tests/test_pycgm2_real.py` already runs CGM2.4 and 2.5 with OpenSim (it skips without OpenSim). Test the branch with OpenMotionLabel's workaround switched off, or the workaround hides the fix.
   - For Windows and Linux: temporarily point OpenMotionLabel's `pyCGM2 bridge` workflow at the fork branch (clone URL and `PYCGM2_COMMIT`), and start it by hand. Pushing that change needs your go-ahead.
   - For fix 1: confirm with BTK that the results don't change, using `tools/btk_reference/` (`run_cases.py`, then `compare_runs.py`; see its README). `build_reference_env.sh` rebuilds the BTK environment on macOS.
8. **Commit, push and open the PR**, linking the issue. You do this, or I do it with `gh` after your explicit go-ahead.
   - PR text: the problem, a reproduction, the change, how it was tested, and on which platforms.
9. **Review.** Answer comments, keep PRs small, and rebase on master.
10. **After each merge, in OpenMotionLabel:**
    - bump `PYCGM2_COMMIT` in `.github/workflows/pycgm2.yml` and `TESTED_VERSIONS` (`bridges/pycgm2/client.py:42`);
    - keep the worker's workarounds (path rewrite, intellEvent paths, snapshot `Iterate`) for older pyCGM2 versions, and gate them by version once a release contains the fixes;
    - update the README and PLAN.md.

### 5.3 Rules

- Never copy pyCGM2 code into OpenMotionLabel (CC-BY-SA); patches live in the fork.
- No patient data in issues or PRs: use synthetic files or pyCGM2's own test data.
- Take outward steps one at a time, each with your go-ahead.

---

## 6. Order of work and checklist

| # | Work | Needs your go-ahead | Status |
|---|---|---|---|
| 1 | `c3d_io` residual fix, with tests and corpus checks (§2) | no (local) | not started |
| 2 | BTK layer: remove-by-iterator returns the next iterator (§3) | no (local) | not started |
| 3 | ezc3d issue (§4) | yes | not started |
| 4 | pyCGM2 discussion issue (§5.2, step 3) | yes | not started |
| 5 | pyCGM2 PRs 1–3: iteration, intellEvent paths, path constants | yes | not started |
| 6 | pyCGM2 PR 4: OpenSim paths, plus CGM2.4 in our real tests | yes | not started |
| 7 | pyCGM2 PRs 5–7: remaining paths, packaging, CI | yes | not started |
| 8 | Discussion on replacing BTK (§5.1, item 8) | yes | not started |
