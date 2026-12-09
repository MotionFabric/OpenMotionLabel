# OpenMotionLabel — plan for an open-source alternative to Vicon Nexus labeling

> **Status (29 Nov 2026):** Phases 0 to 8 are built; 1.0.0rc1 is ready to publish from github.com/MotionFabric/OpenMotionLabel (docs at motionfabric.github.io/OpenMotionLabel). Verified on macOS only. Auto-labeling of the hands and of marker sets with markers missing (e.g. no RBAK) is the main weakness (Phase 8 notes, public data). Still open: CI on GitHub (Windows, Linux), opening exported files in Nexus, Firefox and Safari, a real tunnel, and the Phase 3 targets. See the phase notes in §8.
>
> Earlier status (23 Nov 2026): Phases 0 (foundations), 1 (viewer) and 2 (manual editor) are built and tested locally on macOS. Phase 3 (static auto-labeling) works on standing statics; it is a work in progress that misses its acceptance targets, with the improvements planned after 1.0. Phase 4 (auto-labeling of walking trials) is built: with the session's labeled static it meets its targets for every marker but the arms, where the two wrist-bar markers can come out swapped (see "Phase 4 notes"). Still open: CI on GitHub (Windows, Linux, Python 3.10–3.12), opening exported files in Nexus and pyCGM2 (no Windows or Nexus access for now), checking the UI in Firefox and Safari, and timing labeling sessions with a person. See the phase notes in §8.

## Context

Gait labs using Vicon depend on Nexus, a paid, Windows-only tool, to turn reconstructed but **unlabeled** trajectories into labeled markers (usually CGM / Plug-in Gait) before modeling. Mokka was the closest open-source tool, but its last release was 0.6.2 in May 2013. It is built on C++/Qt4/VTK5 and no longer builds on modern macOS or Apple Silicon. It also never had auto-labeling or gap filling.

**Goal:** a cross-platform (macOS/Windows/Linux) tool with a browser UI that:
- imports unlabeled Vicon Nexus C3D files (markers, force plates, analogs);
- auto-labels markers against a marker-set template (CGM/PiG built in, custom sets supported);
- lets the user fix labels quickly by hand;
- fills gaps, filters, shows force plates and GRF, and detects gait events;
- writes a C3D that Nexus, pyCGM2 and OpenSim accept;
- hands labeled trials to pyCGM2 to run the CGM and check the labels, on Windows, macOS and Linux.

The project folder `/Users/nicolas/Github/nvanvlasselaer/OpenMotionLabel` contains only `Test_data/`, four Vicon C3Ds that serve as reference cases:
- `Static.c3d`: chaotic `*N` channels and a whole-body L/R label swap;
- `Kop01.c3d`: fast motion, with extra markers on the body;
- `Trial_1.c3d`: walking, 19k frames, 3 force plates;
- `gait01.c3d`: processed PiG trial with model-output channels and 2 plates.

There is no code yet, so this is a new build.

### Decisions already made
| Topic | Decision |
|---|---|
| Runtime | **Local Python backend + browser UI.** `pip install openmotionlabel` → `oml serve` opens the browser at `127.0.0.1`. The same engine runs headless as `oml label …` for batch jobs. |
| Labeling v1 | **Template fit + tracking**, like Nexus Auto-Initialize plus kinematic fit, and Qualisys AIM. No training data needed. ML is a later plugin. |
| v1 scope | Labeling, manual editor, **gap filling, force plates/GRF view, gait events, filtering**, C3D export. |
| Test data | The user has only **labeled** data (≈3,160 fully labeled PiG trials, private patient data). Unlabeled ground truth is **synthesized** from them. |
| Mokka | **Used as a reference, not forked.** Its Qt4/VTK5 C++ can't run in a browser and no longer builds. The parts worth keeping (UX, BTK force-plate and event algorithms, VSK sticks) are rebuilt on a modern stack. |
| Frontend | React + TypeScript + Vite, three.js (@react-three/fiber), uPlot, Zustand. |
| License | **PolyForm Noncommercial 1.0.0.** |
| Distribution | v1.0: `pip install` / `uvx` (wheel with the bundled UI). Standalone executables come after 1.0. |
| pyCGM2 | **Optional external dependency**, run as a separate process in its own conda environment through a small worker (§5.6). It provides CGM modeling and model-based label checks, Kalman/PCA gap filling, extra event detectors and anomaly checks. pyCGM2 reads and writes C3D files through BTK, which is published for Windows only; the worker gives pyCGM2 a BTK-compatible layer over ezc3d instead, so pyCGM2 runs on Windows, macOS and Linux (§1, workstream P, done 25 Nov 2026). Everything else runs on all three OSes regardless. |

---

## 1. What to reuse, and what not to

| Source | License | Use |
|---|---|---|
| **Mokka 0.6.2** (real source: `Tools/Mokka` on the `pre-mokka-deletion` branch of github.com/Alzathar/b-tk.googlecode.backup. The `Biomechanical-ToolKit/Mokka` repo is only a 2013 PythonQt proof of concept) | BSD-3 | **Reference, not a fork.** Qt4/VTK5 UI can't run in a browser. Borrow its UX: model tree (Markers / Virtual / Force plates / Analogs / Events / Segments), VST/VSK sticks and segments, GRF "butterfly" and COP path views, marker property editing with undo. |
| **BTK (BTKCore)**, dead since 2015 | BSD-3 | Port algorithms with attribution: force-plate types 1–6 wrench math, `GroundReactionWrenchFilter` (COP), `AnalogOffsetRemover`, GRF-based event detector. |
| **ezc3d 1.7.x** (pyomeca) | MIT | **C3D read/write engine.** Handles LABELS2+, Vicon quirks, force-plate types 1–4 (COP, free moment). Already installed in the user's conda env. |
| **auto-marker-label** (Clouthier 2021) | Apache-2.0 | Later ML plugin (LSTM + Hungarian). Its post-processing ideas (segment distance checks, trajectory splitting at jumps) are useful in v1. |
| **gapfill** (mkjung99), **MoGapFill** | MIT | Reference for pattern and rigid-body fill. Kalman and PCA fills come from pyCGM2; MoGapFill is an MIT fallback for machines without pyCGM2. |
| **pyCGM2** (GitHub `Master`, 4.4rc2) | **CC-BY-SA-4.0** (share-alike) | **Optional external dependency**, installed by the user and called as a separate process through the bridge (§5.6). Never copied into the repo. See the next subsection. |
| gcvspline (Woltring GCVSPL) | GPL-3 | Avoid as a dependency. Reimplement a quintic or smoothing spline with scipy. |
| mocap-web-viewer (JEbbecke) | PolyForm **Noncommercial** | Not OSI-licensed: study the UX only, copy no code. |
| **User's own `Gait_analysis` repo** | user-owned | Reuse directly: `gait/io.py` (ezc3d reader + validity mask, `parse_vsk()`), `gait/events.py` (Zeni 2008 events), `dashboards/animation.py` (`SKELETON_CONNECTIONS`, PiG stick list). |

**Project license:** PolyForm Noncommercial 1.0.0 (noncommercial use only). CC-BY-SA and GPL code stays out of the repository.

### pyCGM2 as an external dependency (checked 22 Nov 2026)
- **Which version:** the GitHub `Master` branch, 4.4rc2 (a release candidate from July 2025; the repo is still active). The PyPI package stops at 4.2 (2022), supports only Python 3.7 and pins numpy 1.18, so it can't be used.
- **What it needs:** Python 3.9–3.11 (64-bit), numpy <1.26, **BTK** and **OpenSim**, all from conda: either its `environment.yml` or its own `pyCGM2` conda channel.
- **Windows-only in practice:**
  - BTK's only Python 3 build is conda-forge `btk 0.4.dev0` for win-64 (last upload Nov 2022). There is none for macOS or Linux.
  - pyCGM2's conda package is win-64 only, its recipe skips other platforms, and `pyCGM2/__init__.py` builds paths with Windows `\\` separators.
  - OpenSim itself has conda builds for all three OSes.
- **No upstream test CI:** its only GitHub workflow deploys documentation.
- **What this means for OpenMotionLabel:**
  1. **The core never imports pyCGM2.** C3D I/O, labeling, the editor, spline/pattern/rigid fill, Butterworth filtering, force plates, force-plate events and export work on all three OSes, on Python 3.10–3.13 with numpy 2.
  2. **pyCGM2 runs as a separate process** in its own conda environment, through the bridge (§5.6). That avoids its version pins and keeps a clean line between our MIT code and its CC-BY-SA code: we ship none of it, and the user installs it.
  3. **Where no pyCGM2 environment is found**, pyCGM2-backed features show as unavailable, with the reason and the setup steps.
- **What we call:**
  - CGM1.0–2.5: `pyCGM2.Lib.CGM.cgm1 … cgm2_5` → `calibrate(DATA_PATH, calibrateFilenameLabelled, translators, …)` and `fitting(model, DATA_PATH, reconstructFilenameLabelled, …)`. Both work on files.
  - Gap filling: `Gap.gapFilters.GapFillingFilter` with `Burke2016KalmanGapFillingProcedure` or `Gloersen2016GapFillingProcedure`.
  - Events: `Lib.eventDetector.oconnor` and `intellEvent`; `ForcePlates.forceplates.matchingFootSideOnForceplate` and `detectGaitConsecutiveForcePlates`.
  - Checks: `Anomaly.anomalyDetectionProcedures` (`MarkerAnomalyDetectionRollingProcedure`, `GaitEventAnomalyProcedure`, `ForcePlateAnomalyProcedure`, `AnthropoDataAnomalyProcedure`) and `Model.Procedures.modelQuality`.
  - Anthropometrics: `Nexus.vskTools.Vsk` and `getFromVskSubjectMp`.
  - Marker lists and translators: `Model.CGM2.cgm` / `cgm2` and `Settings/CGM*-pyCGM2.settings`, used to check our own CGM templates.
- **What we still keep ourselves:**
  - The CGM marker-set YAML. The labeling engine needs clusters, mirror pairs and canonical positions that pyCGM2 doesn't define, and the core must work without pyCGM2.
  - The simple, interactive-speed tools in point 1.
- **License handling:**
  - Separate process and file exchange, with no vendored code.
  - Attribution in README and NOTICE.
  - Fixes to pyCGM2 itself go upstream to pyCGM2, under its license.
  - Post-1.0 standalone executables won't bundle pyCGM2.
  This is the usual way to keep share-alike terms from reaching our code, but it isn't legal advice.

### Making pyCGM2 run on macOS and Linux (v1 workstream P)
**Status (25 Nov 2026): done with Fallback B.** The worker gives pyCGM2 `bridges/pycgm2/btk_compat.py`, a BTK-compatible layer over ezc3d and numpy, instead of BTK. On identical C3D files, pyCGM2 gives the same results through it as through BTK. The details and evidence are in "Workstream P notes" after the Phase 7 notes. BTK binaries are no longer needed on any system. The upstream pyCGM2 fixes (step 2) are still worth offering. The plan as written on 22 Nov follows.

**What stood in the way (checked 22 Nov 2026):**
- **BTK was never built for macOS or Linux on conda-forge.** The `btk-feedstock` recipe builds BTKCore's last commit (Dec 2015) with a 484-line patch for Python 3 and newer compilers, but it has only a Windows build script (`bld.bat`) and `skip: true # [not win]`. BTK itself was cross-platform until 2015.
- **Someone already got BTK running on ARM with Python 3.** The `d4tt1e/BTKCore` fork (24 Mar 2026) needed only 2 lines: Python 3 `print()` in `CMake/FindNumPy.cmake`, and `__aarch64__`/`__arm__` in the little-endian check of `Code/IO/btkBinaryByteOrderFormat.h`.
- **pyCGM2 builds paths with Windows separators:** 214 string literals in 62 files. Most are in the Nexus and QTM apps, which the bridge never uses. The ones on the bridge's path:
  - `__init__.py` (12);
  - `Utils/files.py` (19);
  - the OpenSim interface used by CGM2.2–2.5 (~30);
  - `Lib/CGM/cgm2_4.py` (6, OpenSim model and IK-setup paths);
  - `Lib/eventDetector.py` (2, intellEvent model paths).
- **Windows-only extras to guard:** `viconnexusapi` (Vicon's Nexus SDK, imported at module level in 17 app files), `os.startfile` (6 files), and `xcopy` in the conda recipe.
- **Everything else already exists on macOS and Linux:** OpenSim 4.5 with Python 3.10/3.11 (osx-arm64, osx-64, linux-64), numpy 1.23–1.25 and onnxruntime.

**Steps:**
1. **BTK for osx-arm64, osx-64 and linux-64** (1–2 wk):
   - Add a `build.sh` to the conda-forge recipe that mirrors `bld.bat` (CMake, `BTK_WRAP_PYTHON=1`, shared libraries, an older C++ standard such as C++11 for modern clang and gcc), plus the 2-line ARM fix.
   - Build for Python 3.9–3.11 with numpy <2, which is pyCGM2's range.
   - Pass BTK's own Python tests, and check that reading `Test_data/` gives the same points, analogs and force-plate wrenches as BTK on Windows.
   - Open a PR to `conda-forge/btk-feedstock` and offer to co-maintain it. Until it's merged, publish the builds on a project conda channel.
2. **A portable pyCGM2** (1–2 wk, plus review time):
   - Replace the hard-coded separators with `os.path.join`/`pathlib`, starting with the files on the bridge's path, then the rest.
   - Import `viconnexusapi` lazily, guard `os.startfile`, and let the conda recipe build on every OS.
   - Add a GitHub Actions smoke test on Windows, macOS and Linux: CGM1.1 and CGM2.4 calibrate + fit on pyCGM2's own test data, Kalman fill and intellEvent. That also gives pyCGM2 the test CI it lacks.
   - Agree on the approach with the pyCGM2 maintainer before writing the PR. Until it's merged, Mac and Linux users install pyCGM2 from a fork branch, kept in its own repository under CC-BY-SA, never inside OpenMotionLabel.
3. **Go/no-go after a 1-week spike on Apple Silicon**, during Phase 0–1. If native BTK fails:
   - **Fallback A, if the Linux build works:** run the worker in a Linux container (Podman, Colima or Docker). The bridge only needs a launch command (`pycgm2.command`) and a shared temp folder, so nothing else changes.
   - **Fallback B, if BTK can't be built outside Windows at all:** write a BTK-compatible Python module over ezc3d covering what pyCGM2 uses: 17 classes (`btkAcquisition`, `btkPoint`, `btkAnalog`, `btkEvent`, `btkMetaData`, `btkForcePlatformsExtractor`, `btkGroundReactionWrenchFilter`, …), `btk.Iterate`, and roughly 80–110 methods. Check it output-for-output against real BTK on Windows. About 3–5 weeks, and a last resort, because it must reproduce BTK's numbers exactly.

Outward steps (PRs, publishing a conda channel, contacting the maintainer) happen only with your go-ahead.

**End state (as reached):** on any OS, a conda environment with Python 3.10, numpy 1.25, `ezc3d` (no BTK), `opensim` for CGM2.2–2.5, and pyCGM2 installed from source. `oml pycgm2 doctor` confirms it works and says which BTK pyCGM2 is using.

---

## 2. Architecture

```
┌──────────── Browser (Chrome/Edge/Firefox/Safari) ──────────────┐
│ React + TypeScript + Vite                                      │
│  ├─ 3D viewport: three.js / @react-three/fiber (InstancedMesh) │
│  ├─ Timeline + plots: uPlot (fast time series)                 │
│  ├─ State: Zustand (mirror of the session + typed arrays)      │
│  └─ API client: REST (JSON) + binary Float32Array endpoints,   │
│     WebSocket for command patches + job progress               │
└───────────────▲────────────────────────────────────────────────┘
                │ http://127.0.0.1:<port>/?token=<random>
┌───────────────┴──────── Python ≥3.10 (FastAPI + uvicorn) ──────┐
│ server/    routes, session manager, token + Host-header check  │
│ core/      Trial, Tracklet table, state, commands, history     │
│ io/        C3D (ezc3d), VSK/VST, PROCESSING params, MKR/MP     │
│ markerset/ YAML library (PiG, CGM1.0–2.5) + custom builder     │
│ model/     geometry (Kabsch/Umeyama), clusters, subject model  │
│ labeling/  tracklets, static fit, RANSAC seed, propagation     │
│ learn/ eval/ gapfill/ filters forceplates events bridges/      │
│ cli.py     `oml serve|label|static|calibrate|learn|eval|apply` │
└────────────────────────────────────────────────────────────────┘
```

```
        Python backend (above)
                │  JSON-lines over stdin/stdout · data as temp C3D files
┌─── separate pyCGM2 conda env (optional; Windows/macOS/Linux) ──┐
│ bridges/pycgm2/worker.py (MIT; Python 3.9–3.11; no OML imports)│
│   imports pyCGM2 4.4.x, BTK, OpenSim                           │
│   info · models · mp_from_vsk · calibrate · fit · anomalies    │
│   gapfill · events                                             │
└────────────────────────────────────────────────────────────────┘
```

- **The backend owns the state.** The server holds the authoritative session: loaded trials, label assignments and the undo stack. The UI and CLI both send the same **commands**, and the server returns small diffs. On localhost each round trip is a few milliseconds.
- **Binary transfer.** Point data goes as `Float32Array` (`frames × points × 3`, NaN for gaps): a 4 MB C3D is about 6 MB raw and loads at once.
- **Security.** Bind only to 127.0.0.1, require a random per-launch token, and reject unexpected `Host` headers to guard against DNS rebinding. No telemetry. Remote access is opt-in (26 Nov 2026), through a tunnel such as Cloudflare Tunnel:
  - the tunnel's host names must be allowed explicitly (`oml serve --public-host`);
  - over HTTPS the session cookie is Secure;
  - no response sends a referrer, API responses are not cached, and pages can't be framed;
  - the data then cross the tunnel provider's network, so the README asks for Cloudflare Access in front and a check with the data protection officer.
- **pyCGM2 bridge (optional).** pyCGM2 runs as a separate process in its own conda environment, started on demand and kept alive for the session (§5.6). The core never imports it, so OpenMotionLabel's dependencies aren't tied to pyCGM2's pins (Python ≤3.11, numpy <1.26, BTK).
- **Packaging.**
  - The frontend build is bundled inside the Python wheel (`openmotionlabel/web/`), installable with pip or `uvx openmotionlabel`.
  - CI runs on Ubuntu, macOS (arm64 and x86) and Windows with Python 3.10–3.13.
  - After 1.0: a PyInstaller single-file app for locked-down hospital PCs, and a conda-forge recipe.

### Repository layout
```
OpenMotionLabel/
  pyproject.toml  LICENSE  README.md  CONTRIBUTING.md  mkdocs.yml
  src/openmotionlabel/
    cli.py                    # typer
    server/{app.py, session.py, routes_*.py, ws.py}
    core/{trial.py, tracklets.py, state.py, commands.py, history.py, project.py}
    io/{c3d_io.py, vsk.py, processing_params.py, mkr_mp.py, trc.py}
    markerset/{schema.py, from_trial.py,
               library/{pig_lower, pig_full, cgm10, cgm10_kad, cgm11, cgm21…cgm25}.yaml}
    model/{geometry.py, clusters.py, subject.py, calibrate.py}
    labeling/{tracklet_build.py, static_consensus.py, template_fit.py, cluster_ransac.py,
              scoring.py, propagate.py, conflicts.py, swaps.py, ghosts.py,
              validate.py, bootstrap.py, pipeline.py}
    learn/{corpus_clean.py, corpus_stats.py}
    eval/{synth.py, metrics.py, run_eval.py}
    gapfill/{spline.py, pattern.py, rigid.py, pca.py}
    filters.py  forceplates.py  events.py
    bridges/pycgm2/{client.py, discovery.py, protocol.py, worker.py}  # worker.py runs in the pyCGM2 env
    web/                      # built frontend (generated, git-ignored)
  frontend/
    package.json  vite.config.ts  tsconfig.json
    src/{main.tsx, App.tsx, api/, store/, viewport/, timeline/,
         panels/{DataManager, MarkerList, Graphs, GapFill, Events, ForcePlates, Inspector}}
  tests/          # pytest; tests/data/ holds only synthetic or public files; tests/bridge/ runs with -m pycgm2
  .github/workflows/{ci.yml, pycgm2.yml, release.yml}
```

---

## 3. Vicon C3D specifics to handle (checked on the user's files)

- **Partly labeled files are normal.** Unlabeled `*N` points sit next to labeled markers in the same file (`Static.c3d`: 113 points, 56 of them `*N`). The tool starts from whatever labels exist; a "relabel all" mode ignores them.
- **Unlabeled names** are `*0 … *N`. Each `*N` channel is a trajectory that Nexus has already linked across frames. It can contain gaps and internal **swaps**.
- **Gaps** come as residual `−1` (ezc3d returns NaN). **Valid samples have residual `0` in these exports**, so residual 0 can't be taken to mean "interpolated" on input. For gaps, rely on residual < 0, NaN, or exact (0,0,0), the same mask as `Gait_analysis/gait/io.py`. On output, write filled samples with residual 0 and gaps with −1, following the C3D standard.
- **Groups present:** TRIAL, SUBJECTS (`NAMES`, `USES_PREFIXES=0`, `MARKER_SETS='Custom PlugInGait FullBody'`), POINT, ANALOG, FORCE_PLATFORM, EVENT, EVENT_CONTEXT, MANUFACTURER, ANALYSIS, and **PROCESSING**. PROCESSING holds the subject's Height, leg length, knee and ankle widths, and so on, which is enough to scale a template without the `.mp` file.
- **Rates and plates:** points at 100 Hz; analogs at 1000 Hz (10 samples per frame). **Every file has type-2 force plates** (2 in the HOA lab, 3 in `Test_data/`), which ezc3d supports.
- **Marker sets in the files** (`SUBJECTS:MARKER_SETS`): `PlugInGait`, `Custom PlugInGait FullBody`, `PlugInGait FullBody Ai`, and `pyCGM2-FullBody_CGM24`. The first library templates are therefore **PiG full body and lower body, and CGM2.4 full body**. CGM1.0/1.1/2.1–2.3/2.5 follow as variants. In the pyCGM2 CI job, these templates are checked against pyCGM2's own marker lists. Mismatches that are pyCGM2 bugs get reported upstream; earlier research saw two, RTIAP/RTIAD listed twice in the CGM2.5 settings and LMED instead of LKNM in `getStaticMarkers`.
- **Labels:** support `Subject:Marker` prefixes (`SUBJECTS:LABEL_PREFIXES`) on read, and offer them on write. Labels beyond 255 go in POINT:LABELS2.
- **Events** go in `EVENT:CONTEXTS/LABELS/TIMES/ICON_IDS/GENERIC_FLAGS` ("Left"/"Right" × "Foot Strike"/"Foot Off"), compatible with Nexus and pyCGM2.
- **On write, keep every unknown group and parameter** (ANALYSIS, PROCESSING, MANUFACTURER) untouched. Check analog scaling across a write, because ezc3d 1.7.0 changed how it rescales analogs.
- **VSK** is XML: `KinematicModel > Parameters / Skeleton > Segment / MarkerSet > Markers (Marker NAME POSITION SEGMENT STATUS RGB COVARIANCE) / Sticks`. POSITION is in segment-local coordinates. The user has 410 subject VSKs that can serve as ready-made subject models.

---

## 4. Labeling engine

All thresholds below are **starting defaults to tune** with the evaluation harness (§7). They were derived from measurements on `Test_data/`.

### 4.0 What the real data says (measured on `Test_data/`)
- **Residuals carry no quality information:** they are only 0 or −1. `SUBJECTS:IS_STATIC` is 0 even in a static trial, so static trials have to be detected from how little they move.
- **`*N` channel identity can't be trusted.**
  - `Static.c3d` has 58 points per frame in 58 tight 15 mm spatial clusters.
  - Yet single channels jump up to 1.3 m between markers, about 18 times per channel.
  - Its existing labels have a whole-body L/R swap from frame 9 onward, so **the labeled corpus itself contains errors**.
- **Speeds:**
  - Walking (`Trial_1`, 19k frames): ≤10 mm/frame (p99.9); second difference ‖a‖ ≤11 mm/frame² (p99.99).
  - Fast motion (`Kop01`): up to 124 mm/frame and ‖a‖ up to 36 mm/frame².
  - **Thresholds must adapt to the speed of the motion.**
- **Rigidity (within-segment distance SD):**
  - head 0.7 mm; pelvis 1.5–2.5; shank 1.6–2; foot 1.3–3.5;
  - KNE–ANK 4–5; THAP–THAD up to 7.6 in fast motion;
  - across a joint, 17–28 mm.
- **Real on-body extra markers exist** that belong to no template marker: 8 in `Kop01`, 4 in `Trial_1`.
- **Subject-model sources:** processed C3Ds hold calibrated labeling-skeleton parameters in the **PROCESSING group** (for example `LKNE_L_Femur_X/Y/Z`). Any processed trial therefore yields a subject model, as does a VSK.
- **Non-marker points:** processed C3Ds mix model outputs into POINT (angles, forces, moments, powers, PiG bones `xxxO/A/L/P`, CentreOfMass). Filter them out using `POINT:ANGLES/FORCES/MOMENTS/POWERS/SCALARS` and template membership.

### 4.1 Core data model
- **Trial** (never changed after loading):
  - `X: float32[F,C,3]` in mm, NaN when missing.
  - Original labels with prefixes stripped, and `channel_kind ∈ {marker, unlabeled, model_output}`.
  - Analogs, force plates, events and all params are kept untouched for export.
- **Tracklet:** one contiguous valid run of one channel. It is the **unit of labeling**.
  - Columnar table: `id, channel, f0, f1, label (int16, −1 none), source {auto, manual, locked}, deleted, conf, ghost_class`.
  - Lookup array `tk_of[F,C]`.
  - **Invariants:** the label is constant within a tracklet; each label appears at most once per frame. Range operations split tracklets first. There is only this one representation, so nothing has to be kept in sync.
- **Export:** each label's trajectory is built from its tracklets. Unlabeled tracklets are optionally written as renumbered `*N`.
- **MarkerSet YAML** (`markerset/library/*.yaml`):
  - Canonical frame (+Z up, +X forward, +Y left; coordinates divided by body height).
  - Segments with parents.
  - **Labeling clusters**, separate from anatomical segments because PiG thigh and shank have only 2 markers each. Clusters may share markers (KNE sits in both thigh and shank) and can have virtual points such as the hip joint centre.
  - Per-marker fields: `segment, side, mirror, asym, static_only, optional, aliases, pos`.
  - Plus `alternatives` (for example `SACR ↔ [LPSI, RPSI]`) and `sticks`.
  - Custom sets come from `oml template-from-trial` (one labeled static) or a VSK/VST import.
- **SubjectModel** (JSON, like a VSK):
  - height;
  - per cluster, local marker coordinates;
  - the full static pose in the body frame;
  - pair statistics (μ, σ, min, max) within clusters and between adjacent clusters;
  - static-only marker positions and provenance.
  - Importers: VSK (`POSITION` in segment coordinates) and C3D PROCESSING parameters.

### 4.2 Tracklet construction (`labeling/tracklet_build.py`)
1. Split at every gap. Re-linking across gaps is the labeler's job.
2. **Jump and swap detection** inside each run:
   - Second difference aₜ = xₜ − 2xₜ₋₁ + xₜ₋₂. A teleport Δ gives an opposite-sign pair aₜ ≈ Δ, aₜ₊₁ ≈ −Δ.
   - Jump size Jₜ = ‖aₜ − aₜ₊₁‖/2; antisymmetry ρₜ = ‖aₜ + aₜ₊₁‖/‖aₜ − aₜ₊₁‖.
   - **Split if** Jₜ > max(15 mm, 6σ̂) and ρₜ < 0.5, where σ̂ = 1.4826·MAD(‖a‖) over ±50 frames.
   - **Always split** if a single step exceeds 150 mm.
   - Rescale by rate: accelerations × (100/rate)², steps × 100/rate.
3. **Prefer over-splitting.** An extra split costs one automatic re-join; a missed swap mislabels part of a tracklet. A second, geometric split pass runs during labeling (§4.5) for swaps between markers less than 25 mm apart (FMH/VMH, KAD), which kinematics can't see.
4. Precompute continuation candidates as a soft prior: tracklet j starts within 10 frames of k's end, inside a constant-velocity gate.

The whole step is vectorized and costs O(F·C).

### 4.3 Static auto-initialization without a subject model (`static_consensus.py`, `template_fit.py`)
1. **Consensus cloud.** Run DBSCAN (eps 15 mm, present in ≥10% of frames) on all valid points from all frames. This gives marker centroids even when channels are chaotic. If clusters spread more than 20 mm, fall back to the stillest window with a full point count.
2. **Generic template**, learned from the corpus (§4.6):
   - Canonical pose with origin at mid-pelvis, coordinates divided by height H, and a mean plus 3×3 covariance per marker.
   - 2–3 **pose variants** (arms down / 45° / T-pose).
   - H comes from the C3D PROCESSING group, `.mp`, or `max z / 0.87`.
3. **Hypotheses.** Up = lab Z. 24 headings (15° steps) × the pose variants. Proper rotations only (never mirrored), which preserves chirality.
4. **Assignment-ICP per hypothesis** (≤30 iterations):
   - Mahalanobis cost Cᵢⱼ = (pᵢ − T(μⱼ))ᵀ Σⱼ⁻¹ (pᵢ − T(μⱼ)).
   - Pad with dummy rows and columns at τ² for missing or extra markers; τ anneals 3σ→2σ.
   - Solve with `scipy.optimize.linear_sum_assignment`.
   - Re-estimate a similarity transform (Umeyama) on trunk, pelvis and head.
   - Then refine **hierarchically**: try a small rotation grid about each child cluster's proximal joint, then run Kabsch-ICP.
   - About 72 hypotheses in total, under 2 s.
5. **Choose and verify.**
   - Take the lowest cost, then hill-climb with 2-opt swaps between same-cluster markers and mirror pairs.
   - Chirality check: ((f × ẑ) · r) > 0, with r = RASI − LASI and f = PSI-mid → ASI-mid.
   - Left-limb markers must lie left of the trunk's sagittal plane.
   - PiG's **asymmetric THI/TIB placement** and RBAK separate L from R.
6. **Leftover points.** Points more than 300 mm from every predicted marker → `background`. Points nearer the body → `onbody_extra`, with an "add to template?" prompt.
7. **Confidence** per marker = exp(−z²/2) · min(1, (c₂ − c₁)/τ²), from the margin over the second-best candidate.
   - Below 0.5 shows yellow in the UI.
   - The trial counts as confident if every core marker scores above 0.8 and the best hypothesis beats the next by at least 2τ².
8. **User correction.**
   - **Pin** a point to a label: that row and column become hard constraints, then refit. One or two pins fix nearly any wrong hypothesis.
   - Buttons "Mirror L/R" and "Retry heading +180°".

### 4.4 Subject calibration (`model/calibrate.py`)
- Static position per marker = median over still frames. Per cluster: local coordinates about the centroid, rotated into the template cluster frame by Kabsch.
- Two-marker clusters get virtual points: hip joint centre from the ASIs (Davis/Harrington), and the knee shared between thigh and shank.
- Pair σ = √(σ²_corpus-within + (2 mm + 1%·d)²).
- After each verified dynamic trial, refine μ and σ robustly, since dynamic σ is more realistic. Static-only markers are kept so their absence in dynamic trials is expected.

### 4.5 Dynamic labeling (`cluster_ransac.py`, `propagate.py`, `conflicts.py`, `swaps.py`, `ghosts.py`, `validate.py`)
- **Seeding** (pose-independent, AIM-like):
  - Pick K = 8 seed frames at least 1 s apart, preferring a full point count, no nearby jumps and low speed.
  - Per cluster, run **distance-indexed RANSAC**: index all observed point pairs by distance; take model pairs with |d − μ| < 3σ + 3 mm; close triangles; Kabsch; score by inliers within 15 mm.
  - Select placements greedily under these constraints: points not reused (except shared markers), joint distances between clusters within learned ranges, chirality correct.
- **Propagation** (best-first, deterministic), using a priority queue of (tracklet k, label ℓ):
  - Predict ℓ over k's first W = min(len, 10) frames:
    1. Kabsch of ℓ's cluster on at least 3 labeled visible markers;
    2. otherwise the last full pose aligned on 2 markers;
    3. otherwise constant-velocity extrapolation for gaps of 10 frames or less, with σ growing with the gap.
  - Cost = mean z² of position + mean over visible neighbours of ((d_kj − μ_ℓj)/σ_ℓj)². The pose-free distance term keeps it robust at 124 mm/frame.
  - **Accept** if cost ≤ 9 and the second-best label scores at least 4 worse.
  - Tracklets starting together are assigned jointly with Hungarian (dummy cost 9).
  - Otherwise defer and re-score as more context gets labeled. Anything left at the end stays **unlabeled and flagged**: leaving a point unlabeled beats mislabeling it.
  - Each commit re-scores only tracklets that overlap the affected cluster and frames, for roughly O(T log T).
- **Conflicts.** When a label overlaps another tracklet, compare costs on the overlap; the loser's overlap is split off and re-queued. `manual` and `locked` tracklets always win. Points less than 10 mm apart → the worse one becomes `duplicate`.
- **Geometric swap splitting.** If per-frame z stays above 4 for 3 or more frames, split at the CUSUM change point and re-queue both parts.
- **Ghost classes:**
  - `background`: still for more than 1 s and more than 300 mm from the body;
  - `duplicate`;
  - `onbody_extra`: rigid with a cluster, SD < 5 mm;
  - `noise`: shorter than 5 frames.
- **Validation:** suspicion sₗ(f) = max of:
  - rigidity z/4;
  - jump at a tracklet join;
  - pelvis or thorax chirality flip;
  - wrong-side limb by more than 50 mm, sustained;
  - low assignment margin;
  - pyCGM2 model checks, when the bridge is connected (§5.6).
  The UI gets merged events (start, end, label, reason) for the timeline's problem track and the "next problem" key.
- **No static available.** Use a VSK or PROCESSING import if possible. Otherwise:
  1. Fit the height-scaled generic template to the 20 best-fitting frames.
  2. Keep only high-confidence labels.
  3. Estimate clusters by generalized Procrustes.
  4. Label, re-estimate, and label again (two passes, EM-like).

### 4.6 Learning from labeled trials (AIM-style, `learn/`)
- **Clean the corpus first.** Validators (chirality, rigidity z) drop bad frames and trials, as in `Static.c3d`. Use only median/MAD statistics.
- **Learn per marker set:**
  - pair distances normalized by H, with within-trial σ and between-subject spread;
  - rigid edges (σ ≤ 6 mm), which build clusters automatically for custom sets;
  - distance ranges across joints, used as seeding gates;
  - canonical static template with covariance and pose variants;
  - per-marker speed and acceleration quantiles (jump-threshold floors);
  - occlusion rate and gap-length distributions, which drive extrapolation limits and the synthetic generator.
- **Plug-in:** σ in every z-score = √(σ²_subject + σ²_within).
- **Output:** `learned/<set>.npz` (aggregates only) from `oml learn`. Shipped defaults should come from **public** PiG data. Whether aggregates from the patient corpus may be published is the user's decision.

### 4.7 Edit-command model, shared by UI and CLI (`core/commands.py`, `core/history.py`)
- **State** = tracklet table + label registry. Every command produces a **Patch** of primitive ops, each storing its old values, so undo is trivial:
  - `Split(k, at, new_id)`
  - `SetLabel(k, old, new, old_src, new_src)`
  - `SetDeleted`, `SetGhost`
  Redo re-applies the stored patch and never re-runs an algorithm. Tracklet ids are stable.
- **Commands:**
  - `Assign(target, label, on_conflict = steal | swap | reject)`. The target is a tracklet, a (channel, f0, f1) range, or a point with an extent of whole / forward / backward.
  - `Unassign`, `SwapLabels(a, b, from, to)`, `Split`, `Join`, `DeleteRange`, `DeleteTrajectory`, `DeleteUnlabeled(classes, min_len)`.
  - `Lock`/`Unlock`, `AddLabel`/`RenameLabel`, `Macro`.
  - Gap fills and event edits use the same mechanism.
- **AutoLabel(scope, params):**
  - Runs on a cloned state that honours manual and locked tracklets.
  - The result is diffed into **one patch and one undo entry**.
  - Has a dry-run preview.
  - Records engine version, params and model hash.
- **Project file** = source-C3D hash + JSON-lines command log + snapshots. `oml apply edits.jsonl` replays edits headlessly, which makes every labeling session reproducible.
- **Frontend data flow:**
  - Coordinates and the tracklet table are sent once as binary.
  - The browser composes label trajectories locally.
  - Each command returns `{version, patch rows, dirty frame ranges}` (bytes to KB). A version mismatch triggers a full resync.

---

## 5. Other v1 features

### 5.1 Gap filling (`gapfill/`)
- **Gap inventory per label:** start, end, length. Gaps at the start or end of a trial are kept apart, because they can only be extrapolated, not interpolated.
- **Methods:**
  1. **Spline:** cubic with clamped ends, plus PCHIP to avoid overshoot. Default maximum gap is 10 frames.
  2. **Woltring-style:** quintic smoothing spline built with scipy, anchored on N valid frames either side.
  3. **Pattern:** take the donor marker's displacement over the gap and blend it linearly to match the gap's endpoints.
  4. **Rigid body:** use three or more donors on the same segment (from the marker set, or chosen by the user). Run Kabsch/SVD between a reference frame and each gap frame, and transform the missing marker. If no frame has all markers visible, fall back to the subject model's local coordinates.
  5. **Regression** (added in Phase 5): a linear model, learned from the trial's own frames, predicts the marker from its nearest markers in their own frame. It fills the long gaps of two-marker segments that rigid fills can't; see "Phase 5 notes".
  6. **Kalman and PCA, through pyCGM2 (§5.6):** Burke & Lasenby 2016 low-dimensional Kalman smoothing and Gløersen & Federolf 2016 PCA (PLoS ONE 11:e0152616), for long gaps in full-body sets. Available only where the bridge is connected; elsewhere the gap list offers rigid or pattern fill instead.
- **UI:** a gap list like Nexus's Gap Filling pane. Selecting a gap previews each method as an overlay curve, then the user accepts. There are also batch actions: "fill all gaps < N frames with X" and "auto" (rigid if donors are available, else spline).
- **Undo and export:** every fill is an undoable command. Filled samples are flagged and written with residual 0.

### 5.2 Filtering (`filters.py`)
- **Markers:** 4th-order zero-lag Butterworth low-pass (`scipy.signal.butter` + `filtfilt`), default 6 Hz. It runs on each contiguous valid segment, with padding, and never across gaps. The order given is the design's (default 2); the forward and backward passes double it, as in Winter and Kinetics Toolkit.
- **Woltring alternative:** a GCV smoothing spline (scipy `make_smoothing_spline` with a GCV-chosen λ).
- **Force-plate analogs:** optional low-pass and offset removal over an unloaded window.
- **Non-destructive:** filters are part of an export "processing recipe" and the raw data stays in the session. The user can preview raw and filtered curves together in Graphs.

### 5.3 Force plates (`forceplates.py`)
- **Computation:** use ezc3d's force-platform extraction (types 1–4) for force, moment, COP and free moment Tz. Add our own port of the BTK type 1–6 math as a fallback, cross-checked against ezc3d.
- **Thresholds and transforms:** a configurable Fz threshold (default 20 N) for contact, with COP masked below it. Transforms use `FORCE_PLATFORM:CORNERS`, `ORIGIN` and `CAL_MATRIX`.
- **3D view:** plate outlines and labels, a GRF vector at the COP (scaled N→mm), a COP path, and an optional Pedotti "butterfly" view.
- **Plots:** a panel with Fx, Fy and Fz per plate, synced to the timeline.

### 5.4 Gait events (`events.py`)
- **Force-plate events:**
  1. Foot strike or foot off is where Fz crosses the threshold, with hysteresis and a minimum contact time.
  2. The side is assigned by which foot's HEE/TOE markers project inside the plate polygon at contact.
  3. Events on plates hit by more than one foot are rejected.
- **Kinematic events** for steps off the plates:
  - Zeni et al. 2008, ported from `Gait_analysis/gait/events.py`, which uses heel and toe positions relative to the sacrum or PSI midpoint;
  - Through the pyCGM2 bridge (§5.6): O'Connor 2007 (foot velocity) and pyCGM2's deep-learning intellEvent, plus pyCGM2's foot-side matching on force plates as a cross-check.
  - Each event is refined to the nearest force-plate event when one exists.
- **Editing and storage:** events show on the timeline per side and can be added, moved or deleted by hand. They are written to the C3D EVENT group.

### 5.5 Export (`io/c3d.py`)
- **Labeled C3D output:**
  - Options: delete unlabeled trajectories, write subject prefixes, set marker descriptions from the template, apply the filter recipe.
  - Analogs, force plates and events are kept, along with all original parameters.
  - Written atomically, either to a new file name or by overwriting after a confirmation.
- **Optional extras:** TRC (OpenSim), and a sidecar `.oml.json` with the labeling provenance (template, subject model, confidence flags, edit log).

### 5.6 pyCGM2 bridge (`bridges/pycgm2/`, optional)
- **Finding pyCGM2** (first match wins):
  1. `oml config set pycgm2.python <path-to-python>`, or `pycgm2.command` for a full launch command (for example a container);
  2. the `OML_PYCGM2_PYTHON` environment variable;
  3. the current interpreter, if it can `import pyCGM2`;
  4. a conda environment whose name starts with `pycgm2` (from `conda env list --json`).
  `oml pycgm2 doctor` reports what it found (pyCGM2, BTK and OpenSim versions) and why anything fails.
- **Setup (Windows, macOS, Linux):** a documented one-time step. Create a conda environment with pyCGM2, BTK and OpenSim, then run `oml pycgm2 doctor`. On macOS and Linux, BTK comes from the builds in §1.
- **Worker:** `worker.py` ships inside OpenMotionLabel (MIT) but runs on the pyCGM2 environment's Python.
  - It imports only pyCGM2, BTK, numpy and the standard library, and must stay compatible with Python 3.9.
  - One persistent process per session, because importing pyCGM2 and OpenSim takes seconds. It restarts if it crashes, every call has a timeout, and pyCGM2's log streams to the UI's log panel.
- **Protocol:** JSON-lines requests and replies over stdin/stdout. Data travels as C3D files in a session temp folder:
  1. OpenMotionLabel writes the labeled trial with ezc3d. It writes markers only, without `*N` points or model outputs, so labels stay under 255 and BTK can read the file.
  2. The worker reads it with `btkTools.smartReader`, runs pyCGM2, and writes the result with `smartWriter`.
  3. OpenMotionLabel reads it back with ezc3d and merges only what was asked for (model outputs, filled samples, events or flags) as one undoable command.
- **Methods:**

  | Method | pyCGM2 | Result in OpenMotionLabel |
  |---|---|---|
  | `info` | `pyCGM2.__version__`, imports | status badge; tested-version check |
  | `models` | marker constants in `Model.CGM2.cgm` / `cgm2`; `Settings/*.settings` translators | template consistency check; translator choice on export |
  | `mp_from_vsk` | `vskTools.Vsk`, `getFromVskSubjectMp` | prefills the Subject panel |
  | `calibrate` | `Lib.CGM.<model>.calibrate` on the labeled static | calibrated model kept in the worker for the session |
  | `fit` | `Lib.CGM.<model>.fitting` on a labeled dynamic trial | angles, forces, moments, powers and virtual markers (optional on export) |
  | `anomalies` | `Anomaly.anomalyDetectionProcedures.*`, `Model.Procedures.modelQuality` | suspicion events with reason `pycgm2` |
  | `gapfill` | `GapFillingFilter` with Burke 2016 Kalman or Gløersen 2016 PCA | one undoable fill |
  | `events` | `eventDetector.oconnor`, `intellEvent`, `matchingFootSideOnForceplate` | one undoable event edit |

- **Model-based label checks ("Check with CGM"):** calibrate once per subject, then fit each auto-labeled trial and turn the results into suspicion events:
  - pyCGM2's anomaly flags and model-quality scores;
  - joint angles outside the normative range (pyCGM2 ships normative data).
  This catches swaps that geometry can't, for example THI ↔ KNE inside the two-marker thigh cluster.
- **Batch:** `oml label … --cgm CGM2.4` runs the same checks after labeling.
- **Versions:** the worker compares `pyCGM2.__version__` with a list of tested versions (starting with 4.4rc2) and warns about others. Because pyCGM2 has no test CI of its own, our CI job pins a pyCGM2 commit and runs a contract test for every method on Windows, macOS and Linux.
- **Development:** once the macOS BTK build exists (§1), the bridge can be built and tested on a Mac. Windows is covered by CI and the lab's Nexus PC.

---

## 6. UI design (browser)

Layout follows Nexus and Mokka:
```
┌ Open · Save · Auto-label · Fill · Events · CGM ▾ · Undo/Redo · Template ▾ ┐
├──────────────┬───────────────────────────────────┬────────────────────────┤
│ Data manager │                                   │ Tabs:                  │
│ (folder tree:│        3D viewport                │  Graphs (xyz, gaps)    │
│ patient/     │  markers, sticks, trails, plates, │  Force plates          │
│ session/     │  GRF arrows, floor grid           │  Gap filling           │
│ trial +      │                                   │  Events                │
│ status)      │                                   │  Inspector             │
│──────────────│                                   │  Subject / CGM         │
│ Marker list  │                                   │                        │
│ by segment,  │                                   │                        │
│ % coverage,  │                                   │                        │
│ gaps, flags  │                                   │                        │
├──────────────┴───────────────────────────────────┴────────────────────────┤
│ Timeline: ▶ speed · scrubber · events (L/R FS/FO) · problem track:        │
│ unlabeled points, suspect frames, gaps · range selection                  │
└───────────────────────────────────────────────────────────────────────────┘
```

- **Click-to-label:** pick a label in the list, click a point in 3D, and the label auto-advances to the next missing one. Labeling applies to the whole tracklet, or "from here forward", "backward", or "within the selected range".
- **Fix operations:** swap two labels from frame *f*; split a trajectory at *f*; unlabel; delete a range or a trajectory; delete all unlabeled. A "next problem" key jumps to the next flagged frame.
- **Viewport:**
  - Labeled markers are coloured by segment (from VSK RGB or the template); unlabeled markers are white; suspect markers have a red halo.
  - Sticks come from the template or VSK.
  - Trails of ±N frames.
  - View presets: front, side, top, and follow the subject.
- **Graphs:** x, y, z of the selected markers, with gaps shaded and fills previewed. Click to seek.
- **Keyboard:** Space plays, ←/→ steps a frame, Shift+←/→ steps 10, Ctrl/Cmd+Z/Y undoes and redoes, N goes to the next problem, L enters label mode.
- **Data manager:** browses a local root folder through the backend and lists C3Ds with a status (unlabeled, partly labeled, labeled, events present). Matches the user's layout `HOAxxx/{M0,M6}/{Calibration,gait}/`.
  - **Upload** (26 Nov 2026) stores C3D files as `<subject>/<session>/<file>`, statics and dynamic trials side by side (`server/uploads.py`, `POST /api/uploads`). The static is found by its name (27 Nov 2026: the earlier `Calibration`/`gait` split was dropped at the user's request).
  - Each file is streamed to a hidden temporary file, checked as a readable C3D file with data, then moved into place.
  - Names are checked (no path separators, no hidden or Windows-reserved names).
  - A file is replaced only when asked, and never while it is open.
  - The limit is 100 MB per file (Cloudflare's per-request limit).
- **Subject panel:** anthropometrics (mass, height, leg length, knee and ankle widths, and so on), prefilled from the C3D PROCESSING group, a VSK or an `.mp` file, and editable. The labeling engine uses height; pyCGM2 needs the full set.
- **CGM menu:** Calibrate, Check with CGM, Kalman/PCA fill and intellEvent. It is enabled only when the pyCGM2 bridge is connected, which a toolbar badge shows. Otherwise a tooltip explains how to set up pyCGM2 and points to `oml pycgm2 doctor`.
- **Performance:** InstancedMesh for spheres and BufferGeometry lines. Target 60 fps playback for 200 points × 10k frames.

---

## 7. Test data and evaluation (no patient data in the repo)

- **Private corpus, local only.**
  - Point `OML_PRIVATE_CORPUS` at the local folder that holds it (outside the repository).
  - Opt-in tests (`pytest -m private`) and `oml eval` run against it.
  - Never commit those files or anything derived from them that could identify a patient.
- **`Test_data/` (4 files) are the hand-picked reference cases.** Keep them **git-ignored** until it is confirmed they may be published: consent, anonymized, and the subject not identifiable. Add a pre-commit guard that blocks committing `*.c3d` outside `tests/data/`.
- **Synthetic unlabeling (`oml eval synth`)** turns a labeled trial into an unlabeled one with ground truth.
  1. **Prepare the input:** apply the cleaning pass, strip non-marker channels and prefixes.
  2. **Inject gaps:** Poisson-distributed, scaled by the learned per-marker occlusion priors, with log-normal lengths (median 5, p95 50 frames).
  3. **Mis-link channels the way Nexus does:**
     - join pieces of different markers when one ends and the other starts ≤50 mm and ≤2 frames apart (p = 0.5);
     - add explicit swaps between markers 30–80 mm apart (about 1 per 10 s).
  4. **Add ghosts:**
     - duplicates (N(0, 3 mm), 1–20 frames);
     - short ghosts near the body;
     - flickering background points;
     - rigid on-body extras 50–100 mm from a cluster.
  5. **Shuffle and rename** to `*0..*N`, and write a ground-truth sidecar: (channel, frame) → label or ghost class.
  6. **Difficulty levels:** L0 (gaps only), L1 (+ghosts), L2 (+swaps and heavy occlusion).
  7. **Calibrate the generator** so its tracklet-length and jump distributions match the real unlabeled data.
- **Metrics:**
  - wrong-label rate (precision) and unlabeled-left rate (recall), reported separately;
  - tracklet purity;
  - ID switches per label-minute;
  - ghosts that received a label;
  - edit-effort proxy (corrections needed per trial);
  - runtime.
- **Real unlabeled checks:**
  - The 12 unlabeled static trials (for example `HOA073 Cal 01.c3d`, 48 `*N`). Label them once by hand in the manual editor to get ground truth.
  - The partly labeled dynamic trials `HOA095/M0/gait/gait07–22`.
  - The `*N` leftovers that Nexus did not label in `Test_data/Kop01` and `Trial_1`.
  - Always report results on real data next to synthetic results.
- **Public data for CI** (licenses must be checked before use): CC-BY Vicon/PiG gait datasets such as Van Criekinge et al. 2023 (Sci Data, full-body PiG with force plates), the Fukuchi 2017/2018 running and walking datasets, and the ezc3d test files. Tiny synthetic C3Ds generated in tests go in `tests/data/`.
- **Event ground truth:** the labeled corpus already contains Nexus `Foot Strike`/`Foot Off` events to compare against.

---

## 8. Phased roadmap

Each phase ends in something usable. Rough effort assumes one developer with an AI assistant.

| Phase | Deliverables | Acceptance |
|---|---|---|
| **0. Foundations** (1–2 wk) | Scaffolding: `git init`, repo, pyproject, ruff/mypy/pytest, Vite + React + TS, CI on 3 OSes, `.gitignore` plus a pre-commit guard for C3D/patient data. `io/c3d_io.py` read/write with full parameter preservation and non-marker filtering. Tracklet table, state, commands and history. Marker-set YAML schema plus PiG/CGM library. VSK, MKR, MP and PROCESSING importers. `eval/synth.py` and `metrics.py`, built **before** any algorithm. | A labeled trial written and read back is identical (points within 1e-4 mm, analogs, params, events). The output opens in Nexus and pyCGM2. CI is green on macOS, Windows and Linux. |
| **P. pyCGM2 on macOS + Linux** (3–4 wk, in parallel with Phases 1–6) | 1-week BTK spike on Apple Silicon (go/no-go). BTK builds for osx-arm64, osx-64 and linux-64. A portable pyCGM2 branch with smoke-test CI on all three OSes. Upstream PRs to conda-forge and pyCGM2, with your go-ahead. Details in §1. | BTK passes its Python tests on all three platforms and reads `Test_data/` exactly as Windows BTK does. The portable pyCGM2 runs CGM1.1 and CGM2.4 on its own test data on macOS, Linux and Windows with matching results. If the native route fails, the chosen fallback meets the same bar. |
| **1. Viewer** (2 wk) | `oml serve`, data manager, 3D viewport, timeline playback, marker list, graphs, force plates with GRF/COP, event display. | A 4 MB gait trial plays in real time. GRF arrows line up with foot contacts. Works in Chrome, Firefox and Safari. |
| **2. Manual editor** (2 wk) | Click-to-label UI on top of the Phase 0 command system: swap/split/delete, delete unlabeled, undo/redo, project file (command log), save C3D (with or without prefixes). | `HOA073 Cal 01` (48 `*N`) can be fully labeled by hand in under 3 minutes. Nexus PiG and pyCGM2 CGM1.1 run on the output without errors. |
| **3. Static auto-label** (2–3 wk) | `learn/` corpus cleaning and statistics, generic template and pose variants, static consensus and template fit, pins and the Mirror/Retry review UI, subject calibration, VSK and PROCESSING importers. | ≥95% of static trials fully correct with no pins, and 100% with ≤2 pins. `Test_data/Static.c3d` is labeled correctly with no L/R swap. |
| **4. Dynamic auto-label** (3–4 wk) | Tracklet building with jump splitting, RANSAC seeding, propagation, conflicts, geometric swap splitting, ghost classes, suspicion events, bootstrap without a static, batch `oml label`, `oml apply`. | On ≥200 synthetic gait trials at level L1: wrong ≤0.1%, unlabeled ≤1%, ≤0.5 ID switches/min. At L2: wrong ≤0.5%, unlabeled ≤3%. Ghosts labeled <0.5%. Runtime ≤1 s per 1,000 frames for 50 markers (`Trial_1` <30 s). Median ≤2 manual corrections per real trial. |
| **5. Gap filling + filtering** (2 wk) | All gap-fill methods and their UI, filters, the export recipe. | Artificially removed 5–50 frame spans are reconstructed with RMSE ≤2 mm (rigid/pattern) and ≤5 mm (spline, ≤10 frames). Filter response matches scipy. |
| **6. Force-plate events** (1–2 wk) | FP and kinematic events, event editing, EVENT write. | Events within ±1 frame of the Nexus events in the labeled corpus for ≥95% of force-plate contacts, and ±3 frames for kinematic events. |
| **7. pyCGM2 bridge** (2–3 wk) | Worker, client, discovery and `oml pycgm2 doctor`. Subject panel. CGM menu: calibrate, Check with CGM, Kalman/PCA fill, O'Connor and intellEvent. pyCGM2 flags on the suspicion track. `oml label --cgm`. CI job on Windows, macOS and Linux with a pinned pyCGM2 environment. | **On Windows, macOS (Apple Silicon) and Linux:** `Test_data/Static.c3d` + `Kop01.c3d` (CGM2.4) and one HOA subject (Cal 01 + gait trials, CGM1.1), labeled in OpenMotionLabel, calibrate and fit with no errors, and the results match pyCGM2 run directly on the same files. Check with CGM flags most injected within-segment swaps that the rigidity checks missed (starting target ≥90%, synthetic L2). Kalman/PCA fills reach median RMSE ≤5 mm on artificial 20–100 frame gaps in walking trials. **Without pyCGM2:** the app runs normally, and the CGM menu explains how to set it up. |
| **8. Release 1.0** (1–2 wk) | Docs site (mkdocs), user guide with GIFs, PyPI wheels with the bundled UI (`pip`/`uvx`), example data, CONTRIBUTING, issue templates. | `pip install openmotionlabel && oml serve` works on clean macOS, Windows and Linux machines. A full pipeline (static → dynamic → fill → events → export) runs on a public dataset. |

**After 1.0:**
- **Auto-labeling improvements.** Static auto-labeling (Phase 3) works on standing statics but is still a work in progress; see "Phase 3 notes" for measurements. Planned:
  - An articulated template fit, with segments turning about their joints, for statics that aren't standing upright. `Test_data/Static.c3d` is a half squat with the arms held forward.
  - Labels for body parts that move during a static (an arm raised, the head turned), by tracking across gaps; this shares work with Phase 4.
  - Better handling of extra markers right next to real ones, and of the wrist-bar orientation (WRA vs WRB).
  - The target stays the Phase 3 one: ≥95% of statics fully correct without pins, and 100% with ≤2 pins.
  - Walking trials (Phase 4), see "Phase 4 notes":
    - Telling the two wrist-bar markers apart when the elbow marker is about as far from both. Candidates: the hand marker's side, or the forearm's rotation over the whole trial.
    - Trials without a labeled static. Candidates: two passes (label, learn the subject from the trial, label again), and the articulated fit.
    - Geometric swap splitting: two markers less than 25 mm apart that swap channels without a jump.
    - Suspicion events on the timeline's problem track (now it shows unlabeled samples; doubtful labels are flagged per label).
    - Choosing the subject's static in the UI (now it is found automatically; the API and the CLI take one).
- **Gait events** (Phase 6): marker events within 3 frames of the plates for ≥95% of contacts (now 93%), for example by combining heel and toe criteria or learning from a lab's own plate contacts; splitting plates loaded by two feet.
- **Gap filling and filtering** (Phase 5): low-pass filtering and offset removal of force-plate analogs over an unloaded window (§5.2); choosing a fill's donors in the UI (the API and the planner take them); nonlinear or local regression for the feet, the weakest markers.
- Standalone executables (PyInstaller or Briefcase, signed, for PCs without Python). pyCGM2 stays a separate install.
- An ML plugin (`oml[ml]`): an auto-marker-label adapter trained locally on the private labeled corpus.
- VSK/VST export, multi-subject trials, TRC/OpenSim export, and Qualisys/OptiTrack C3D quirks.
- Possibly a Pyodide/WASM build for zero-install use.

### Phase 0 notes (findings that affect later phases)
- **ezc3d writing quirks, handled in `io/c3d_io.py`:**
  - The file header always gets scale −1.0 while POINT:SCALE is copied from the source. Readers that trust the header then refuse the file or misread residuals, so the header is patched to match POINT:SCALE after writing.
  - `add_parameter` stores Python integers as REAL, so INT parameters (EVENT:USED, TRIAL:ACTUAL_START_FIELD, …) are set with an explicit type.
  - Missing samples must be written with residual −1 explicitly.
  - With more than 255 points, the first 255 POINT:DESCRIPTIONS come back empty. This is an ezc3d limitation worth reporting upstream; descriptions are empty in every Vicon file seen so far.
- **Real-file variety:**
  - 9 of 410 VSKs are damaged XML (read in tolerant mode), and 3 are stubs without segments or positions.
  - MKR files come in two layouts (`[Autolabel]` and `[Display]` with sticks).
  - Some PROCESSING groups hold only zeros.
  - Processed trials mix Plug-in Gait bone quartets (`PELO/PELA/PELL/PELP`) into POINT; these are classified as model outputs.
- **Synthetic unlabeling defaults are light:** a level-2 run on `Kop01` produced no mixed channels for that seed. Calibrate rates against real unlabeled data before using the numbers as acceptance gates (Phase 3/4).
- **Verified:** lossless round trip and markers-only export on 64 real files (`Test_data` plus 60 corpus files), checked with an independent C3D reader as well as ezc3d. Wheel and sdist contain the templates and UI and no private files.

### Phase 1 notes
- **Built:**
  - `oml serve`: FastAPI on 127.0.0.1, localhost-only Host check, and a per-launch token exchanged for an HttpOnly SameSite=Strict cookie.
  - A data manager with per-file status from a header-only C3D reader (1–2 ms per file).
  - A 3D view: instanced markers, sticks, trail, plates with solid GRF arrows.
  - A timeline with events, a marker list grouped by segment, and uPlot graphs for markers and plates.
  - The marker set is guessed from the labels and the file's declared set.
- **Force plates:**
  - Types 2 and 4 are computed with numpy (25 ms for a 3-minute trial; ezc3d took 3.7 s) and match ezc3d's force and COP on every plate checked.
  - Two convention points:
    - like BTK and ezc3d, an ORIGIN with a negative z is reversed;
    - our `moment` is about the plate's surface centre, while ezc3d's `moment` output uses the opposite ORIGIN sign. COP and free moment agree with ezc3d.
- **Acceptance:**
  - Playback is time-based and stayed real time on the 19k-frame `Trial_1` (ratio 0.996–1.009).
  - The GRF arrow lines up with the stance foot on `gait01`: COP inside plate 2 during stance, about 512 N at mid-stance.
  - Checked in the embedded Chromium only. Render rate was capped at 30 fps there because the preview pane was hidden (identical with an empty scene); measure in a visible window.
- **Tooling:**
  - npm 10 crashes on vitest 5's optional peers, so `frontend/.npmrc` sets `legacy-peer-deps`.
  - Starlette's test client now wants `httpx2` (Python 3.11+); the dev extras use `httpx` on 3.10.

### Phase 2 notes
- **Built:**
  - **Click-to-label.** Click a label in the marker list to arm it, then click a point in the 3D view. The next marker missing at that frame is armed automatically. Optional markers are skipped, and so are static-only markers in walking trials.
  - **Lock label.** A switch above the marker list (or `L`) keeps the armed label after each click, for working on one marker, such as labeling all its pieces. The setting is remembered in the browser.
  - **Unlabel everywhere.** The × on a marker-list row (shown on hover) removes that label from every sample in the trial; the samples stay, unlabeled. It is one undo step (`ClearLabel` command).
  - **Picking.** Picking works in screen space: a click takes the drawn marker nearest the pointer, within 14 px. A tag names the marker under the pointer.
  - **Extents** ("Apply to", keys 1–6). An edit covers the piece between gaps by default. The alternatives are the whole `*N` trajectory (as in Nexus), from this frame on, up to this frame, a range marked with `[` and `]`, and this frame only.
  - **Selection panel.** Label as…, unlabel, split here, delete, and swap with another label from this frame on.
  - **Toolbar.** Undo/redo, plus "Delete unlabeled", which can be undone and says how many trajectories it removed.
  - **Timeline.** A strip shows where unlabeled points are. `N`/`Shift+N` jump to where the next or previous unlabeled piece starts. The `?` button lists all shortcuts.
  - **Undo and redo** run on the server, as invertible patches. Undoing a click-to-label step re-arms that label, and redo moves on again.
- **Project log:** `<name>.oml.jsonl` next to the trial, rewritten after every edit.
  - It holds the source SHA-256, the marker set and the commands. It also records what the last save wrote: `saved_to`, `saved_sha256`, and `saved_edits`, the number of commands that save contained.
  - **Reopening:**
    - Unsaved edits are offered for restore.
    - A trial we saved over is reopened from its `.orig`, with the saved edits replayed, so undo works across sessions.
    - Edits made after such a save can be restored, which switches back to the original channels, or discarded, which returns to exactly what was saved.
    - Restore and discard change nothing if a command no longer applies.
  - **Protection:**
    - A log written for another version of the file is moved to `.stale` rather than overwritten.
    - An overwrite save is refused when another program changed the file.
- **Saving:**
  - The user either overwrites the trial (the first time, the original is kept as `<name>.orig`) or saves a copy.
  - Unlabeled trajectories and model outputs can each be left out.
  - Subject prefixes can follow the original file, be removed, or be added.
  - `oml apply <log> --out x.c3d` replays a log without the UI. It finds the source by SHA-256, falling back to `.orig`.
- **Acceptance on a scratch copy of `HOA073 Cal 01` (M6, 48 `*N`):**
  - **Labeling:**
    - The 35 core PiG markers took 35 clicks, in auto-advance order, with no skip.
    - "Delete unlabeled" then removed the 13 extra trajectories, which sit around the pelvis and one hand.
    - With arming, deleting and saving, the whole trial took about 40 interactions.
  - **Saved file:**
    - 35 markers, no unlabeled channels, no missing samples.
    - Points are identical to the source channels; analogs and force plates are unchanged.
    - The independent `c3d` reader opens it, and `oml apply` reproduces it exactly.
  - **How the run was driven:**
    - Which channel is which marker came from the labeled `HOA073 Cal 04` of the same session. 32 channels matched within 28 mm; the right wrist and finger were 46–59 mm off, because the arm pose differed.
    - The clicks went through the editor's own click handler. Clicks with the real mouse were checked separately.
    - The "under 3 minutes by hand" criterion therefore still needs a person with a stopwatch.
  - **Speed (server round trip plus redraw):**
    - On this trial, a label click took a median of 8 ms (max 19 ms).
    - On the 19k-frame `Trial_1`: a label click 28 ms, undo/redo 13–18 ms, a swap in mid-trial 117 ms, opening the trial 0.7 s.
  - **Still pending:** Nexus PiG and pyCGM2 CGM1.1 on the output, and Firefox and Safari.
- **Fixed along the way:**
  - Markers are 2–3 px wide at the default zoom, too small to hit by ray casting, hence screen-space picking.
  - After a rebuild, the browser kept a cached `index.html` that pointed at deleted assets. An upgrade would do the same, so pages are now served with `Cache-Control: no-cache` and hashed assets as immutable.
  - A quickly restarted `oml serve` landed on a new port, because the old connections were still in TIME_WAIT. The port probe now sets SO_REUSEADDR like uvicorn does, except on Windows, where that option allows sharing a busy port.
  - Undo and redo descriptions counted frames from 0; they now count from the trial's first frame.
  - Shift+N could arrive as `n` with Shift held and go forward instead of back; the handler now checks the Shift key.
  - Shortcuts stopped working while a checkbox, switch or slider had focus. Only text fields and lists take the keys now.
  - The hover tag kept naming the previous marker after the frame changed; it now follows the frame and the data.
- `window.__oml` exposes the editor's store, for end-to-end tests (Playwright, §9) and the browser console.

### Phase 3 notes
- **Built:**
  - **Consensus cloud:** every sample of the static is clustered in space regardless of channel, so markers are found even when `*N` channels jump between them. A duplicate reconstruction loses to the sample whose channel stays with the cluster.
  - **Templates:** marker positions in a pelvis frame, in units of body height, with pose variants for the arms.
    - The default template comes from body proportions, with the arm as one chain (shoulder–elbow 0.19, elbow–wrist 0.155 of height, and a wrist bar 0.08 wide with the hand marker 0.04 beyond it). Distances therefore don't change between poses. It leaves out optional markers (SACR, LBAK, UPA, FRM).
    - `oml learn` builds a template from a lab's labeled statics. It leaves out statics with swapped or outlying labels, groups arm poses on all three axes, and learns the joint covariance of all markers (a shape model, shrunk towards the diagonal).
    - Learned templates are stored outside the repository; `load_template` uses one when it exists and fills in missing markers from the defaults.
  - **Fit:**
    1. 24 headings per pose variant, assignment-ICP with dummy rows and columns (for ghosts and missing markers), and only turns about the vertical (so no mirroring). Once the pelvis is matched, the template is placed from it, the frame it was learned in.
    2. Gaussian conditioning: each marker is predicted from the markers already matched, then everything is reassigned.
    3. Distance-based completion: unmatched markers are found by their distances to matched markers of the same cluster. This covers poses no variant has, such as arms raised forward.
    4. A swap check uses distances between markers within a cluster.
    5. Each alternative group keeps its best-fitting option (PSIs vs SACR, RBAK vs LBAK). Optional markers only take clusters left over.
    6. Every label gets a confidence, and the report includes warnings (left/right at the pelvis, pelvis incomplete, many uncertain labels).
  - **Labels per sample:** a sample takes its cluster's label. A sample that moved away from its cluster takes the label of its neighbours in the same unbroken channel.
  - **Result as one command:** `ApplyLabels` stores the computed runs, so an auto-label run is one undo step and replays exactly. It never touches labels set by hand, and replaces file labels only in "relabel" mode.
  - **Server, CLI and UI:** `POST /trials/{id}/autolabel` treats trials whose markers typically move slower than 40 mm/s as statics (statics measure under 25; walking 400–1100). Faster ones go to the walking-trial labeler of Phase 4. The CLI has `oml label`, `oml learn` and `oml eval-static`. The UI has an Auto-label button, a result panel (what to check, Mirror left/right, Facing the other way, Relabel all) and "?" marks on uncertain labels.
- **Results:**
  - **Benchmark:** the 208 labeled statics of the private corpus, labels removed synthetically (`oml eval-static`). The learned template is cross-validated by subject.

    | Template | Level | Fully correct | With ≤2 pins | Time |
    |---|---|---|---|---|
    | learned | 1 | 76.4% | 88.9% | 0.14 s median |
    | learned | 2 | 71.6% | 88.5% | 0.14 s |
    | default | 1 | 72.6% | 88.0% | 0.13 s |
    | default | 2 | 66.8% | 88.0% | 0.13 s |
  - **Real unlabeled static (`HOA073 Cal 01`, M6, 48 `*N`):** all 35 markers correct and none of the 13 extra trajectories labeled, in 0.17 s, with the learned template. The reference came from the labeled `Cal 04` of the same session.
  - **`Test_data/Static.c3d`:** not solved. It is a half squat with the arms held forward: the pelvis at 0.48 of height, the knees 0.14 of height in front of it, the trunk leaning. A standing template can't fit that. The run flags it with both warnings, and the acceptance test is marked as an expected failure.
- **Acceptance not met yet:** ≥95% fully correct without pins (best: 76.4%), and 100% with ≤2 pins (best: 88.9%). The improvements are planned after 1.0 (see "After 1.0"). What remains, by frequency:
  1. **Body parts moving during the static** (an arm raised, the head turned). This needs tracking across gaps, which is Phase 4 work.
  2. **Extra markers 5–10 cm from a real one** (synthetic on-body extras). This is genuinely ambiguous; the label is flagged as uncertain.
  3. **Wrist-bar orientation** (WRA vs WRB): in a static, only forearm rotation tells them apart.
  4. **Statics that are not standing upright** (`Static.c3d`). This needs an articulated fit, with segments turning about their joints; PLAN.md §4.3 already lists hierarchical refinement.
- **Privacy:** the default template's wrist-bar width and hand-marker offset were corrected after comparing them with aggregate distances in the corpus. They are single rounded geometric constants. A template learned from the corpus is not in the repository; whether to ship one (aggregates only) is still the user's decision.

### Phase 4 notes
- **Built:**
  - **Pieces** (`labeling/pieces.py`): each channel is cut at gaps, at jumps to another marker, and where an existing label changes.
    - A jump is a second difference above max(15 mm, 6 robust spreads) followed by one of opposite sign; a step over 150 mm always cuts.
    - On 1,050 channel runs of labeled gait trials it cut none by mistake. It found all 38 synthetic swaps of level 2, and no piece mixed two markers.
  - **The subject's static** (`labeling/autolabel.py`): it is looked for in the trial's folder and its sibling folders (Nexus keeps it in `Calibration` next to `gait`).
    - The most completely labeled still trial wins. A session may keep a half-labeled first try.
    - A static labeled in the app but not saved counts: its edit log is replayed.
    - A static that declares another subject (`SUBJECTS:NAMES`) is skipped.
  - **Subject model** (`labeling/subject.py`): the static gives each rigid cluster's shape, the distances inside clusters, and each marker's place in the pelvis frame. Without a static, a rough model comes from the template, and cluster shapes are learned from the trial's first labels.
  - **Seeds:**
    - The template, centred on the subject's static, is fitted to 6–24 frames spread over the trial. Start directions are taken around the walking direction.
    - In each of those frames, every rigid cluster is re-solved against the static's shape. All ways of giving the cluster's labels to its points and to free points nearby are tried. The cluster must stay upright and face where the pelvis faces (the pelvis: where the subject walks).
    - This removes the head front/back and heel/toe swaps that a template fit makes when a patient walks with the head bent forward.
    - Pieces the frames agree on become seeds.
  - **Propagation:** in rounds, every unlabeled piece is scored against every label free in its frames:
    - where three cluster mates are labeled, the cluster's shape predicts the marker (Kabsch);
    - distances to labeled partners: inside rigid clusters the static's distance (wrong labels can't pull it), elsewhere the trial's own;
    - place in the pelvis frame, and front/back and left/right order;
    - a label backed by a prediction or a distance comes first; one known only by its rough place can't block it.

    A piece takes a label when its cost is low, clearly lower than for any other label, and no other piece fits that label as well in the same frames. Long pieces are scored on about 50 of their frames.
  - **Checks:** every automatic label is scored again with all the others in place, without itself as evidence.
    - Labels that no longer fit come off. So do labels another label fits clearly better, which undoes swapped pairs.
    - The propagation then runs again.
    - What stays unlabeled gets a ghost class: duplicate, background, extra marker on the body, or noise.
  - **Arms:** a static's arm pose (often out or up) says nothing about walking. So arm markers get no place prior from the static, and arm clusters are checked by distances only.
    - Shoulder, upper-arm and hand markers move against their clusters, so their static distances are loose priors only.
    - Where the elbow marker is about as far from both wrist-bar markers, WRA and WRB can't be told apart. Their labels are flagged as uncertain, and the report warns.
  - **Server, CLI and UI:**
    - `POST /trials/{id}/autolabel` handles both kinds of trial and takes an optional `static`.
    - `oml label` labels any trial (`--static`, `--no-search`). `oml eval-dynamic` is the benchmark.
    - The UI's Auto-label button works on walking trials. Its panel names the static it followed, counts the samples left unlabeled, and lists what to check.
    - `eval/bodies.synthetic_walk` makes walking test subjects, with no recording involved.
- **Results** on the private corpus (`oml eval-dynamic`, 260 gait trials, the session's static found as in the app):
  - 219 trials were scored. 40 were skipped because their own labels contradict their static (a marker on the other side, a rigid distance off, a marker away from its cluster). One was not usable.
  - Wrist pairs labeled the other way round than in the static are not scored.

    | Level | Wrong, without arms | Unlabeled, without arms | Wrong, all | Unlabeled, all | Ghosts labeled | ID switches/min | Median corrections |
    |---|---|---|---|---|---|---|---|
    | 1 | 0.000% | 0.085% | 1.45% | 1.33% | 0.00% | 0.00 | 0 |
    | 2 | 0.000% | 0.225% | 1.34% | 1.92% | 0.74% | 0.00 | 1 |
  - The wrong labels left are WRA/WRB swaps, on trials whose report warns about them.
  - **Speed (one process):** a typical gait trial of about 1,000 frames takes 0.6–0.9 s, most of it in the seed fits. `Trial_1` (19,147 frames, no static) takes 10 s (0.5 s per 1,000). The static is read once per session.
  - **Synthetic walking subjects:** no wrong label at levels 1 and 2 with a static.
  - **Without a static:** 1.3% wrong and 11% unlabeled (40 trials, level 1). The report says to label the static first.
- **What the corpus showed:**
  - Its labels are not all right. A quarter of the wrist sides that can be told apart are labeled the other way round than in the session's static.
  - There are also whole arms with left and right swapped, C7 swapped with RSHO, and an LASI trajectory labeled LELB.
  - The benchmark therefore checks every trial against its static before scoring it.
- **Acceptance:**
  - Met for every marker but the arms: wrong 0.000% at both levels (targets ≤0.1% and ≤0.5%), unlabeled 0.085% and 0.225% (≤1% and ≤3%), ID switches 0.00/min (≤0.5), and the runtime.
  - **Not met with the arms:** wrong 1.45% and 1.34% (WRA/WRB), unlabeled 1.33% at level 1, and ghosts labeled 0.74% at level 2 (target <0.5%). The ghosts are copies of a shoulder or hand marker 5–10 cm away.
  - **Not measured:** the median of ≤2 corrections per real trial. It needs a person, and real unlabeled walking trials.

### Phase 5 notes
- **Built:**
  - **Fills as an overlay** (`core/state.py`): each label has a fill track, kept apart from its samples. A label's position is its sample where it has one, else its fill. So labeling, unlabeling or deleting samples never loses a fill, and a point labeled into a filled gap takes over. Swapping two labels takes their fills along; unlabeling a label everywhere removes them.
  - **Commands:** `FillGaps` stores the computed positions (to 0.001 mm), the method and the expected error, so undo, redo and replaying a log (`oml apply`) give exactly the fills that were reviewed. `RemoveFills` takes fills off, and `SetFilter` sets the filter recipe. All three go into the edit log.
  - **Methods** (`gapfill/methods.py`):
    - cubic spline, and Woltring's quintic smoothing spline (a third-difference Whittaker smoother with GCV smoothing);
    - pattern (one donor, the offset blended across the gap);
    - rigid body, with three or more donors (Kabsch), or with two (the marker follows their line, and its turn about the line is blended);
    - regression: ridge regression on the 10 nearest markers in their own rigid frame, learned from up to 1,000 frames on each side of the gap, with the offset at the gap's ends blended.

    Pattern, rigid body and regression also extrapolate gaps at the start or end of a trial.
  - **Choosing** (`gapfill/planner.py`): donors come from the trial, not the marker set. Pattern uses the marker whose offset varies least, rigid the markers whose distance varies least, and regression the nearest ones. Every method is then tried on up to four stretches of the gap's length near the gap, where the marker was seen. That gives each method an expected error, and "auto" picks the smallest. "Fill all" leaves open the gaps expected to be off by more than 5 mm.
  - **Filters** (`filters.py`): a zero-lag Butterworth (scipy `butter` + `filtfilt`) and a GCV smoothing spline (scipy `make_smoothing_spline`). Each stretch between gaps is filtered on its own. The filter is applied when saving, and the session keeps the raw data.
  - **Export:** filled samples are written with residual 0 and camera mask 0.
  - **Server, CLI and UI:**
    - Endpoints: `/fill/preview`, `/fill` (one gap or all), `/fills`, and `/filtered` (a label's filtered curve).
    - `oml fill` fills (and filters) a labeled trial; `oml eval-fill` is the benchmark; `oml apply --no-filter` skips the filter.
    - A Gaps tab: "Fill gaps" with its options, "Filter on save", the gap list, and for one gap every method's curve and expected error. G and Shift+G go to the next and previous open gap.
    - Fills show as see-through markers, and as dashed lines in Graphs (with the filtered curve on request). Sticks and trails go through them.
- **Results** on the private corpus (`oml eval-fill`, 260 labeled gait trials, 20 hidden stretches each, 5,200 in all). RMS error in mm, mean (median):

  | Method | 5 frames | 10 | 20 | 30 | 50 | All |
  |---|---|---|---|---|---|---|
  | Spline | 0.04 | 0.29 | 2.13 | 6.30 | 19.06 | 5.56 (1.11) |
  | Woltring | 0.01 | 0.11 | 1.04 | 3.67 | 12.60 | 3.48 (0.54) |
  | Pattern | 1.05 | 2.09 | 5.33 | 8.40 | 14.69 | 6.31 (2.50) |
  | Rigid body | 0.64 | 1.19 | 2.87 | 4.77 | 6.68 | 3.23 (1.15) |
  | Regression | 0.32 | 0.61 | 1.14 | 1.42 | 1.81 | 1.06 (0.66) |
  | **Auto** | **0.01** | **0.11** | **0.90** | **1.42** | **1.80 (1.34)** | **0.85 (0.37)** |

  - Auto picked Woltring for 50% of the stretches, regression for 42%, rigid body for 7%.
  - The expected error is a little cautious: the actual error is 0.72 of it (median), and 98.6% of fills are within twice the estimate plus 0.5 mm.
  - Weakest markers: the feet, at about 2 mm mean over all lengths.
  - **Speed:** 16 ms per gap on gait trials. On `Trial_1` (19,147 frames), 284 hidden stretches were filled in 6.0 s at 0.42 mm mean error.
  - **Real gaps** in `Kop01` (fast movement): 78 of 84 were filled in 1 s. The 6 left open were expected to be off by 12–52 mm.
- **Acceptance:**
  - Met: splines on gaps up to 10 frames are within 0.29 mm mean (target ≤5 mm). The filters match scipy (tests compare them output for output, and the response at the cutoff).
  - "Rigid/pattern ≤2 mm" is met by the regression fill and by auto at every length up to 50 frames (mean ≤1.81 mm), not by rigid body and pattern alone. Plug-in Gait thighs, shanks and feet have only two or three markers, so a rigid fill needs a donor across a joint. Rigid body is within 2 mm up to 10 frames, pattern only at 5.
- **Not done** (listed under "After 1.0"): low-pass filtering and offset removal of force-plate analogs (§5.2), and choosing donors in the UI (the API and the planner take them). Kalman and PCA fills come with the pyCGM2 bridge (Phase 7). Pending without Nexus: opening filled and filtered files in Nexus.

### Phase 6 notes
- **Built:**
  - **Plate contacts** (`events.py`):
    - A contact runs from where the plate's normal force rises above the threshold (20 N) to where it falls below it. Dips under 10 ms are bridged, and contacts under 0.1 s are ignored.
    - Its foot is the one whose heel, toe or ankle marker is over the plate for most of the contact.
    - It gives events only when clean: the heel over the plate at the strike and the toe at the foot off (20 mm allowed for marker placement), and the other foot not standing on the plate. "Standing" means low, slow and over the plate for at least 30 ms, so a foot swinging low over the plate doesn't count.
    - The report says why a contact was left out.
  - **Marker events:**
    - Foot off: Zeni et al. 2008, the toe furthest behind the pelvis (SACR, or the PSIs' midpoint) along the walking direction.
    - Foot strike: Zeni's heel peak (furthest forward) comes a median 4–5 frames before the force rises. So the strike is where the heel then stops coming down: its lowest point in the next 0.15 s.
    - The walking direction is the pelvis's smoothed horizontal velocity, so turns and walking back work. Where the pelvis stays put (a treadmill), it is the axis the heels move along, pointing the way they move while lifted.
    - A plate event replaces the marker event of the same foot and kind within 0.15 s.
  - **Editing:** events are part of the labeling state. The `SetEvents` command replaces them all, so detecting, adding, moving and deleting are each one undo step, and `oml apply` replays them. The export writes the EVENT group as Nexus does: icon 1 for strikes and 2 for offs, its descriptions, and the subject. A trial whose events weren't edited keeps its EVENT group as it was.
  - **Server, CLI and UI:**
    - `POST /events/detect` (threshold, shortest contact). Every edit payload carries the events.
    - `oml events` detects and writes events; `oml eval-events` is the benchmark.
    - An Events tab: Detect events with its report, Add at this frame (left or right, strike or off), the event list with Move here and ×.
    - The timeline's event track has left above right; click an event to go to it and select it, drag it to move it.
- **What the corpus showed:** its events are not force-plate events.
  - Its force channels are zeroed below about 25 N (Nexus 1.7–1.8 exports).
  - Against the clean plate contacts, its foot strikes come a median 3 frames before the force rises (10% within ±1 frame) and its foot offs 1.75 frames before it drops.
  - They follow Zeni's heel peak instead: 2 frames after it, 87% within ±1 frame. So they look kinematic, or set by hand.
- **Results** (`oml eval-events`, 1,500 corpus trials, 15 s). Our events minus the reference, in frames at 100 Hz:

  | | Median | Within ±1 | Within ±3 |
  |---|---|---|---|
  | Marker foot strikes vs plates (1,401) | 0 | 67.0% | 93.1% |
  | Marker foot offs vs plates (1,407) | 0 | 72.4% | 93.0% |
  | Marker foot strikes vs the files (11,346) | +3 | 18.9% | 53.4% |
  | Marker foot offs vs the files (8,682) | +2 | 23.1% | 77.8% |
  | Plate foot strikes vs the files (1,401) | +3 | 14.6% | 57.8% |

  - 1,423 of 3,032 plate contacts were clean. The foot of every clean contact checked (1,404) is the side the files give.
  - Of the files' foot strikes, 2.9% had no detection within 0.15 s, mostly at the ends of trials. Most detections the files don't have are foot offs before a foot's first strike or after its last one, which the files leave out.
- **Acceptance:**
  - "Within ±1 frame of the Nexus events for ≥95% of plate contacts": not met, and not meaningful for this corpus, whose events aren't plate events (see above). Plate events sit at the threshold crossing, to the nearest frame, and their foot is right in all 1,404 contacts checked.
  - "Within ±3 frames for kinematic events": 93% against the force plates (strikes and offs, no bias); 53% (strikes) and 78% (offs) against the files' events, which sit 2–3 frames earlier.
- **Not done:** plates loaded by two feet are left out, not split. O'Connor and intellEvent come with the pyCGM2 bridge (Phase 7). Pending without Nexus: opening files with these events in Nexus.

### Phase 7 notes
- **Requirement (24 Nov 2026):** pyCGM2 is never needed to launch OpenMotionLabel. Without it, the rest works and the app says why CGM features are unavailable. The bridge is cross-platform from day one.
- **Built:**
  - **Worker** (`bridges/pycgm2/worker.py`, MIT): runs in the pyCGM2 environment, keeps to Python 3.9 syntax and imports only the standard library and pyCGM2 (a test checks both).
    - Methods: `info`, `models`, `calibrate`, `fit`, `gapfill`, `events`, `mp_from_vsk`, `forget`.
    - Protocol: JSON lines; stdout carries the protocol only (file descriptor 1 is redirected to stderr, so prints from pyCGM2 or BTK's C code can't break it). Data go as C3D files in a temporary folder.
    - It calls each CGM version's `calibrate` and `fitting` by parameter name, from pyCGM2's own settings files.
    - On macOS and Linux it rewrites the path constants pyCGM2 builds with Windows separators.
  - **Client** (`client.py`):
    - One worker per OpenMotionLabel process, started on first use.
    - Byte pipes decoded as UTF-8, no console window on Windows.
    - A timeout per call (600 s by default; the worker is stopped and the next call starts it again).
    - The worker's stderr is kept as a log.
  - **Discovery** (`discovery.py`): the `pycgm2.command` or `pycgm2.python` setting, `OML_PYCGM2_PYTHON`, this Python, then conda environments named `pycgm2…` (from `~/.conda/environments.txt` or `conda env list`). It knows each system's paths (`python.exe` on Windows, `bin/python` elsewhere).
  - **Service** (`service.py`):
    - Check with CGM: calibrate on the session's labeled static (found as in Phase 4) and fit the trial. It reports pyCGM2's findings and the range of every model output.
    - Kalman and PCA fills become a `FillGaps` command; O'Connor and intellEvent events become `SetEvents`.
  - **Subject:** a `SetSubject` command, prefilled from the C3D's PROCESSING group. The CGM tab can fill it from the session's VSK or MP files.
  - **Server, CLI and UI:**
    - `GET /api/pycgm2`, and `POST /trials/{id}/cgm/check|fill|events`, which answer 503 with the reason and setup steps without pyCGM2. `GET /trials/{id}/subject`.
    - `oml pycgm2 doctor`, `oml config list|get|set|unset`, `oml label --cgm`.
    - A CGM tab: status (or why not and how to set it up), the actions, the report, the subject's measurements.
    - `oml serve` stops the worker on exit, and the temporary folder is removed at exit.
  - **Tests:**
    - A stand-in for pyCGM2 (`tests/pycgm2_standin`: the same module names and signatures, trivial behaviour, none of pyCGM2's code) lets 13 tests run the real worker on every system: protocol, discovery, timeouts and restarts, unavailability, the server endpoints, the CLI.
    - `tests/test_pycgm2_real.py` (`pytest -m pycgm2`) and the `pyCGM2 bridge` CI job (Windows, pyCGM2 pinned at commit 83112a7) run against the real thing.
- **Verified** on macOS only, against the stand-in: the tests, and in the browser both without pyCGM2 (explanation shown, actions disabled, measurements still editable) and with the stand-in (check, Kalman fill, O'Connor events).
- **Not verified:** anything with the real pyCGM2. No Windows machine was available, and pyCGM2 can't be installed on macOS (below). The CI job and the real tests have never run.
- **Can the full integration run natively on Windows, macOS and Linux?** Findings from pyCGM2's sources (4.4rc2, commit 83112a7, 12 Nov 2026) and the package indexes (24 Nov 2026):
  - **BTK is the blocker.**
    - pyCGM2 uses it in 100 of its 310 modules: 906 call sites, 21 distinct BTK names, 600 of them `btkAcquisition`. That includes the CGM models, gap filling, events and anomaly checks. There is no other C3D path (ezc3d appears only in a vendored Kinetics Toolkit).
    - BTK is published only for Windows: conda-forge `btk` 0.4.dev0, win-64, last built Nov 2022. PyPI has `btk` 0.3 (an old source package) and `pybtk` 0.1.1 (a Windows wheel).
  - **Everything else exists on all three systems,** Apple Silicon included: OpenSim (4.5.2 on conda-forge, 4.6 on opensim-org), onnxruntime (intellEvent), SWIG, numpy 1.23–1.25 and Python 3.9–3.11 on conda-forge.
  - **pyCGM2's own Windows-only parts:**
    - Its conda recipe is `skip: true # [not win]` and copies its data with `xcopy`. Its only CI workflow builds the documentation.
    - `pyCGM2/__init__.py` builds 12 path constants with Windows separators. The functions the bridge uses read them at call time (`pyCGM2.PYCGM2_SETTINGS_FOLDER`), so the worker's rewrite fixes them.
    - Separators inside functions remain in the OpenSim parts of CGM2.2–2.5 (`Lib/CGM/cgm2_x.py`, `Model/Opensim/*`) and in `Lib/eventDetector.intellEvent` (its model files). These need upstream fixes.
    - The Nexus SDK import is guarded, and `os.startfile` is only in the Nexus/QTM apps the bridge doesn't use.
  - **So:** Windows works today. macOS and Linux need:
    1. BTK binaries. Either build BTKCore with the conda-forge patch, the 2-line ARM fix and a `build.sh` (offered to conda-forge, or a project channel until merged), or Fallback B, a BTK-compatible layer over ezc3d covering the 21 names.
    2. Path fixes in pyCGM2 for CGM2.2+ and intellEvent (an upstream PR).
    3. A non-Windows install (pip plus the Data folder copied next to the package).

    With BTK alone, CGM1.0/1.1, Kalman and PCA fills, and the Zeni and O'Connor events should already work through the bridge, thanks to the worker's path rewrite (to be verified).
  - **Next steps** need the user's go-ahead: the BTK spike on this Mac (a local conda environment, building BTK from source), and the PRs to conda-forge and pyCGM2.
- **Acceptance:**
  - "Without pyCGM2: the app runs normally, and the CGM menu explains how to set it up": met on macOS.
  - The CGM criteria (Static/Kop01 with CGM2.4, an HOA subject with CGM1.1, matching pyCGM2 run directly, swap detection ≥90%, Kalman/PCA median ≤5 mm): not run, for lack of a pyCGM2 on any machine here.
- **Not done:** pyCGM2 findings on a timeline track (they are listed in the CGM tab). Swap detection from joint angles against normative ranges, which needs real CGM outputs to tune.

### Workstream P notes (25 Nov 2026): pyCGM2 without BTK
- **Question:** can ezc3d give pyCGM2 everything it gets from BTK, including force plates, analog signals, events and numerical results? If so, OpenMotionLabel needn't maintain an old library on three systems.
- **Answer: yes.** pyCGM2 gives the same results through the layer as through BTK, on the same C3D files.
- **What pyCGM2 calls:**
  - *Statically:* the 30 pyCGM2 modules on the bridge's paths use 17 BTK names and about 75 BTK methods. They cover CGM1.0/1.1/2.1, gap filling, events (intellEvent included), force plates, anomaly checks and progression.
  - *At run time:* every BTK call was recorded while the worker ran all its flows on 4 subjects. That gave 88 distinct calls (class, method, argument types) from 13 pyCGM2 modules. The busiest are `GetPoint(str)` (4.5 million calls), `GetResidual(int)` (3.1 million) and `GetValues()` (1.3 million).
  - *Force plates:* pyCGM2 uses `btkForcePlatformsExtractor` → `btkGroundReactionWrenchFilter`, refreshed through the output's `Update()`, plus `btkForcePlatformWrenchFilter` and `btkWrench`.
- **The layer** (`bridges/pycgm2/btk_compat.py`): Python 3.9 syntax, numpy and ezc3d only, MIT with BTK's BSD notice for the ported parts.
  - *Data model:* acquisitions, points, analog channels, events and metadata, with BTK's conventions:
    - `GetValues()` returns copies, and residuals come as (N, 1);
    - event frame = round(time × rate) + 1;
    - Char values are padded, Integer and Real values stored as int16 and float32;
    - BTK's error messages.
  - *Reading:* ezc3d supplies the metadata and analogs. The point block is decoded from the file as BTK does it (see the ezc3d residual issue below). Parameters that ezc3d adds but the file doesn't contain are dropped.
  - *Writing:* BTK's metadata update is applied (POINT, ANALOG, TRIAL, EVENT, EVENT_CONTEXT and Vicon's blanks), and ezc3d writes the file. The point block is then rewritten with standard residual words, and the header's scale and interpolation gap are corrected.
  - *Force platforms:* ports of BTK's code:
    - the extractor (types 1–5);
    - the plate wrench (types 1–4);
    - the ground reaction wrench: point of wrench application (Shimba 1984), origin inversion, threshold;
    - the global transform.
- **Reference:** BTK 0.4dev built on this Mac (Apple Silicon, Python 3.10, numpy 1.25) from BTKCore d4c03aa with the conda-forge Python 3 patch, in a separate environment. It is never shipped. `tools/btk_reference/build_reference_env.sh` rebuilds it, and the comparison scripts are in the same folder (see its README). Beyond the 2-line ARM byte-order fix, the build needed:
  - two CMake commands removed in CMake 3 or later, commented out;
  - SWIG 4.1+ fixes: `%nestedworkaround` → `%ignore`, and Python 2 aliases in the bundled `numpy.i`;
  - undoing the patch's Windows-only move of the `.tpp` template includes. With clang, that move leaves the C3D reader's non-native byte-order streams undefined.
- **Comparison (same files, BTK vs the layer):**
  - **Reading:** 3,546 C3D files, all identical. They are Test_data, the comparison cases and the private corpus, written by Nexus and by OpenMotionLabel. Within 1e-9 relative, infinities included, they agree on:
    - points (invalid samples included), residuals, analog channels and events;
    - every metadata entry (format, dimensions, values, descriptions);
    - force platforms: the extractor's channels, the ground reaction wrench (global and local frame, with and without threshold) and the plate wrench.
  - **pyCGM2 through the worker:** 4 subjects, each with a static and 3 gait trials with clean plate contacts, written by OpenMotionLabel as the bridge sends them. About 19,000 arrays compared; nothing differs beyond rounding.
    - CGM1.0, 1.1 and 2.1 calibration: bit-identical, including the 240 computed subject parameters.
    - Fitting with kinetics: angles bit-identical. Forces, moments and powers agree within 1.3e-12 of values up to 882, which is rounding.
    - Kalman and PCA fills agree within 7e-13 mm. Zeni, O'Connor and intellEvent give identical events.
    - Time: 101 s with BTK, 98 s with the layer.
  - **Writing:** the files pyCGM2 writes read back the same, with BTK and with ezc3d, apart from encoding details:
    - DATA_START, and group order;
    - POINT:TYPE_GROUPS flattened to 2D;
    - EVENT:GENERIC_FLAGS stored as Integer instead of Byte;
    - dimensions of empty parameters;
    - ezc3d's own EZC3D and ROTATION groups, and an empty FORCE_PLATFORM:CAL_MATRIX where it was missing.
  - **Real-pyCGM2 tests:** `tests/test_pycgm2_real.py` passes on macOS (Apple Silicon) through the layer and through BTK.
- **Found along the way:**
  - **ezc3d 1.7 swaps the residual and camera-mask bytes** of a point's 4th word. The C3D standard, BTK and Vicon keep the residual in the low byte.
    - ezc3d's own files round-trip. But residuals it reads from Vicon files come out as 0 (they land in the camera mask), and residuals it writes land in the mask byte for other readers. A residual of 1.28 mm or more at a 0.01 scale would even read as invalid.
    - OpenMotionLabel's `io/c3d_io.py` inherits this, so the Phase 0 finding "residuals are only 0 or −1" came from ezc3d's reading.
    - The layer decodes and writes the point block itself. Fixing `c3d_io.py` and reporting the issue to ezc3d are follow-ups.
  - **pyCGM2's `btkTools.cleanAcq` removes points while iterating over them.** With BTK's iterator this reads freed memory: harmless by luck on Windows, a segmentation fault on macOS. The layer's `Iterate` works on a snapshot, and the worker gives the real BTK the same `Iterate`.
  - **BTK crashes on `FindChild(...).value()` for a missing entry.** The layer raises RuntimeError instead.
  - **Worker bugs** surfaced on first contact with the real pyCGM2, and are fixed:
    - the moment-projection enum lives in `pyCGM2.enums` (the stand-in mirrored the wrong module);
    - a missing settings file is now a clear error;
    - intellEvent builds its model paths with Windows separators inside the function, so on macOS and Linux the worker makes the same calls with portable paths.
  - **pyCGM2 installs its Settings only from a complete checkout** (it relies on `MANIFEST.in`).
- **Choosing the BTK:** the `pycgm2.btk` setting or `OML_PYCGM2_BTK`.
  - `auto` (the default) uses the layer when ezc3d is installed in the pyCGM2 environment, else BTK.
  - `ezc3d` and `btk` force one or the other.
  - The setup instructions are now the same on all three systems, without BTK.
- **Not verified:**
  - Windows and Linux: no machine available. The CI job now covers all three systems, but has never run.
  - ~~CGM2.2–2.5~~: verified on macOS on 27 Nov 2026 (next entry).
  - Force-platform types 1, 3, 4 and 5 on real data: the corpus has type 2 only. The ports follow BTK's code, and type 5 inherits BTK's dimension quirk.
  - DEC and big-endian C3D files: the decoding is written, but there was no test file.
  - Motion Analysis files.
- **A permanent pyCGM2 environment with OpenSim, and CGM2.4/2.5 on macOS (27 Nov 2026):**
  - The environment is `~/miniconda3/envs/pycgm2` on the development Mac: Python 3.10.22, numpy 1.25.2, OpenSim 4.5.2 (opensim-org, osx-arm64), ezc3d 1.7.2 from pip, pyCGM2 4.4rc2 at `83112a73` with its `Data` folder. OpenMotionLabel finds it by name.
  - **ezc3d must come from pip.** OpenSim's conda package ships its own `lib/libezc3d.dylib` (ezc3d 1.5.8), which replaces conda-forge's 1.7.2 library, after which conda-forge's ezc3d fails to import ("symbol not found"). The pip wheel carries its own copy, so both load in one process. The setup instructions, README and CI now install ezc3d with pip. Linux and Windows packages likely behave the same; on Windows, two DLLs named `ezc3d.dll` in one process may still clash (not verified; BTK is the fallback there).
  - **OpenSim paths:** pyCGM2 4.4 joins the OpenSim paths of CGM2.2–2.5 with backslashes inside its functions (`Lib/CGM/cgm2_x.py`, `Model/Opensim/**`). Off Windows, the worker now loads those modules with every backslash in their strings turned into `/` (an import hook that compiles them in memory; pyCGM2's files and caches are not changed). For 4.4rc2, every backslash string in those modules is a path separator, apart from one error message.
  - **The BTK layer now writes TRC files.** pyCGM2 hands OpenSim each trial as a TRC file through BTK's writer; the layer wrote C3D only, so OpenSim found no marker file. pyCGM2 then logs "IK solver fails" and computes the angles without OpenSim, silently. The layer now ports BTK's `TRCFileIO::Write`: byte-identical to real BTK on 7 files (synthetic ones, and the 4 private reference trials, up to 19,000 frames). `tests/data/btk_reference.json` gained BTK's TRC of the synthetic file.
  - **Errors pyCGM2 logs and carries on after** (such as "IK solver fails") are now collected by the worker during calibrate and fit, and shown in the CGM tab and by `oml label --cgm`.
  - **Results:** CGM2.4 and 2.5 calibrate and fit with OpenSim's inverse kinematics on a synthetic CGM2.4 subject; joint angles differ from the fit without IK by 0.6° (knee) and 0.7° (hip) RMS. The inverse kinematics runs at about 10 frames per second (pyCGM2's accuracy 1e-8). `tests/test_pycgm2_real.py` now includes both models (10 tests, all passing on macOS).
  - **Not verified:** real patient trials with CGM2.4 markers; Windows and Linux; the musculoskeletal (`Lib/CGM/musculoskeletal`) and OpenSim-interface procedures (scaling, ID, static optimisation), which the bridge does not call.

---

### Phase 8 notes (29 Nov 2026): release 1.0.0rc1

- **Decisions (user, 29 Nov):** version 1.0.0rc1 now, 1.0.0 after CI is green on GitHub and Windows is checked; the repository goes to github.com/MotionFabric/OpenMotionLabel (the user commits and pushes); a few public subjects for the full-pipeline check.
- **Built:**
  - Docs site (`mkdocs.yml`, `docs/`, Material for MkDocs): install, quick start, user guide (10 pages), reference (CLI and settings generated from the code by `tools/docs/reference.py`, `tests/test_docs.py` fails when they are stale), files, privacy and security, validation, development, changelog, license. `mkdocs build --strict` is clean. Screenshots and two GIFs come from the synthetic example session in the browser pane.
  - `oml example`: a synthetic session (unlabeled static without gaps, two walking trials with gaps, mis-links and ghosts; PROCESSING measurements). Auto-labeled with no wrong or unlabeled sample; the whole pipeline is a test, and the CGM1.1 check on it is a real-pyCGM2 test.
  - Packaging: version 1.0.0rc1, project URLs, `docs` extra, sdist excludes (private folders, `.claude`, PLAN.md, c3d_io_fix.md). The wheel (610 kB) carries the interface; the sdist has no C3D file.
  - `release.yml` (tag v*: build the UI and packages, install the wheel on Windows, macOS and Linux with Python 3.10 and 3.13 and run `tools/release/smoke_test.py`, then PyPI trusted publishing and a GitHub release) and `docs.yml` (strict build on PRs, GitHub Pages from main).
  - CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, CHANGELOG, issue forms (with a no-patient-data checkbox) and a PR template.
- **Acceptance:**
  - `pip install` and `oml serve` work in fresh environments on macOS with Python 3.10 and 3.13 (smoke test: example, label, fill, events, server, interface and API), and through `uvx`. Windows and Linux: the release workflow tests them once it runs.
  - The full pipeline runs on public recordings: 3 subjects of Van Criekinge et al. 2023 (CC0, 11 MB read out of the 463 MB zip with range requests; `tools/public_pipeline/`). Results (level-1 synthetic unlabeling): statics 81–91 % of samples labeled as in Nexus, walking trials 75–91 %; the errors are the hands (WRA, WRB, FIN mixed up), T10 labeled RBAK (the lab has no RBAK), and RKNE/RTIB in one trial. Fills of correctly labeled markers within 2.6 mm of Nexus; events 120/124 found, plate events within 1 frame for 35/36, marker events 2 frames off on average; every written file reads back identically in ezc3d and py-c3d.
- **Fixed on the way:**
  - The static finder now prefers the trial's own folder: siblings are searched only when no file there is named like a static, and an own-folder static beats a fuller sibling one. With uploads in `<subject>/<session>/`, another session's static could otherwise be used.
  - `eval.metrics.evaluate` counts a label the truth does not have (T10 labeled RBAK) as wrong, not as unlabeled. Earlier benchmark numbers were optimistic wherever that happened.
  - `write_c3d` writes the PROCESSING group of trials built in memory.
  - Real subject codes removed from code, UI placeholder, tests and README (PLAN.md still has some).
- **Open:**
  - Auto-labeling of the hands, and of marker sets missing a template marker; the public subjects are now a benchmark for it.
  - Material for MkDocs reaches end of life in May 2027; Zensical, its successor, reads `mkdocs.yml`.
  - Publishing steps, the user's: create the repository, push, set Pages to GitHub Actions, add the PyPI trusted publisher and the `pypi` environment, tag v1.0.0rc1.
  - PLAN.md (local paths, subject codes, private-corpus statistics) becomes public with the repository unless trimmed first.

### Notes (6 Dec 2026): running behind a reverse proxy, for 1.0.0rc2

- **Why:** a web portal that embeds OpenMotionLabel runs one `oml serve` per user in a sandbox
  without network. It sits behind the portal's own login and reverse proxy, at a path prefix,
  shown in a frame. 1.0.0rc1 could not do that, as checked behind a prefix-stripping stand-in
  proxy on Linux:
  - The built UI asked for `/assets/…` and `/api/…` at the site root, so the page stayed blank
    under a prefix.
  - The server listened on a TCP port only, which a sandbox without network can't offer.
  - The token came only as a cookie, and `X-Frame-Options: DENY` was fixed.
- **Built (in the working tree, not committed):**
  - **Relative URLs:** Vite `base: "./"` (`frontend/vite.config.ts`) and `api/…` paths in
    `frontend/src/api/client.ts`. One build works at `/` and under any prefix a proxy strips. The
    page must be opened with the prefix's trailing slash; the proxy redirects to it.
  - **`oml serve --uds PATH`** (`cli.py`), not on Windows:
    - The command binds the socket itself under umask 0177 (mode 0600: only this user) and hands
      it to uvicorn. uvicorn's own `uds=` makes sockets 0666.
    - A stale socket file (connection refused) is replaced. A regular file, a symlink or a live
      server's socket is refused, and so is a path over 103 bytes (macOS's limit).
    - At exit the file is removed, but only while it is still ours (same inode).
    - `--port` with `--uds` is an error, and no browser is opened.
    - The token is printed only if it was generated, so a supervisor that sets `OML_TOKEN` can
      log the startup lines.
  - **Bearer token:** `Authorization: Bearer <token>` is accepted besides the cookie
    (`server/app.py`), and 401s carry `WWW-Authenticate: Bearer`. Tokens are compared as bytes,
    so a non-ASCII value no longer makes `compare_digest` raise.
  - **Settings** (`config.py`); `/api/info` reports the last two:
    - `server.frame_ancestors`: `'self'`, `'none'` or origins, validated so that no other
      directive can slip in. It gives `Content-Security-Policy: frame-ancestors …` instead of
      `X-Frame-Options: DENY`.
    - `server.uploads`: false hides Upload, and `/api/uploads` answers 403.
    - `pycgm2.enabled`: false hides the CGM tab. `/api/pycgm2` then says it is off without
      looking for pyCGM2, and `cgm/*` answers 403.
  - **SIGTERM:** uvicorn raises the signal again after its graceful shutdown, so the default
    action used to end the process before `serve`'s `finally` ran. The pyCGM2 worker was left
    running, and with `--uds` the socket file stayed. `serve` now turns SIGTERM into a normal
    exit (code 0). Ctrl+C still exits with 130, after cleaning up.
  - **Security headers:** the guard's own refusals (a foreign Host, no token) now carry them too.
  - **Docs:**
    - New pages: `guide/reverse-proxy.md`, with nginx and Caddy sketches, and
      `reference/stability.md`.
    - Updated: privacy-and-security, uploads-and-remote and the generated reference pages.
    - CHANGELOG "Unreleased".
  - **Release smoke test:**
    - The page's assets must be `./assets/…`, and they must load.
    - Except on Windows, `oml serve --uds` must answer over the socket with a Bearer token. The
      socket must be 0600, SIGTERM must remove it, and a given token must not be printed.
- **Checked** on Linux, in a copy of the working tree without the macOS `._*` files:
  - pytest 304 passed (16 new), ruff, mypy, `tools/docs/reference.py --check` and
    `mkdocs build --strict`.
  - Frontend: typecheck, vitest 50 passed (2 new), build.
  - The wheel, installed in a fresh venv, passes the smoke test.
  - In a browser behind a stand-in proxy at `/apps/label/`, over the socket with the Bearer
    header:
    - The UI and a trial's 3D view and data load, and no cookie is set.
    - Upload and the CGM tab are hidden.
    - The proxy's own page may frame it; another origin is refused.
- **Not changed:**
  - The cookie keeps `Path=/`. The proxy strips the prefix, so OpenMotionLabel never knows it; a
    root-path option would need the auth guard to test the path after the prefix.
  - `/api` stays private (see the Stability page).
- **Releasing it (recommendation):**
  - **A new version on PyPI is needed.** These are features, not internal changes: a new option,
    new settings, a new way to send the token and a changed UI build. And an embedding platform
    installs OpenMotionLabel only as a pinned PyPI release, never from git, so it can use none of
    this until it is published.
  - **Publish it as 1.0.0rc2, not as a separate pre-release of 1.1:**
    - **Nothing breaks.** Every default stays as in rc1: 127.0.0.1, cookie login, no framing,
      uploads and pyCGM2 on. The 1.0 candidate can take it.
    - **The promise ships once.** The Stability page defines what 1.0.0 promises. It should come
      with 1.0.0, embedding included, rather than 1.1 widening the promise right after.
    - **New users keep the 1.0 line.** No final release exists, so `pip install openmotionlabel`
      installs the newest pre-release. A `1.1.0a1` published now would be what every new user
      gets before 1.0.0 is out. rc1 → rc2 → 1.0.0 keeps the line simple.
    - **The platform can start now.** rc2 is the pre-release with the proxy features that the
      embedding platform needs to start: it pins `openmotionlabel==1.0.0rc2`, and
      `>=1.0,<2` after 1.0.0.
    - **The other routes:** "no new version" leaves the platform without these features. "1.0.0
      now" would ship new features without a candidate round.
  - **Then 1.0.0**, once rc2 has passed the release workflow on Windows, macOS and Linux and the
    Windows check of Phase 8 is done. Later features go into 1.1, 1.2 and so on, as minor
    versions under the Stability rules: JSON outputs with a schema version, a deep link to a
    trial, more round-trip checks.
  - **Steps** (`docs/development/releasing.md`):
    1. Set `__version__ = "1.0.0rc2"`; the working tree still says 1.0.0rc1.
    2. Move "Unreleased" under `## 1.0.0rc2` in CHANGELOG.md.
    3. Run the local checks, then commit.
    4. Tag `v1.0.0rc2` and push.

    The `rc` tag makes it a pre-release on GitHub and on PyPI.
- **Open:**
  - **`--uds-mode`:** needed if a proxy running as another user (separate service accounts) must
    connect; for now only the owner can. Adding it later is a minor change.
  - **The nginx and Caddy examples** are untested; neither is installed on the Linux machine.
  - **macOS `._*.yaml` files:** the marker-set library reads every `*.yaml`, including the
    AppleDouble files of a checkout copied through a non-Mac file system. `oml markersets` then
    fails with a UnicodeDecodeError, and ruff fails on the `._*.py` files. Ignoring dot-files
    in the library is a one-line fix.

### Notes (7 Dec 2026): force plate moments and a round-trip survey

- **Force plate moments (a documentation fix):**
  - `ForcePlate.moment`'s docstring said ezc3d's `moment` uses the opposite sign for the ORIGIN
    offset. It doesn't.
  - Synthetic type-2 plates with ORIGIN z = +40.5 and −40.5 mm, each aligned, turned 90° in the
    lab and with z pointing down: force, moment and centre of pressure equal ezc3d's (difference
    0). Both reverse an ORIGIN with a negative z.
  - On 31 real recordings with three type-2 plates, the second plate differs from ezc3d by at most
    2.5e-5 N and 0.009 N·mm. Its corners are off-square by about 1e-4 mm, and the two build the
    plate axes from them with different rounding.
  - Fixed: the docstrings in `forceplates.py`. New test:
    `test_moment_and_cop_match_ezc3d_for_any_origin_and_layout`. The code is unchanged.
- **Round-trip survey** (input for the "more round-trip checks" of 1.x):
  - `read_c3d` → `write_c3d` → `read_c3d` → `diff_trials` on 3,557 real C3D files from two labs:
    static and dynamic trials, processed Plug-in Gait with model outputs and plates.
  - No errors, and no differences in points, residuals, analogs or events.
  - Two parameter changes lose nothing:
    1. **A string parameter that holds one empty string comes back empty** (`['']` → `[]`):
       ezc3d's writer drops it. 10 files: `SUBJECTS:MARKER_SETS` (6) and `POINT:DESCRIPTIONS` (4).
    2. **`EVENT:TIMES` is rewritten** as 0 minutes and minutes × 60 + seconds (`_write_events`).
       1 file changed: an event stored with a garbage minutes value (−2147483648) and NaN seconds
       comes back with 0 minutes; its time stays NaN.
  - When `diff_trials` gets its explicit list of normalisations, these two belong in it, and
    every other difference stays a failure.
- **Releasing it (recommendation):**
  - **No new version for this alone.** Only docstrings and a test change; the code and its
    results stay the same, so nothing in the published 1.0.0rc2 misleads a user beyond one
    docstring.
  - It ships with the next release (1.0.0 or another candidate), under "Fixed" in the
    CHANGELOG's "Unreleased" section, already written.
  - The survey needs no release until the `diff_trials` extension is built, a minor version in
    1.x.

### Notes (9 Dec 2026): links to a trial

A portal that embeds OpenMotionLabel sends people to one trial: a labeling task waiting for
them, or a marker a later analysis warned about. Until now it could only open the interface and
say where the trial is. This is the deep link of the "scripting and API" release (O2 in the
portal's plan); the rest of that release (a Python API reference, `oml info --json` with the
labeling status and a schema version, `check-io --json`, JSON errors) is not built yet.

- **The link:** `?open=<path in the data folder>`, with optional `markerset=`, `frame=` and
  `marker=`. `frontend/src/link.ts` reads it; the store's `openLink` opens the trial, then:
  - changes the marker set only as the Info tab does, before any label is edited (the server
    refuses a change after edits, and a trial reopened from its edit log keeps the log's set);
  - goes to the frame, numbered as the timeline numbers frames (the C3D's first frame on), and
    clamps it to the trial;
  - selects the marker by its label, or by its name after a subject prefix when only one label
    has it, and says so when the trial has no such marker.
- **The address follows the open trial:** opening any trial sets `?open=` with
  `history.replaceState` and drops the link's other parts, so a reload or a bookmark comes back
  to the trial without applying the frame or the marker set again. Other parameters stay.
- **Unchanged:** the server and its API. Opening a trial was already `POST /api/trials`, which
  checks that the path stays in the data folder; a link adds no way in, it only does what a
  click in Files does. `authenticate()` already kept every parameter but `token`.
- **Checked:**
  - `frontend/src/link.test.ts` (9 new): reading links, folders, the address, labels with and
    without a subject prefix; opening a link with its marker set, frame and marker, a frame
    beyond the trial, a marker it hasn't, a trial whose labels were edited, a trial that doesn't
    open. `client.test.ts` (1 new): a `?token=` link keeps the trial's link when the token goes.
  - `npm run typecheck`, `npm test` (60) and `npm run build` on Linux, in a copy of the
    working tree with its own `node_modules` (the checkout's are a macOS install);
    `mkdocs build --strict`.
  - A wheel of that build (its version marked `1.0.0rc3.dev0`, never published) behind an
    embedding portal's proxy, under its prefix, on a Unix socket with the Bearer token: the link
    opened a static, a walking trial at frame 120 with LKNE selected, and another trial with the
    `cgm24_full` marker set; each time the address then held `open` alone. Auto-label and Save in
    the opened trial worked as from the Files panel.
- **Docs:** "Links to a trial" in `docs/guide/interface.md`, a "Links" row on the Stability
  page, and the prefix in `docs/guide/reverse-proxy.md`.
- **Releasing it (recommendation):**
  - **A new version on PyPI is needed:** a portal installs OpenMotionLabel only as a pinned
    release, so it can't send people to a trial until one has links.
  - **Publish it as 1.0.0rc3, with the force-plate documentation fix of 7 Dec:** it adds a
    feature and changes no default, as rc2 did, and the Stability page should promise links
    from 1.0.0 on rather than widen the promise in 1.1. No final release exists yet, so a 1.1
    pre-release would become what `pip install openmotionlabel` installs.
  - **Steps** (`docs/development/releasing.md`): set `__version__ = "1.0.0rc3"`, move
    "Unreleased" under `## 1.0.0rc3`, run the local checks, commit, tag `v1.0.0rc3` and push.

## 9. Verification

- **Unit tests (pytest):**
  - C3D read/write round trip and parameter preservation, including LABELS2 (>255 labels) and prefixes;
  - tracklet splitting on synthetic jumps;
  - Hungarian assignment with gating;
  - Kabsch accuracy;
  - each gap-fill method against known truth;
  - Butterworth response;
  - COP against ezc3d;
  - EVENT write and read.
- **Labeling benchmark:**
  - `oml eval --corpus $OML_PRIVATE_CORPUS --n 200 --severity medium` writes a report with per-marker accuracy, swap count, unlabeled-left rate and runtime.
  - It runs locally before each release. CI runs the same harness on public and synthetic data, with thresholds as regression gates.
- **Interoperability:** open exported files in Vicon Nexus (the user has access) and run PiG. Load them in Kinetics Toolkit. pyCGM2 is tested automatically (next bullet).
- **pyCGM2 bridge, as a CI job on Windows, macOS (arm64) and Linux (`pytest -m pycgm2`):** set up the pinned pyCGM2 conda environment with setup-miniconda, then run:
  - a contract test for every bridge method;
  - BTK ⇄ ezc3d round trips of bridge files;
  - CGM1.1 and CGM2.4 calibrate + fit on exported trials, checking that merged results equal pyCGM2's own output files;
  - the same trial's CGM outputs agree across the three OSes, within floating-point tolerance.
- **Frontend:** vitest for store and utility code. Playwright e2e: load a synthetic trial, auto-label, fix one swap, fill a gap, export, then re-read the result with ezc3d in the test.
- **Cross-platform:** the CI matrix, plus a manual smoke test with `pip install` in a fresh venv on a Windows lab PC and on an Apple Silicon Mac.

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Swaps inside Nexus `*N` channels (seen in `Static.c3d`) | Over-split at kinematic jumps, then split geometrically at CUSUM change points. Show a suspicion track in the UI, and keep a "next problem" key. |
| Labeled corpus contains errors (whole-body L/R swap in `Static.c3d`) | Clean the corpus with validators, use only robust (median/MAD) statistics, and keep a manually verified hold-out set. |
| Synthetic data doesn't look like real Nexus output | Calibrate the generator to real tracklet and jump statistics, and always report results on real partly labeled trials too. |
| Two-marker PiG segments (thigh, shank) | Shared-marker clusters (KNE), virtual joint centres, temporal prediction. |
| Fast motion (124 mm/frame in `Kop01`) | Score with pose-free distance terms first, use adaptive thresholds, and over-split. |
| Silent mislabels | Prefer leaving a point unlabeled; always show suspicion events; `manual`/`locked` labels always win. |
| Left/right ambiguity in a symmetric static pose | Use asymmetric PiG thigh/tibia placement and RBAK, plus several orientation hypotheses. Ask the user to confirm when confidence is low. |
| Custom (non-CGM) marker sets | Build the template from a VSK, or learn it from one hand-labeled trial with the manual editor. |
| Write fidelity (analog scaling, unknown params) | Round-trip tests on many corpus files, pin ezc3d to a minor version, and verify in Nexus. |
| Patient-data leakage (GDPR) | Private corpus outside the repo, an opt-in test marker, and only aggregate, non-identifying templates published. Template coordinates should come from public datasets where possible. |
| ezc3d wheel availability on some platform | CI matrix on day 1. Fall back to conda-forge, or the Rust `c3dio` (MIT/Apache) through Python bindings if needed. |
| Scope creep toward a full Nexus | v1 covers labeling and its prerequisites only. We never implement the CGM ourselves: modeling runs in pyCGM2 through the bridge, or in Nexus. |
| pyCGM2 needs BTK, published for Windows only (and Windows paths) | Done (workstream P): the worker gives pyCGM2 a BTK-compatible layer over ezc3d, checked against BTK on 3,546 files and full CGM runs. The worker fixes pyCGM2's path constants and intellEvent's paths, and loads its CGM and OpenSim modules with `/` separators off Windows (CGM2.2–2.5 with OpenSim verified on macOS, 27 Nov 2026); the upstream fixes are still worth sending. The core never needs pyCGM2 either way. |
| Upstream doesn't merge (conda-forge feedstock or pyCGM2 maintainer unresponsive) | Ship BTK from a project conda channel and pyCGM2 from a fork branch. Keep the patches small and rebased; the bridge works with any pyCGM2 install. |
| The BTK layer drifts from BTK's behaviour (new pyCGM2 code paths, other C3D producers) | Reference values computed with BTK in `tests/data/btk_reference.json`; the comparison tools in `tools/btk_reference/`; the real-pyCGM2 CI job on three systems; `pycgm2.btk = btk` stays available where BTK is installed. |
| pyCGM2 API changes (4.4 is a release candidate; no upstream test CI) | Pin a tested version and commit, run contract tests for every bridge method in Windows CI, and have the worker warn on untested versions. |
| BTK can't read some ezc3d-written files | Write bridge files conservatively (markers only, labels under 255, standard parameters) and round-trip test BTK ⇄ ezc3d in CI. |
| pyCGM2's CC-BY-SA share-alike reaching our code | Separate process plus file exchange, no vendored code, the user installs pyCGM2, and fixes go upstream. |
