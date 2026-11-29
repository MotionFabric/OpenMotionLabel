# Changelog

All notable changes to OpenMotionLabel. Versions follow [semantic versioning](https://semver.org/).

## Unreleased

## 1.0.0rc1

The first release candidate of 1.0: everything below is new.

### Labeling

- A browser interface (`oml serve`) with a data manager, a 3D view, a timeline with gait events,
  a marker list, and marker and force-plate graphs.
- Labeling by hand: click a label, then a marker, with auto-advance; label a piece, a whole
  trajectory, from or up to a frame, a frame range or one frame; swap, split, unlabel, delete and
  delete unlabeled; undo and redo.
- Automatic labeling of static trials against a marker-set template, with templates learned from
  your own labeled statics (`oml learn`), and of walking trials following the subject's static.
  Uncertain labels are flagged, and doubtful samples stay unlabeled.
- Marker sets: Plug-in Gait lower and full body, CGM1.0 with KAD, CGM1.1, CGM2.3 and CGM2.4, and
  your own in YAML.
- An edit log next to each trial: crash recovery, the undo history across saves, and replay with
  `oml apply`.

### Gaps, filtering and events

- Gap filling by regression, rigid body, pattern, Woltring and cubic spline, each previewed with
  its expected error, and "the best method" for every gap at once.
- Zero-lag Butterworth and GCV smoothing-spline filtering on saving.
- Gait events from clean force-plate contacts and from the heel, toe and pelvis markers, edited
  on the timeline.
- Force plates of types 1 to 4: ground reaction force, moments, centre of pressure and free
  moment, shown in 3D and in graphs.

### pyCGM2 (optional)

- A bridge to pyCGM2 in its own environment: CGM1.0 to 2.5 checks, Kalman and PCA gap filling,
  O'Connor and intellEvent events, and the subject's measurements.
- pyCGM2 runs on Windows, macOS and Linux without BTK, through a BTK-compatible layer over ezc3d
  that gives the same results as BTK, including the TRC files OpenSim reads.
- CGM2.2 to 2.5 with OpenSim's inverse kinematics on macOS and Linux (pyCGM2's Windows-only paths
  are handled), and the errors pyCGM2 logs and carries on after are reported.

### Files, sharing and the command line

- Lossless C3D reading and writing, including `POINT:LABELS2` and every parameter group.
- Uploading C3D files into `<subject>/<session>/` folders, and remote access through a
  Cloudflare tunnel (`--public-host`, a fixed `OML_TOKEN`, secure cookies).
- Commands for every step: `oml label`, `fill`, `events`, `apply`, `learn`, `info`, `coverage`,
  `check-io`, `synth`, the `eval-*` benchmarks, `pycgm2 doctor` and `config`.
- `oml example` writes a synthetic session to try everything on.
- Documentation at <https://motionfabric.github.io/OpenMotionLabel/>.

### Known limitations

- Hand and wrist markers are the weak spot of auto-labeling, especially in statics; check them by
  eye. A marker the lab doesn't use but the marker set expects (such as RBAK) can draw a
  neighbouring marker's label.
- Verified on macOS. Windows and Linux are covered by the test suite in continuous integration;
  opening the written files in Vicon Nexus, Firefox and Safari, and remote access through a real
  tunnel are not verified yet.
