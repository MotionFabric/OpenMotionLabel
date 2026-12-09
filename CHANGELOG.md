# Changelog

All notable changes to OpenMotionLabel. Versions follow [semantic versioning](https://semver.org/).

## Unreleased

### Added

- **Links to a trial.** A page address with `?open=` and a trial's path in the data folder
  (`?open=S01/M0/walk01.c3d`) opens that trial when the page loads, its folder shown in Files.
  Optional parts choose its marker set (`markerset=pig_full`, before any label is edited), its
  frame (`frame=120`, numbered as the timeline numbers frames) and a marker to select
  (`marker=LKNE`). The address then keeps only `open` and follows the trial opened next, so a
  reload comes back to it. Links work behind a reverse proxy too, under its prefix, and after a
  `?token=` link. The Stability page now covers them. See
  [Links to a trial](https://motionfabric.github.io/OpenMotionLabel/guide/interface/#links-to-a-trial).

### Fixed

- The documentation of `ForcePlate.moment` said that ezc3d's `moment` output uses the opposite
  sign for the ORIGIN offset. It doesn't: force, moment and centre of pressure equal ezc3d's,
  also for an ORIGIN with a negative z (both reverse it: the sensor lies below the surface) and
  for plates turned in the lab or with z pointing down. A new test compares them. The code is
  unchanged.

## 1.0.0rc2

### Running behind a reverse proxy

- The interface asks for its files and the API with relative URLs, so the same package works at
  `/` and under any path prefix that a reverse proxy strips. Open it with the prefix's trailing
  slash (`/label/`, not `/label`).
- `oml serve --uds PATH` listens on a Unix socket instead of a port, for a proxy on the same
  computer (not on Windows). Only the user running `oml serve` may connect to it. It is removed
  when the server stops, and a socket file left by a crash is replaced. When the token comes
  from `OML_TOKEN` or `--token`, the startup lines don't print it.
- The access token is also accepted in an `Authorization: Bearer` header, so a proxy can add it
  and the browser never holds it.
- New settings for an embedded OpenMotionLabel:
  - `server.frame_ancestors`: origins (or `self`) that may show the interface in a frame. They
    get a `Content-Security-Policy: frame-ancestors` header instead of `X-Frame-Options: DENY`.
  - `server.uploads`: `false` hides **Upload** and refuses uploads.
  - `pycgm2.enabled`: `false` hides the CGM tab and never starts pyCGM2.
- New documentation pages:
  [Behind a reverse proxy](https://motionfabric.github.io/OpenMotionLabel/guide/reverse-proxy/)
  and [Stability](https://motionfabric.github.io/OpenMotionLabel/reference/stability/), which
  lists what semantic versioning covers from 1.0.0 on.

### Fixed

- `oml serve` stops cleanly on SIGTERM, as sent by systemd and other service managers. Before,
  the process ended before it could stop the pyCGM2 worker.
- The server's refusals (a foreign host name, a missing token) carry the same security headers
  as its other answers, and a token with non-ASCII characters no longer causes a server error.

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
