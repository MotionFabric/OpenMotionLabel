# OpenMotionLabel

Marker labeling for optical motion capture: an alternative to the labeling part of Vicon
Nexus. OpenMotionLabel reads unlabeled C3D files, labels the markers against a marker set
(Plug-in Gait and CGM built in), lets you fix what it got wrong, fills gaps, finds gait events,
and writes C3D files that Nexus, pyCGM2 and OpenSim accept. It runs on your own computer (macOS,
Windows or Linux), with the interface in your browser.

![The OpenMotionLabel window with a labeled walking trial](https://raw.githubusercontent.com/MotionFabric/OpenMotionLabel/main/docs/assets/overview.png)

**Documentation: <https://motionfabric.github.io/OpenMotionLabel/>**

> **Status:** 1.0.0rc1, a release candidate. See
> [Validation](https://motionfabric.github.io/OpenMotionLabel/validation/) for what is measured
> and the known limitations.

## Try it

Python 3.10 or newer:

```bash
pip install --pre openmotionlabel
```

```bash
oml example ~/oml-example
```

```bash
oml serve --root ~/oml-example
```

`oml example` writes a synthetic session (a static and two walking trials, unlabeled), and
`oml serve` opens the interface in your browser. The
[quick start](https://motionfabric.github.io/OpenMotionLabel/getting-started/quickstart/) walks
through labeling it.

## What it does

- **Auto-labels** a static against a marker-set template, then the session's walking trials
  following the subject's static, flagging uncertain labels.
- **Labeling by hand:** click a label, then a marker; swap, split, unlabel and delete by frame
  range, with undo, redo and an edit log that survives crashes.
- **Fills gaps** (regression, rigid body, pattern, Woltring, spline) with each method's expected
  error, and filters on saving.
- **Finds gait events** from force plates and markers, editable on the timeline.
- **Checks labels with the CGM** through an optional pyCGM2 bridge (CGM1.0 to 2.5, with OpenSim
  for CGM2.2 to 2.5), on Windows, macOS and Linux, without BTK.
- **Keeps files intact:** lossless C3D reading and writing.
- **Shares and scripts:** uploads into `<subject>/<session>/` folders, remote access through a
  Cloudflare tunnel, and a command for every step (`oml label`, `fill`, `events`, `apply`).

## Patient data

OpenMotionLabel processes everything locally; its server answers only on this computer, with an
access token. Recordings of patients must never enter this repository, an issue or a pull
request: `tools/check_no_patient_data.py` blocks C3D and subject files in pre-commit and CI. See
[Privacy and security](https://motionfabric.github.io/OpenMotionLabel/privacy-and-security/).

## License

© 2026 Nicolas Van Vlasselaer. Free for noncommercial use (research, education, personal use
and noncommercial organisations) under the
[PolyForm Noncommercial License 1.0.0](https://github.com/MotionFabric/OpenMotionLabel/blob/main/LICENSE).
Commercial use needs a commercial license: see
[License](https://motionfabric.github.io/OpenMotionLabel/license/). Contributors accept the
[Contributor License Agreement](https://github.com/MotionFabric/OpenMotionLabel/blob/main/CLA.md) once, on their first pull request.

pyCGM2 (CC-BY-SA-4.0) is an optional external dependency that runs in its own process; no pyCGM2
code is included in this repository. The [License](https://motionfabric.github.io/OpenMotionLabel/license/)
page lists the other projects OpenMotionLabel builds on.
