# License

OpenMotionLabel is © 2026 Nicolas Van Vlasselaer.

- **Noncommercial use** is free under the PolyForm Noncommercial License 1.0.0 (below): you may
  use, modify and share OpenMotionLabel for research, education and personal use, and
  noncommercial organisations such as universities and public research or health organisations
  may use it.
- **Commercial use** needs a commercial license from the copyright holder. To ask for one,
  contact Nicolas Van Vlasselaer through [MotionFabric on GitHub](https://github.com/MotionFabric).
- **Contributions:** contributors accept the
  [Contributor License Agreement](https://github.com/MotionFabric/OpenMotionLabel/blob/main/CLA.md) once, on their first pull request. They keep the
  copyright in their contributions, and their contributions can be offered under both the
  noncommercial and the commercial licenses.

The license:

```text
--8<-- "LICENSE"
```

## Other people's work

- **[ezc3d](https://github.com/pyomeca/ezc3d)** (MIT) reads and writes C3D files.
- **[BTK](https://github.com/Biomechanical-ToolKit/BTKCore)** (BSD-3-Clause): the force-platform
  computations, the C3D conventions and the TRC writer of `btk_compat.py` are ports of BTK's
  C++; its notice is at the end of that file.
- **[pyCGM2](https://github.com/pyCGM2/pyCGM2)** (CC-BY-SA-4.0) is an optional, separate install
  that runs in its own process; no pyCGM2 code is included in OpenMotionLabel.
- **[OpenSim](https://opensim.stanford.edu/)** (Apache-2.0) runs inside the pyCGM2 environment
  for CGM2.2 to 2.5.
- The interface uses [React](https://react.dev/), [three.js](https://threejs.org/) with
  [React Three Fiber](https://r3f.docs.pmnd.rs/), [uPlot](https://github.com/leeoniya/uPlot) and
  [zustand](https://github.com/pmndrs/zustand) (all MIT).
- The validation uses the public gait dataset of Van Criekinge et al. (2023), whose C3D files
  are CC0; none of it is included in OpenMotionLabel.
