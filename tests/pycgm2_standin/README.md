A stand-in for pyCGM2, for the bridge's tests: the same module names and function signatures as
the parts of pyCGM2 4.4 the worker calls, with trivial behaviour (no CGM is computed). It lets
the tests run the real worker process on any system, without pyCGM2, BTK or OpenSim. It is
not pyCGM2 and contains none of its code.

`Data/intellEventModels/version0/*.onnx` are empty placeholders: on macOS and Linux the worker
builds the paths to intellEvent's trained models itself, and the stand-in checks that they
exist, as pyCGM2 does.
