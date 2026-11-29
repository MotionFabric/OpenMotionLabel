"""The optional pyCGM2 bridge: CGM checks, Kalman and PCA gap filling, more event detectors.

pyCGM2 runs in its own Python environment, as a child process (``worker.py``), and is never
needed to use OpenMotionLabel: without it, :meth:`PyCGM2Bridge.status` explains why it is
unavailable and how to set it up.
"""

from openmotionlabel.bridges.pycgm2.client import (
    TESTED_VERSIONS,
    WORKER,
    BridgeError,
    BridgeTimeout,
    BridgeUnavailable,
    PyCGM2Bridge,
    WorkerFailed,
    setup_instructions,
)
from openmotionlabel.bridges.pycgm2.discovery import Discovery, discover

__all__ = [
    "TESTED_VERSIONS",
    "WORKER",
    "BridgeError",
    "BridgeTimeout",
    "BridgeUnavailable",
    "Discovery",
    "PyCGM2Bridge",
    "WorkerFailed",
    "discover",
    "setup_instructions",
]
