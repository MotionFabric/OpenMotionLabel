"""File input and output: C3D, Vicon VSK/MKR/MP and the C3D PROCESSING group."""

from openmotionlabel.io.c3d_io import (
    ChannelKind,
    Event,
    Trial,
    classify_labels,
    diff_trials,
    read_c3d,
    strip_prefix,
    write_c3d,
)

__all__ = [
    "ChannelKind",
    "Event",
    "Trial",
    "classify_labels",
    "diff_trials",
    "read_c3d",
    "strip_prefix",
    "write_c3d",
]
