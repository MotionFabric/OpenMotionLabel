"""Stand-in (tests only): an "acquisition" is an OpenMotionLabel trial."""

import sys

from openmotionlabel.io import read_c3d, write_c3d


def smartReader(filename, translators=None):
    print("BTK-like output on stdout, which must not reach the protocol")  # as C code might
    sys.stdout.flush()
    return read_c3d(filename)


def smartWriter(acq, filename, extension=None):
    write_c3d(acq, filename)
