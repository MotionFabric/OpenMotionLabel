"""Stand-in (tests only): checks the trained models' paths as pyCGM2 does."""

import os

from pyCGM2.Lib.eventDetector import _events


class IntellEventProcedure:
    def __init__(self, globalFrameOrientation, forwardProgression):
        self.orientation = globalFrameOrientation
        self.forward = forwardProgression

    def setModels(self, trainedModelInitialContactFile, trainedModelFootOffFile):
        for path in (trainedModelInitialContactFile, trainedModelFootOffFile):
            if not os.path.isfile(path):
                raise FileNotFoundError("[intellevent] - trained model not exist. check your path")

    def detect(self, acq):
        _events(acq, 7)
        return 0
