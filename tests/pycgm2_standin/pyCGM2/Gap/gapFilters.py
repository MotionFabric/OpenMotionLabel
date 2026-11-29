"""Stand-in (tests only): fills gaps with straight lines."""

import numpy as np


class GapFillingFilter:
    def __init__(self, procedure, acq):
        self.procedure, self.acq, self.filled, self.markers = procedure, acq, None, []

    def fill(self):
        points = self.acq.points.copy()
        residuals = self.acq.residuals.copy()
        for c in range(points.shape[1]):
            missing = np.isnan(points[:, c, 0])
            known = np.flatnonzero(~missing)
            if not missing.any() or len(known) < 2:
                continue
            inside = np.flatnonzero(
                missing
                & (np.arange(len(missing)) > known[0])
                & (np.arange(len(missing)) < known[-1])
            )
            for k in range(3):
                points[inside, c, k] = np.interp(inside, known, points[known, c, k])
            residuals[inside, c] = 0.0  # filled samples are present, with residual 0
            self.markers.append(self.acq.labels[c])
        self.filled = self.acq.replace_points(
            points,
            self.acq.labels,
            residuals=residuals,
            camera_masks=self.acq.camera_masks,
            descriptions=self.acq.descriptions,
        )

    def getFilledAcq(self):
        return self.filled

    def getFilledMarkers(self):
        return self.markers
