"""Stand-in (tests only): adds a CentreOfMass "model output" instead of computing a CGM."""

import numpy as np

from pyCGM2.Tools import btkTools


def _with_output(trial):
    points = trial.points
    centre = np.nanmean(points, axis=1, keepdims=True).astype(np.float32)
    return trial.replace_points(
        np.concatenate([points, centre], axis=1),
        [*trial.labels, "CentreOfMass"],
        residuals=np.concatenate(
            [trial.residuals, np.zeros((trial.n_frames, 1), np.float32)], axis=1
        ),
        camera_masks=np.concatenate(
            [trial.camera_masks, np.zeros((trial.n_frames, 1), np.uint8)], axis=1
        ),
        descriptions=[*trial.descriptions, ""],
    )


def calibrate(
    DATA_PATH,
    calibrateFilenameLabelled,
    translators,
    required_mp,
    optional_mp,
    leftFlatFoot,
    rightFlatFoot,
    headFlat,
    markerDiameter,
    pointSuffix,
    **kwargs,
):
    if not required_mp.get("Bodymass"):
        raise Exception("[pyCGM2] Bodymass is 0: give the subject's measurements")
    acq = btkTools.smartReader(DATA_PATH + calibrateFilenameLabelled)
    model = {
        "static": calibrateFilenameLabelled,
        "flat": [leftFlatFoot, rightFlatFoot],
        "diameter": markerDiameter,
    }
    return model, _with_output(acq), {"Calibration": {"warnings": ["stand-in: no CGM computed"]}}


def fitting(
    model,
    DATA_PATH,
    reconstructFilenameLabelled,
    translators,
    markerDiameter,
    pointSuffix,
    mfpa,
    momentProjection,
    **kwargs,
):
    acq = btkTools.smartReader(DATA_PATH + reconstructFilenameLabelled)
    return _with_output(acq), {"Fitting": {"projection": str(momentProjection)}}
