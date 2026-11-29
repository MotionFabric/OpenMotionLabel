"""Stand-in (tests only)."""

import os

import pyCGM2


def loadModelSettings(DATA_PATH, expertsettings_filename):
    folder = pyCGM2.PYCGM2_SETTINGS_FOLDER
    if not os.path.isfile(os.path.join(folder, expertsettings_filename)):
        return False  # as pyCGM2's files.openFile does
    return {
        "Global": {"Marker diameter": 14, "Point suffix": "None"},
        "Calibration": {"Left flat foot": 1, "Right flat foot": 1, "Head flat": 0},
        "Fitting": {"Moment Projection": "Distal"},
        "Translators": {},
    }


def getTranslators(DATA_PATH, translatorType="CGM1.translators"):
    return False
