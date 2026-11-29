"""Stand-in for pyCGM2 (tests only): paths built with Windows separators, as pyCGM2 4.4 does."""

import os

__version__ = "4.4rc2"

MAIN_PYCGM2_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)) + "\\"
PYCGM2_SETTINGS_FOLDER = MAIN_PYCGM2_PATH + "pyCGM2\\Settings\\"
PYCGM2_APPDATA_PATH = MAIN_PYCGM2_PATH + "Data\\"
NORMATIVE_DATABASE_PATH = MAIN_PYCGM2_PATH + "Data\\normativeData\\"
if os.environ.get("STANDIN_FAIL_IMPORT"):
    raise ImportError("No module named 'btk'")
