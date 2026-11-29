"""OpenMotionLabel's pyCGM2 worker (PolyForm Noncommercial licence, part of OpenMotionLabel).

This script runs in the Python environment where pyCGM2 is installed (pyCGM2 4.4 needs Python
3.9 to 3.11), as a child process of OpenMotionLabel. It imports only the standard library and
pyCGM2 (with what pyCGM2 needs), never OpenMotionLabel, so the two can live in different
environments, and it keeps to Python 3.9 syntax. It contains no pyCGM2 code: it calls pyCGM2's
public functions, which the user installed.

pyCGM2 reads and writes C3D files through BTK, which is published for Windows only. Before
pyCGM2 is imported, the worker gives it ``btk_compat.py`` (next to this file: BTK's interface
over ezc3d, which installs everywhere) or the real BTK, as ``OML_PYCGM2_BTK`` says: ``auto``
(the layer when ezc3d is installed, else BTK), ``ezc3d`` or ``btk``.

Protocol: one JSON object per line, UTF-8. OpenMotionLabel writes requests to stdin,

    {"id": 1, "method": "calibrate", "params": {...}}

and the worker answers each on stdout, in order:

    {"id": 1, "ok": true, "result": {...}}
    {"id": 1, "ok": false, "error": {"type": "...", "message": "...", "traceback": "..."}}

The first line it writes is ``{"ready": true, ...}``. Data travel as C3D files in a folder
both processes can read: pyCGM2 reads the inputs and writes its results there, and
OpenMotionLabel reads them back. Whatever pyCGM2 (or BTK, from C) prints goes to stderr,
which OpenMotionLabel keeps as the bridge's log; stdout carries the protocol only.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import json
import logging
import os
import platform
import re
import sys
import traceback
from collections.abc import Callable, Iterator
from typing import Any

PROTOCOL = 1

#: What pyCGM2 may use as BTK (``OML_PYCGM2_BTK``).
BTK_CHOICES = ("auto", "ezc3d", "btk")

#: CGM versions this worker drives, and the pyCGM2 module and settings file of each.
MODELS: dict[str, dict[str, str]] = {
    "CGM1.0": {
        "module": "pyCGM2.Lib.CGM.cgm1",
        "settings": "CGM1-pyCGM2.settings",
        "translators": "CGM1.translators",
    },
    "CGM1.1": {
        "module": "pyCGM2.Lib.CGM.cgm1_1",
        "settings": "CGM1_1-pyCGM2.settings",
        "translators": "CGM1_1.translators",
    },
    "CGM2.1": {
        "module": "pyCGM2.Lib.CGM.cgm2_1",
        "settings": "CGM2_1-pyCGM2.settings",
        "translators": "CGM2_1.translators",
    },
    "CGM2.2": {
        "module": "pyCGM2.Lib.CGM.cgm2_2",
        "settings": "CGM2_2-pyCGM2.settings",
        "translators": "CGM2_2.translators",
    },
    "CGM2.3": {
        "module": "pyCGM2.Lib.CGM.cgm2_3",
        "settings": "CGM2_3-pyCGM2.settings",
        "translators": "CGM2_3.translators",
    },
    "CGM2.4": {
        "module": "pyCGM2.Lib.CGM.cgm2_4",
        "settings": "CGM2_4-pyCGM2.settings",
        "translators": "CGM2_4.translators",
    },
    "CGM2.5": {
        "module": "pyCGM2.Lib.CGM.cgm2_5",
        "settings": "CGM2_5-pyCGM2.settings",
        "translators": "CGM2_5.translators",
    },
}

#: Module-level paths pyCGM2 builds with Windows separators; fixed on other systems.
PATH_CONSTANTS = (
    "MAIN_PYCGM2_PATH",
    "MAIN_PYCGM2_TESTS_PATH",
    "OPENSIM_KSLIB_PATH",
    "PYCGM2_SETTINGS_FOLDER",
    "PYCGM2_APPDATA_PATH",
    "MAIN_PYCGM2_APPS_PATH",
    "NORMATIVE_DATABASE_PATH",
    "OPENSIM_PREBUILD_MODEL_PATH",
    "NEXUS_PYCGM2_TOOLS_PATH",
)

#: pyCGM2 modules that join paths with Windows separators inside their functions (the OpenSim
#: models, setup files and results of CGM2.2 to 2.5); loaded with ``/`` on other systems.
PORTABLE_MODULES = ("pyCGM2.Lib.CGM.", "pyCGM2.Model.Opensim")


class WorkerError(Exception):
    """A request the worker cannot do (bad parameters, unknown model, ...)."""


class Worker:
    def __init__(self) -> None:
        self.pycgm2: Any = None
        self.import_error: str | None = None
        self.btk: dict[str, Any] | None = None
        self.path_fixes: list = []
        self.models: dict[str, Any] = {}
        self.next_model = 1

    # ------------------------------------------------------------------ pyCGM2

    def load(self) -> Any:
        """Import pyCGM2 (once); raise WorkerError with the reason when it cannot."""
        if self.pycgm2 is None and self.import_error is None:
            try:
                self.btk = install_btk(os.environ.get("OML_PYCGM2_BTK", "auto"))
            except WorkerError as error:
                self.import_error = str(error)
                raise
            portable = install_portable_paths()
            try:
                module = importlib.import_module("pyCGM2")
            except BaseException as error:  # pyCGM2 or one of its dependencies is missing
                self.import_error = f"pyCGM2 cannot be imported: {type(error).__name__}: {error}"
            else:
                self.path_fixes = fix_paths(module) + portable
                self.pycgm2 = module
        if self.pycgm2 is None:
            raise WorkerError(str(self.import_error))
        return self.pycgm2

    # ------------------------------------------------------------------ methods

    def info(self, params: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {
            "protocol": PROTOCOL,
            "python": platform.python_version(),
            "executable": sys.executable,
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "pycgm2": None,
            "pycgm2_path": None,
            "error": None,
            "path_fixes": [],
            "packages": {},
            "btk": None,
            "data": {},
        }
        try:
            module = self.load()
        except WorkerError as error:
            module = None
            result["error"] = str(error)
        result["btk"] = self.btk
        for name in ("numpy", "ezc3d", "btk", "opensim", "onnxruntime"):
            result["packages"][name] = _version_of(name)
        if module is None:
            return result
        result["pycgm2"] = getattr(module, "__version__", None)
        result["pycgm2_path"] = os.path.dirname(getattr(module, "__file__", "") or "")
        result["path_fixes"] = self.path_fixes
        for name in ("PYCGM2_SETTINGS_FOLDER", "NORMATIVE_DATABASE_PATH", "PYCGM2_APPDATA_PATH"):
            value = getattr(module, name, None)
            exists = isinstance(value, str) and bool(value) and os.path.isdir(value)
            result["data"][name] = {"path": value, "exists": exists}
        return result

    def models_(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"models": sorted(MODELS)}

    def _settings(self, model: str, folder: str) -> Any:
        files = importlib.import_module("pyCGM2.Utils.files")
        settings = files.loadModelSettings(folder, MODELS[model]["settings"])
        if not isinstance(settings, dict):
            where = getattr(self.pycgm2, "PYCGM2_SETTINGS_FOLDER", "?")
            raise WorkerError(
                f"pyCGM2's {MODELS[model]['settings']} was not found in {where}: install pyCGM2 "
                "from its source folder with `pip install --no-deps .`, which copies its Settings"
            )
        return settings

    def calibrate(self, params: dict[str, Any]) -> dict[str, Any]:
        """Calibrate a CGM on a labeled static; the model stays in the worker for ``fit``."""
        self.load()
        model_name = _model(params)
        folder, static = _folder(params), _required(params, "static")
        files = importlib.import_module("pyCGM2.Utils.files")
        library = importlib.import_module(MODELS[model_name]["module"])
        settings = self._settings(model_name, folder)
        translators = files.getTranslators(folder, MODELS[model_name]["translators"])
        if not translators:
            translators = settings.get("Translators", {})
        mp = params.get("mp") or {}
        values = {
            "DATA_PATH": folder,
            "calibrateFilenameLabelled": static,
            "translators": translators,
            "required_mp": dict(mp.get("required") or {}),
            "optional_mp": dict(mp.get("optional") or {}),
        }
        values.update(_settings_arguments(settings))
        options = dict(params.get("options") or {})
        with pycgm2_errors() as errors:
            outputs = library.calibrate(**_arguments(library.calibrate, values, options))
        model, acquisition = outputs[0], outputs[1]
        anomalies = outputs[2] if len(outputs) > 2 else None
        model_id = f"m{self.next_model}"
        self.next_model += 1
        self.models[model_id] = {
            "name": model_name,
            "model": model,
            "settings": settings,
            "translators": translators,
        }
        written = _write(acquisition, folder, static, "-oml-calibrated")
        return {
            "model_id": model_id,
            "model": model_name,
            "output": written,
            "anomalies": _jsonable(anomalies),
            "errors": errors,
        }

    def fit(self, params: dict[str, Any]) -> dict[str, Any]:
        """Fit a calibrated model to a labeled trial; the outputs are written next to it."""
        self.load()
        model_id = _required(params, "model_id")
        if model_id not in self.models:
            raise WorkerError(f"no calibrated model {model_id!r}: calibrate first")
        entry = self.models[model_id]
        folder, trial = _folder(params), _required(params, "trial")
        library = importlib.import_module(MODELS[entry["name"]]["module"])
        values = {
            "model": entry["model"],
            "DATA_PATH": folder,
            "reconstructFilenameLabelled": trial,
            "translators": entry["translators"],
            "mfpa": None,
        }
        values.update(_settings_arguments(entry["settings"]))
        options = dict(params.get("options") or {})
        with pycgm2_errors() as errors:
            outputs = library.fitting(**_arguments(library.fitting, values, options))
        acquisition = outputs[0] if isinstance(outputs, tuple) else outputs
        anomalies = outputs[1] if isinstance(outputs, tuple) and len(outputs) > 1 else None
        written = _write(acquisition, folder, trial, "-oml-fitted")
        return {"output": written, "anomalies": _jsonable(anomalies), "errors": errors}

    def gapfill(self, params: dict[str, Any]) -> dict[str, Any]:
        """Fill every gap of a trial with Burke's Kalman smoother or Gløersen's PCA."""
        self.load()
        folder, trial = _folder(params), _required(params, "trial")
        method = params.get("method", "kalman")
        procedures = importlib.import_module("pyCGM2.Gap.gapFillingProcedures")
        filters = importlib.import_module("pyCGM2.Gap.gapFilters")
        btk_tools = importlib.import_module("pyCGM2.Tools.btkTools")
        if method == "kalman":
            procedure = procedures.Burke2016KalmanGapFillingProcedure()
        elif method == "pca":
            procedure = procedures.Gloersen2016GapFillingProcedure()
        else:
            raise WorkerError(f"unknown gap-filling method {method!r} (kalman or pca)")
        acquisition = btk_tools.smartReader(os.path.join(folder, trial))
        gap_filter = filters.GapFillingFilter(procedure, acquisition)
        gap_filter.fill()
        filled = gap_filter.getFilledAcq()
        markers = gap_filter.getFilledMarkers() if hasattr(gap_filter, "getFilledMarkers") else None
        written = _write(filled, folder, trial, "-oml-filled")
        return {"output": written, "markers": _jsonable(markers)}

    def events(self, params: dict[str, Any]) -> dict[str, Any]:
        """Detect foot strikes and foot offs with one of pyCGM2's detectors."""
        self.load()
        folder, trial = _folder(params), _required(params, "trial")
        method = params.get("method", "oconnor")
        detector = importlib.import_module("pyCGM2.Lib.eventDetector")
        btk_tools = importlib.import_module("pyCGM2.Tools.btkTools")
        functions: dict[str, Callable[..., Any] | None] = {
            "zeni": getattr(detector, "zeni", None),
            "oconnor": getattr(detector, "oconnor", None),
            "intellevent": getattr(detector, "intellEvent", None)
            if os.sep == "\\"
            else _intellevent,
        }
        function = functions.get(method)
        if function is None:
            raise WorkerError(f"unknown event detector {method!r} (zeni, oconnor or intellevent)")
        acquisition = btk_tools.smartReader(os.path.join(folder, trial))
        outputs = function(acquisition)
        acquisition, state = (
            (outputs[0], outputs[1]) if isinstance(outputs, tuple) else (outputs, None)
        )
        written = _write(acquisition, folder, trial, "-oml-events")
        return {"output": written, "state": _jsonable(state)}

    def mp_from_vsk(self, params: dict[str, Any]) -> dict[str, Any]:
        self.load()
        vsk_tools = importlib.import_module("pyCGM2.Nexus.vskTools")
        vsk = vsk_tools.Vsk(_required(params, "path"))
        required, optional = vsk_tools.getFromVskSubjectMp(vsk)
        return {"required": _jsonable(required), "optional": _jsonable(optional)}

    def forget(self, params: dict[str, Any]) -> dict[str, Any]:
        """Drop a calibrated model."""
        return {"forgotten": self.models.pop(params.get("model_id", ""), None) is not None}


# ---------------------------------------------------------------------- helpers


def install_btk(choice: str) -> dict[str, Any]:
    """Make ``import btk`` give pyCGM2 a BTK, as ``choice`` says (see the module docstring),
    and say which: ``{"implementation": "ezc3d" or "btk", "version": ..., "ezc3d": ...}``."""
    choice = (choice or "auto").strip().lower()
    if choice not in BTK_CHOICES:
        raise WorkerError(
            "unknown BTK choice {!r} (one of {})".format(choice, ", ".join(BTK_CHOICES))
        )
    current = sys.modules.get("btk")
    if (
        current is not None
        and getattr(current, "__name__", "") == "btk"
        and hasattr(current, "EZC3D_VERSION")
    ):
        return {
            "implementation": "ezc3d",
            "version": current.__version__,
            "ezc3d": current.EZC3D_VERSION,
        }
    if choice in ("auto", "ezc3d"):
        if importlib.util.find_spec("ezc3d") is not None:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "btk_compat.py")
            spec = importlib.util.spec_from_file_location("btk", path)
            if spec is None or spec.loader is None:
                raise WorkerError(f"OpenMotionLabel's BTK layer is missing: {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules["btk"] = module
            try:
                spec.loader.exec_module(module)
            except BaseException as error:
                del sys.modules["btk"]
                raise WorkerError(
                    f"OpenMotionLabel's BTK layer cannot be loaded: {type(error).__name__}: {error}"
                ) from error
            return {
                "implementation": "ezc3d",
                "version": getattr(module, "__version__", None),
                "ezc3d": getattr(module, "EZC3D_VERSION", None),
            }
        if choice == "ezc3d":
            raise WorkerError(
                "ezc3d is not installed in the pyCGM2 environment (`pip install ezc3d`)"
            )
    try:
        btk: Any = importlib.import_module("btk")
    except ImportError as error:
        raise WorkerError(
            "pyCGM2 needs ezc3d (or BTK) in its environment: `pip install ezc3d` there"
            + ("" if choice == "auto" else f" ({error})")
        ) from error
    btk.Iterate = _snapshot_iterate
    return {"implementation": "btk", "version": _version_of("btk"), "ezc3d": None}


def _snapshot_iterate(collection: Any) -> Iterator[Any]:
    """BTK's ``Iterate`` over a snapshot of the collection. pyCGM2 (``btkTools.cleanAcq``)
    removes points while iterating, which makes BTK's own generator read freed memory."""
    items = []
    iterator, end = collection.Begin(), collection.End()
    while iterator != end:
        items.append(iterator.value())
        iterator.incr()
    yield from items


def fix_paths(module: Any) -> list:
    """pyCGM2 4.4 builds its settings and data paths with Windows separators; on other systems
    they are rewritten with the system's own (the functions read them at call time)."""
    if os.sep == "\\":
        return []
    fixed = []
    for name in PATH_CONSTANTS:
        value = getattr(module, name, None)
        if isinstance(value, str) and "\\" in value:
            setattr(module, name, value.replace("\\", os.sep))
            fixed.append(name)
    return fixed


class _SlashSeparators(ast.NodeTransformer):
    def visit_Constant(self, node: ast.Constant) -> ast.Constant:
        if isinstance(node.value, str) and "\\" in node.value:
            node.value = node.value.replace("\\", "/")
        return node


class _PortableLoader(importlib.machinery.SourceFileLoader):
    """Compiles a module from its source with each ``\\`` in its strings turned into ``/``. It
    happens in memory: neither the source nor a cached ``.pyc`` is written."""

    def get_code(self, fullname: str) -> Any:
        path = self.get_filename(fullname)
        tree = _SlashSeparators().visit(ast.parse(self.get_data(path), filename=path))
        return compile(tree, path, "exec", dont_inherit=True)


class PortablePaths(importlib.abc.MetaPathFinder):
    """Loads the pyCGM2 modules of ``PORTABLE_MODULES`` through :class:`_PortableLoader`.

    pyCGM2 4.4 joins the paths of its OpenSim steps with ``\\``, as in
    ``OPENSIM_PREBUILD_MODEL_PATH + "models\\osim\\lowerLimb_ballsJoints.osim"``, so CGM2.2 to
    2.5 cannot find their OpenSim files on macOS and Linux. In those modules every backslash in
    a string is such a separator (checked for 4.4rc2), and ``/`` works on every system.
    """

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if not fullname.startswith(PORTABLE_MODULES):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and type(spec.loader) is importlib.machinery.SourceFileLoader:
            spec.loader = _PortableLoader(fullname, str(spec.origin))
        return spec


def install_portable_paths() -> list:
    """Load the modules of ``PORTABLE_MODULES`` with ``/`` separators from now on (not on
    Windows, where pyCGM2's own work); what it covers, for ``info``."""
    if os.sep == "\\":
        return []
    if not any(isinstance(finder, PortablePaths) for finder in sys.meta_path):
        sys.meta_path.insert(0, PortablePaths())
    return [prefix.rstrip(".") + "*" for prefix in PORTABLE_MODULES]


class _Errors(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.messages: list = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = re.sub(r"^(\[+pyCGM2\]+\s*-?\s*)+", "", record.getMessage().strip())
        except Exception:
            return
        if text and text not in self.messages:
            self.messages.append(text)


@contextlib.contextmanager
def pycgm2_errors() -> Iterator[list]:
    """The errors pyCGM2 logs while the block runs. It logs some failures and carries on: when
    OpenSim's inverse kinematics fails, CGM2.2 to 2.5 log "IK solver fails" and compute the
    angles without it."""
    handler = _Errors()
    logger = logging.getLogger("pyCGM2")
    logger.addHandler(handler)
    try:
        yield handler.messages
    finally:
        logger.removeHandler(handler)


def _intellevent(acquisition: Any) -> Any:
    """pyCGM2's ``Lib.eventDetector.intellEvent`` on macOS and Linux: the same calls, with the
    trained models' paths built for the system (pyCGM2 4.4 joins them with Windows separators)."""
    pycgm2 = importlib.import_module("pyCGM2")
    progression = importlib.import_module("pyCGM2.Lib.Processing.progression")
    procedures = importlib.import_module("pyCGM2.Events.procedures.intellEventProcedures")
    event_filters = importlib.import_module("pyCGM2.Events.eventFilters")
    axis, forward, _ = progression.detectProgressionFrame(acquisition, staticFlag=False)
    models = os.path.join(pycgm2.PYCGM2_APPDATA_PATH, "intellEventModels", "version0")
    procedure = procedures.IntellEventProcedure(axis, forward)
    procedure.setModels(
        os.path.join(models, "ic_intellevent.onnx"), os.path.join(models, "fo_intellevent.onnx")
    )
    event_filter = event_filters.EventFilter(procedure, acquisition)
    event_filter.detect()
    return acquisition, event_filter.getState()


def _version_of(name: str) -> str | None:
    try:
        module = importlib.import_module(name)
    except BaseException:
        return None
    for attribute in ("__version__", "version", "VERSION"):
        value = getattr(module, attribute, None)
        if isinstance(value, str):
            return value
    getter = getattr(module, "GetVersion", None)
    if callable(getter):
        try:
            return str(getter())
        except BaseException:
            pass
    return "installed"


def _required(params: dict[str, Any], key: str) -> Any:
    if params.get(key) in (None, ""):
        raise WorkerError(f"missing parameter {key!r}")
    return params[key]


def _model(params: dict[str, Any]) -> str:
    name = params.get("model", "CGM1.1")
    if name not in MODELS:
        raise WorkerError("unknown model {!r} (one of {})".format(name, ", ".join(sorted(MODELS))))
    return name


def _folder(params: dict[str, Any]) -> str:
    """The data folder, ending with the system's separator (pyCGM2 appends file names to it)."""
    folder = os.path.abspath(_required(params, "folder"))
    if not os.path.isdir(folder):
        raise WorkerError(f"no folder {folder!r}")
    return folder if folder.endswith(os.sep) else folder + os.sep


def _settings_arguments(settings: Any) -> dict[str, Any]:
    """Calibration and fitting arguments from a pyCGM2 model settings file."""
    values: dict[str, Any] = {}
    sections = settings if isinstance(settings, dict) else {}
    general = sections.get("Global") or {}
    calibration = sections.get("Calibration") or {}
    fitting = sections.get("Fitting") or {}
    if "Marker diameter" in general:
        values["markerDiameter"] = float(general["Marker diameter"])
    suffix = general.get("Point suffix")
    values["pointSuffix"] = None if suffix in (None, "None", "") else suffix
    for key, name in (
        ("Left flat foot", "leftFlatFoot"),
        ("Right flat foot", "rightFlatFoot"),
        ("Head flat", "headFlat"),
    ):
        if key in calibration:
            values[name] = bool(calibration[key])
    if "HJC" in calibration:
        values["hjcMethod"] = calibration["HJC"]
    if "Weight" in fitting:
        values["weights"] = fitting["Weight"]
    if "EnableIK" in general:
        values["ik_flag"] = bool(general["EnableIK"])
    projection = fitting.get("Moment Projection")
    if projection:
        enums = importlib.import_module("pyCGM2.enums")
        try:
            values["momentProjection"] = getattr(enums.MomentProjection, str(projection))
        except AttributeError:
            raise WorkerError(
                f"unknown moment projection {projection!r} in the settings "
                "(Distal, Proximal, Global or JCS)"
            ) from None
    return values


def _arguments(
    function: Callable[..., Any], values: dict[str, Any], options: dict[str, Any]
) -> dict[str, Any]:
    """The values ``function`` takes, by parameter name (pyCGM2's CGM versions differ), plus
    the caller's explicit ``options`` (which may go to ``**kwargs``)."""
    parameters = inspect.signature(function).parameters
    chosen = {k: v for k, v in values.items() if k in parameters}
    chosen.update(options)
    return chosen


def _write(acquisition: Any, folder: str, name: str, suffix: str) -> str:
    btk_tools = importlib.import_module("pyCGM2.Tools.btkTools")
    stem = name[:-4] if name.lower().endswith(".c3d") else name
    path = os.path.join(folder, stem + suffix + ".c3d")
    btk_tools.smartWriter(acquisition, path)
    return path


def _jsonable(value: Any) -> Any:
    """``value`` as JSON-friendly data (numpy numbers and arrays included)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    for attribute in ("tolist", "item"):
        method = getattr(value, attribute, None)
        if callable(method):
            try:
                return _jsonable(method())
            except BaseException:
                pass
    return repr(value)


# ---------------------------------------------------------------------- main loop


def _protocol_stream() -> Any:
    """A text stream for protocol lines. File descriptor 1 is pointed at stderr, so output
    from pyCGM2 or from BTK's C code cannot mix with the protocol."""
    channel = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(channel, "w", encoding="utf-8", newline="\n", buffering=1)


def main() -> int:
    out = _protocol_stream()
    stdin = sys.stdin.buffer
    worker = Worker()
    methods: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
        "info": worker.info,
        "models": worker.models_,
        "calibrate": worker.calibrate,
        "fit": worker.fit,
        "gapfill": worker.gapfill,
        "events": worker.events,
        "mp_from_vsk": worker.mp_from_vsk,
        "forget": worker.forget,
    }

    def send(message: dict[str, Any]) -> None:
        out.write(json.dumps(message) + "\n")
        out.flush()

    send(
        {
            "ready": True,
            "protocol": PROTOCOL,
            "python": platform.python_version(),
            "pid": os.getpid(),
        }
    )
    for raw in stdin:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            method = request.get("method")
            if method == "shutdown":
                send({"id": request_id, "ok": True, "result": {}})
                return 0
            if method not in methods:
                raise WorkerError(f"unknown method {method!r}")
            result = methods[method](request.get("params") or {})
            send({"id": request_id, "ok": True, "result": result})
        except BaseException as error:  # report everything; only a dead pipe ends the loop
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            send(
                {
                    "id": request_id,
                    "ok": False,
                    "error": {
                        "type": type(error).__name__,
                        "message": str(error),
                        "traceback": traceback.format_exc(limit=8),
                    },
                }
            )
        sys.stderr.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
