"""Finding the Python that has pyCGM2, on Windows, macOS and Linux.

First match wins:

1. the user's setting ``pycgm2.command`` (a full command, for example a container) or
   ``pycgm2.python`` (an interpreter), see ``oml config``;
2. the environment variable ``OML_PYCGM2_PYTHON``;
3. this Python, when it can import pyCGM2 itself;
4. a conda environment whose name starts with ``pycgm2`` (any case).

Nothing is started here: the bridge checks the interpreter by starting the worker.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from openmotionlabel.config import get_setting

__all__ = ["Discovery", "conda_environments", "discover", "env_python"]

ENV_VARIABLE = "OML_PYCGM2_PYTHON"


@dataclass
class Discovery:
    command: list[str] | None
    """How to start Python in the pyCGM2 environment (the worker script is appended)."""
    source: str = ""
    """Where the command came from."""
    tried: list[str] = field(default_factory=list)
    """Every place looked at, in order, with what was found there."""

    @property
    def found(self) -> bool:
        return self.command is not None


def env_python(prefix: str | Path) -> Path:
    """The interpreter of a conda environment (``python.exe`` at its root on Windows)."""
    prefix = Path(prefix)
    return prefix / "python.exe" if os.name == "nt" else prefix / "bin" / "python"


def _conda_executable() -> str | None:
    candidates = [os.environ.get("CONDA_EXE"), shutil.which("conda")]
    home = Path.home()
    for base in ("miniconda3", "anaconda3", "miniforge3", "mambaforge"):
        for root in (home, Path(os.environ.get("LOCALAPPDATA", home)), Path("/opt")):
            name = "Scripts/conda.exe" if os.name == "nt" else "bin/conda"
            candidates.append(str(root / base / name))
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def conda_environments(timeout: float = 20.0) -> list[Path]:
    """Prefixes of the user's conda environments: from ``~/.conda/environments.txt`` (no
    process needed), else from ``conda env list --json``."""
    listed = Path.home() / ".conda" / "environments.txt"
    prefixes: list[Path] = []
    if listed.is_file():
        for line in listed.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                prefixes.append(Path(line.strip()))
    if prefixes:
        return prefixes
    conda = _conda_executable()
    if conda is None:
        return []
    try:
        result = subprocess.run(
            [conda, "env", "list", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return [Path(p) for p in json.loads(result.stdout).get("envs", [])]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def _command_setting(value: object) -> list[str] | None:
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return list(value)
    if isinstance(value, str) and value.strip():
        return shlex.split(value, posix=os.name != "nt")
    return None


def discover() -> Discovery:
    tried: list[str] = []
    command = _command_setting(get_setting("pycgm2.command"))
    if command:
        return Discovery(command, "setting pycgm2.command", [*tried, "setting pycgm2.command: set"])
    tried.append("setting pycgm2.command: not set")
    configured = get_setting("pycgm2.python")
    if isinstance(configured, str) and configured:
        if Path(configured).is_file():
            return Discovery(
                [configured],
                "setting pycgm2.python",
                [*tried, f"setting pycgm2.python: {configured}"],
            )
        tried.append(f"setting pycgm2.python: {configured} does not exist")
    else:
        tried.append("setting pycgm2.python: not set")
    variable = os.environ.get(ENV_VARIABLE)
    if variable:
        if Path(variable).is_file():
            return Discovery([variable], ENV_VARIABLE, [*tried, f"{ENV_VARIABLE}: {variable}"])
        tried.append(f"{ENV_VARIABLE}: {variable} does not exist")
    else:
        tried.append(f"{ENV_VARIABLE}: not set")
    if importlib.util.find_spec("pyCGM2") is not None:
        return Discovery(
            [sys.executable], "this Python", [*tried, f"this Python ({sys.executable}): has pyCGM2"]
        )
    tried.append(f"this Python ({sys.executable}): no pyCGM2")
    environments = [p for p in conda_environments() if p.name.lower().startswith("pycgm2")]
    for prefix in sorted(environments):
        python = env_python(prefix)
        if python.is_file():
            return Discovery(
                [str(python)], f"conda environment {prefix.name}", [*tried, f"conda: {prefix}"]
            )
        tried.append(f"conda environment {prefix}: no Python at {python}")
    if not environments:
        tried.append("conda: no environment named pycgm2…")
    return Discovery(None, "", tried)
