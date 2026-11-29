"""Talking to the pyCGM2 worker: one child process, started when first needed and kept.

The worker (``worker.py``) runs in the pyCGM2 environment; this module runs in
OpenMotionLabel's. They exchange JSON lines over the worker's stdin and stdout (see the
worker's docstring). Everything is the same on Windows, macOS and Linux: byte pipes decoded
as UTF-8, no console window on Windows, and a worker that is stopped when a call takes too
long and started again by the next call.

OpenMotionLabel never needs pyCGM2: without it, :meth:`PyCGM2Bridge.status` says why and
how to set it up, and calls raise :class:`BridgeUnavailable`.
"""

from __future__ import annotations

import collections
import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import IO, Any

from openmotionlabel.bridges.pycgm2.discovery import Discovery, discover
from openmotionlabel.config import get_setting

__all__ = [
    "TESTED_VERSIONS",
    "WORKER",
    "BridgeError",
    "BridgeTimeout",
    "BridgeUnavailable",
    "PyCGM2Bridge",
    "WorkerFailed",
    "setup_instructions",
]

WORKER = Path(__file__).with_name("worker.py")
TESTED_VERSIONS = ("4.4rc2",)
"""pyCGM2 versions the bridge was written against; others get a warning."""


class BridgeError(RuntimeError):
    """The bridge could not do what was asked."""


class BridgeUnavailable(BridgeError):
    """No usable pyCGM2: not found, or its Python cannot start the worker."""


class BridgeTimeout(BridgeError):
    """A call took longer than allowed; the worker was stopped."""


class WorkerFailed(BridgeError):
    """pyCGM2 (or the worker) reported an error."""

    def __init__(self, error: dict[str, Any]) -> None:
        super().__init__(f"{error.get('type', 'Error')}: {error.get('message', '')}")
        self.error = error


def btk_choice() -> str:
    """What the worker gives pyCGM2 as BTK: the ``pycgm2.btk`` setting, else
    ``OML_PYCGM2_BTK``, else ``auto`` (OpenMotionLabel's layer over ezc3d when ezc3d is
    installed in the pyCGM2 environment, else BTK)."""
    value = get_setting("pycgm2.btk", None) or os.environ.get("OML_PYCGM2_BTK") or "auto"
    return str(value).strip().lower()


def setup_instructions(platform: str | None = None) -> str:
    """How to make pyCGM2 available on this system, in a few sentences."""
    platform = platform or sys.platform
    prompt = "an Anaconda or Miniforge prompt" if platform.startswith("win") else "a terminal"
    return (
        "pyCGM2 is an optional, separate install; everything else in OpenMotionLabel works "
        f"without it. In {prompt}: `conda create -n pycgm2 -c conda-forge -c opensim-org "
        'python=3.10 "numpy>=1.25,<1.26" opensim=4.5 scipy pandas matplotlib-base '
        "scikit-learn seaborn beautifulsoup4 lxml pyyaml yamlordereddictloader openpyxl jinja2 "
        "onnxruntime python-dotenv python-docx docxtpl`, then `conda activate pycgm2` and "
        "`pip install ezc3d` (from pip, not conda: OpenSim's conda package brings an older "
        "ezc3d library that breaks conda-forge's ezc3d). Install pyCGM2 from "
        "github.com/pyCGM2/pyCGM2 (`pip install --no-deps .` in its folder, with its Data "
        "folder copied next to the installed package, as its conda recipe does). pyCGM2's BTK "
        "is not needed: OpenMotionLabel gives pyCGM2 its own BTK layer over ezc3d. OpenSim is "
        "needed only for CGM2.2 to 2.5 (leave `opensim=4.5` out otherwise). Then run "
        "`oml pycgm2 doctor`; OpenMotionLabel finds an environment whose name starts with "
        "pycgm2, or the one set with `oml config set pycgm2.python <path to its python>`."
    )


class PyCGM2Bridge:
    """The pyCGM2 worker of one OpenMotionLabel process."""

    def __init__(
        self,
        command: list[str] | None = None,
        *,
        timeout: float | None = None,
        start_timeout: float = 120.0,
    ) -> None:
        self._command = command
        self.timeout = float(timeout if timeout is not None else get_setting("pycgm2.timeout", 600))
        self.start_timeout = start_timeout
        self.discovery: Discovery | None = None
        self.info: dict[str, Any] | None = None
        self._lock = threading.RLock()
        self._process: subprocess.Popen[bytes] | None = None
        self._lines: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._log: collections.deque[str] = collections.deque(maxlen=2000)
        self._next_id = 0

    # ------------------------------------------------------------------ process

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def command(self) -> list[str]:
        """The command that starts the pyCGM2 Python (found once, then kept)."""
        if self._command is not None:
            return self._command
        if self.discovery is None:
            self.discovery = discover()
        if self.discovery.command is None:
            raise BridgeUnavailable("pyCGM2 was not found. " + setup_instructions())
        return self.discovery.command

    def _start(self) -> None:
        command = [*self.command(), str(WORKER)]
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        env["OML_PYCGM2_BTK"] = btk_choice()
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            raise BridgeUnavailable(f"cannot start {command[0]}: {error}") from error
        self._process = process
        self._lines = queue.Queue()
        assert process.stdout is not None and process.stderr is not None
        threading.Thread(
            target=self._read_protocol, args=(process.stdout, self._lines), daemon=True
        ).start()
        threading.Thread(target=self._read_log, args=(process.stderr,), daemon=True).start()
        message = self._next_message(self.start_timeout)
        if not message or not message.get("ready"):
            self._kill()
            raise BridgeUnavailable(
                "the pyCGM2 worker did not start"
                + (f": {self.log_tail(5)}" if self._log else f" ({' '.join(command)})")
            )

    def _read_protocol(self, stream: IO[bytes], lines: queue.Queue[dict[str, Any] | None]) -> None:
        for raw in stream:
            text = raw.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                lines.put(json.loads(text))
            except ValueError:
                self._log.append(f"(not protocol) {text}")
        lines.put(None)  # the worker ended

    def _read_log(self, stream: IO[bytes]) -> None:
        for raw in stream:
            self._log.append(raw.decode("utf-8", errors="replace").rstrip())

    def _next_message(self, timeout: float) -> dict[str, Any] | None:
        try:
            return self._lines.get(timeout=timeout)
        except queue.Empty as error:
            raise BridgeTimeout(f"no answer from the pyCGM2 worker within {timeout:g} s") from error

    def _kill(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=5)

    # ------------------------------------------------------------------ calls

    def call(
        self, method: str, params: dict[str, Any] | None = None, *, timeout: float | None = None
    ) -> dict[str, Any]:
        """Run ``method`` in the worker and return its result (one call at a time)."""
        with self._lock:
            if not self.running:
                self._start()
            assert self._process is not None and self._process.stdin is not None
            self._next_id += 1
            request = {"id": self._next_id, "method": method, "params": params or {}}
            try:
                self._process.stdin.write((json.dumps(request) + "\n").encode("utf-8"))
                self._process.stdin.flush()
            except OSError as error:
                self._kill()
                raise BridgeError(f"the pyCGM2 worker stopped: {self.log_tail(5)}") from error
            deadline = time.monotonic() + (timeout if timeout is not None else self.timeout)
            while True:
                try:
                    message = self._next_message(max(0.0, deadline - time.monotonic()))
                except BridgeTimeout:
                    self._kill()
                    raise
                if message is None:
                    self._kill()
                    raise BridgeError(f"the pyCGM2 worker stopped: {self.log_tail(5)}")
                if message.get("id") != request["id"]:
                    continue  # an answer to a call that timed out earlier
                if message.get("ok"):
                    result = message.get("result")
                    return result if isinstance(result, dict) else {}
                raise WorkerFailed(message.get("error") or {})

    def status(self, *, refresh: bool = False) -> dict[str, Any]:
        """Whether pyCGM2 can be used, why not, and the versions found. Starts the worker."""
        with self._lock:
            if refresh:
                self.close()
                self.discovery, self.info = None, None
            status: dict[str, Any] = {
                "available": False,
                "reason": "",
                "source": None,
                "command": None,
                "tried": [],
                "info": None,
                "tested": False,
                "setup": setup_instructions(),
            }
            try:
                command = self.command()
            except BridgeUnavailable as error:
                status["reason"] = str(error).split(". ")[0] + "."
                status["tried"] = self.discovery.tried if self.discovery else []
                return status
            status["command"] = command
            status["source"] = self.discovery.source if self.discovery else "given"
            status["tried"] = self.discovery.tried if self.discovery else []
            try:
                if self.info is None:
                    self.info = self.call("info", timeout=self.start_timeout)
            except BridgeError as error:
                status["reason"] = str(error)
                return status
            status["info"] = self.info
            if self.info.get("error"):
                status["reason"] = str(self.info["error"])
                return status
            status["available"] = True
            status["tested"] = self.info.get("pycgm2") in TESTED_VERSIONS
            return status

    def log_tail(self, lines: int = 50) -> str:
        return "\n".join(list(self._log)[-lines:])

    def close(self) -> None:
        """Ask the worker to stop (and make sure it does)."""
        with self._lock:
            if self.running:
                with contextlib.suppress(BridgeError):
                    self.call("shutdown", timeout=5)
            self._kill()
