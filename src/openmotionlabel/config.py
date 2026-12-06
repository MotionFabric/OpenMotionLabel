"""The user's OpenMotionLabel settings: a small JSON file, the same on every system.

The file is ``~/.openmotionlabel/config.json`` (``%USERPROFILE%\\.openmotionlabel`` on Windows),
or the path in ``$OML_CONFIG``. Keys are dotted names such as ``pycgm2.python``; ``oml config``
reads and writes them.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

__all__ = [
    "KNOWN_KEYS",
    "config_path",
    "get_setting",
    "load_config",
    "set_setting",
    "unset_setting",
]

KNOWN_KEYS: dict[str, str] = {
    "pycgm2.enabled": "whether `oml serve` may use pyCGM2: true (default) or false, which hides "
    "the CGM tab and never starts pyCGM2",
    "pycgm2.python": "Python interpreter of the environment where pyCGM2 is installed",
    "pycgm2.command": "full command that starts Python with pyCGM2 (for example in a container), "
    "as a JSON list or one string",
    "pycgm2.timeout": "seconds a pyCGM2 call may take before it is stopped (default 600)",
    "pycgm2.btk": "what pyCGM2 uses as BTK: auto (OpenMotionLabel's layer over ezc3d when "
    "ezc3d is installed, else BTK), ezc3d, or btk",
    "server.public_hosts": "host names a tunnel (Cloudflare Tunnel, for instance) forwards to "
    "`oml serve`, as a JSON list or one name",
    "server.max_upload_mb": "largest C3D file an upload may send, in MB (default 100, "
    "Cloudflare's limit per request)",
    "server.uploads": "whether the browser may upload C3D files to the data folder: true "
    "(default) or false",
    "server.frame_ancestors": "origins that may show the interface in a frame, as a JSON list or "
    "one origin; 'self' is the page's own origin, for example behind a reverse proxy (default: "
    "none, so no page may frame it)",
}


def config_path() -> Path:
    override = os.environ.get("OML_CONFIG")
    return Path(override) if override else Path.home() / ".openmotionlabel" / "config.json"


def load_config() -> dict[str, Any]:
    """The settings, or an empty dict when the file is missing or unreadable."""
    try:
        data = json.loads(config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def get_setting(key: str, default: Any = None) -> Any:
    return load_config().get(key, default)


def _write(data: dict[str, Any]) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".config-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def set_setting(key: str, value: Any) -> None:
    data = load_config()
    data[key] = value
    _write(data)


def unset_setting(key: str) -> bool:
    """Remove a setting; whether it was there."""
    data = load_config()
    if key not in data:
        return False
    del data[key]
    _write(data)
    return True
