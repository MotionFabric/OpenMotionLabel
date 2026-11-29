"""Uploaded C3D files, stored as ``<data folder>/<subject>/<session>/<file>``.

Static and dynamic trials of a session sit side by side in its folder; auto-labeling and the CGM
check find the session's static there by its name ("... Cal 01.c3d", "static.c3d").

* Subject, session and file names must each stay one name that works on Windows, macOS and
  Linux: no path separators, no ``.`` or ``..`` or hidden names, none of ``< > : " | ? *``, no
  control characters, no Windows device names (CON, NUL, COM1, ...), no trailing dot or space.
* A file is streamed to a hidden temporary file next to its destination, checked as a C3D file
  (it must read, with ezc3d, and hold points or analog channels), and only then moved into
  place, so a failed or partial upload never leaves a half-written trial behind.
* An existing trial is replaced only when asked, and never while it is open.
"""

from __future__ import annotations

import asyncio
import os
import secrets
import shutil
import unicodedata
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ezc3d

from openmotionlabel.io.c3d_header import read_c3d_info

__all__ = [
    "DEFAULT_MAX_BYTES",
    "Upload",
    "UploadError",
    "clean_name",
    "plan_upload",
    "store_upload",
]

DEFAULT_MAX_BYTES = 100_000_000
"""Largest upload by default: 100 MB, what Cloudflare accepts per request on its free plan."""
MAX_FOLDER_NAME = 64
MAX_FILE_NAME = 128
_FORBIDDEN = frozenset('<>:"/\\|?*')
_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_DISK_RESERVE = 50_000_000
"""Space left free on the disk after an upload."""


class UploadError(Exception):
    """An upload that cannot be stored, with the HTTP status that says why."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def clean_name(value: str, what: str, max_length: int = MAX_FOLDER_NAME) -> str:
    """``value`` as one folder or file name, or UploadError (400) saying what is wrong."""
    name = unicodedata.normalize("NFC", value or "").strip()
    if not name:
        raise UploadError(400, f"the {what} is missing")
    if len(name) > max_length:
        raise UploadError(400, f"the {what} is longer than {max_length} characters")
    if name.startswith("."):
        raise UploadError(400, f"the {what} may not start with a dot")
    bad = sorted({c for c in name if c in _FORBIDDEN or ord(c) < 32 or ord(c) == 127})
    if bad:
        shown = " ".join(c if ord(c) >= 32 and ord(c) != 127 else f"U+{ord(c):04X}" for c in bad)
        raise UploadError(400, f"the {what} may not contain {shown}")
    if name.endswith((".", " ")):
        raise UploadError(400, f"the {what} may not end with a dot or a space")
    if name.split(".")[0].strip().upper() in _RESERVED:
        raise UploadError(400, f"{name!r} is a reserved name on Windows")
    return name


@dataclass(frozen=True)
class Upload:
    """Where one uploaded file goes."""

    subject: str
    session: str
    name: str

    @property
    def folder(self) -> str:
        """Its session folder, relative to the data folder (with ``/``)."""
        return f"{self.subject}/{self.session}"

    @property
    def relative(self) -> str:
        return f"{self.folder}/{self.name}"


def plan_upload(subject: str, session: str, name: str) -> Upload:
    """The checked destination of a file; UploadError (400) when a name is not usable."""
    file_name = clean_name(name, "file name", MAX_FILE_NAME)
    if not file_name.lower().endswith(".c3d") or len(file_name) <= 4:
        raise UploadError(400, "only C3D files (.c3d) can be uploaded")
    return Upload(clean_name(subject, "subject"), clean_name(session, "session"), file_name)


def _destination(root: Path, upload: Upload) -> Path:
    """The file's absolute path; UploadError (403) if it would leave the data folder (through a
    symbolic link, for instance)."""
    root = root.resolve()
    path = (root / upload.subject / upload.session / upload.name).resolve()
    if root not in path.parents:
        raise UploadError(403, "the destination is outside the data folder")
    return path


def _make_folders(folder: Path) -> list[Path]:
    """Create ``folder`` and its missing parents; the ones created, deepest first."""
    created = []
    current = folder
    while not current.exists():
        created.append(current)
        current = current.parent
    folder.mkdir(parents=True, exist_ok=True)
    return created


async def store_upload(
    root: Path,
    upload: Upload,
    chunks: AsyncIterator[bytes],
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    overwrite: bool = False,
    declared_size: int | None = None,
    is_open: Callable[[Path], bool] = lambda path: False,
) -> dict[str, Any]:
    """Write the uploaded bytes to their place in ``root``; what was stored. UploadError with
    the status: 409 (exists, or open), 413 (too large), 415 (not a C3D file), 422 (a C3D file
    that does not read), 507 (disk full)."""
    path = _destination(root, upload)
    limit = f"{max_bytes / 1e6:g} MB"
    if declared_size is not None and declared_size > max_bytes:
        raise UploadError(413, f"{upload.name} is larger than the {limit} upload limit")
    replaced = path.exists()
    if replaced and not path.is_file():
        raise UploadError(409, f"{upload.relative} is a folder")
    if replaced and not overwrite:
        raise UploadError(409, f"{upload.relative} already exists")
    if replaced and is_open(path):
        raise UploadError(409, f"{upload.relative} is open here: close it before replacing it")
    created = _make_folders(path.parent)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.upload")
    stored = False
    size = 0
    try:
        if (
            declared_size is not None
            and shutil.disk_usage(path.parent).free < declared_size + _DISK_RESERVE
        ):
            raise UploadError(507, "not enough disk space on the server")
        head = b""
        with open(temporary, "wb") as out:
            async for chunk in chunks:
                if not chunk:
                    continue
                size += len(chunk)
                if size > max_bytes:
                    raise UploadError(413, f"{upload.name} is larger than the {limit} upload limit")
                if len(head) < 2:
                    head = (head + chunk)[:2]
                    if len(head) == 2 and head[1] != 0x50:
                        raise UploadError(415, f"{upload.name} is not a C3D file")
                out.write(chunk)
        if size == 0:
            raise UploadError(400, f"{upload.name} is empty")
        if len(head) < 2:
            raise UploadError(415, f"{upload.name} is not a C3D file")
        try:
            info = read_c3d_info(temporary)
            await asyncio.to_thread(ezc3d.c3d, str(temporary))  # the data must read too
        except Exception as error:
            raise UploadError(422, f"{upload.name} does not read as a C3D file: {error}") from error
        if info.point_rate <= 0 or (info.points == 0 and info.analog_channels == 0):
            raise UploadError(422, f"{upload.name} holds no point or analog data")
        os.replace(temporary, path)
        stored = True
    finally:
        temporary.unlink(missing_ok=True)
        if not stored:
            for folder in created:  # the folders this upload created, if still empty
                try:
                    folder.rmdir()
                except OSError:
                    break
    return {
        "path": upload.relative,
        "folder": upload.folder,
        "name": upload.name,
        "size": size,
        "replaced": replaced,
        "info": info.as_dict(),
    }
