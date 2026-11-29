#!/usr/bin/env python3
"""Refuse to commit motion-capture or subject files that may contain patient data.

Rules:
  * Nothing under ``Test_data/`` may be committed.
  * C3D files (and their ``.c3d.orig`` backups) are only allowed under ``tests/data/``
    (synthetic or public data); so are OpenMotionLabel edit logs (``.oml.jsonl``).
  * Subject and session files (``.vsk``, ``.mp``, ``.enf``, ``.x1d``, ``.x2d``,
    ``.xcp``, ``.system``) and videos are never allowed.

Usage:
  check_no_patient_data.py FILE...   check the given paths (pre-commit passes staged files)
  check_no_patient_data.py --all     check every file tracked by git (used in CI)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import PurePosixPath

ALLOWED_C3D_DIR = PurePosixPath("tests/data")
ALWAYS_BLOCKED = {".vsk", ".mp", ".enf", ".x1d", ".x2d", ".xcp", ".system", ".avi", ".mp4"}
BLOCKED_DIRS = {"Test_data"}


def problem(path_str: str) -> str | None:
    """Return why ``path_str`` must not be committed, or None if it is fine."""
    path = PurePosixPath(path_str.replace("\\", "/"))
    if path.parts and path.parts[0] in BLOCKED_DIRS:
        return f"files under {path.parts[0]}/ are private test data"
    suffix = path.suffix.lower()
    if suffix in ALWAYS_BLOCKED:
        return f"'{suffix}' files can contain subject or patient data"
    suffixes = [s.lower() for s in path.suffixes]
    if ".c3d" in suffixes and ALLOWED_C3D_DIR not in path.parents:
        # Also ``trial.c3d.orig``: the original a save over the trial keeps.
        return f"C3D files are only allowed under {ALLOWED_C3D_DIR}/ (synthetic or public data)"
    if ".oml" in suffixes and ALLOWED_C3D_DIR not in path.parents:
        return "edit logs (.oml.jsonl) belong next to their trials, not in the repository"
    return None


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True)
    return [line for line in out.stdout.splitlines() if line]


def main(argv: list[str]) -> int:
    files = tracked_files() if argv == ["--all"] else argv
    failures = [(f, why) for f in files if (why := problem(f))]
    for f, why in failures:
        print(f"BLOCKED {f}: {why}", file=sys.stderr)
    if failures:
        print(
            "\nPatient data must never enter the repository. "
            "Unstage these files, or move synthetic/public C3Ds to tests/data/.",
            file=sys.stderr,
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
