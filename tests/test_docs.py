"""The documentation: generated reference pages up to date, every page and image present, and
nothing private in it (the site and the README are published)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PUBLISHED = [
    *sorted(DOCS.rglob("*.md")),
    ROOT / "README.md",
    ROOT / "CHANGELOG.md",
    ROOT / "SECURITY.md",
    ROOT / "CLA.md",
]


def _reference() -> Any:
    spec = importlib.util.spec_from_file_location(
        "docs_reference", ROOT / "tools" / "docs" / "reference.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_reference_pages_match_the_code() -> None:
    stale = _reference().stale()
    assert not stale, f"run python tools/docs/reference.py ({', '.join(p.name for p in stale)})"


def _nav_files(entries: Any) -> list[str]:
    files: list[str] = []
    for entry in entries:
        value = next(iter(entry.values())) if isinstance(entry, dict) else entry
        if isinstance(value, list):
            files += _nav_files(value)
        else:
            files.append(value)
    return files


def test_every_page_in_the_navigation_exists_and_every_page_is_in_it() -> None:
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    listed = _nav_files(config["nav"])
    assert all((DOCS / f).is_file() for f in listed), [
        f for f in listed if not (DOCS / f).is_file()
    ]
    pages = {p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.md")}
    assert pages == set(listed), pages ^ set(listed)


def test_every_image_exists() -> None:
    for page in DOCS.rglob("*.md"):
        for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            if not target.startswith("http"):
                assert (page.parent / target).resolve().is_file(), f"{page.name}: {target}"


def test_nothing_private_is_published() -> None:
    """No subject codes of the lab's private recordings and no local paths."""
    for page in PUBLISHED:
        text = page.read_text(encoding="utf-8")
        assert not re.search(r"\bHOA\d", text), page
        assert "/Users/" not in text, page
