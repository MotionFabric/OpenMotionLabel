"""Marker-set templates: which markers exist, where they sit and how they group.

A marker set is written in YAML (see ``library/``) and validated with pydantic. Templates can
build on others with ``extends``; entries with the same name replace the inherited ones,
``extend_clusters`` adds markers to inherited clusters and ``remove_markers`` drops markers.
File names starting with ``_`` are building blocks and are not listed as templates.

Left/right pairs are inferred from names (``LASI`` <-> ``RASI``) unless a marker sets
``mirror`` explicitly (``mirror: null`` for none).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

__all__ = [
    "Alternative",
    "Cluster",
    "Coverage",
    "Marker",
    "MarkerSet",
    "Segment",
    "list_library",
    "load_markerset",
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Marker(_Model):
    name: str
    segment: str | None = None
    side: Literal["L", "R", "C"] = "C"
    mirror: str | None = None
    asym: bool = False
    """Placed asymmetrically on purpose (helps tell left from right)."""
    static_only: bool = False
    """Only present in static (calibration) trials."""
    optional: bool = False
    aliases: tuple[str, ...] = ()
    description: str = ""
    pos: tuple[float, float, float] | None = None
    """Canonical position in the template frame, in units of body height (learned later)."""


class Segment(_Model):
    name: str
    parent: str | None = None


class Cluster(_Model):
    """Markers that move (nearly) rigidly together; used to predict and check labels."""

    name: str
    markers: tuple[str, ...]
    virtual: tuple[str, ...] = ()


class Alternative(_Model):
    """Interchangeable marker groups; a lab uses one option. The first option is the default."""

    options: tuple[tuple[str, ...], ...]


class Frame(_Model):
    up: str = "+Z"
    forward: str = "+X"
    left: str = "+Y"


@dataclass
class Coverage:
    """How a file's labels compare with a marker set."""

    matched: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)
    missing_optional: list[str] = field(default_factory=list)
    missing_static_only: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    """Labels the marker set does not define (after resolving aliases)."""
    aliases_used: dict[str, str] = field(default_factory=dict)
    """File label -> marker-set name, where an alias matched."""

    @property
    def complete(self) -> bool:
        return not self.missing_required


class MarkerSet(_Model):
    name: str
    description: str = ""
    version: int = 1
    abstract: bool = False
    """A building block for other templates; skips checks that need the full body."""
    frame: Frame = Frame()
    segments: tuple[Segment, ...] = ()
    clusters: tuple[Cluster, ...] = ()
    markers: tuple[Marker, ...]
    alternatives: tuple[Alternative, ...] = ()
    sticks: tuple[tuple[str, str], ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _infer_sides_and_mirrors(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        markers = [dict(m) for m in data.get("markers", [])]
        names = {m["name"] for m in markers if "name" in m}
        for m in markers:
            name = m.get("name", "")
            partner = _mirror_name(name)
            if "mirror" not in m:
                m["mirror"] = partner if partner in names else None
            if "side" not in m:
                m["side"] = name[0] if partner is not None and partner in names else "C"
        return {**data, "markers": markers}

    @model_validator(mode="after")
    def _check(self) -> MarkerSet:
        problems: list[str] = []
        names = [m.name for m in self.markers]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            problems.append(f"duplicate markers: {duplicates}")
        known = set(names)
        alias_owner: dict[str, str] = {}
        for m in self.markers:
            for alias in m.aliases:
                if alias in known or alias in alias_owner:
                    problems.append(f"alias {alias!r} of {m.name} is already used")
                alias_owner[alias] = m.name
            if m.mirror is not None:
                partner = next((p for p in self.markers if p.name == m.mirror), None)
                if partner is None:
                    problems.append(f"{m.name}: mirror {m.mirror!r} is not a marker")
                elif partner.mirror != m.name:
                    problems.append(f"{m.name} and {m.mirror} do not mirror each other")
        segment_names = [s.name for s in self.segments]
        if len(set(segment_names)) != len(segment_names):
            problems.append("duplicate segments")
        segments = set(segment_names)
        if not self.abstract:
            for s in self.segments:
                if s.parent is not None and s.parent not in segments:
                    problems.append(f"segment {s.name}: unknown parent {s.parent!r}")
            problems += _cycles(self.segments)
            for m in self.markers:
                if m.segment is not None and segments and m.segment not in segments:
                    problems.append(f"{m.name}: unknown segment {m.segment!r}")
        for c in self.clusters:
            unknown = [x for x in c.markers if x not in known]
            if unknown:
                problems.append(f"cluster {c.name}: unknown markers {unknown}")
        for a, b in self.sticks:
            if a not in known or b not in known:
                problems.append(f"stick {a}-{b} uses an unknown marker")
        for alt in self.alternatives:
            unknown = [x for option in alt.options for x in option if x not in known]
            if unknown:
                problems.append(f"alternative uses unknown markers {unknown}")
        if problems:
            raise ValueError(f"marker set {self.name!r}: " + "; ".join(problems))
        return self

    # ------------------------------------------------------------------ queries

    @property
    def marker_names(self) -> list[str]:
        return [m.name for m in self.markers]

    @property
    def tracking_markers(self) -> list[str]:
        """Markers expected in dynamic trials."""
        return [m.name for m in self.markers if not m.static_only]

    def marker(self, name: str) -> Marker:
        canonical = self.resolve(name)
        if canonical is None:
            raise KeyError(f"{name!r} is not in marker set {self.name!r}")
        return next(m for m in self.markers if m.name == canonical)

    def resolve(self, label: str) -> str | None:
        """Marker-set name for a file label (the label itself or one of its aliases)."""
        for m in self.markers:
            if label == m.name or label in m.aliases:
                return m.name
        return None

    def required_markers(self, *, static: bool = False, present: Iterable[str] = ()) -> list[str]:
        """Markers a complete trial must contain.

        Optional markers are never required, static-only markers only when ``static``.
        For each alternative, the option used in ``present`` (or the default) is required.
        """
        present_set = set(present)
        not_required: set[str] = set()
        for alt in self.alternatives:
            used = next(
                (o for o in alt.options if all(x in present_set for x in o)), alt.options[0]
            )
            not_required |= {x for o in alt.options if o is not used for x in o}
        return [
            m.name
            for m in self.markers
            if not m.optional and (static or not m.static_only) and m.name not in not_required
        ]

    def coverage(self, labels: Iterable[str], *, static: bool = False) -> Coverage:
        """Compare a file's (prefix-free) marker labels with this marker set."""
        result = Coverage()
        canonical: set[str] = set()
        for label in labels:
            name = self.resolve(label)
            if name is None:
                result.extra.append(label)
                continue
            if name != label:
                result.aliases_used[label] = name
            canonical.add(name)
        required = set(self.required_markers(static=static, present=canonical))
        for m in self.markers:
            if m.name in canonical:
                result.matched.append(m.name)
            elif m.name in required:
                result.missing_required.append(m.name)
            elif m.static_only and not static:
                result.missing_static_only.append(m.name)
            else:
                result.missing_optional.append(m.name)
        return result


def _mirror_name(name: str) -> str | None:
    if len(name) > 1 and name[0] in "LR" and name[1].isupper():
        return ("R" if name[0] == "L" else "L") + name[1:]
    return None


def _cycles(segments: Iterable[Segment]) -> list[str]:
    parent = {s.name: s.parent for s in segments}
    for start in parent:
        seen: set[str] = set()
        node: str | None = start
        while node is not None:
            if node in seen:
                return [f"segment hierarchy has a cycle through {start}"]
            seen.add(node)
            node = parent.get(node)
    return []


# ---------------------------------------------------------------------- loading

_LIST_KEYS = ("segments", "clusters", "markers")


def _library_dir() -> Path:
    return Path(str(resources.files("openmotionlabel.markerset") / "library"))


def list_library() -> list[str]:
    """Names of the built-in marker sets."""
    return sorted(p.stem for p in _library_dir().glob("*.yaml") if not p.name.startswith("_"))


def load_markerset(ref: str | Path) -> MarkerSet:
    """Load a marker set from a YAML file path or a built-in name (``"pig_full"``)."""
    return MarkerSet.model_validate(_load_raw(ref, base_dir=None, chain=()))


def _locate(ref: str | Path, base_dir: Path | None) -> Path:
    candidate = Path(ref)
    if candidate.suffix in (".yaml", ".yml") and candidate.is_absolute() and candidate.exists():
        return candidate
    for directory in [d for d in (base_dir, _library_dir()) if d is not None]:
        for name in (str(ref), f"{ref}.yaml"):
            path = directory / name
            if path.exists():
                return path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"marker set {ref!r} not found (built-in: {', '.join(list_library())})")


def _load_raw(ref: str | Path, base_dir: Path | None, chain: tuple[Path, ...]) -> dict[str, Any]:
    path = _locate(ref, base_dir).resolve()
    if path in chain:
        raise ValueError(f"marker set {path.name} extends itself")
    with open(path, encoding="utf-8") as handle:
        own = yaml.safe_load(handle) or {}
    bases_refs = own.pop("extends", [])
    if isinstance(bases_refs, str):
        bases_refs = [bases_refs]
    bases = [_load_raw(b, path.parent, (*chain, path)) for b in bases_refs]
    return _merge(bases, own)


def _merge(bases: list[dict[str, Any]], own: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {key: [] for key in _LIST_KEYS}
    merged["alternatives"], merged["sticks"] = [], []
    for part in [*bases, own]:
        for key in _LIST_KEYS:
            for item in part.get(key, []) or []:
                items = merged[key]
                index = next((i for i, x in enumerate(items) if x["name"] == item["name"]), None)
                if index is None:
                    items.append(dict(item))
                else:
                    items[index] = dict(item)
        for alt in part.get("alternatives", []) or []:
            if alt not in merged["alternatives"]:
                merged["alternatives"].append(alt)
        for stick in part.get("sticks", []) or []:
            pair = list(stick)
            if pair not in merged["sticks"] and pair[::-1] not in merged["sticks"]:
                merged["sticks"].append(pair)
        for key in ("name", "description", "version", "frame", "abstract"):
            if key in part:
                merged[key] = part[key]
    for cluster_name, extra in (own.get("extend_clusters") or {}).items():
        cluster = next((c for c in merged["clusters"] if c["name"] == cluster_name), None)
        if cluster is None:
            raise ValueError(f"extend_clusters: unknown cluster {cluster_name!r}")
        cluster["markers"] = [
            *cluster["markers"],
            *[x for x in extra if x not in cluster["markers"]],
        ]
    removed = set(own.get("remove_markers") or [])
    if removed:
        merged["markers"] = [m for m in merged["markers"] if m["name"] not in removed]
        for c in merged["clusters"]:
            c["markers"] = [x for x in c["markers"] if x not in removed]
        merged["sticks"] = [s for s in merged["sticks"] if not removed & set(s)]
        merged["alternatives"] = [
            {"options": [o for o in a["options"] if not removed & set(o)]}
            for a in merged["alternatives"]
        ]
        merged["alternatives"] = [a for a in merged["alternatives"] if len(a["options"]) > 1]
    if not bases:
        merged.setdefault("abstract", False)
    elif "abstract" not in own:
        merged["abstract"] = False
    return merged
