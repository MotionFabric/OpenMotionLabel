"""Pick the built-in marker set that fits a trial best."""

from __future__ import annotations

from collections.abc import Iterable
from functools import cache

from openmotionlabel.markerset.schema import MarkerSet, list_library, load_markerset

__all__ = ["best_markerset"]


@cache
def _library_set(name: str) -> MarkerSet:
    return load_markerset(name)


def _from_declared(declared: Iterable[str]) -> str | None:
    """Map Vicon's SUBJECTS:MARKER_SETS text (e.g. ``pyCGM2-FullBody_CGM24``) to a template."""
    hint = " ".join(declared).lower().replace(" ", "").replace(".", "")
    full = "fullbody" in hint
    for key, lower, whole in (
        ("cgm24", "cgm24_lower", "cgm24_full"),
        ("cgm23", "cgm23_lower", None),
        ("cgm11", "cgm11_lower", None),
        ("kad", "cgm1_kad_lower", None),
    ):
        if key in hint:
            return whole if full and whole else lower
    if "plugingait" in hint or "pig" in hint:
        return "pig_full"
    return None


def best_markerset(labels: Iterable[str], declared: Iterable[str] = ()) -> str:
    """Name of the built-in marker set that covers ``labels`` best.

    The set matching the most labels wins; ties go to the set the file declares, then to the
    set with the fewest markers left unmatched. Without labels, the declared set is used
    (Plug-in Gait full body if nothing is declared).
    """
    labels = list(labels)
    hinted = _from_declared(declared)
    if labels:
        scores: list[tuple[int, int, int, str]] = []
        for name in list_library():
            coverage = _library_set(name).coverage(labels, static=True)
            missing = (
                len(coverage.missing_required)
                + len(coverage.missing_static_only)
                + len(coverage.missing_optional)
            )
            scores.append((len(coverage.matched), int(name == hinted), -missing, name))
        best = max(scores)
        if best[0] > 0:
            return best[3]
    return hinted or "pig_full"
