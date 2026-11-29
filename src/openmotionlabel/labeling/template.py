"""Static templates: where each marker sits on a standing subject, in units of body height.

Template frame: the origin is on the floor below the middle of the pelvis (the mean of the
ASIS and PSIS markers), +x points forward (from the PSIS towards the ASIS), +y to the subject's
left and +z up. Lengths are divided by the subject's height.

A template holds one or more *pose variants* (the arms are what varies most between static
poses: hanging, out to the side, T-pose), each with a mean and a covariance per marker, plus the
spread of distances between markers that share a cluster.

* :func:`default_template` gives approximate positions from body proportions, rounded and with
  wide spreads. It needs no data.
* :func:`learn_template` learns positions from labeled static trials. Learned templates live
  outside the repository (``~/.openmotionlabel/templates`` or ``$OML_TEMPLATE_DIR``), so a
  private corpus never ends up in the code; :func:`load_template` uses one when it exists.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from openmotionlabel.io.c3d_io import ChannelKind, Trial
from openmotionlabel.io.processing_params import processing_parameters, subject_height
from openmotionlabel.markerset.schema import MarkerSet

__all__ = [
    "HEAD_HEIGHT_RATIO",
    "PoseVariant",
    "StaticSample",
    "StaticTemplate",
    "body_frame",
    "complete_template",
    "default_template",
    "learn_template",
    "load_template",
    "static_sample",
    "subject_template",
    "template_dir",
]

HEAD_HEIGHT_RATIO = 0.956
"""Height of the highest (head) marker as a fraction of body height, in a static pose."""

ARM_MARKERS = ("UPA", "ELB", "FRM", "WRA", "WRB", "FIN")
"""Marker names (without side) whose position depends on the static arm pose."""

# --------------------------------------------------------------------------- defaults
# Approximate positions from body proportions (segment lengths as fractions of height) and
# the Plug-in Gait / CGM placement guides, rounded to 0.005. Left side and midline; right-side
# markers mirror their left partner unless listed.
_BASE: dict[str, tuple[float, float, float]] = {
    # pelvis
    "LASI": (0.065, 0.085, 0.555),
    "LPSI": (-0.065, 0.035, 0.585),
    "SACR": (-0.070, 0.0, 0.585),
    # legs
    "LTHI": (0.0, 0.105, 0.390),
    "LTHAP": (0.050, 0.085, 0.450),
    "LTHAD": (0.045, 0.080, 0.340),
    "LKNE": (0.0, 0.095, 0.285),
    "LKNM": (0.0, 0.035, 0.285),
    "LTIB": (-0.015, 0.100, 0.175),
    "LTIAP": (0.030, 0.075, 0.230),
    "LTIAD": (0.020, 0.075, 0.110),
    "LANK": (-0.020, 0.085, 0.045),
    "LMED": (-0.015, 0.045, 0.045),
    "LHEE": (-0.050, 0.055, 0.025),
    "LTOE": (0.065, 0.080, 0.025),
    "LSMH": (0.050, 0.070, 0.030),
    "LFMH": (0.060, 0.050, 0.020),
    "LVMH": (0.040, 0.100, 0.020),
    # head and trunk
    "LFHD": (0.070, 0.040, 0.950),
    "LBHD": (-0.020, 0.035, 0.930),
    "C7": (-0.030, 0.0, 0.855),
    "T10": (-0.070, 0.0, 0.700),
    "CLAV": (0.065, 0.0, 0.800),
    "STRN": (0.105, 0.0, 0.700),
    "RBAK": (-0.070, -0.055, 0.745),
    "LBAK": (-0.070, 0.055, 0.745),
    "LSHO": (0.0, 0.100, 0.835),
}


def _arm(abduction: float, forward: float) -> dict[str, tuple[float, float, float]]:
    """Left-arm markers for a straight arm raised ``abduction`` degrees sideways and tilted
    ``forward`` degrees to the front, thumbs forward. Segment lengths (shoulder marker to
    elbow 0.19, elbow to wrist 0.155 of height), the wrist bar (its markers 0.08 of height
    apart, across the wrist) and the hand marker (0.04 beyond the middle of the bar) are the
    same in every pose, so distances between arm markers do not change.
    """
    a, b = np.radians(abduction), np.radians(forward)
    shoulder = np.array(_BASE["LSHO"])
    down = np.array([np.sin(b), np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b)])
    out = np.array([0.0, np.cos(a), np.sin(a)])  # lateral, across the arm
    front = np.array([1.0, 0.0, 0.0])
    elbow = shoulder + 0.19 * down - 0.015 * front
    forearm = down + 0.15 * front
    forearm /= np.linalg.norm(forearm)
    wrist = elbow + 0.155 * forearm
    bar = front - (front @ forearm) * forearm  # across the wrist, square to the forearm
    bar /= np.linalg.norm(bar)
    points = {
        "LUPA": shoulder + 0.1 * down + 0.025 * out - 0.01 * front,
        "LELB": elbow,
        "LFRM": elbow + 0.075 * forearm + 0.02 * out,
        "LWRA": wrist + 0.04 * bar,
        "LWRB": wrist - 0.04 * bar,
        "LFIN": wrist + 0.04 * forearm,
    }
    return {
        name: (round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4))
        for name, v in points.items()
    }


_ARMS: dict[str, dict[str, tuple[float, float, float]]] = {
    "arms down": _arm(12.0, 5.0),
    "arms out": _arm(40.0, 8.0),
    "T-pose": _arm(88.0, 5.0),
}
_SD_TRUNK = (0.025, 0.025, 0.025)
_SD_FOOT = (0.025, 0.025, 0.010)
_SD_ARM = (0.040, 0.040, 0.040)
_SD_HAND = (0.050, 0.050, 0.050)
_COV_FLOOR = 0.004**2
"""Added to every learned variance (about 7 mm for a 1.7 m subject)."""


def _mirror(name: str) -> str | None:
    if len(name) > 1 and name[0] in "LR" and name[1].isupper():
        return ("R" if name[0] == "L" else "L") + name[1:]
    return None


def _default_position(name: str, variant: str) -> tuple[float, float, float] | None:
    table = {**_BASE, **_ARMS[variant]}
    if name in table:
        return table[name]
    partner = _mirror(name)
    if partner is not None and partner in table:
        x, y, z = table[partner]
        return (x, -y, z)
    return None


def _default_sd(name: str) -> tuple[float, float, float]:
    core = name[1:] if _mirror(name) else name
    if core in ("UPA", "ELB"):
        return _SD_ARM
    if core in ("FRM", "WRA", "WRB", "FIN"):
        return _SD_HAND
    if core in ("ANK", "MED", "HEE", "TOE", "SMH", "FMH", "VMH"):
        return _SD_FOOT
    return _SD_TRUNK


def _is_arm(name: str) -> bool:
    return bool(_mirror(name)) and name[1:] in ARM_MARKERS


# --------------------------------------------------------------------------- template


@dataclass
class PoseVariant:
    name: str
    weight: float
    """Share of the training statics in this pose (1 for a single variant)."""
    mean: NDArray[np.float64]
    """(M, 3) marker positions in the template frame (units of height)."""
    cov: NDArray[np.float64]
    """(M, 3, 3) covariance of each marker position (units of height squared)."""
    joint: NDArray[np.float64] | None = None
    """(3M, 3M) covariance of all positions together (x, y, z of marker 0, then marker 1...):
    how markers move together between subjects. None means independent markers."""

    def joint_cov(self) -> NDArray[np.float64]:
        """The joint covariance, built from the per-marker ones when there is none."""
        if self.joint is not None:
            return self.joint
        m = len(self.mean)
        out = np.zeros((3 * m, 3 * m))
        for j in range(m):
            out[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] = self.cov[j]
        return out


def _blocks(index: Sequence[int]) -> NDArray[np.intp]:
    """Rows of a joint covariance for the markers ``index``."""
    return (3 * np.asarray(index, dtype=np.intp)[:, None] + np.arange(3)).reshape(-1)


@dataclass
class StaticTemplate:
    markerset: str
    markers: list[str]
    variants: list[PoseVariant]
    pairs: NDArray[np.int32] = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    """(P, 2) markers that share a cluster, by index."""
    pair_mean: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    """(P,) distance between the two markers (units of height)."""
    pair_sd: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    optional: frozenset[str] = frozenset()
    """Markers a lab may leave out; they need a closer fit to be labeled."""
    source: str = "default"
    """``"default"`` (body proportions) or ``"learned"``."""
    trials: int = 0
    """Number of statics the template was learned from."""
    notes: list[str] = field(default_factory=list)

    def index(self, name: str) -> int:
        return self.markers.index(name)

    def subset(self, names: Sequence[str]) -> StaticTemplate:
        """The template restricted to ``names`` (in that order)."""
        keep = [self.index(n) for n in names]
        where = {old: new for new, old in enumerate(keep)}
        mask = [a in where and b in where for a, b in self.pairs.tolist()]
        pairs = np.asarray(
            [
                [where[a], where[b]]
                for (a, b), ok in zip(self.pairs.tolist(), mask, strict=True)
                if ok
            ],
            dtype=np.int32,
        ).reshape(-1, 2)
        return StaticTemplate(
            markerset=self.markerset,
            markers=list(names),
            variants=[
                PoseVariant(
                    v.name,
                    v.weight,
                    v.mean[keep],
                    v.cov[keep],
                    None if v.joint is None else v.joint[np.ix_(_blocks(keep), _blocks(keep))],
                )
                for v in self.variants
            ],
            pairs=pairs,
            pair_mean=self.pair_mean[np.asarray(mask, dtype=bool)] if len(mask) else self.pair_mean,
            pair_sd=self.pair_sd[np.asarray(mask, dtype=bool)] if len(mask) else self.pair_sd,
            optional=frozenset(n for n in names if n in self.optional),
            source=self.source,
            trials=self.trials,
            notes=list(self.notes),
        )

    # ---- persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "openmotionlabel-static-template",
            "version": 1,
            "markerset": self.markerset,
            "source": self.source,
            "trials": self.trials,
            "notes": self.notes,
            "markers": self.markers,
            "optional": sorted(self.optional),
            "variants": [
                {
                    "name": v.name,
                    "weight": round(v.weight, 4),
                    "mean": np.round(v.mean, 5).tolist(),
                    "cov": np.round(v.cov, 7).tolist(),
                    "joint": None if v.joint is None else np.round(v.joint, 8).tolist(),
                }
                for v in self.variants
            ],
            "pairs": self.pairs.tolist(),
            "pair_mean": np.round(self.pair_mean, 5).tolist(),
            "pair_sd": np.round(self.pair_sd, 5).tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StaticTemplate:
        if data.get("format") != "openmotionlabel-static-template":
            raise ValueError("not an OpenMotionLabel static template")
        return cls(
            markerset=str(data["markerset"]),
            markers=[str(m) for m in data["markers"]],
            variants=[
                PoseVariant(
                    str(v["name"]),
                    float(v["weight"]),
                    np.asarray(v["mean"], dtype=np.float64),
                    np.asarray(v["cov"], dtype=np.float64),
                    None if v.get("joint") is None else np.asarray(v["joint"], dtype=np.float64),
                )
                for v in data["variants"]
            ],
            pairs=np.asarray(data.get("pairs", []), dtype=np.int32).reshape(-1, 2),
            pair_mean=np.asarray(data.get("pair_mean", []), dtype=np.float64),
            pair_sd=np.asarray(data.get("pair_sd", []), dtype=np.float64),
            optional=frozenset(data.get("optional", [])),
            source=str(data.get("source", "learned")),
            trials=int(data.get("trials", 0)),
            notes=[str(n) for n in data.get("notes", [])],
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> StaticTemplate:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _cluster_pairs(markerset: MarkerSet, names: Sequence[str]) -> NDArray[np.int32]:
    index = {n: i for i, n in enumerate(names)}
    pairs: set[tuple[int, int]] = set()
    for cluster in markerset.clusters:
        members = [index[m] for m in cluster.markers if m in index]
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                pairs.add((min(members[a], members[b]), max(members[a], members[b])))
    return np.asarray(sorted(pairs), dtype=np.int32).reshape(-1, 2)


def _grouped_cov(
    names: Sequence[str], variance: NDArray[np.float64], markerset: MarkerSet, shared: float = 0.8
) -> NDArray[np.float64]:
    """Joint covariance where markers of one segment or cluster move together.

    Each segment and cluster adds an offset shared by its markers (a positive semidefinite
    block); what remains of each marker's ``variance`` is its own. So the matrix is positive
    definite, and about ``shared`` of a marker's variance moves with its group mates.
    """
    index = {n: j for j, n in enumerate(names)}
    groups: list[list[int]] = []
    by_segment: dict[str, list[int]] = {}
    for m in markerset.markers:
        if m.name in index and m.segment:
            by_segment.setdefault(m.segment, []).append(index[m.name])
    groups += list(by_segment.values())
    groups += [[index[n] for n in c.markers if n in index] for c in markerset.clusters]
    groups = [g for g in groups if len(g) > 1]
    memberships = np.zeros(len(names))
    for g in groups:
        memberships[g] += 1
    count = len(names)
    joint = np.zeros((3 * count, 3 * count))
    used = np.zeros((count, 3))
    for g in groups:
        share = shared * variance[g].min(axis=0) / memberships[g].max()
        block = _blocks(g)
        joint[np.ix_(block, block)] += np.kron(np.ones((len(g), len(g))), np.diag(share))
        used[g] += share
    own = np.maximum(variance - used, 0.1 * variance)
    joint[np.arange(3 * count), np.arange(3 * count)] += own.reshape(-1)
    return joint


def default_template(
    markerset: MarkerSet, key: str = "", *, include_optional: bool = False
) -> StaticTemplate:
    """Approximate positions from body proportions for the markers of ``markerset``.

    Markers without a default position (KAD devices, custom markers) are left out, and so are
    optional markers (SACR, LBAK, UPA, FRM) unless ``include_optional``: most labs do not use
    them, and labeling them on a guess would put their names on extra markers. A template
    learned from a lab's statics includes the optional markers that lab uses.
    """
    names = [
        m.name
        for m in markerset.markers
        if _default_position(m.name, "arms out") and (include_optional or not m.optional)
    ]
    optional = frozenset(m.name for m in markerset.markers if m.optional and m.name in names)
    sd = np.asarray([_default_sd(n) for n in names], dtype=np.float64)
    cov = np.zeros((len(names), 3, 3))
    cov[:, [0, 1, 2], [0, 1, 2]] = sd**2
    joint = _grouped_cov(names, sd**2, markerset)
    variants = []
    for variant in _ARMS:
        mean = np.asarray([_default_position(n, variant) for n in names], dtype=np.float64)
        variants.append(PoseVariant(variant, 1.0 / len(_ARMS), mean, cov.copy(), joint.copy()))
    pairs = _cluster_pairs(markerset, names)
    reference = variants[1].mean
    dist = np.linalg.norm(reference[pairs[:, 0]] - reference[pairs[:, 1]], axis=1)
    return StaticTemplate(
        markerset=key or markerset.name,
        markers=names,
        variants=variants,
        pairs=pairs,
        pair_mean=dist,
        pair_sd=np.maximum(0.2 * dist, 0.01),
        optional=optional,
        source="default",
        notes=["approximate positions from body proportions"],
    )


# --------------------------------------------------------------------------- learning


def body_frame(
    positions: Mapping[str, NDArray[np.floating]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Pelvis origin (on the floor) and rotation (rows: forward, left, up) from labeled
    pelvis markers, or None if the pelvis is incomplete."""

    def usable(names: Sequence[str]) -> list[NDArray[np.float64]] | None:
        found = [positions.get(n) for n in names]
        if any(p is None or np.isnan(p).any() for p in found):
            return None
        return [np.asarray(p, dtype=np.float64) for p in found if p is not None]

    asi = usable(("LASI", "RASI"))
    back = usable(("LPSI", "RPSI")) or usable(("SACR",))
    if asi is None or back is None:
        return None
    front = np.mean(asi, axis=0)
    rear = np.mean(back, axis=0)
    forward = front - rear
    forward[2] = 0.0
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        return None
    forward /= norm
    up = np.array([0.0, 0.0, 1.0])
    left = np.cross(up, forward)
    origin = (front + rear) / 2
    origin[2] = 0.0
    return origin, np.stack([forward, left, up])


@dataclass
class StaticSample:
    """A labeled static trial reduced to what template learning needs."""

    positions: dict[str, NDArray[np.float64]]
    """Marker name (marker-set name) -> median position in the template frame (units of height)."""
    height: float
    """Body height in mm (from the file's PROCESSING group, else estimated)."""
    source: str = ""


def estimate_height(z: NDArray[np.floating]) -> float:
    """Body height from the height of the highest markers of a static pose."""
    top = float(np.nanpercentile(z, 99)) if np.isfinite(z).any() else float("nan")
    return top / HEAD_HEIGHT_RATIO


def static_sample(trial: Trial, markerset: MarkerSet, source: str = "") -> StaticSample | None:
    """Median marker positions of a labeled static trial, in the template frame."""
    lab: dict[str, NDArray[np.float64]] = {}
    for c in trial.channels_of(ChannelKind.MARKER).tolist():
        name = markerset.resolve(trial.labels[c])
        if name is None or name in lab:
            continue
        column = trial.points[:, c]
        if np.isnan(column[:, 0]).all():
            continue
        lab[name] = np.nanmedian(column, axis=0).astype(np.float64)
    frame = body_frame(lab)
    if frame is None:
        return None
    height = subject_height(processing_parameters(trial))
    if height is None:
        height = estimate_height(np.asarray([p[2] for p in lab.values()]))
    if not np.isfinite(height) or height < 500:
        return None
    origin, rotation = frame
    positions = {n: (rotation @ (p - origin)) / height for n, p in lab.items()}
    return StaticSample(positions, float(height), source or str(trial.source or ""))


def _consistent(sample: StaticSample) -> bool:
    """Left markers on the left, right markers on the right, head above the pelvis."""
    left = [p[1] for n, p in sample.positions.items() if n[:1] == "L" and _mirror(n)]
    right = [p[1] for n, p in sample.positions.items() if n[:1] == "R" and _mirror(n)]
    if not left or not right:
        return False
    sides = (np.mean(np.asarray(left) > 0) >= 0.8) and (np.mean(np.asarray(right) < 0) >= 0.8)
    head = [p[2] for n, p in sample.positions.items() if n in ("LFHD", "RFHD", "LBHD", "RBHD")]
    pelvis = sample.positions["LASI"][2]
    return bool(sides and (not head or min(head) > pelvis))


def _kmeans(x: NDArray[np.float64], k: int, seed: int = 0) -> NDArray[np.intp]:
    rng = np.random.default_rng(seed)
    order = np.argsort(x[:, 0])  # deterministic, spread-out start
    centers = x[order[np.linspace(0, len(x) - 1, k).astype(int)]].copy()
    labels = np.zeros(len(x), dtype=np.intp)
    for _ in range(50):
        d = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=2)
        new = d.argmin(1)
        if (new == labels).all() and _ > 0:
            break
        labels = new
        for j in range(k):
            members = x[labels == j]
            centers[j] = members.mean(0) if len(members) else x[rng.integers(len(x))]
    return labels


def _shrunk_cov(rows: NDArray[np.float64]) -> NDArray[np.float64]:
    """Covariance of ``rows`` (samples x dims), shrunk towards its diagonal: with fewer statics
    than dimensions the sample covariance alone is singular."""
    n, p = rows.shape
    sample = np.cov(rows.T) if n > 1 else np.zeros((p, p))
    alpha = float(np.clip(p / (n + p), 0.2, 0.9))
    shrunk = (1 - alpha) * sample + alpha * np.diag(np.diag(sample))
    return shrunk + np.eye(p) * _COV_FLOOR


def learn_template(
    samples: Iterable[StaticSample],
    markerset: MarkerSet,
    *,
    key: str = "",
    variants: int = 4,
    min_presence: float = 0.3,
) -> StaticTemplate:
    """Learn a static template from labeled statics.

    Statics with left and right swapped (or otherwise inconsistent labels) are left out, as are
    statics with a marker far from where the others have it. Arm poses are grouped into up to
    ``variants`` pose variants; markers present in fewer than ``min_presence`` of the statics are
    not learned.
    """
    pool = [s for s in samples if _consistent(s)]
    names_all = [m.name for m in markerset.markers]
    present = {n: sum(n in s.positions for s in pool) for n in names_all}
    names = [n for n in names_all if pool and present[n] / len(pool) >= min_presence]
    notes = [f"{len(pool)} consistent statics"]
    if len(pool) < 5 or len(names) < 4:
        raise ValueError(f"too few usable statics ({len(pool)}) to learn a template")

    stack = np.full((len(pool), len(names), 3), np.nan)
    for i, s in enumerate(pool):
        for j, n in enumerate(names):
            if n in s.positions:
                stack[i, j] = s.positions[n]

    # Leave out statics with a marker far from where most statics have it (mislabeled).
    median = np.nanmedian(stack, axis=0)
    mad = np.nanmedian(np.abs(stack - median), axis=0) * 1.4826
    z = np.abs(stack - median) / np.maximum(mad, 0.01)
    keep = ~(np.nan_to_num(z, nan=0.0) > 6.0).any(axis=(1, 2))
    stack = stack[keep]
    notes.append(f"{int((~keep).sum())} statics left out as outliers")

    arm = [j for j, n in enumerate(names) if _is_arm(n)]
    k = max(1, min(variants, len(stack) // 15)) if arm else 1
    features = np.nan_to_num(stack[:, arm, :].reshape(len(stack), -1), nan=0.0) if arm else None
    groups = _kmeans(features, k) if features is not None and k > 1 else np.zeros(len(stack), int)

    out: list[PoseVariant] = []
    for g in range(k):
        members = stack[groups == g]
        if len(members) < 5:
            continue
        mean = np.nanmean(members, axis=0)
        for j in range(len(names)):
            if np.isnan(mean[j]).any():
                mean[j] = np.nanmean(stack[:, j], axis=0)
        filled = np.where(np.isnan(members), mean[None], members).reshape(len(members), -1)
        joint = _shrunk_cov(filled)
        cov = np.stack([joint[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] for j in range(len(names))])
        out.append(PoseVariant(f"pose {g + 1}", len(members) / len(stack), mean, cov, joint))
    if not out:
        raise ValueError("no pose variant has enough statics")
    wrist = [j for j, n in enumerate(names) if n[1:] == "WRA"]
    if wrist:
        out.sort(key=lambda v: float(np.mean(v.mean[wrist, 2])))
        for v in out:
            level = float(np.mean(v.mean[wrist, 2]))
            v.name = f"wrists at {level:.2f} of height"

    pairs = _cluster_pairs(markerset, names)
    dist = np.linalg.norm(stack[:, pairs[:, 0]] - stack[:, pairs[:, 1]], axis=2)
    pair_mean = np.nanmean(dist, axis=0) if len(pairs) else np.zeros(0)
    pair_sd = np.maximum(np.nanstd(dist, axis=0), 0.005) if len(pairs) else np.zeros(0)
    optional = frozenset(m.name for m in markerset.markers if m.optional and m.name in names)
    return StaticTemplate(
        markerset=key or markerset.name,
        markers=names,
        variants=out,
        pairs=pairs,
        pair_mean=pair_mean,
        pair_sd=pair_sd,
        optional=optional,
        source="learned",
        trials=len(stack),
        notes=notes,
    )


def subject_template(base: StaticTemplate, sample: StaticSample) -> StaticTemplate:
    """``base`` centred on one subject, for labeling that subject's other trials.

    The mean positions become the subject's own (from their labeled static); the spreads stay
    those of ``base``, which allow for other poses. The first variant has the static's own arms;
    every arm variant of ``base`` follows with the subject's head, trunk and legs, so arms held
    differently from the static are still found. Markers the static lacks are left out.
    """
    names = [n for n in base.markers if n in sample.positions]
    sub = base.subset(names)
    own = np.asarray([sample.positions[n] for n in names], dtype=np.float64).reshape(-1, 3)
    arm = np.asarray([_is_arm(n) for n in names], dtype=bool)

    def distance(v: PoseVariant) -> float:
        return float(np.linalg.norm(v.mean[arm] - own[arm])) if arm.any() else 0.0

    closest = min(sub.variants, key=distance)
    variants = [PoseVariant("this subject's static", 1.0, own, closest.cov, closest.joint)]
    if arm.any():
        variants += [
            PoseVariant(f"{v.name}, this subject", v.weight, np.where(arm[:, None], v.mean, own),
                        v.cov, v.joint)
            for v in sub.variants
        ]  # fmt: skip
    pair_mean = (
        np.linalg.norm(own[sub.pairs[:, 0]] - own[sub.pairs[:, 1]], axis=1)
        if len(sub.pairs)
        else sub.pair_mean
    )
    return StaticTemplate(
        markerset=sub.markerset,
        markers=names,
        variants=variants,
        pairs=sub.pairs,
        pair_mean=pair_mean,
        pair_sd=sub.pair_sd,
        optional=sub.optional,
        source="subject",
        trials=1,
        notes=[*sub.notes, f"centred on {sample.source or 'one static'}"],
    )


# --------------------------------------------------------------------------- lookup


def template_dir() -> Path:
    """Where learned templates are kept (outside the repository)."""
    configured = os.environ.get("OML_TEMPLATE_DIR")
    return Path(configured) if configured else Path.home() / ".openmotionlabel" / "templates"


def complete_template(
    base: StaticTemplate, fallback: StaticTemplate, markerset: MarkerSet
) -> StaticTemplate:
    """``base`` restricted to ``markerset``, with the markers it lacks taken from ``fallback``.

    Optional markers a learned template never saw are left out: the lab does not use them.
    """
    may_skip = {m.name for m in markerset.markers if m.optional}
    skip = may_skip - set(base.markers) if base.source == "learned" else set()
    wanted = [m.name for m in markerset.markers if m.name not in skip]
    names = [n for n in wanted if n in base.markers or n in fallback.markers]
    wrists_b = [base.index(n) for n in base.markers if n[1:] == "WRA"]
    wrists_f = [fallback.index(n) for n in fallback.markers if n[1:] == "WRA"]
    variants = []
    for v in base.variants:
        # The fallback variant whose wrists are at the most similar height.
        if wrists_b and wrists_f:
            level = float(np.mean(v.mean[wrists_b, 2]))
            fv = min(
                fallback.variants, key=lambda f: abs(float(np.mean(f.mean[wrists_f, 2])) - level)
            )
        else:
            fv = fallback.variants[min(1, len(fallback.variants) - 1)]
        mean = np.zeros((len(names), 3))
        cov = np.zeros((len(names), 3, 3))
        for j, n in enumerate(names):
            source, variant = (base, v) if n in base.markers else (fallback, fv)
            mean[j] = variant.mean[source.index(n)]
            cov[j] = variant.cov[source.index(n)]
        joint = np.zeros((3 * len(names), 3 * len(names)))
        for source, variant in ((base, v), (fallback, fv)):
            mine = [j for j, n in enumerate(names) if (n in base.markers) == (source is base)]
            if not mine:
                continue
            theirs = [source.index(names[j]) for j in mine]
            joint[np.ix_(_blocks(mine), _blocks(mine))] = variant.joint_cov()[
                np.ix_(_blocks(theirs), _blocks(theirs))
            ]
        variants.append(PoseVariant(v.name, v.weight, mean, cov, joint))
    pairs = _cluster_pairs(markerset, names)
    reference = variants[0].mean
    pair_mean = np.zeros(len(pairs))
    pair_sd = np.zeros(len(pairs))
    lookup = {
        (base.markers[a], base.markers[b]): (m, s)
        for (a, b), m, s in zip(base.pairs.tolist(), base.pair_mean, base.pair_sd, strict=True)
    }
    for p, (a, b) in enumerate(pairs.tolist()):
        known = lookup.get((names[a], names[b])) or lookup.get((names[b], names[a]))
        if known:
            pair_mean[p], pair_sd[p] = known
        else:
            pair_mean[p] = float(np.linalg.norm(reference[a] - reference[b]))
            pair_sd[p] = max(0.2 * pair_mean[p], 0.01)
    filled = [n for n in names if n not in base.markers]
    notes = list(base.notes) + ([f"defaults for {', '.join(filled)}"] if filled else [])
    optional = frozenset(m.name for m in markerset.markers if m.optional and m.name in names)
    return StaticTemplate(
        base.markerset, names, variants, pairs, pair_mean, pair_sd, optional, base.source,
        base.trials, notes,
    )  # fmt: skip


def load_template(markerset: MarkerSet, key: str = "") -> StaticTemplate:
    """The best template for ``markerset``: a learned one if there is one (completed with
    defaults for markers it lacks), otherwise the defaults."""
    fallback = default_template(markerset, key, include_optional=True)
    folder = template_dir()
    candidates: list[StaticTemplate] = []
    if folder.is_dir():
        for path in sorted(folder.glob("*.json")):
            try:
                candidates.append(StaticTemplate.load(path))
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
    wanted = {m.name for m in markerset.markers}
    exact = [c for c in candidates if key and c.markerset == key]
    if exact:
        return complete_template(exact[0], fallback, markerset)
    shared = [(len(wanted & set(c.markers)), c) for c in candidates]
    shared = [(n, c) for n, c in shared if n >= 20]
    if shared:
        return complete_template(max(shared, key=lambda item: item[0])[1], fallback, markerset)
    return fallback
