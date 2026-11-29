"""Synthetic unlabeling: turn labeled trials into Nexus-like unlabeled ones, with ground truth.

Clinical archives hold thousands of labeled trials but no unlabeled ground truth.
:func:`unlabel` takes a labeled trial and produces what a raw Nexus export looks like before
labeling:

* extra gaps (occlusions) with log-normal lengths;
* trajectories cut at every gap; with ``mislink_probability`` a piece that starts where another
  marker's piece ended (within ``mislink_max_frames`` and ``mislink_max_distance``) continues
  the same channel, as Nexus sometimes links reconstructions of different markers;
* swaps: two markers ``swap_min_distance``-``swap_max_distance`` apart exchange channels;
* ghosts: duplicates of real markers, short flickers near the body, static reflections near the
  floor, and extra markers rigidly attached to the body;
* shuffled channels named ``*0 .. *N``.

The ground truth (frames x channels) gives, for every sample, the index of the marker in
``label_names`` or a negative ``GT_*`` code for ghosts (``GT_MISSING`` where there is no sample).

Levels: 0 = gaps only; 1 = + mis-links and ghosts; 2 = + swaps and twice the occlusions.
All numbers are starting defaults; they are meant to be calibrated against real unlabeled data.
"""

from __future__ import annotations

import heapq
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from openmotionlabel.io.c3d_io import ChannelKind, Trial

__all__ = [
    "GHOST_NAMES",
    "GT_BACKGROUND",
    "GT_DUPLICATE",
    "GT_MISSING",
    "GT_NEAR_GHOST",
    "GT_ONBODY_EXTRA",
    "SynthConfig",
    "SynthResult",
    "load_truth",
    "unlabel",
]

GT_MISSING = -1
GT_DUPLICATE = -2
GT_NEAR_GHOST = -3
GT_BACKGROUND = -4
GT_ONBODY_EXTRA = -5
GHOST_NAMES = {
    GT_DUPLICATE: "duplicate",
    GT_NEAR_GHOST: "near-body ghost",
    GT_BACKGROUND: "background",
    GT_ONBODY_EXTRA: "on-body extra",
}


@dataclass(frozen=True)
class SynthConfig:
    level: int = 1
    seed: int = 0
    gap_rate: float = 0.05
    """Extra gaps per marker per second."""
    gap_median: float = 5.0
    """Median gap length (frames)."""
    gap_p95: float = 50.0
    """95th percentile of gap length (frames)."""
    mislink_probability: float = 0.5
    mislink_max_distance: float = 50.0
    mislink_max_frames: int = 2
    swap_rate: float = 0.0
    """Swaps per second."""
    swap_min_distance: float = 30.0
    swap_max_distance: float = 80.0
    duplicate_rate: float = 0.05
    """Duplicate ghosts per second."""
    near_ghost_rate: float = 0.1
    """Short near-body ghosts per second."""
    background_points: int = 2
    onbody_extras: int = 1

    @classmethod
    def for_level(cls, level: int, seed: int = 0, **overrides: Any) -> SynthConfig:
        presets: dict[int, dict[str, Any]] = {
            0: {
                "mislink_probability": 0.0,
                "duplicate_rate": 0.0,
                "near_ghost_rate": 0.0,
                "background_points": 0,
                "onbody_extras": 0,
            },
            1: {},
            2: {"gap_rate": 0.10, "swap_rate": 0.1},
        }
        if level not in presets:
            raise ValueError("level must be 0, 1 or 2")
        return cls(level=level, seed=seed, **{**presets[level], **overrides})


@dataclass
class _Piece:
    source: int
    """Marker index (>= 0) or ghost code (< 0)."""
    f0: int
    f1: int
    data: NDArray[np.float32] | None = None
    """(f1 - f0, 3) positions for ghosts; markers read from the marker array."""


@dataclass
class SynthResult:
    trial: Trial
    """The unlabeled trial: channels ``*0 .. *N``, analogs and events of the original."""
    truth: NDArray[np.int16]
    """(F, C) marker index, ghost code or ``GT_MISSING`` for every sample."""
    label_names: list[str]
    config: SynthConfig

    def save_truth(self, path: str | Path) -> Path:
        path = Path(path)
        np.savez_compressed(
            path,
            truth=self.truth,
            label_names=np.asarray(self.label_names),
            config=np.asarray(json.dumps(asdict(self.config))),
        )
        return path if path.suffix == ".npz" else path.with_name(path.name + ".npz")

    def summary(self) -> dict[str, int]:
        truth = self.truth
        mixed = sum(
            len({int(v) for v in np.unique(truth[:, c]) if v >= 0}) > 1
            for c in range(truth.shape[1])
        )
        return {
            "channels": int(truth.shape[1]),
            "markers": len(self.label_names),
            "marker_samples": int((truth >= 0).sum()),
            "ghost_samples": int((truth <= GT_DUPLICATE).sum()),
            "channels_with_several_markers": int(mixed),
        }


def load_truth(path: str | Path) -> tuple[NDArray[np.int16], list[str], SynthConfig]:
    with np.load(path) as data:
        truth = data["truth"].astype(np.int16)
        names = [str(n) for n in data["label_names"]]
        config = SynthConfig(**json.loads(str(data["config"])))
    return truth, names, config


def unlabel(
    trial: Trial, config: SynthConfig | None = None, *, markers: Sequence[str] | None = None
) -> SynthResult:
    """Make an unlabeled version of ``trial`` (see the module docstring).

    ``markers`` limits which labeled channels count as markers (default: all marker channels;
    model outputs and already-unlabeled channels are always dropped).
    """
    config = config or SynthConfig()
    rng = np.random.default_rng(config.seed)
    wanted = set(markers) if markers is not None else None
    channels = [
        c
        for c in trial.channels_of(ChannelKind.MARKER).tolist()
        if wanted is None or trial.labels[c] in wanted
    ]
    names = [trial.labels[c] for c in channels]
    xyz = trial.points[:, channels].copy()
    residuals = trial.residuals[:, channels]
    n_frames = trial.n_frames
    duration = n_frames / trial.point_rate

    _inject_gaps(xyz, rng, config, duration)
    chains: list[list[_Piece]] = [[p] for p in _pieces(xyz)]
    if config.swap_rate > 0:
        chains = _swap(chains, xyz, rng, config, duration)
    if config.mislink_probability > 0:
        chains = _mislink(chains, xyz, rng, config)
    chains += _ghosts(xyz, rng, config, duration)

    order = rng.permutation(len(chains))
    n = len(chains)
    points = np.full((n_frames, n, 3), np.nan, dtype=np.float32)
    truth = np.full((n_frames, n), GT_MISSING, dtype=np.int16)
    out_residuals = np.full((n_frames, n), -1.0, dtype=np.float32)
    for j, ci in enumerate(order.tolist()):
        for p in chains[ci]:
            points[p.f0 : p.f1, j] = _positions(p, xyz)
            truth[p.f0 : p.f1, j] = p.source
            out_residuals[p.f0 : p.f1, j] = (
                residuals[p.f0 : p.f1, p.source] if p.source >= 0 else 0.0
            )

    unlabeled = trial.replace_points(
        points,
        [f"*{j}" for j in range(n)],
        residuals=out_residuals,
        kinds=np.full(n, ChannelKind.UNLABELED, dtype=np.int8),
    )
    return SynthResult(unlabeled, truth, names, config)


# --------------------------------------------------------------------------- steps


def _positions(piece: _Piece, xyz: NDArray[np.float32]) -> NDArray[np.float32]:
    return piece.data if piece.data is not None else xyz[piece.f0 : piece.f1, piece.source]


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    padded = np.concatenate([[0], mask.astype(np.int8), [0]])
    edges = np.diff(padded)
    return list(
        zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist(), strict=True)
    )


def _inject_gaps(
    xyz: NDArray[np.float32], rng: np.random.Generator, config: SynthConfig, duration: float
) -> None:
    n_frames, n_markers = xyz.shape[:2]
    if config.gap_rate <= 0 or n_frames == 0:
        return
    mu = np.log(config.gap_median)
    sigma = np.log(config.gap_p95 / config.gap_median) / 1.645
    for m in range(n_markers):
        count = rng.poisson(config.gap_rate * duration)
        starts = rng.integers(0, n_frames, size=count)
        lengths = np.clip(np.rint(rng.lognormal(mu, sigma, size=count)), 1, n_frames).astype(int)
        for start, length in zip(starts.tolist(), lengths.tolist(), strict=True):
            xyz[start : start + length, m] = np.nan


def _pieces(xyz: NDArray[np.float32]) -> list[_Piece]:
    valid = ~np.isnan(xyz[..., 0])
    pieces = [_Piece(m, f0, f1) for m in range(xyz.shape[1]) for f0, f1 in _runs(valid[:, m])]
    return sorted(pieces, key=lambda p: (p.f0, p.source))


def _swap(
    chains: list[list[_Piece]],
    xyz: NDArray[np.float32],
    rng: np.random.Generator,
    config: SynthConfig,
    duration: float,
) -> list[list[_Piece]]:
    n_frames = xyz.shape[0]
    for _ in range(rng.poisson(config.swap_rate * duration)):
        frame = int(rng.integers(1, max(2, n_frames - 1)))
        active = [
            (ci, pi)
            for ci, chain in enumerate(chains)
            for pi, p in enumerate(chain)
            if p.source >= 0 and p.f0 < frame < p.f1
        ]
        if len(active) < 2:
            continue
        positions = np.stack([xyz[frame, chains[ci][pi].source] for ci, pi in active])
        distance = np.linalg.norm(positions[:, None] - positions[None], axis=2)
        ia, ib = np.nonzero(
            np.triu(
                (distance >= config.swap_min_distance) & (distance <= config.swap_max_distance), k=1
            )
        )
        if not len(ia):
            continue
        pick = int(rng.integers(len(ia)))
        (ca, pa), (cb, pb) = active[int(ia[pick])], active[int(ib[pick])]
        a, b = chains[ca], chains[cb]
        head_a = [*a[:pa], _Piece(a[pa].source, a[pa].f0, frame)]
        tail_a = [_Piece(a[pa].source, frame, a[pa].f1), *a[pa + 1 :]]
        head_b = [*b[:pb], _Piece(b[pb].source, b[pb].f0, frame)]
        tail_b = [_Piece(b[pb].source, frame, b[pb].f1), *b[pb + 1 :]]
        chains[ca], chains[cb] = head_a + tail_b, head_b + tail_a
    return chains


def _mislink(
    chains: list[list[_Piece]],
    xyz: NDArray[np.float32],
    rng: np.random.Generator,
    config: SynthConfig,
) -> list[list[_Piece]]:
    n = len(chains)
    alive = np.ones(n, dtype=bool)
    start = np.array([c[0].f0 for c in chains])
    first = np.stack([_positions(c[0], xyz)[0] for c in chains]) if n else np.zeros((0, 3))
    heap = [(c[-1].f1, i) for i, c in enumerate(chains)]
    heapq.heapify(heap)
    while heap:
        end, ci = heapq.heappop(heap)
        if not alive[ci] or chains[ci][-1].f1 != end:
            continue
        last = _positions(chains[ci][-1], xyz)[-1]
        delay = start - end
        candidates = np.flatnonzero(alive & (delay >= 0) & (delay <= config.mislink_max_frames))
        candidates = candidates[candidates != ci]
        if not len(candidates):
            continue
        distance = np.linalg.norm(first[candidates] - last, axis=1)
        best = int(np.argmin(distance))
        if (
            distance[best] > config.mislink_max_distance
            or rng.random() >= config.mislink_probability
        ):
            continue
        cj = int(candidates[best])
        chains[ci] = chains[ci] + chains[cj]
        alive[cj] = False
        heapq.heappush(heap, (chains[ci][-1].f1, ci))
    return [chains[i] for i in np.flatnonzero(alive).tolist()]


def _random_direction(rng: np.random.Generator) -> NDArray[np.float64]:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _ghosts(
    xyz: NDArray[np.float32], rng: np.random.Generator, config: SynthConfig, duration: float
) -> list[list[_Piece]]:
    n_frames, n_markers = xyz.shape[:2]
    valid = ~np.isnan(xyz[..., 0])
    present = np.argwhere(valid)
    chains: list[list[_Piece]] = []
    if not len(present):
        return chains

    def following(frame: int, marker: int, length: int) -> int:
        """Number of consecutive valid frames of ``marker`` from ``frame`` (at most ``length``)."""
        window = valid[frame : frame + length, marker]
        return int(np.argmin(window)) if not window.all() else len(window)

    for code, rate, max_len in (
        (GT_DUPLICATE, config.duplicate_rate, 20),
        (GT_NEAR_GHOST, config.near_ghost_rate, 10),
    ):
        for _ in range(rng.poisson(rate * duration)):
            frame, marker = present[int(rng.integers(len(present)))].tolist()
            n = following(frame, marker, int(rng.integers(1, max_len + 1)))
            base = xyz[frame : frame + n, marker].astype(np.float64)
            if code == GT_DUPLICATE:
                data = base + rng.normal(0.0, 3.0, size=(n, 3))
            else:
                data = (
                    base
                    + _random_direction(rng) * rng.uniform(30.0, 150.0)
                    + rng.normal(0.0, 1.0, size=(n, 3))
                )
            chains.append([_Piece(code, frame, frame + n, data.astype(np.float32))])

    flat = xyz.reshape(-1, 3)
    low, high = np.nanmin(flat, axis=0), np.nanmax(flat, axis=0)
    for _ in range(config.background_points):
        spot = np.array(
            [
                rng.uniform(low[0] - 500, high[0] + 500),
                rng.uniform(low[1] - 500, high[1] + 500),
                rng.uniform(0, 30),
            ]
        )
        frame = 0
        while frame < n_frames:
            frame += int(rng.geometric(1 / 50))
            if frame >= n_frames:
                break
            stop = min(n_frames, frame + int(rng.geometric(1 / 20)))
            data = spot + rng.normal(0.0, 0.5, size=(stop - frame, 3))
            chains.append([_Piece(GT_BACKGROUND, frame, stop, data.astype(np.float32))])
            frame = stop

    for _ in range(config.onbody_extras):
        marker = int(rng.integers(n_markers))
        track = (xyz[:, marker] + _random_direction(rng) * rng.uniform(50.0, 100.0)).astype(
            np.float32
        )
        holes = track[:, None, :].copy()
        _inject_gaps(holes, rng, config, duration)
        for f0, f1 in _runs(~np.isnan(holes[:, 0, 0])):
            chains.append([_Piece(GT_ONBODY_EXTRA, f0, f1, holes[f0:f1, 0].copy())])
    return chains
