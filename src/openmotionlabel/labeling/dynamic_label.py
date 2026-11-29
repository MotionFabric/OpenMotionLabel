"""Auto-label a moving (dynamic) trial.

Labels go to *pieces*: stretches of a channel without gaps or jumps (see
:mod:`~openmotionlabel.labeling.pieces`). Four steps:

1. **Seeds.** The static template is fitted to a few frames spread over the trial. A piece
   takes the label the fits agree on.
2. **Subject model.** The shape of each rigid cluster (pelvis, head, thorax...) comes from the
   subject's labeled static if there is one, else from the seed labels. Distances between
   markers that hardly change while the subject moves are measured on the frames labeled so far.
3. **Propagation.** In rounds, every unlabeled piece is scored against every label that is free
   in its frames: where three cluster mates of the label are labeled, the cluster shape predicts
   the marker (Kabsch); the distances to the label's labeled partners must match; the marker
   should stay on its side of the pelvis. A piece takes a label when its mean cost is low,
   clearly lower than for any other label, and no other piece fits that label as well in the
   same frames. New labels improve the next round's predictions.
4. **Checks.** Every automatic label is scored again with all other labels in place; labels
   that no longer fit are taken off and the propagation runs again. Pieces left unlabeled get a
   ghost class (duplicate, noise, background, on-body extra).

A doubtful sample stays unlabeled: an unlabeled sample is visible and quick to fix, a wrong
label silently corrupts the model.
"""

from __future__ import annotations

import itertools
import time
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from openmotionlabel.core.commands import ApplyLabels
from openmotionlabel.core.state import LabelingState
from openmotionlabel.core.tracklets import UNLABELED, Ghost, Source
from openmotionlabel.labeling.pieces import Pieces, build_pieces
from openmotionlabel.labeling.static_fit import FitOptions, fit_static
from openmotionlabel.labeling.static_label import Mode
from openmotionlabel.labeling.subject import (
    SubjectModel,
    model_from_template,
    model_from_trajectories,
    pelvis_axes,
    to_pelvis_frame,
)
from openmotionlabel.labeling.template import ARM_MARKERS, StaticTemplate, estimate_height
from openmotionlabel.markerset.schema import MarkerSet

__all__ = ["ENGINE", "DynamicOptions", "DynamicResult", "autolabel_dynamic"]

ENGINE = "dynamic-1"

LOOSE_ARM_MARKERS = ("SHO", "UPA", "FIN")
"""Arm markers whose distances to the others differ from the static's when the arm moves:
the acromion moves with the shoulder girdle, the upper-arm marker sits on muscle, the hand
bends at the wrist. (Elbow and wrist markers keep their distances: the forearm is rigid.)"""


@dataclass(frozen=True)
class DynamicOptions:
    seed_every: float = 3.0
    """Seconds of trial per seed frame (at least ``min_seeds``, at most ``max_seeds``)."""
    min_seeds: int = 6
    max_seeds: int = 24
    seed_vote: float = 0.6
    """Votes (summed fit confidences) a piece needs to become a seed."""
    accept: float = 3.0
    """A piece takes a label if its mean cost is at most this (costs are per degree of freedom:
    about 1 for the right label)..."""
    margin: float = 3.0
    """... and every other label costs at least this much more."""
    relaxed_accept: float = 5.0
    relaxed_margin: float = 5.0
    """Used once nothing more passes the strict thresholds."""
    verify: float = 6.0
    """Automatic labels that cost more than this once all labels are in place are taken off."""
    cap: float = 25.0
    """Cost of one sample is capped here, so a few odd frames do not sink a long piece."""
    position_sd: float = 6.0
    """mm: how far a marker may sit from where its cluster shape puts it."""
    pair_sd_floor: float = 3.0
    max_pair_sd: float = 15.0
    """mm: marker pairs whose distance varies more than this are not used."""
    partners: int = 8
    samples: int = 50
    """Long pieces are scored on about this many of their frames."""
    frame_sd_floor: float = 15.0
    frame_sd_default: tuple[float, float, float] = (150.0, 60.0, 100.0)
    """mm: spread of a marker's place in the pelvis frame (forward, left, up) before any of
    its samples is labeled."""
    order_tolerance: float = 30.0
    """mm: how far a marker may cross a marker it is normally in front of (or to the left
    of) before it costs anything."""
    order_sd: float = 20.0
    duplicate_distance: float = 12.0
    background_distance: float = 300.0
    noise_frames: int = 5
    min_points: int = 8
    """Trials with fewer points in a typical frame are not labeled (no body to recognize)."""
    min_seeded: int = 6
    """Without a static, trials with fewer seeded pieces are not labeled."""


@dataclass
class DynamicResult:
    command: ApplyLabels
    report: dict[str, Any]
    pieces: Pieces
    piece_label: NDArray[np.int32]
    """Marker index of each piece (into the marker set's markers), -1 for none."""


# --------------------------------------------------------------------------- geometry


def _kabsch_predict(
    shape: NDArray[np.float64],
    target: NDArray[np.float64],
    mates: NDArray[np.float64],
    sd: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Where ``target`` (3,) of a rigid ``shape`` (n, 3) is in each frame, from the positions of
    the shape's points ``mates`` (F, n, 3), NaN where missing. Frames with fewer than three
    mates get NaN. Returns positions (F, 3) and their variance (F,) in mm²."""
    n_frames = mates.shape[0]
    pred = np.full((n_frames, 3), np.nan)
    var = np.full(n_frames, np.inf)
    seen = np.isfinite(mates[..., 0])
    count = seen.sum(1)
    use = np.flatnonzero(count >= 3)
    if not len(use):
        return pred, var
    w = seen[use].astype(np.float64)[..., None]
    t = np.nan_to_num(mates[use])
    k = count[use][:, None].astype(np.float64)
    cs = (w * shape[None]).sum(1) / k
    ct = (w * t).sum(1) / k
    sc = (shape[None] - cs[:, None]) * w
    tc = (t - ct[:, None]) * w
    u, _, vt = np.linalg.svd(np.einsum("uni,unj->uij", sc, tc))
    v = np.transpose(vt, (0, 2, 1))
    ut = np.transpose(u, (0, 2, 1))
    d = np.sign(np.linalg.det(v @ ut))
    flip = np.ones((len(use), 3))
    flip[:, 2] = np.where(d == 0, 1.0, d)
    rotation = (v * flip[:, None, :]) @ ut
    pred[use] = np.einsum("uij,uj->ui", rotation, target[None] - cs) + ct
    fitted = np.einsum("uij,unj->uni", rotation, shape[None] - cs[:, None]) + ct[:, None]
    residual = (((fitted - t) ** 2).sum(2) * w[..., 0]).sum(1) / k[:, 0]
    spread = np.sqrt(((sc**2).sum(2)).sum(1) / k[:, 0]) + 1.0
    lever = np.linalg.norm(target[None] - cs, axis=1)
    var[use] = sd**2 + residual * (1.0 + (lever / spread) ** 2)
    return pred, var


# --------------------------------------------------------------------------- labeler


class _Labeler:
    """Piece labels while the labeler runs, and the costs that decide them."""

    def __init__(
        self,
        points: NDArray[np.float64],
        pieces: Pieces,
        model: SubjectModel,
        reference: SubjectModel,
        active: NDArray[np.bool_],
        options: DynamicOptions,
    ) -> None:
        self.x = points
        self.pieces = pieces
        self.model = model
        self.reference = reference
        """Where the markers sit on the body (left/right, front/back): the subject's static,
        else a template's rough pose."""
        self.active = active
        self.o = options
        n_frames = points.shape[0]
        n_labels = len(model.markers)
        n = len(pieces)
        self.n_labels = n_labels
        self.label = np.full(n, -1, dtype=np.int32)
        self.fixed = np.zeros(n, dtype=bool)
        self.conf = np.zeros(n)
        self.banned = np.zeros((n, n_labels), dtype=bool)
        self.occ = np.full((n_frames, n_labels), -1, dtype=np.int32)
        self.pos = np.full((n_frames, n_labels, 3), np.nan)
        lengths = pieces.length.astype(np.int64)
        start = np.concatenate([[0], np.cumsum(lengths)])
        self.sp = np.repeat(np.arange(n), lengths)
        self.sf = np.arange(int(start[-1])) - np.repeat(start[:-1] - pieces.f0, lengths)
        self.sc = np.repeat(pieces.channel.astype(np.int64), lengths)
        self.sx = points[self.sf, self.sc]
        self.partners: list[list[tuple[int, float, float]]] = [[] for _ in range(n_labels)]
        self.frame_mean = np.full((n_labels, 3), np.nan)
        self.frame_sd = np.full((n_labels, 3), np.nan)
        self.order: list[list[tuple[int, int, int]]] = [[] for _ in range(n_labels)]
        """Per label: (other label, axis 0 = forward / 1 = left, sign): the label is on that
        side of the other one along that pelvis axis (the head's front markers in front of its
        back ones, a left marker left of its right mirror...)."""
        self.axis = np.full((n_frames, 3), np.nan)
        self.origin = np.full((n_frames, 3), np.nan)
        self.rear_offset = np.full(3, np.nan)
        """Middle of the second pelvis pair in the pelvis frame (to place the frame when the
        first pair is missing)."""
        self.rounds = 0
        self.set_model(model)

    def set_model(self, model: SubjectModel) -> None:
        self.model = model
        self.arm = np.asarray(
            [n[1:] in ARM_MARKERS and model.side[j] != 0 for j, n in enumerate(model.markers)],
            dtype=bool,
        )
        self.loose = np.asarray(
            [
                n[1:] in LOOSE_ARM_MARKERS and model.side[j] != 0
                for j, n in enumerate(model.markers)
            ],
            dtype=bool,
        )
        self._orders()
        self.mates: list[list[int]] = [[] for _ in range(self.n_labels)]
        for idx, shape in zip(model.clusters, model.shapes, strict=True):
            known = [int(j) for j, row in zip(idx, shape, strict=True) if np.isfinite(row).all()]
            if len(known) >= 4:  # three mates predict the fourth
                for j in known:
                    self.mates[j] = sorted(set(self.mates[j]) | {k for k in known if k != j})
        lateral = self.reference.frame_position[:, 1]
        self.static_side = np.where(
            np.isfinite(lateral) & (np.abs(np.nan_to_num(lateral)) > 60.0),
            np.sign(np.nan_to_num(lateral)), 0.0,
        )  # fmt: skip

    def _orders(self) -> None:
        """Front/back order inside rigid clusters (from the static) and left/right order of
        mirror pairs."""
        model = self.reference
        static = model.frame_position
        order: list[list[tuple[int, int, int]]] = [[] for _ in range(self.n_labels)]
        for j, k in enumerate(model.mirror.tolist()):
            if k >= 0 and model.side[j] != 0:
                order[j].append((k, 1, int(model.side[j])))
        for idx in model.clusters:
            for a in idx.tolist():
                for b in idx.tolist():
                    if a == b or self.arm[a] or self.arm[b]:
                        continue
                    ahead = static[a, 0] - static[b, 0]
                    if np.isfinite(ahead) and abs(ahead) > 60.0:
                        order[a].append((b, 0, 1 if ahead > 0 else -1))
        self.order = [sorted(set(o)) for o in order]

    # ------------------------------------------------------------------ state

    def assign(self, p: int, m: int, conf: float = 0.0) -> None:
        f0, f1, c = int(self.pieces.f0[p]), int(self.pieces.f1[p]), int(self.pieces.channel[p])
        self.label[p] = m
        self.conf[p] = conf
        self.occ[f0:f1, m] = p
        self.pos[f0:f1, m] = self.x[f0:f1, c]

    def release(self, p: int) -> None:
        m = int(self.label[p])
        if m < 0:
            return
        f0, f1 = int(self.pieces.f0[p]), int(self.pieces.f1[p])
        self.label[p] = -1
        self.conf[p] = 0.0
        self.banned[p, m] = True
        self.occ[f0:f1, m] = -1
        self.pos[f0:f1, m] = np.nan

    def is_free(self, p: int, m: int) -> bool:
        f0, f1 = int(self.pieces.f0[p]), int(self.pieces.f1[p])
        return bool((self.occ[f0:f1, m] < 0).all())

    def label_matrix(self) -> NDArray[np.int32]:
        """(F, C) marker index of every sample, -1 for none."""
        id_of = self.pieces.id_of
        out = np.full(id_of.shape, -1, dtype=np.int32)
        present = id_of >= 0
        out[present] = self.label[id_of[present]]
        return out

    # ------------------------------------------------------------------ statistics

    def pelvis_frame(self) -> None:
        """The pelvis frame of every frame, from the labeled pelvis markers."""
        pairs = self.model.pelvis_pairs
        self.axis, self.origin = pelvis_axes(self.pos, pairs)
        if len(pairs) > 1 and np.isfinite(self.rear_offset).all():
            missing = np.isnan(self.origin[:, 0]) & np.isfinite(self.axis[:, 0])
            left, right = pairs[1]
            middle = (self.pos[missing, left] + self.pos[missing, right]) / 2
            axis = self.axis[missing]
            forward = np.stack([axis[:, 1], -axis[:, 0], np.zeros(len(axis))], axis=1)
            fwd, lat, up = self.rear_offset
            self.origin[missing] = middle - fwd * forward - lat * axis - up * np.array([0, 0, 1.0])

    def learn(self) -> None:
        """Measure, on the frames labeled so far, how much the distances between markers and
        their places in the pelvis frame vary. Where the subject model knows them (from a
        static), the typical values stay the model's: wrong labels cannot pull them along."""
        o = self.o
        model = self.model
        self.pelvis_frame()
        n_frames = self.pos.shape[0]
        step = max(1, n_frames // 3000)
        pos = self.pos[::step]
        need = max(5, min(30, len(pos) // 4))
        active = np.flatnonzero(self.active)
        known = {
            (a, b): d
            for (a, b), d in zip(model.pairs.tolist(), model.pair_dist.tolist(), strict=True)
        }
        pairs: dict[tuple[int, int], tuple[float, float]] = {}
        for i, a in enumerate(active.tolist()):
            others = active[i + 1 :]
            if not len(others):
                continue
            dist = np.linalg.norm(pos[:, others] - pos[:, [a]], axis=2)
            count = np.isfinite(dist).sum(0)
            for k in np.flatnonzero(count >= need).tolist():
                b = int(others[k])
                column = dist[:, k][np.isfinite(dist[:, k])]
                med = float(np.median(column))
                spread = max(o.pair_sd_floor, float(_spread(column)))
                key = (min(a, b), max(a, b))
                if key in known and not (self.loose[a] or self.loose[b]):
                    # The static's distance, not this trial's: wrong labels cannot pull it.
                    d = known[key]
                    pairs[key] = (d, float(np.hypot(spread, 2.0 + 0.02 * d)))
                else:
                    pairs[key] = (med, spread)
        for (a, b), d, sd in zip(
            model.pairs.tolist(), model.pair_dist.tolist(), model.pair_sd.tolist(), strict=True
        ):
            if self.active[a] and self.active[b]:
                # Until the trial shows how a pair varies: the model's distance, loosely for
                # markers that move against their cluster (the hand bends at the wrist).
                loose = self.loose[a] or self.loose[b]
                pairs.setdefault((a, b), (d, max(sd, o.max_pair_sd) if loose else sd))
        partners: list[list[tuple[int, float, float]]] = [[] for _ in range(self.n_labels)]
        for (a, b), (d, sd) in pairs.items():
            if sd <= o.max_pair_sd:
                partners[a].append((b, d, sd))
                partners[b].append((a, d, sd))
        self.partners = [sorted(p, key=lambda t: t[2])[: o.partners] for p in partners]

        # Each marker's place in the pelvis frame (forward, left, up).
        coords = to_pelvis_frame(pos, self.axis[::step][:, None], self.origin[::step][:, None])
        static = self.reference.frame_position
        for m in active.tolist():
            seen = coords[:, m][np.isfinite(coords[:, m, 0])]
            if len(seen) >= need:
                self.frame_mean[m] = np.median(seen, axis=0)
                self.frame_sd[m] = np.maximum(o.frame_sd_floor, _spread(seen))
            elif np.isfinite(static[m]).all() and not self.arm[m]:
                # A loose prior only; none for arms, often held out or up in a static.
                self.frame_mean[m] = static[m]
                self.frame_sd[m] = np.asarray(o.frame_sd_default, dtype=float)
        pelvis = model.pelvis_pairs
        if len(pelvis) > 1:
            left, right = pelvis[1]
            if np.isfinite(static[[left, right]]).all():
                self.rear_offset = (static[left] + static[right]) / 2
            else:
                middle = to_pelvis_frame(
                    (pos[:, left] + pos[:, right]) / 2, self.axis[::step], self.origin[::step]
                )
                middle = middle[np.isfinite(middle[:, 0])]
                if len(middle) >= need:
                    self.rear_offset = np.median(middle, axis=0)

    # ------------------------------------------------------------------ costs

    def predict(
        self, m: int, frames: NDArray[np.int64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """Where label ``m`` should be in ``frames``, from its labeled cluster mates (Kabsch);
        positions (n, 3) and variances (n,), NaN/inf where too few mates are labeled."""
        if not self.mates[m]:
            return None
        best: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
        for idx, shape in zip(self.model.clusters, self.model.shapes, strict=True):
            rows = np.flatnonzero(idx == m)
            if not len(rows) or not np.isfinite(shape[rows[0]]).all():
                continue
            mates = [
                r for r, j in enumerate(idx.tolist())
                if j != m and self.active[j] and np.isfinite(shape[r]).all()
            ]  # fmt: skip
            if len(mates) < 3:
                continue
            pred, var = _kabsch_predict(
                shape[mates], shape[rows[0]], self.pos[frames][:, idx[mates]], self.o.position_sd
            )
            if best is None:
                best = (pred, var)
            else:
                better = var < best[1]
                best[0][better] = pred[better]
                best[1][better] = var[better]
        return best

    def sample_cost(
        self,
        m: int,
        f: NDArray[np.int64],
        x: NDArray[np.float64],
        coords: NDArray[np.float64],
        owner: NDArray[np.int64],
        *,
        frame_term: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Cost (per degree of freedom, NaN without evidence) and degrees of freedom of
        samples ``x`` at frames ``f`` (``coords``: their places in the pelvis frame; ``owner``:
        their pieces, whose own labels are no evidence) for label ``m``."""
        num = np.zeros(len(f))
        dof = np.zeros(len(f))
        prediction = None
        if self.mates[m] and len(f):
            frames, back = np.unique(f, return_inverse=True)
            prediction = self.predict(m, frames)
        if prediction is not None:
            where, var = prediction[0][back], prediction[1][back]
            ok = np.isfinite(where[:, 0])
            mates = self.mates[m]
            if mates:
                ok &= ~(self.occ[f][:, mates] == owner[:, None]).any(axis=1)
            num[ok] += ((x[ok] - where[ok]) ** 2).sum(1) / var[ok]
            dof[ok] += 3
        for j, mu, sd in self.partners[m]:
            other = self.pos[f, j]
            ok = np.isfinite(other[:, 0]) & (self.occ[f, j] != owner)
            if not ok.any():
                continue
            dist = np.linalg.norm(x[ok] - other[ok], axis=1)
            num[ok] += ((dist - mu) / sd) ** 2
            dof[ok] += 1
        if frame_term and np.isfinite(self.frame_mean[m]).all():
            ok = np.isfinite(coords[:, 0])
            z2 = (((coords[ok] - self.frame_mean[m]) / self.frame_sd[m]) ** 2).sum(1)
            num[ok] += z2 / 3.0
            dof[ok] += 1
        o = self.o
        if self.order[m]:
            left = self.axis[f]
            forward = np.stack([left[:, 1], -left[:, 0], np.zeros(len(f))], axis=1)
            for j, along, sign in self.order[m]:
                other = np.where((self.occ[f, j] == owner)[:, None], np.nan, self.pos[f, j])
                direction = forward if along == 0 else left
                ahead = sign * ((x - other) * direction).sum(1)
                with np.errstate(invalid="ignore"):
                    crossed = ahead < -o.order_tolerance
                if crossed.any():
                    num[crossed] += ((-ahead[crossed] - o.order_tolerance) / o.order_sd) ** 2
        side = self.static_side[m]
        if side:
            with np.errstate(invalid="ignore"):
                crossed = side * coords[:, 1] < -o.order_tolerance
            if crossed.any():
                num[crossed] += ((-side * coords[crossed, 1] - o.order_tolerance) / o.order_sd) ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            cost = np.where(dof > 0, num / np.maximum(dof, 1), np.nan)
        return np.minimum(cost, self.o.cap), dof

    def piece_costs(
        self, mask: NDArray[np.bool_], *, occupancy: bool = True, frame_term: bool = True
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
        """For the pieces in ``mask``: mean cost (P, M) over the frames with evidence (inf
        where there is none), frames with evidence, mean degrees of freedom, and whether the
        label is held by another piece somewhere in the piece's frames. With ``occupancy``,
        frames where the label is held by another piece do not count."""
        n, n_labels = len(self.pieces), self.n_labels
        total = np.zeros((n, n_labels))
        cover = np.zeros((n, n_labels))
        dofs = np.zeros((n, n_labels))
        blocked = np.zeros((n, n_labels), dtype=bool)
        # Long pieces are scored on (at most about) ``samples`` frames spread over them.
        step = np.maximum(1, self.pieces.length // self.o.samples).astype(np.int64)
        rank = self.sf - self.pieces.f0[self.sp]
        s = np.flatnonzero(mask[self.sp] & (rank % step[self.sp] == 0))
        if len(s):
            self.pelvis_frame()
            f, sp, x = self.sf[s], self.sp[s], self.sx[s]
            weight = step[sp].astype(np.float64)
            coords = to_pelvis_frame(x, self.axis[f], self.origin[f])
            for m in np.flatnonzero(self.active).tolist():
                holder = self.occ[f, m]
                busy = (holder >= 0) & (holder != sp)
                if busy.any():
                    blocked[np.unique(sp[busy]), m] = True
                use = ~busy if occupancy else np.ones(len(s), dtype=bool)
                cost, dof = self.sample_cost(
                    m, f[use], x[use], coords[use], sp[use], frame_term=frame_term
                )
                ok = np.isfinite(cost)
                pieces = sp[use][ok]
                w = weight[use][ok]
                total[:, m] = np.bincount(pieces, weights=cost[ok] * w, minlength=n)
                cover[:, m] = np.bincount(pieces, weights=w, minlength=n)
                dofs[:, m] = np.bincount(pieces, weights=dof[ok] * w, minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(cover > 0, total / np.maximum(cover, 1), np.inf)
            dof_mean = np.where(cover > 0, dofs / np.maximum(cover, 1), 0.0)
        return mean, cover, dof_mean, blocked

    # ------------------------------------------------------------------ decisions

    def _usable(
        self,
        cand: NDArray[np.bool_],
        mean: NDArray[np.float64],
        cover: NDArray[np.float64],
        dof: NDArray[np.float64],
        blocked: NDArray[np.bool_],
    ) -> NDArray[np.float64]:
        length = self.pieces.length.astype(np.float64)[:, None]
        enough = (cover >= np.minimum(length, 3)) & (cover >= np.minimum(0.25 * length, 30))
        sure = (dof >= 2) | (cover >= 10)
        usable = enough & sure & ~blocked & ~self.banned & cand[:, None] & self.active[None]
        return np.where(usable, mean, np.inf)

    def accept(
        self,
        cand: NDArray[np.bool_],
        mean: NDArray[np.float64],
        cover: NDArray[np.float64],
        dof: NDArray[np.float64],
        blocked: NDArray[np.bool_],
        threshold: float,
        margin: float,
    ) -> int:
        """Give labels to the candidate pieces that clearly fit one; returns how many."""
        cost = self._usable(cand, mean, cover, dof, blocked)
        if not cost.size or self.n_labels < 2:
            return 0
        # Labels backed by a distance to a labeled partner or a cluster prediction come first: a
        # label known only by its loose place in the pelvis frame must not stand in their way.
        best, c1, gap = _best_two(np.where(dof >= 2, cost, np.inf))
        weak_best, weak_c1, weak_gap = _best_two(cost)
        strong = (c1 <= threshold) & (gap >= margin)
        best = np.where(strong, best, weak_best)
        c1 = np.where(strong, c1, weak_c1)
        gap = np.where(strong, gap, weak_gap)
        ok = cand & (c1 <= threshold) & (gap >= margin)
        if not ok.any():
            return 0
        f0, f1 = self.pieces.f0, self.pieces.f1
        length = self.pieces.length
        # A piece loses a label to another piece that fits it about as well in the same frames,
        # unless it is much longer (the other is then a duplicate or a stray).
        for m in np.unique(best[ok]).tolist():
            # Pieces that might take m: it fits them well, and (about) best of all labels.
            contenders = np.flatnonzero(
                cand & (cost[:, m] <= threshold + margin) & (cost[:, m] <= c1 + 0.5)
            )
            for p in np.flatnonzero(ok & (best == m)).tolist():
                overlap = (f0[contenders] < f1[p]) & (f1[contenders] > f0[p])
                q = contenders[(contenders != p) & overlap]
                if not len(q):
                    continue
                safe = (length[p] >= 3 * length[q]) | (cost[p, m] + margin <= cost[q, m])
                if not safe.all():
                    ok[p] = False
        accepted = 0
        for p in sorted(np.flatnonzero(ok).tolist(), key=lambda k: -int(length[k])):
            m = int(best[p])
            if self.is_free(p, m):
                self.assign(p, m, _confidence(float(c1[p]), float(gap[p]), margin))
                accepted += 1
        return accepted

    def propagate(self) -> None:
        o = self.o
        while True:
            cand = (self.label < 0) & ~self.fixed
            if not cand.any():
                return
            mean, cover, dof, blocked = self.piece_costs(cand)
            accepted = self.accept(cand, mean, cover, dof, blocked, o.accept, o.margin)
            if not accepted:
                accepted = self.accept(
                    cand, mean, cover, dof, blocked, o.relaxed_accept, o.relaxed_margin
                )
            if not accepted:
                return
            self.rounds += 1
            if self.rounds % 4 == 0:
                self.learn()

    def verify(self) -> int:
        """Take off automatic labels that do not fit with all other labels in place, or that
        another label fits clearly better (even one held by another piece: two pieces with
        swapped labels both come off, and the propagation gives them the right ones)."""
        o = self.o
        auto = (self.label >= 0) & ~self.fixed
        if not auto.any():
            return 0
        mean, _, _, _ = self.piece_costs(auto, occupancy=False, frame_term=False)
        released = []
        for p in np.flatnonzero(auto).tolist():
            m = int(self.label[p])
            own = float(mean[p, m])
            others = np.where(self.active & ~self.banned[p], mean[p], np.inf)
            others[m] = np.inf
            alt = float(others.min())
            if not np.isfinite(own):
                continue  # nothing to check it against: keep the seed's label
            if own > o.verify or alt + o.margin <= own:
                released.append(p)
            else:
                self.conf[p] = _confidence(own, alt - own, o.margin)
        for p in released:
            self.release(p)
        if released:
            self.learn()
        return len(released)

    # ------------------------------------------------------------------ leftovers

    def ghost_classes(self) -> NDArray[np.int8]:
        o = self.o
        ghost = np.zeros(len(self.pieces), dtype=np.int8)
        for p in np.flatnonzero((self.label < 0) & ~self.fixed).tolist():
            f0, f1, c = int(self.pieces.f0[p]), int(self.pieces.f1[p]), int(self.pieces.channel[p])
            x = self.x[f0:f1, c]
            labeled = self.pos[f0:f1]
            dist = np.linalg.norm(labeled - x[:, None], axis=2)
            seen = np.isfinite(dist).any(axis=1)
            if not seen.any():
                ghost[p] = Ghost.NOISE if f1 - f0 < o.noise_frames else Ghost.NONE
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                nearest = np.nanmin(dist[seen], axis=1)
            near = float(np.median(nearest))
            if near < o.duplicate_distance:
                ghost[p] = Ghost.DUPLICATE
            elif near > o.background_distance:
                ghost[p] = Ghost.BACKGROUND
            elif f1 - f0 < o.noise_frames:
                ghost[p] = Ghost.NOISE
            elif f1 - f0 >= 20:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    spread = np.nanstd(dist[seen], axis=0)
                if np.nanmin(spread, initial=np.inf) < 5.0:
                    ghost[p] = Ghost.ONBODY_EXTRA
        return ghost


def _look_alike(
    model: SubjectModel, arm: NDArray[np.bool_], loose: NDArray[np.bool_], within: float = 8.0
) -> list[tuple[int, int]]:
    """Pairs of arm markers that only distances could tell apart, and whose distances to their
    cluster mates differ by less than ``within`` mm (a wrist bar's two markers when the elbow
    marker is about as far from both): their labels may come out swapped."""
    dist = {
        (a, b): d for (a, b), d in zip(model.pairs.tolist(), model.pair_dist.tolist(), strict=True)
    }
    dist.update({(b, a): d for (a, b), d in list(dist.items())})
    known = model.known_mask
    gaps: dict[tuple[int, int], list[float]] = {}
    for idx in model.clusters:
        if not arm[idx].any():
            continue  # orientation tells markers of the trunk and legs apart
        members = [int(j) for j in idx.tolist() if not loose[j] and known[j]]
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                found = gaps.setdefault((min(a, b), max(a, b)), [])
                found += [
                    abs(dist[(a, j)] - dist[(b, j)])
                    for j in members
                    if j not in (a, b) and (a, j) in dist and (b, j) in dist
                ]
    return sorted(pair for pair, g in gaps.items() if not g or max(g) < within)


def _best_two(
    cost: NDArray[np.float64],
) -> tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.float64]]:
    """Per row of ``cost``: the cheapest column, its cost, and how much more the next costs
    (inf if there is no other)."""
    order = np.argpartition(cost, 1, axis=1)[:, :2]
    rows = np.arange(len(cost))
    c_a, c_b = cost[rows, order[:, 0]], cost[rows, order[:, 1]]
    best = np.where(c_a <= c_b, order[:, 0], order[:, 1])
    c1, c2 = np.minimum(c_a, c_b), np.maximum(c_a, c_b)
    with np.errstate(invalid="ignore"):
        gap = np.where(np.isfinite(c2), c2 - c1, np.inf)
    return best, c1, gap


def _spread(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """A cautious standard deviation of ``values`` (along the first axis): the larger of the
    MAD-based one and the one from the 5-95% range, which a skewed distribution (a distance
    across the knee: long in stance, short in swing) would otherwise hide, plus 25%."""
    med = np.median(values, axis=0)
    mad = 1.4826 * np.median(np.abs(values - med), axis=0)
    low, high = np.percentile(values, [5.0, 95.0], axis=0)
    return np.asarray(1.25 * np.maximum(mad, (high - low) / 3.29), dtype=np.float64)


def _confidence(cost: float, margin: float, needed: float) -> float:
    """0-1 from a label's cost (about 1 when it fits) and its margin over the next label."""
    fit = float(np.exp(-max(0.0, cost - 1.0) / 3.0))
    clear = min(1.0, max(0.0, margin) / (2.0 * needed)) if np.isfinite(margin) else 1.0
    return round(fit * (0.5 + 0.5 * clear), 3)


# --------------------------------------------------------------------------- seeds


def _seed_frames(pieces: Pieces, present: NDArray[np.bool_], count: int) -> list[int]:
    """The frame with the most samples in long pieces, in each of ``count`` equal windows."""
    n_frames = present.shape[0]
    id_of = pieces.id_of
    long = np.zeros(present.shape, dtype=bool)
    ok = id_of >= 0
    long[ok] = pieces.length[id_of[ok]] >= 10
    score = long.sum(1) + 0.01 * present.sum(1)
    frames = []
    for window in np.array_split(np.arange(n_frames), count):
        if len(window) and score[window].max() > 0:
            frames.append(int(window[int(np.argmax(score[window]))]))
    return frames


def _rigid_fits(
    source: NDArray[np.float64], target: NDArray[np.float64], forward: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64]]:
    """Best rigid fits of shapes ``source`` (P, k, 3) onto points ``target`` (P, k, 3): RMS
    error, whether the shape stays upright, and where its ``forward`` direction points."""
    cs = source.mean(1, keepdims=True)
    ct = target.mean(1, keepdims=True)
    u, _, vt = np.linalg.svd(np.einsum("pni,pnj->pij", source - cs, target - ct))
    v = np.transpose(vt, (0, 2, 1))
    ut = np.transpose(u, (0, 2, 1))
    d = np.sign(np.linalg.det(v @ ut))
    flip = np.ones((len(source), 3))
    flip[:, 2] = np.where(d == 0, 1.0, d)
    rotation = (v * flip[:, None, :]) @ ut
    fitted = np.einsum("pij,pnj->pni", rotation, source - cs) + ct
    rms = np.sqrt(((fitted - target) ** 2).sum(2).mean(1))
    upright = rotation[:, 2, 2] > 0.26  # the shape's up within 75 degrees of vertical
    return rms, upright, rotation @ forward


def _settle_clusters(
    model: SubjectModel,
    arm: NDArray[np.bool_],
    loose: NDArray[np.bool_],
    points: NDArray[np.float64],
    marker_of_point: NDArray[np.intp],
    *,
    tolerance: float = 10.0,
    heading: float | None = None,
    max_maps: int = 30000,
) -> NDArray[np.intp]:
    """One frame's labels (marker of each point, -1 for none) made to agree with the subject's
    rigid clusters. Arm clusters are checked by their distances only (the static's arm pose
    says nothing about this one), leaving out ``loose`` markers (shoulder, upper arm), which
    move against the others when the arm is raised.

    For each cluster the labels go to the points (those labeled with the cluster's markers and
    unlabeled ones nearby) that best fit the cluster's static shape while it stays upright and
    faces the way the pelvis does: a template fit easily swaps the front and back markers of a
    head bent forward, or a heel and a toe, or leaves some of them out. The most markers that fit
    within ``tolerance`` mm (RMS) win; a cluster that fits nowhere loses its labels in this
    frame.
    """
    out = marker_of_point.copy()
    if not np.isfinite(model.forward).all():
        return out
    walking = (
        None if heading is None
        else np.array([np.cos(np.radians(heading)), np.sin(np.radians(heading)), 0.0])
    )  # fmt: skip
    forward_now: NDArray[np.float64] | None = None
    order = sorted(
        range(len(model.clusters)), key=lambda k: model.cluster_names[k] != "pelvis"
    )  # the pelvis first: it gives the direction the others must face
    for k in order:
        idx, shape = model.clusters[k], model.shapes[k]
        limb = bool(arm[idx].any())  # an arm moves away from its static pose: distances only
        rows = [r for r in range(len(idx)) if np.isfinite(shape[r]).all() and not loose[idx[r]]]
        labels = [int(idx[r]) for r in rows]
        held = np.flatnonzero(np.isin(out, labels))
        if len(held) < 2:
            continue
        if len(rows) == 2:
            expected = float(np.linalg.norm(shape[rows[0]] - shape[rows[1]]))
            found = (
                float(np.linalg.norm(points[held[0]] - points[held[1]])) if len(held) == 2 else 0.0
            )
            if len(held) != 2 or abs(found - expected) > max(15.0, 0.1 * expected):
                out[held] = -1
            continue
        # Candidates: the points holding the cluster's labels and free points close to them.
        size = float(np.linalg.norm(shape[rows] - shape[rows].mean(0), axis=1).max())
        center = points[held].mean(0)
        free = np.flatnonzero(out < 0)
        near = free[np.linalg.norm(points[free] - center, axis=1) < size + 80.0]
        cand = np.concatenate([held, near])
        cand = cand[np.argsort(np.linalg.norm(points[cand] - center, axis=1))][: len(rows) + 2]
        best: tuple[int, float, tuple[int, ...], tuple[int, ...]] | None = None
        for count in range(len(rows), 2, -1):
            maps = [
                (lab, pts)
                for lab in itertools.combinations(range(len(rows)), count)
                for pts in itertools.permutations(range(len(cand)), count)
            ]
            if not maps or len(maps) > max_maps:
                continue
            lab_idx = np.asarray([m[0] for m in maps], dtype=np.intp)
            pts_idx = np.asarray([m[1] for m in maps], dtype=np.intp)
            source = shape[np.asarray(rows)[lab_idx]]
            target = points[cand[pts_idx]]
            rms, upright, facing = _rigid_fits(source, target, model.forward)
            valid = rms <= tolerance
            if not limb:
                valid &= upright
                # Facing within 60 degrees of the pelvis (the pelvis: of the walking direction).
                ahead = walking if model.cluster_names[k] == "pelvis" else forward_now
                if ahead is not None:
                    valid &= facing @ ahead > 0.5
            if valid.any():
                i = int(np.argmin(np.where(valid, rms, np.inf)))
                best = (
                    count,
                    float(rms[i]),
                    tuple(lab_idx[i].tolist()),
                    tuple(pts_idx[i].tolist()),
                )
                break
        out[held] = -1
        if best is None:
            continue
        _, _, lab, pts = best
        for li, pi in zip(lab, pts, strict=True):
            out[cand[pi]] = labels[li]
        if model.cluster_names[k] == "pelvis":
            pos = np.full((1, len(model.markers), 3), np.nan)
            for i, m in enumerate(out.tolist()):
                if m >= 0:
                    pos[0, m] = points[i]
            axis, _ = pelvis_axes(pos, model.pelvis_pairs)
            if np.isfinite(axis).all():
                forward_now = np.array([axis[0, 1], -axis[0, 0], 0.0])
    return out


def _walking_direction(center: NDArray[np.float64], f: int, rate: float) -> float | None:
    """Direction (degrees) the cloud moves in around frame ``f``, if it moves at walking speed
    (a walking subject faces that way); None otherwise."""
    half = max(1, round(0.1 * rate))
    a, b = max(0, f - half), min(len(center) - 1, f + half)
    step = center[b] - center[a]
    if b <= a or not np.isfinite(step).all():
        return None
    speed = float(np.hypot(step[0], step[1])) * rate / (b - a)
    if speed < 300.0:
        return None
    return float(np.degrees(np.arctan2(step[1], step[0])))


def _seed(
    work: _Labeler,
    template: StaticTemplate,
    markerset: MarkerSet,
    present: NDArray[np.bool_],
    frames: Sequence[int],
    height: float | None,
    rate: float,
) -> int:
    """Fit the template to ``frames``; pieces the fits agree on take that label."""
    names = work.model.markers
    lookup = {n: j for j, n in enumerate(names)}
    in_template = set(template.markers)
    subject = work.reference is work.model  # the subject's own static, not a template
    alternatives = [a.options for a in markerset.alternatives]
    votes = np.zeros((len(work.pieces), work.n_labels))
    id_of = work.pieces.id_of
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        center = np.nanmedian(work.x, axis=1)  # (F, 3) middle of the cloud in each frame
    for f in frames:
        channels = np.flatnonzero(present[f])
        if len(channels) < 4:
            continue
        heading = _walking_direction(center, f, rate)
        options = FitOptions(heading_hint=heading)
        pins = {
            i: names[int(work.label[id_of[f, c]])]
            for i, c in enumerate(channels.tolist())
            if work.label[id_of[f, c]] >= 0 and names[int(work.label[id_of[f, c]])] in in_template
        }
        fit = fit_static(
            work.x[f, channels], template, height=height, pins=pins or None,
            alternatives=alternatives, options=options,
        )  # fmt: skip
        fitted = np.asarray([
            lookup.get(fit.markers[j], -1) if j >= 0 else -1 for j in fit.marker_of_point.tolist()
        ], dtype=np.intp)  # fmt: skip
        conf_of = {
            lookup[n]: float(c) for n, c in zip(fit.markers, fit.confidence.tolist(), strict=True)
            if n in lookup
        }  # fmt: skip
        settled = fitted
        if subject:  # a template's rough shapes would let wrong permutations through
            settled = _settle_clusters(
                work.reference, work.arm, work.loose, work.x[f, channels], fitted,
                heading=heading,
            )  # fmt: skip
        for i, c in enumerate(channels.tolist()):
            m = int(settled[i])
            conf = conf_of.get(m, np.nan)
            if m >= 0 and work.active[m] and np.isfinite(conf):
                votes[id_of[f, c], m] += conf
    top = np.argsort(-votes, axis=1)[:, :2]
    rows = np.arange(len(votes))
    v1, v2 = votes[rows, top[:, 0]], votes[rows, top[:, 1]]
    ok = (v1 >= work.o.seed_vote) & (v2 <= 0.5 * v1) & ~work.fixed & (work.label < 0)
    seeded = 0
    for p in sorted(np.flatnonzero(ok).tolist(), key=lambda k: -(v1[k] - v2[k])):
        m = int(top[p, 0])
        if work.is_free(p, m):
            work.assign(p, m, round(min(1.0, (v1[p] - v2[p]) / 2.0), 3))
            seeded += 1
    return seeded


# --------------------------------------------------------------------------- entry point


def autolabel_dynamic(
    state: LabelingState,
    markerset: MarkerSet,
    template: StaticTemplate,
    *,
    mode: Mode = "keep",
    model: SubjectModel | None = None,
    height: float | None = None,
    options: DynamicOptions | None = None,
) -> DynamicResult:
    """Label a moving trial. Nothing changes until the returned command is executed.

    ``model`` is the subject's geometry, from a labeled static of the same session (see
    :func:`~openmotionlabel.labeling.subject.model_from_static`); without one it is learned
    from the trial itself, which works less well. ``template`` and ``height`` are used to find
    the first labels (seeds).
    """
    started = time.perf_counter()
    o = options or DynamicOptions()
    rate = float(state.trial.point_rate) or 100.0
    names = [m.name for m in markerset.markers]
    table = state.table
    tk = state.tk_of
    points = state.points.astype(np.float64)
    deleted = table.deleted[np.maximum(tk, 0)] & (tk >= 0)
    points[deleted | (tk < 0)] = np.nan
    present = np.isfinite(points[..., 0])
    breaks = np.zeros(present.shape, dtype=bool)
    breaks[1:] = tk[1:] != tk[:-1]
    pieces = build_pieces(points, present, breaks=breaks)

    given = model is not None
    if model is not None:
        work_model = reference = model
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            tall = height or estimate_height(points[..., 2])
        reference = model_from_template(template, markerset, float(tall))
        work_model = model_from_trajectories(
            np.full((state.n_frames, len(names), 3), np.nan), markerset, "this trial"
        )
    static_only = np.asarray([m.static_only for m in markerset.markers], dtype=bool)
    active = ~static_only
    in_template = np.isin(names, template.markers)
    if given:
        known = work_model.known_mask
        required = np.isin(
            names,
            markerset.required_markers(present=[n for n, k in zip(names, known, strict=True) if k]),
        )
        if known[required].mean() < 0.8:
            # A half-labeled static: the markers it lacks are looked for all the same.
            known = known | (required & in_template)
        active &= known
    else:
        active &= in_template
    work = _Labeler(points, pieces, work_model, reference, active, o)

    # Labels that stay: a person's always, the file's in "keep" mode.
    keep = {int(Source.MANUAL), int(Source.LOCKED)} | (
        {int(Source.IMPORTED)} if mode == "keep" else set()
    )
    lookup = {n: j for j, n in enumerate(names)}
    ks = tk[pieces.f0, pieces.channel]
    for p, k in enumerate(ks.tolist()):
        if table.label[k] == UNLABELED or int(table.source[k]) not in keep:
            continue
        work.fixed[p] = True
        name = markerset.resolve(state.labels.name(int(table.label[k])))
        m = lookup.get(name, -1) if name else -1
        if m >= 0:
            work.active[m] = True
            if work.is_free(p, m):
                work.assign(p, m, 1.0)

    duration = state.n_frames / rate
    n_seeds = int(np.clip(round(duration / o.seed_every), o.min_seeds, o.max_seeds))
    seed_frames = _seed_frames(pieces, present, n_seeds)
    seed_template = template.subset(
        [n for n in template.markers if n in lookup and work.active[lookup[n]]]
    )
    # A cloud too small to be a body, or (without a static, nothing else to go on) one the
    # template fits in hardly any frame: no labels rather than made-up ones.
    crowd = float(np.median(present.sum(1))) if present.size else 0.0
    trouble = "too few markers to recognize a body" if crowd < o.min_points else ""
    seeded = 0
    if not trouble:
        seeded = _seed(work, seed_template, markerset, present, seed_frames, height, rate)
        if not given and seeded < o.min_seeded:
            trouble = "the template fits no frame of this trial: label its static first"
    if trouble:
        for p in np.flatnonzero((work.label >= 0) & ~work.fixed).tolist():
            work.release(p)
        ghosts = np.zeros(len(pieces), dtype=np.int8)
    else:
        if not given:
            work.set_model(model_from_trajectories(work.pos, markerset, "this trial"))
            work.active &= work.model.known_mask | np.isin(
                np.arange(len(names)), work.label[work.label >= 0]
            )
        work.learn()
        work.propagate()
        for _ in range(3):
            if not work.verify():
                break
            work.propagate()
        ghosts = work.ghost_classes()
    look_alike = _look_alike(work.reference, work.arm, work.loose)
    doubtful = {j for pair in look_alike for j in pair}
    for p in np.flatnonzero((work.label >= 0) & ~work.fixed).tolist():
        if int(work.label[p]) in doubtful:
            work.conf[p] = min(float(work.conf[p]), 0.4)

    channel, f0, f1, label, conf, ghost = [], [], [], [], [], []
    for p in range(len(pieces)):
        if work.fixed[p] or (work.label[p] < 0 and ghosts[p] == Ghost.NONE):
            continue
        m = int(work.label[p])
        channel.append(int(pieces.channel[p]))
        f0.append(int(pieces.f0[p]))
        f1.append(int(pieces.f1[p]))
        label.append(names[m] if m >= 0 else "")
        conf.append(round(float(work.conf[p]), 3) if m >= 0 else 0.0)
        ghost.append(0 if m >= 0 else int(ghosts[p]))
    labeled_names = sorted(
        {names[int(m)] for m in work.label[work.label >= 0].tolist()}, key=names.index
    )
    command = ApplyLabels(
        channel=tuple(channel),
        f0=tuple(f0),
        f1=tuple(f1),
        label=tuple(label),
        conf=tuple(conf),
        ghost=tuple(ghost),
        replace=mode == "relabel",
        description=f"Auto-label ({len(labeled_names)} markers)",
        engine=f"{ENGINE}; seeds from the {template.source} template; model from {work.model.source}",
    )
    report = _report(work, pieces, ghosts, names, seed_frames, seeded, given, mode, started, rate)
    if trouble:
        report["warnings"].insert(0, trouble)
    swappable = [
        f"{names[a]}/{names[b]}" for a, b in look_alike
        if names[a] in report["coverage"] and names[b] in report["coverage"]
    ]  # fmt: skip
    if swappable:
        report["warnings"].append(
            f"{', '.join(swappable)} cannot be told apart reliably: check that they are not swapped"
        )
    return DynamicResult(command, report, pieces, work.label.copy())


def _report(
    work: _Labeler,
    pieces: Pieces,
    ghosts: NDArray[np.int8],
    names: list[str],
    seed_frames: list[int],
    seeded: int,
    given: bool,
    mode: Mode,
    started: float,
    rate: float,
) -> dict[str, Any]:
    labels = work.label_matrix()
    n_frames = labels.shape[0]
    counts = np.bincount(labels[labels >= 0], minlength=len(names))
    coverage = {
        names[m]: round(float(counts[m]) / n_frames, 3) for m in np.flatnonzero(counts).tolist()
    }
    leftover = (work.label < 0) & ~work.fixed
    left_samples = int(pieces.length[leftover & (ghosts == Ghost.NONE)].sum())
    ghost_counts = Counter(Ghost(int(g)).name.lower() for g in ghosts[leftover] if g)
    uncertain = sorted(
        {
            names[int(work.label[p])]
            for p in np.flatnonzero((work.label >= 0) & ~work.fixed & (work.conf < 0.5))
        },
        key=names.index,
    )
    warnings_: list[str] = []
    if not given:
        warnings_.append(
            "no labeled static of this subject: the subject model was learned from this trial"
        )
    expected = [names[m] for m in np.flatnonzero(work.active).tolist()]
    missing = [n for n in expected if n not in coverage]
    return {
        "kind": "dynamic",
        "markers": len(coverage),
        "expected": len(expected),
        "labeled": list(coverage),
        "missing": missing,
        "coverage": coverage,
        "uncertain": uncertain,
        "unlabeled_samples": left_samples,
        "ghosts": dict(ghost_counts),
        "pieces": len(pieces),
        "seed_frames": [int(f) for f in seed_frames],
        "seeded": seeded,
        "rounds": work.rounds,
        "model": work.model.source,
        "mode": mode,
        "warnings": warnings_,
        "frames": n_frames,
        "rate": rate,
        "seconds": round(time.perf_counter() - started, 3),
    }
