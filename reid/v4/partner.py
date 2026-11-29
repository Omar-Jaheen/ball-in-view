"""The partner model.

Training (labelled frames [0, end) only, in-camera positions only): for every ordered pair (P, X) of
players who are on camera at the same moment we count
* together[P, X]  how many (sampled) frames both are on camera, and
* offsets[P, X]   a 2D histogram of X's position minus P's position (cells of ``cell`` metres),
  lightly smoothed. Teammates and opponents alike.

At a re-entry, the partner clue for candidate X is a weighted geometric mean, over the players P
on screen right now (with the system's names), of

    ratio(P, X) = P(offset = entry - P | P, X) / (1 / number of cells)

i.e. "how much more likely than chance is X to stand at the entry point, given where P is".
With ``mix`` < 1 the ratio is blended with 1 (no information): mix * ratio + (1 - mix).
Weight of P = strength(P, X) * exp(-distance(P, entry) / dist), with strength = the share of X's
on-camera frames where P is also on camera. Pairs seen together fewer than MIN_TOGETHER frames are
ignored. No useful partner on screen -> log clue 0 (clue = 1, neutral).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..data import AnswerKey, CameraView

OFFSET_HALF_X = 60.0  # metres of offset covered along the pitch (+-)
OFFSET_HALF_Y = 45.0  # across the pitch (+-)
SAMPLE_STEP = 3  # use every 3rd frame (10 per second) for counting
MIN_TOGETHER = 50  # sampled frames (5 s) together before a pair is used
ALPHA = 0.5  # add-a-little count per cell
WHO = ("both", "team", "opp")


@dataclass(frozen=True)
class PartnerCfg:
    cell: float = 5.0  # m
    dist: float = 20.0  # m, how fast a partner's weight drops with his distance to the entry (inf = no drop)
    who: str = "both"  # which partners count: both teams, teammates only, opponents only
    mix: float = 1.0  # 1 = raw ratio; 0.5 = half ratio, half "no information" (one unlikely partner can't veto)


@dataclass
class PartnerModel:
    cell: float
    nx: int
    ny: int
    counts: np.ndarray  # [S, S, nx, ny] smoothed counts of X - P offsets (P = first index)
    together: np.ndarray  # [S, S]
    seen: np.ndarray  # [S] sampled frames on camera
    teams: list[str]

    def cell_of(self, dx, dy):
        ix = np.clip(np.floor((np.asarray(dx, float) + OFFSET_HALF_X) / self.cell), 0, self.nx - 1).astype(int)
        iy = np.clip(np.floor((np.asarray(dy, float) + OFFSET_HALF_Y) / self.cell), 0, self.ny - 1).astype(int)
        return ix, iy

    def prob_map(self, p: int, x: int) -> np.ndarray:
        c = self.counts[p, x] + ALPHA
        return c / c.sum()

    def log_ratio(self, p: int, x: int, dx: float, dy: float, mix: float = 1.0) -> float:
        ix, iy = self.cell_of(dx, dy)
        c = self.counts[p, x]
        prob = (c[int(ix), int(iy)] + ALPHA) / (c.sum() + ALPHA * c.size)
        return math.log(mix * prob * c.size + (1.0 - mix))

    def strength(self, p: int, x: int) -> float:
        return float(self.together[p, x] / self.seen[x]) if self.seen[x] > 0 else 0.0


def _blur(a: np.ndarray) -> np.ndarray:
    """[1 2 1] x [1 2 1] / 16 smoothing over the last two axes (edges padded)."""
    k = np.array([1.0, 2.0, 1.0]) / 4.0
    for axis in (-2, -1):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (1, 1)
        b = np.pad(a, pad, mode="edge")
        n = a.shape[axis]
        sl = lambda s: tuple(slice(s, s + n) if d == (a.ndim + axis) % a.ndim else slice(None) for d in range(a.ndim))  # noqa: E731
        a = k[0] * b[sl(0)] + k[1] * b[sl(1)] + k[2] * b[sl(2)]
    return a


def train_partners(view: CameraView, key: AnswerKey, slot_teams: list[str], end: int, cell: float, step: int = SAMPLE_STEP) -> PartnerModel:
    """Count pairs and offsets over frames [0, end) (every ``step``-th frame), in-camera players only."""
    S = len(slot_teams)
    nx = int(math.ceil(2 * OFFSET_HALF_X / cell))
    ny = int(math.ceil(2 * OFFSET_HALF_Y / cell))
    counts = np.zeros((S, S, nx, ny))
    together = np.zeros((S, S))
    seen = np.zeros(S)
    model = PartnerModel(cell, nx, ny, counts, together, seen, list(slot_teams))
    for f in range(0, end, step):
        tracks, xy, _ = view.frame(f)
        if len(tracks) == 0:
            continue
        slots = np.array([key.slot_of(t) for t in tracks])
        ok = np.isfinite(xy).all(axis=1)
        slots, xy = slots[ok], xy[ok]
        seen[slots] += 1
        if len(slots) < 2:
            continue
        p, x = np.meshgrid(np.arange(len(slots)), np.arange(len(slots)), indexing="ij")
        mask = p != x
        p, x = p[mask], x[mask]
        sp, sx = slots[p], slots[x]
        together[sp, sx] += 1
        ix, iy = model.cell_of(xy[x, 0] - xy[p, 0], xy[x, 1] - xy[p, 1])
        np.add.at(counts, (sp, sx, ix, iy), 1.0)
    model.counts = _blur(counts)
    return model


def log_clue(model: PartnerModel, cand: int, cand_team: str, entry_xy, partners, cfg: PartnerCfg) -> float:
    """Weighted mean of log ratios over on-screen partners; 0 (= neutral clue 1) when none is useful.

    ``partners``: (slot, x, y) of the players on screen right now, named by the system.
    """
    num = den = 0.0
    for p, px, py in partners:
        if p is None or p == cand:
            continue
        same = model.teams[p] == cand_team
        if (cfg.who == "team" and not same) or (cfg.who == "opp" and same):
            continue
        if model.together[p, cand] < MIN_TOGETHER:
            continue
        d = math.hypot(entry_xy[0] - px, entry_xy[1] - py)
        w = model.strength(p, cand) * (1.0 if not math.isfinite(cfg.dist) else math.exp(-d / cfg.dist))
        if w <= 1e-9:
            continue
        num += w * model.log_ratio(p, cand, entry_xy[0] - px, entry_xy[1] - py, cfg.mix)
        den += w
    return num / den if den > 0 else 0.0
