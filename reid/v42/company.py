"""V4.2's zone-company clue.

Training (labelled frames [0, end), every 3rd frame, on-camera players only):
    the pitch is cut into nx x ny big zones. For every on-camera player X in zone Z:
        N[Z, X]    += 1                              (frames X was in Z)
        C[Z, X, P] += 1 for every other on-camera P within R metres of X
    typical[Z, P] = sum_X C[Z, X, P] / sum_{X != P} N[Z, X]
                    (how often P is within R of whoever is in zone Z: P's "normal" company rate there)
    rate[Z, X, P] = (C[Z, X, P] + alpha * typical[Z, P]) / (N[Z, X] + alpha)     (shrunk towards typical)
    lift          = rate / typical      (2 = P is twice as often near X in this zone as near a typical player)

At a re-entry: Z = the entry's zone; voters = on-screen players within R of the entry (nearest 5).
    clue(X) = weighted mean over voters of log(lift[Z, X, P])     (weight exp(-d/20) or 1)
    neutral (0) if N[Z, X] < min_n, or if no voter has data.
A voter "points at" the candidate with his highest lift (needs 2+ candidates with data).
Period 1 only: teams do not change ends. For the second half the zones must be mirrored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..data import AnswerKey, CameraView
from ..v41.core import ClueInfo, nearest

HALF_L, HALF_W = 52.5, 34.0
GRIDS = ((6, 3), (4, 3), (9, 4))
RADII = (10.0, 20.0, 30.0)
STEP = 3
N_VOTERS = 5
N_AGREE = 3


@dataclass(frozen=True)
class Clue42Cfg:
    grid: tuple = (6, 3)
    radius: float = 20.0
    alpha: float = 50.0  # pseudo-frames pulling a thin rate towards "typical"
    min_n: float = 30.0  # sampled frames (3 s) of X in the zone before he gets a clue
    dist_weight: bool = True


@dataclass
class CompanyModel:
    grid: tuple
    radius: float
    N: np.ndarray  # [Z, S]
    C: np.ndarray  # [Z, S, S]  (zone, X, P)
    typical: np.ndarray  # [Z, S]

    def zone(self, x: float, y: float) -> int:
        nx, ny = self.grid
        ix = min(max(int((x + HALF_L) / (2 * HALF_L) * nx), 0), nx - 1)
        iy = min(max(int((y + HALF_W) / (2 * HALF_W) * ny), 0), ny - 1)
        return ix * ny + iy

    def rate(self, z: int, x: int, p: int, alpha: float) -> float:
        return (self.C[z, x, p] + alpha * self.typical[z, p]) / (self.N[z, x] + alpha)

    def lift(self, z: int, x: int, p: int, alpha: float) -> float | None:
        if self.typical[z, p] <= 0:
            return None
        return self.rate(z, x, p, alpha) / self.typical[z, p]


def _zones(xy: np.ndarray, grid) -> np.ndarray:
    nx, ny = grid
    ix = np.clip(((xy[:, 0] + HALF_L) / (2 * HALF_L) * nx).astype(int), 0, nx - 1)
    iy = np.clip(((xy[:, 1] + HALF_W) / (2 * HALF_W) * ny).astype(int), 0, ny - 1)
    return ix * ny + iy


def train_company(view: CameraView, key: AnswerKey, n_slots: int, end: int, grids=GRIDS, radii=RADII, step: int = STEP) -> dict:
    """One pass over frames [0, end); returns {(grid, radius): CompanyModel}."""
    S = n_slots
    N = {g: np.zeros((g[0] * g[1], S)) for g in grids}
    C = {(g, r): np.zeros((g[0] * g[1], S, S)) for g in grids for r in radii}
    for f in range(0, end, step):
        tracks, xy, _ = view.frame(f)
        if len(tracks) == 0:
            continue
        ok = np.isfinite(xy).all(axis=1)
        slots = np.array([key.slot_of(t) for t in tracks])[ok]
        xy = xy[ok]
        if len(slots) == 0:
            continue
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        np.fill_diagonal(d, np.inf)
        for g in grids:
            z = _zones(xy, g)
            np.add.at(N[g], (z, slots), 1.0)
            for r in radii:
                xi, pi = np.nonzero(d <= r)
                np.add.at(C[(g, r)], (z[xi], slots[xi], slots[pi]), 1.0)
    out = {}
    for g in grids:
        for r in radii:
            c = C[(g, r)]
            # typical[Z, P] = sum over X != P of C[Z, X, P] / sum over X != P of N[Z, X]
            num = c.sum(axis=1)  # [Z, P] (C[Z, P, P] is 0)
            den = N[g].sum(axis=1, keepdims=True) - N[g]  # [Z, P]
            typical = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
            out[(g, r)] = CompanyModel(g, r, N[g], c, typical)
    return out


def clue42(ev, cm: CompanyModel, cfg: Clue42Cfg) -> ClueInfo:
    z = cm.zone(*ev.entry_xy)
    voters = nearest(ev.partners, ev.entry_xy, k=N_VOTERS, radius=cfg.radius)
    clue, rows = {}, []
    lifts_by_voter = {p: {} for _, p, _, _ in voters}
    for c in ev.candidates:
        x = c.slot
        if cm.N[z, x] < cfg.min_n:
            clue[x] = 0.0
            continue
        num = den = 0.0
        for d, p, _, _ in voters:
            if p == x:
                continue
            lift = cm.lift(z, x, p, cfg.alpha)
            if lift is None or lift <= 0:
                continue
            w = math.exp(-d / 20.0) if cfg.dist_weight else 1.0
            v = math.log(lift)
            lifts_by_voter[p][x] = lift
            rows.append({"voter": p, "cand": x, "d": d, "w": w, "lift": lift, "vote": v, "zone": z,
                         "C": float(cm.C[z, x, p]), "N": float(cm.N[z, x]), "typical": float(cm.typical[z, p])})
            num += w * v
            den += w
        clue[x] = num / den if den > 0 else 0.0
    points = []
    for _, p, _, _ in voters[:N_AGREE]:
        ls = lifts_by_voter[p]
        points.append(max(ls, key=lambda s: (ls[s], -s)) if len(ls) >= 2 else None)
    return ClueInfo(clue, points, rows)
