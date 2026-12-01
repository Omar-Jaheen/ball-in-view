"""Football structure LEARNED from tracking (in-camera frames, frames before ``end`` only).

1. Roles. For every player: his median position relative to his team centre (V3's team picture),
   turned so that "forward" points at the goal his team attacks and "left" is the team's left.
   * Goalkeeper = the player of each team whose median |x| on the pitch is largest (he stays near
     his own goal); his side tells which way the team attacks.
   * LINE (defence / midfield / attack): the 10 outfield players are split into 3 groups by their
     forward position with a tiny 1-D k-means (start at the 20/50/80 % quantiles).
   * LANE (left wing, left inside, centre, right inside, right wing): the 10 outfield players are
     ranked by their left-right position and given 2 per lane.
   The roster position is NOT used here; it is only shown next to the result as a sanity check.
2. Pair statistics (both on camera, every 3rd frame): how often together, the mean and spread of
   X - P, and how often X is left of / ahead of P (pitch coordinates, period 1 only).
   stability(X, P) = strength(P, X) / (1 + spread / 10 m)
3. Structural partners of X:
   * flank triangle: the 2 teammates in his own or a neighbouring lane and the neighbouring line,
     with the highest stability;
   * line neighbours: the nearest teammate on his left and on his right in his own line;
   * direct opponents: the 2 opponents with the highest stability x exp(-|mean offset| / 10 m).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..data import AnswerKey, CameraView
from ..v3.state import training_points

LANES = ("left wing", "left inside", "centre", "right inside", "right wing")
LINES = ("defence", "midfield", "attack")
STEP = 3
MIN_PAIR = 50  # sampled frames (5 s) together before pair statistics are trusted


@dataclass
class Role:
    slot: int
    team: str
    gk: bool
    forward: float  # median metres ahead of the team centre (towards the goal the team attacks)
    left: float  # median metres to the team's left of the team centre
    line: int  # 0 defence, 1 midfield, 2 attack; -1 goalkeeper
    lane: int  # 0 left wing ... 4 right wing; 2 for the goalkeeper

    @property
    def name(self) -> str:
        return "goalkeeper" if self.gk else f"{LINES[self.line]}, {LANES[self.lane]}"


@dataclass
class PairStats:
    together: np.ndarray  # [S, S] frames both on camera
    seen: np.ndarray  # [S]
    sx: np.ndarray  # [S, S] sum of (X - P) x      (first index X, second P)
    sy: np.ndarray
    sxx: np.ndarray
    syy: np.ndarray
    left: np.ndarray  # [S, S] frames X.y > P.y
    ahead: np.ndarray  # [S, S] frames X.x > P.x

    def mean(self, x, p):
        n = self.together[x, p]
        return (self.sx[x, p] / n, self.sy[x, p] / n) if n else (math.nan, math.nan)

    def spread(self, x, p) -> float:
        n = self.together[x, p]
        if n < 2:
            return math.inf
        mx, my = self.sx[x, p] / n, self.sy[x, p] / n
        return math.sqrt(max(self.sxx[x, p] / n - mx * mx, 0) + max(self.syy[x, p] / n - my * my, 0))

    def strength(self, p, x) -> float:
        return float(self.together[x, p] / self.seen[x]) if self.seen[x] else 0.0

    def stability(self, x, p) -> float:
        if self.together[x, p] < MIN_PAIR:
            return 0.0
        return self.strength(p, x) / (1.0 + self.spread(x, p) / 10.0)

    # order: how often X is left of / ahead of P, and how often anybody is (typical)
    def p_order(self, x, p, axis: str, positive: bool) -> float | None:
        n = self.together[x, p]
        if n < MIN_PAIR:
            return None
        k = (self.left if axis == "y" else self.ahead)[x, p]
        q = (k + 1.0) / (n + 2.0)
        return q if positive else 1.0 - q

    def typical_order(self, p, axis: str, positive: bool) -> float:
        arr = self.left if axis == "y" else self.ahead
        k = arr[:, p].sum() - arr[p, p]
        n = self.together[:, p].sum() - self.together[p, p]
        q = (k + 1.0) / (n + 2.0)
        return q if positive else 1.0 - q


@dataclass
class Structure:
    roles: list[Role]
    pairs: PairStats
    partners: dict  # slot -> {"flank": [...], "line": [...], "opponents": [...]}
    attack_dir: dict  # team -> +1 (attacks +x) or -1
    teams: list[str]
    all_partners: dict = field(default_factory=dict)  # slot -> set of structural partner slots

    def is_partner(self, x: int, p: int) -> bool:
        return p in self.all_partners.get(x, set())


def _kmeans_1d(v: np.ndarray, k: int = 3, iters: int = 50) -> np.ndarray:
    centres = np.quantile(v, [0.2, 0.5, 0.8][:k])
    for _ in range(iters):
        lab = np.argmin(np.abs(v[:, None] - centres[None, :]), axis=1)
        new = np.array([v[lab == j].mean() if np.any(lab == j) else centres[j] for j in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    order = np.argsort(centres)  # 0 = most backward
    rank = np.empty(k, dtype=int)
    rank[order] = np.arange(k)
    return rank[lab]


def pair_stats(view: CameraView, key: AnswerKey, n_slots: int, end: int, step: int = STEP) -> PairStats:
    S = n_slots
    z = lambda: np.zeros((S, S))  # noqa: E731
    ps = PairStats(z(), np.zeros(S), z(), z(), z(), z(), z(), z())
    for f in range(0, end, step):
        tracks, xy, _ = view.frame(f)
        if len(tracks) == 0:
            continue
        ok = np.isfinite(xy).all(axis=1)
        s = np.array([key.slot_of(t) for t in tracks])[ok]
        xy = xy[ok]
        ps.seen[s] += 1
        if len(s) < 2:
            continue
        xi, pi = np.meshgrid(np.arange(len(s)), np.arange(len(s)), indexing="ij")
        m = xi != pi
        xi, pi = xi[m], pi[m]
        dx = xy[xi, 0] - xy[pi, 0]
        dy = xy[xi, 1] - xy[pi, 1]
        X, P = s[xi], s[pi]
        np.add.at(ps.together, (X, P), 1)
        np.add.at(ps.sx, (X, P), dx)
        np.add.at(ps.sy, (X, P), dy)
        np.add.at(ps.sxx, (X, P), dx * dx)
        np.add.at(ps.syy, (X, P), dy * dy)
        np.add.at(ps.left, (X, P), (dy > 0).astype(float))
        np.add.at(ps.ahead, (X, P), (dx > 0).astype(float))
    return ps


def learn_structure(view: CameraView, key: AnswerKey, slot_teams: list[str], gk_slots_for_team_picture: set[int], end: int) -> Structure:
    """``gk_slots_for_team_picture`` is only passed on to V3's team picture (unchanged V3 code); roles never read it."""
    S = len(slot_teams)
    pts = training_points(view, key, slot_teams, gk_slots_for_team_picture, end)
    ok = np.isfinite(pts["cx"]) & np.isfinite(pts["x"])
    rx = pts["x"] - pts["cx"]
    ry = pts["y"] - pts["cy"]
    med_rx = np.array([np.median(rx[ok & (pts["slot"] == s)]) if np.any(ok & (pts["slot"] == s)) else 0.0 for s in range(S)])
    med_ry = np.array([np.median(ry[ok & (pts["slot"] == s)]) if np.any(ok & (pts["slot"] == s)) else 0.0 for s in range(S)])
    med_ax = np.array([np.median(pts["x"][pts["slot"] == s]) if np.any(pts["slot"] == s) else 0.0 for s in range(S)])
    roles: list[Role | None] = [None] * S
    attack = {}
    for team in sorted(set(slot_teams)):
        members = [s for s in range(S) if slot_teams[s] == team]
        gk = max(members, key=lambda s: abs(med_ax[s]))
        d = -1 if med_ax[gk] > 0 else 1  # keeper near +x goal -> the team attacks -x
        attack[team] = d
        roles[gk] = Role(gk, team, True, d * med_rx[gk], d * med_ry[gk], -1, 2)
        out = [s for s in members if s != gk]
        fwd = np.array([d * med_rx[s] for s in out])
        lft = np.array([d * med_ry[s] for s in out])
        lines = _kmeans_1d(fwd, 3)
        order = np.argsort(-lft)  # most left first
        lanes = np.empty(len(out), dtype=int)
        for rank, i in enumerate(order):
            lanes[i] = min(rank * len(LANES) // len(out), len(LANES) - 1)
        for i, s in enumerate(out):
            roles[s] = Role(s, team, False, float(fwd[i]), float(lft[i]), int(lines[i]), int(lanes[i]))
    ps = pair_stats(view, key, S, end)
    partners, allp = {}, {}
    for x in range(S):
        rx_ = roles[x]
        mates = [p for p in range(S) if p != x and slot_teams[p] == slot_teams[x]]
        opps = [p for p in range(S) if slot_teams[p] != slot_teams[x]]
        flank = [p for p in mates if abs(roles[p].lane - rx_.lane) <= 1 and abs(roles[p].line - rx_.line) == 1]
        flank = sorted(flank, key=lambda p: -ps.stability(x, p))[:2]
        line = []
        if not rx_.gk:
            same = [p for p in mates if roles[p].line == rx_.line and not roles[p].gk]
            lefts = [p for p in same if roles[p].left > rx_.left]
            rights = [p for p in same if roles[p].left < rx_.left]
            if lefts:
                line.append(min(lefts, key=lambda p: roles[p].left - rx_.left))
            if rights:
                line.append(min(rights, key=lambda p: rx_.left - roles[p].left))

        def duel(p):
            mx, my = ps.mean(x, p)
            if not math.isfinite(mx):
                return 0.0
            return ps.stability(x, p) * math.exp(-math.hypot(mx, my) / 10.0)

        opp = sorted(opps, key=lambda p: -duel(p))[:2]
        partners[x] = {"flank": flank, "line": line, "opponents": opp}
        allp[x] = set(flank) | set(line) | set(opp)
    return Structure([r for r in roles], ps, partners, attack, list(slot_teams), allp)
