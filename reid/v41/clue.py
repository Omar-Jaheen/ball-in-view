"""V4.1's clue: V4's offset partner maps, but only the 5 on-screen players nearest to the entry vote.

For candidate X, voter P (P != X, seen together at least MIN_TOGETHER sampled frames):
    weight w = (strength(P, X) if use_strength else 1) * exp(-distance(P, entry) / 20 m)
    vote     = log(ratio of X's map seen from P, at the square entry - P)      (as in V4)
    clue(X)  = sum(w * vote) / sum(w)                                          (0 if nobody votes)
A voter "points at" the candidate he gives the highest vote (needs votes for 2+ candidates).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..v4.partner import MIN_TOGETHER, PartnerModel
from .core import ClueInfo, nearest

N_VOTERS = 5
N_AGREE = 3
DIST_SCALE = 20.0


@dataclass(frozen=True)
class Clue41Cfg:
    use_strength: bool = True


def clue41(ev, pm: PartnerModel, cfg: Clue41Cfg) -> ClueInfo:
    voters = nearest(ev.partners, ev.entry_xy, k=N_VOTERS)
    clue, rows = {}, []
    votes_by_voter = {p: {} for _, p, _, _ in voters}
    for c in ev.candidates:
        num = den = 0.0
        for d, p, px, py in voters:
            if p == c.slot or pm.together[p, c.slot] < MIN_TOGETHER:
                continue
            w = (pm.strength(p, c.slot) if cfg.use_strength else 1.0) * math.exp(-d / DIST_SCALE)
            if w <= 1e-9:
                continue
            v = pm.log_ratio(p, c.slot, ev.entry_xy[0] - px, ev.entry_xy[1] - py)
            votes_by_voter[p][c.slot] = v
            rows.append({"voter": p, "cand": c.slot, "d": d, "w": w, "vote": v, "dx": ev.entry_xy[0] - px, "dy": ev.entry_xy[1] - py})
            num += w * v
            den += w
        clue[c.slot] = num / den if den > 0 else 0.0
    points = []
    for d, p, _, _ in voters[:N_AGREE]:
        vs = votes_by_voter[p]
        points.append(max(vs, key=lambda s: (vs[s], -s)) if len(vs) >= 2 else None)
    return ClueInfo(clue, points, rows)
