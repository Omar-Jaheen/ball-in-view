"""The V4.3 clue, and the V4.2-based ablations, in one function.

For candidate X at a re-entry:
* VOTERS
    mode "structural": X's structural partners on screen within ``dist`` m of the entry (V4.3);
    mode "nearest":    V4.2's voters, the nearest 5 on-screen players within R of the entry.
* each voter P gives  vote = a * log(company lift of P around X in the entry zone)      (V4.2's table)
                           + b * order vote
  order vote = log(P(X's observed side of P | X, P) / P(anybody's side of P))  across (y) and along (x),
  an axis is skipped when the entry is within ORDER_MARGIN m of P on it.
* clue(X) = crowd_factor * weighted mean of the votes (weight exp(-d / 20 m)); 0 if nobody votes.
* crowd: the entry is "crowded" if it is inside a penalty area (when ``crowd_box``) or at least
  ``crowd_n`` on-screen players are within 15 m. Crowded -> factor ``crowd_factor``, else 1.
* agreement: the 3 voters nearest to the entry (over all candidates' voters) point at their highest
  vote. "nearest" mode needs votes for 2+ candidates (exactly V4.2); "structural" mode also lets a
  voter who is a partner of only one candidate point at him when his vote is positive.
With a=1, b=0, crowd_factor=1 and mode "nearest", this is exactly V4.2's clue.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..v41.core import ClueInfo, nearest
from ..v42.company import Clue42Cfg, CompanyModel
from .structure import Structure

ORDER_MARGIN = 2.0
CROWD_RADIUS = 15.0
BOX_X = 52.5 - 16.5
BOX_Y = 20.16


@dataclass(frozen=True)
class Clue43Cfg:
    mode: str = "structural"
    dist: float = 30.0
    a: float = 1.0
    b: float = 0.0
    crowd_factor: float = 1.0
    crowd_n: float = math.inf
    crowd_box: bool = True
    company: Clue42Cfg = Clue42Cfg((9, 4), 20.0, 50.0, 100.0, True)


def in_box(x: float, y: float) -> bool:
    return abs(x) > BOX_X and abs(y) < BOX_Y


def crowd_count(ev) -> int:
    return sum(1 for _, px, py in ev.partners if math.hypot(ev.entry_xy[0] - px, ev.entry_xy[1] - py) <= CROWD_RADIUS)


def is_crowded(ev, cfg: Clue43Cfg) -> bool:
    return (cfg.crowd_box and in_box(*ev.entry_xy)) or crowd_count(ev) >= cfg.crowd_n


def order_vote(st: Structure, x: int, p: int, px: float, py: float, entry) -> float | None:
    v, used = 0.0, False
    for axis, delta in (("y", entry[1] - py), ("x", entry[0] - px)):
        if abs(delta) < ORDER_MARGIN:
            continue
        q = st.pairs.p_order(x, p, axis, delta > 0)
        if q is None:
            continue
        v += math.log(q / st.pairs.typical_order(p, axis, delta > 0))
        used = True
    return v if used else None


def clue43(ev, st: Structure, cm: CompanyModel, cfg: Clue43Cfg) -> ClueInfo:
    cc = cfg.company
    z = cm.zone(*ev.entry_xy)
    crowded = cfg.crowd_factor != 1.0 and is_crowded(ev, cfg)
    cf = cfg.crowd_factor if crowded else 1.0
    if cfg.mode == "nearest":
        shared = nearest(ev.partners, ev.entry_xy, k=5, radius=cc.radius)
    else:
        on = nearest(ev.partners, ev.entry_xy, radius=cfg.dist)
    clue, rows, by_voter = {}, [], {}
    for c in ev.candidates:
        x = c.slot
        voters = shared if cfg.mode == "nearest" else [v for v in on if st.is_partner(x, v[1])]
        company_ok = cm.N[z, x] >= cc.min_n
        if cfg.mode == "nearest" and not company_ok and cfg.b == 0:
            clue[x] = 0.0  # exactly V4.2
            continue
        num = den = 0.0
        for d, p, px, py in voters:
            if p == x:
                continue
            vote, parts = 0.0, {}
            if cfg.a and company_ok:
                lift = cm.lift(z, x, p, cc.alpha)
                if lift is not None and lift > 0:
                    parts["company"] = math.log(lift)
                    parts["lift"] = lift
                    vote += cfg.a * parts["company"]
            if cfg.b:
                ov = order_vote(st, x, p, px, py, ev.entry_xy)
                if ov is not None:
                    parts["order"] = ov
                    vote += cfg.b * ov
            if "company" not in parts and "order" not in parts:
                continue
            w = math.exp(-d / 20.0) if cc.dist_weight else 1.0
            by_voter.setdefault(p, {})[x] = vote
            rows.append({"voter": p, "cand": x, "d": d, "w": w, "vote": vote, **parts})
            num += w * vote
            den += w
        clue[x] = cf * (num / den) if den > 0 else 0.0
    if cfg.mode == "nearest":
        order3 = [p for _, p, _, _ in shared[:3]]
    else:
        union = sorted({(d, p) for d, p, _, _ in on if p in by_voter})
        order3 = [p for _, p in union[:3]]
    points = []
    for p in order3:
        vs = by_voter.get(p, {})
        if len(vs) >= 2:
            points.append(max(vs, key=lambda s: (vs[s], -s)))
        elif len(vs) == 1 and cfg.mode == "structural" and next(iter(vs.values())) > 0:
            points.append(next(iter(vs)))
        else:
            points.append(None)
    info = ClueInfo(clue, points, rows)
    info.crowded = crowded
    info.crowd_factor = cf
    return info
