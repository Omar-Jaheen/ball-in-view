"""The clues of every on-screen player for every team name, once per second, with TRUE names.

The detector never changes a name: it only flags and proposes. So the evidence can be computed once per check
with the true names (names at every entry are the truth), and every trial only changes the name each affected
player is checked against. Limitation (said in the report): the other players' clues see the true names around
them, not the injected wrong name.

At a check at time t, a player's clues use his samples in [t - L, t] only (never later frames), for L in WINDOWS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..recheck.engine import Engine, Method
from ..v43.clue import in_box

EVIDENCE = ("e2", "e3", "e4", "e6", "e7", "e8", "e9")  # E1 and E5 only work at a re-entry: not used here
SCORED = ("e2", "e3", "e4", "e6", "e8", "e9")  # E7 is a filter (impossible names), not a score
WINDOWS = (3.0, 5.0, 10.0)
CHECK_S = 1.0
WARM_S = 120.0  # s of evidence before the part (the state itself runs from frame 0)
CROWD_R, CROWD_N = 15.0, 4


@dataclass
class TeamCheck:
    trs: list  # on-screen tracks of the team
    names: list  # every name (slot) of the team
    truth: np.ndarray  # index into names of each track's true name
    xy: np.ndarray  # [n, 2]
    crowded: np.ndarray  # [n] bool
    P: dict = field(default_factory=dict)  # L -> [n, n_names, len(SCORED)] centred evidence (0 = no value)
    imp: dict = field(default_factory=dict)  # L -> [n, n_names] bool: impossible by E7 (keeper far from his area)


@dataclass
class Check:
    t: float
    teams: dict  # team -> TeamCheck
    exit_xy: np.ndarray  # [S, 2] last position of every name (nan if never seen), for type-B "nearby"
    on_names: set  # names on screen


class _TruthEngine(Engine):
    """Names at every entry are the truth; evidence snapshots only from ``ev_from`` on (speed)."""

    def __init__(self, ctx, method, ev_from):
        super().__init__(ctx, method)
        self.ev_from = ev_from
        self.measure_from = math.inf

    def name_newcomers(self, f, t, new, xy, teams, now, centres):
        super().name_newcomers(f, t, new, xy, teams, now, centres)
        self.due_r1, self.keep2 = [], {}
        return {tr: self.ctx.key.slot_of(tr) for tr in new}

    def snapshot(self, t, xy, now, centres):
        if t < self.ev_from:
            for tr in [tr for tr in self.cs.active if tr in now]:
                inf = self.core.info.get(tr)
                if inf is not None:
                    _, x, y = self.cs.hist[tr][-1]
                    inf.samples.append((t, x, y))
                    while inf.samples and inf.samples[0][0] < t - 15.0:
                        inf.samples.popleft()
            return
        super().snapshot(t, xy, now, centres)

    def recheck(self, t):
        return  # the detector is evaluated separately; nothing is changed here


def build(ctx, e8_min=3.0, e9="r8", e9_zone="here", windows=WINDOWS, log=print) -> list[Check]:
    """One Check per second of the part [ctx.start, ctx.end)."""
    view = ctx.view
    m = Method("detector", w=tuple((k, 1.0) for k in ("e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9")), r2=True,
               e8_min=e8_min, e9=e9, e9_zone=e9_zone)
    t0 = float(view.time_s[ctx.start])
    eng = _TruthEngine(ctx, m, t0 - WARM_S)
    allowed = set(EVIDENCE)
    ones = {k: 1.0 for k in EVIDENCE}
    out = []
    next_t = t0
    for f in range(ctx.end):
        tracks, xy, teams = view.frame(f)
        t = float(view.time_s[f])
        eng.step(f, t, tracks, xy, teams, {int(tr): i for i, tr in enumerate(tracks)})
        if t < next_t or f % 5 != 0:
            continue
        next_t += CHECK_S
        cs = eng.cs
        pos = {tr: (cs.hist[tr][-1][1], cs.hist[tr][-1][2]) for tr in cs.active}
        allxy = np.array(list(pos.values())) if pos else np.zeros((0, 2))
        T = {}
        for team in ctx.teams:
            names = [s for s in range(cs.n_slots) if ctx.slot_teams[s] == team]
            trs = [tr for tr, n in cs.active.items() if n is not None and tr in eng.core.info and eng.core.info[tr].team == team
                   and eng.core.info[tr].snaps]
            if not trs:
                continue
            xyv = np.array([pos[tr] for tr in trs])
            crowd = np.array([in_box(x, y) or int((np.hypot(allxy[:, 0] - x, allxy[:, 1] - y) <= CROWD_R).sum()) - 1 >= CROWD_N for x, y in xyv])
            tc = TeamCheck(trs, names, np.array([names.index(eng.core.info[tr].truth) for tr in trs]), xyv, crowd)
            for L in windows:
                P = np.zeros((len(trs), len(names), len(SCORED)))
                imp = np.zeros((len(trs), len(names)), dtype=bool)
                for i, tr in enumerate(trs):
                    sc = eng.scores(tr, names, t - L, t, allowed, w=ones)
                    for j, s in enumerate(names):
                        if s not in sc:
                            imp[i, j] = True
                            continue
                        for k, v in sc[s][1].items():
                            if k in SCORED:
                                P[i, j, SCORED.index(k)] = v
                tc.P[L], tc.imp[L] = P, imp
            T[team] = tc
        ex = np.array([[np.nan, np.nan] if cs.exit_xy[s] is None else cs.exit_xy[s] for s in range(cs.n_slots)], dtype=float)
        out.append(Check(t, T, ex, {n for n in cs.active.values() if n is not None}))
    log(f"{ctx.part}: {len(out)} checks cached")
    return out
