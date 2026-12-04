"""Detector v2 cache: the detector's clue tables (reid/detector/cache.py, unchanged) plus what E10 needs, per check.

For each check and team, for each window L (past samples only):
  E10a[L]   [n players, n names]  line/lane score of every name (formation.e10a)
  O_left[L], O_ahead[L], O_cnt[L]  [n, n]  share of common samples with player i left of / ahead of player k
                                   (team's attacking direction), and how many samples they share
E10b depends on the names shown at the moment (an injected wrong name changes it), so it is computed in the trial
from these observed orders (detect2.py), not cached.
"""

from __future__ import annotations

import numpy as np

from ..detector.cache import CHECK_S, EVIDENCE, SCORED, WARM_S, WINDOWS, Check, TeamCheck, _TruthEngine
from ..recheck.engine import Method
from ..v43.clue import in_box
from .formation import e10a, observed_line_lane


class _Eng(_TruthEngine):
    def __init__(self, ctx, method, ev_from):
        super().__init__(ctx, method, ev_from)
        self.centre_at = {}

    def snapshot(self, t, xy, now, centres):
        self.centre_at[round(t, 4)] = dict(centres)
        for k in [k for k in self.centre_at if k < t - 15.0]:
            del self.centre_at[k]
        super().snapshot(t, xy, now, centres)


def build2(ctx, F, e8_min=3.0, e9="r8", e9_zone="here", windows=WINDOWS, log=print):
    view = ctx.view
    m = Method("detector", w=tuple((k, 1.0) for k in ("e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9")), r2=True,
               e8_min=e8_min, e9=e9, e9_zone=e9_zone)
    t0 = float(view.time_s[ctx.start])
    eng = _Eng(ctx, m, t0 - WARM_S)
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
            crowd = np.array([in_box(x, y) or int((np.hypot(allxy[:, 0] - x, allxy[:, 1] - y) <= 15.0).sum()) - 1 >= 4 for x, y in xyv])
            tc = TeamCheck(trs, names, np.array([names.index(eng.core.info[tr].truth) for tr in trs]), xyv, crowd)
            tc.E10a, tc.O_left, tc.O_ahead, tc.O_cnt = {}, {}, {}, {}
            d = F.attack[team]
            for L in windows:
                # ---- the detector's clue table (identical code to reid/detector/cache.py)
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
                # ---- E10: positions over the window (past samples only)
                smp = [{round(s[0], 4): (s[1], s[2]) for s in eng.core.info[tr].samples if t - L - 1e-6 <= s[0] <= t + 1e-6} for tr in trs]
                A = np.zeros((len(trs), len(names)))
                for i in range(len(trs)):
                    rel = [(d * (x - eng.centre_at[ts][team][0]), d * (y - eng.centre_at[ts][team][1]))
                           for ts, (x, y) in smp[i].items() if ts in eng.centre_at and eng.centre_at[ts].get(team) is not None]
                    if rel:
                        li, la = observed_line_lane(F, team, float(np.mean([r[0] for r in rel])), float(np.mean([r[1] for r in rel])))
                        A[i] = e10a(F, names, li, la)
                A = A - A.mean(axis=1, keepdims=True)
                n = len(trs)
                Ol, Oa, Oc = np.full((n, n), 0.5), np.full((n, n), 0.5), np.zeros((n, n))
                for i in range(n):
                    for k in range(n):
                        if i == k:
                            continue
                        common = [ts for ts in smp[i] if ts in smp[k]]
                        if not common:
                            continue
                        dl = np.array([d * (smp[i][ts][1] - smp[k][ts][1]) for ts in common])
                        da = np.array([d * (smp[i][ts][0] - smp[k][ts][0]) for ts in common])
                        Ol[i, k], Oa[i, k], Oc[i, k] = float((dl > 0).mean()), float((da > 0).mean()), len(common)
                tc.E10a[L], tc.O_left[L], tc.O_ahead[L], tc.O_cnt[L] = A, Ol, Oa, Oc
            T[team] = tc
        ex = np.array([[np.nan, np.nan] if cs.exit_xy[s] is None else cs.exit_xy[s] for s in range(cs.n_slots)], dtype=float)
        out.append(Check(t, T, ex, {n for n in cs.active.values() if n is not None}))
    log(f"{ctx.part}: {len(out)} checks cached (with E10)")
    return out
