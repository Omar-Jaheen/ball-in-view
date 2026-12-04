"""Detector v2: the detector's methods (reid/detector/detect.py, unchanged) with the E10 formation clue added.

Score of player i for name X = sum_k w_k * clue_k (as before) + w10 * [E10a(i, X) + E10b(i, X | the other players'
CURRENT names)]. E10b is recomputed at every check from the names shown then, so an injected wrong name changes it.
D2's swap check also compares the order of the two players with each other under "keep" and under "swap".
Without E10 (w10 = 0) every function gives exactly the old detector's answer.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..detector.cache import EVIDENCE, SCORED
from ..detector.detect import CONDS, IMPOSSIBLE, LEN, SEEDS, Stateful, choose, fa_rate, starts, summarise
from .formation import e10b_unary, pair_term

EXP = {}  # threshold -> (E_left, E_ahead); set by set_formation


def set_formation(F, thresholds):
    EXP.clear()
    for thr in thresholds:
        EXP[thr] = F.expected(thr)


@dataclass(frozen=True)
class Config2:
    method: str = "D3"
    L: float = 5.0
    margin: float = 32.0
    N: int = 1
    w: tuple = (("e2", 1.0), ("e3", 0.0), ("e4", 0.0), ("e6", 0.0), ("e7", 1.0), ("e8", 0.0), ("e9", 0.0))
    w10: float = 0.0
    thr: float = 0.8
    name: str = ""

    @property
    def wvec(self):
        d = dict(self.w)
        return np.array([d.get(k, 0.0) for k in SCORED])

    @property
    def gk_on(self):
        return dict(self.w).get("e7", 0.0) > 0

    def label(self):
        s = f"{self.method} L={self.L:g} margin={self.margin:g}"
        if self.method == "D4":
            s += f" N={self.N}"
        if self.w10:
            s += f" E10 weight {self.w10:g} (stable >= {self.thr:g})"
        return s


def team_scores2(tc, cfg: Config2, cur) -> np.ndarray:
    S = tc.P[cfg.L] @ cfg.wvec
    if cfg.w10:
        El, Ea = EXP[cfg.thr]
        b = e10b_unary(tc.O_left[cfg.L], tc.O_ahead[cfg.L], tc.O_cnt[cfg.L], El, Ea, tc.names, cur)
        b = b - b.mean(axis=1, keepdims=True)
        S = S + cfg.w10 * (tc.E10a[cfg.L] + b)
    if cfg.gk_on:
        S = np.where(tc.imp[cfg.L], IMPOSSIBLE, S)
    return S


def raw_flags2(S, cur, cfg: Config2, tc=None) -> np.ndarray:
    n = len(cur)
    out = np.full(n, -1)
    ar = np.arange(n)
    if cfg.method == "D1":
        best = S.argmax(axis=1)
        gain = S[ar, best] - S[ar, cur]
        out[gain > cfg.margin] = best[gain > cfg.margin]
    elif cfg.method == "D2":
        bestg = np.full(n, cfg.margin)
        if cfg.w10:
            El, Ea = EXP[cfg.thr]
            Ol, Oa, Oc = tc.O_left[cfg.L], tc.O_ahead[cfg.L], tc.O_cnt[cfg.L]
            nm = tc.names
        for i in range(n):
            for k in range(i + 1, n):
                g = S[i, cur[k]] + S[k, cur[i]] - S[i, cur[i]] - S[k, cur[k]]
                if cfg.w10:
                    # the order of i and k with EACH OTHER under the swapped names. (Under the kept names it is already in
                    # S[i, cur_i] and S[k, cur_k]; under the swap, S skips it because each would carry the other's name.)
                    X, Y = nm[cur[i]], nm[cur[k]]
                    g += cfg.w10 * (pair_term(Ol, Oa, Oc, El, Ea, i, k, Y, X) + pair_term(Ol, Oa, Oc, El, Ea, k, i, X, Y))
                if g > bestg[i] and g > bestg[k]:
                    bestg[i] = bestg[k] = g
                    out[i], out[k] = cur[k], cur[i]
    else:  # D3 / D4
        M = S.copy()
        M[ar, cur] += cfg.margin
        r, c = linear_sum_assignment(-M)
        prop = np.full(n, -1)
        prop[r] = c
        ch = prop != cur
        out[ch] = prop[ch]
    return out


def control2(checks, cfg: Config2, detail=False):
    st = {team: Stateful(cfg) for team in ("home", "away")}
    onsets, conf_prev, raw_cache = [], {}, []
    for ci, c in enumerate(checks):
        rc = {}
        for team, tc in c.teams.items():
            S = team_scores2(tc, cfg, tc.truth)
            raw = raw_flags2(S, tc.truth, cfg, tc)
            rc[team] = raw
            conf = st[team].step(tc.trs, raw)
            for tr, p in conf.items():
                if p >= 0 and conf_prev.get(tr, -1) < 0:
                    onsets.append((ci, tr) if not detail else (ci, tr, team, int(p)))
                conf_prev[tr] = p
        raw_cache.append(rc)
    return onsets, raw_cache


def run_trial2(checks, raw_cache, cfg: Config2, si: int, err: dict, detail=False):
    team, aff = err["team"], err["aff"]
    st = {t: Stateful(cfg) for t in ("home", "away")}
    conf_prev = {}
    det_t = cor_t = None
    left = False
    fp = 0
    trace = []
    k = 0
    for k in range(1, LEN + 1):
        ci = si + k
        if ci >= len(checks):
            break
        c = checks[ci]
        tc = c.teams.get(team)
        if tc is None or any(tr not in tc.trs for tr in aff):
            left = det_t is None
            break
        cur = tc.truth.copy()
        for tr, wrong in aff.items():
            cur[tc.trs.index(tr)] = wrong
        S = team_scores2(tc, cfg, cur)
        raw = raw_flags2(S, cur, cfg, tc)
        conf = {}
        for t2, tc2 in c.teams.items():
            conf.update(st[t2].step(tc2.trs, raw if t2 == team else raw_cache[ci][t2]))
        flagged = all(conf.get(tr, -1) >= 0 for tr in aff)
        right = flagged and all(conf[tr] == tc.truth[tc.trs.index(tr)] for tr in aff)
        if det_t is None and flagged:
            det_t = k
        if cor_t is None and right:
            cor_t = k
        for tr, p in conf.items():
            if tr not in aff and p >= 0 and conf_prev.get(tr, -1) < 0:
                fp += 1
            conf_prev[tr] = p
        if detail:
            trace.append({"k": k, "t": c.t, "S": S, "cur": cur.copy(), "trs": list(tc.trs), "conf": dict(conf), "xy": tc.xy.copy(),
                          "names": list(tc.names), "truth": tc.truth.copy()})
        if det_t is not None and cor_t is not None:
            break
    res = {"start": si, "kind": err["kind"], "team": team, "slots": err["slots"], "dist": err["dist"], "crowded": err["crowded"],
           "detected": det_t, "corrected": cor_t, "left": left, "fp": fp, "checks": k}
    if detail:
        res["trace"] = trace
    return res


def run_all2(checks, cfg: Config2, seeds=SEEDS, conds=CONDS):
    onsets, raw_cache = control2(checks, cfg)
    trials = []
    for si in starts(checks):
        for cond in conds:
            for sd in seeds:
                err = choose(checks[si], cond, sd, si)
                if err is None:
                    continue
                r = run_trial2(checks, raw_cache, cfg, si, err)
                r["cond"], r["seed"] = cond, sd
                trials.append(r)
    return trials, onsets


def evaluate2(checks, cfg):
    tr, on = run_all2(checks, cfg)
    return summarise(tr, on, checks), tr, on


def with_w2(cfg, **kw):
    w = dict(cfg.w)
    w.update({k: v for k, v in kw.items() if k in EVIDENCE})
    return replace(cfg, w=tuple((k, float(w.get(k, 0.0))) for k in EVIDENCE))
