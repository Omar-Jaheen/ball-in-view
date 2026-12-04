"""The wrong-name detector: methods D1-D4, injected-error trials, false alarms, tuning.

A check happens every second. For one team at one check, with the clue table P[player, name, clue] (cache.py) and
weights w: score[player, name] = sum_k w_k * P[..., k]; a name impossible by E7 (a keeper far from his area) gets
-1e6 when E7 is on.

  D1 "Does his name fit?"   flag a player if his best name beats his current name by more than the margin;
                             the proposed name is the best one.
  D2 "Swap check"           for every pair of teammates, compare keeping the names with swapping them; flag both
                             if swapping is better by more than the margin; the proposal is the swap.
  D3 "Whole team together"  re-assign all on-screen names of the team at once (Hungarian method, off-screen names
                             allowed); each player's current name gets a bonus = the margin; flag every player whose
                             name would change; the proposal is the new name.
  D4 "Be patient"           D3, but flag only when D3 has proposed the same name for N checks in a row.

A result counts only if it holds for 2 checks in a row (a flag is "confirmed" at the second check).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .cache import EVIDENCE, SCORED

CONDS = ("A_near", "A_rand", "B_near", "B_rand")
SEEDS = (0, 1, 2, 3, 4)
EVERY_S = 5.0
LEN = 60  # checks (s) per trial
NEAR_M = 10.0
CATCH_AT = (2, 5, 10, 30, 60)
N_BOOT = 2000
IMPOSSIBLE = -1e6


@dataclass(frozen=True)
class Config:
    method: str = "D1"
    L: float = 5.0
    margin: float = 2.0
    N: int = 1
    w: tuple = tuple((k, 1.0) for k in EVIDENCE)

    @property
    def wvec(self) -> np.ndarray:
        d = dict(self.w)
        return np.array([d.get(k, 0.0) for k in SCORED])

    @property
    def gk_on(self) -> bool:
        return dict(self.w).get("e7", 0.0) > 0

    def label(self):
        return f"{self.method} L={self.L:g} margin={self.margin:g}" + (f" N={self.N}" if self.method == "D4" else "")


# --------------------------------------------------------------------------- one check, one team (stateless)


def team_scores(tc, cfg: Config) -> np.ndarray:
    S = tc.P[cfg.L] @ cfg.wvec
    if cfg.gk_on:
        S = np.where(tc.imp[cfg.L], IMPOSSIBLE, S)
    return S


def raw_flags(S: np.ndarray, cur: np.ndarray, cfg: Config) -> np.ndarray:
    """Per player: the proposed name index if the method flags him at this check, else -1 (D4's patience is applied later)."""
    n = len(cur)
    out = np.full(n, -1)
    ar = np.arange(n)
    if cfg.method == "D1":
        best = S.argmax(axis=1)
        gain = S[ar, best] - S[ar, cur]
        out[gain > cfg.margin] = best[gain > cfg.margin]
    elif cfg.method == "D2":
        bestg = np.full(n, cfg.margin)
        for i in range(n):
            for k in range(i + 1, n):
                g = S[i, cur[k]] + S[k, cur[i]] - S[i, cur[i]] - S[k, cur[k]]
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


class Stateful:
    """Applies D4's patience and the "2 checks in a row" rule, per player (track id)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.same = {}  # track -> (last raw proposal, how many checks in a row)
        self.prev = {}  # track -> proposal of the method at the previous check (-1 = no flag)

    def step(self, trs, raw) -> dict:
        """track -> confirmed proposal (-1 if not confirmed)."""
        out = {}
        for tr, p in zip(trs, raw):
            if self.cfg.method == "D4":
                lp, cnt = self.same.get(tr, (-1, 0))
                cnt = cnt + 1 if (p >= 0 and p == lp) else (1 if p >= 0 else 0)
                self.same[tr] = (p, cnt)
                p = p if cnt >= self.cfg.N else -1
            q = self.prev.get(tr, -1)
            out[tr] = p if (p >= 0 and q >= 0) else -1  # flagged at this check and the one before
            self.prev[tr] = p
        for tr in [t for t in self.prev if t not in set(trs)]:
            self.prev.pop(tr, None)
            self.same.pop(tr, None)
        return out


# --------------------------------------------------------------------------- control: no error, whole screen


def control(checks, cfg: Config):
    """False alarms on the whole screen with all names true: onsets of confirmed flags (a flag on a correct name)."""
    st = {team: Stateful(cfg) for team in ("home", "away")}
    onsets, conf_prev = [], {}
    raw_cache = []
    for ci, c in enumerate(checks):
        rc = {}
        n_on = 0
        for team, tc in c.teams.items():
            S = team_scores(tc, cfg)
            raw = raw_flags(S, tc.truth, cfg)
            rc[team] = raw
            conf = st[team].step(tc.trs, raw)
            n_on += len(tc.trs)
            for tr, p in conf.items():
                if p >= 0 and conf_prev.get(tr, -1) < 0:
                    onsets.append((ci, tr))
                conf_prev[tr] = p
        raw_cache.append(rc)
    return onsets, raw_cache


def fa_rate(checks, onsets, n_boot=N_BOOT, seed=0):
    mins = max(len(checks) / 60.0, 1e-9)
    per_min = np.zeros(int(np.ceil(len(checks) / 60.0)))
    for ci, _ in onsets:
        per_min[ci // 60] += 1
    full = per_min[: len(checks) // 60] if len(checks) >= 60 else per_min
    idx = np.random.default_rng(seed).integers(0, len(full), size=(n_boot, len(full)))
    return {"per_min": round(len(onsets) / mins, 3), "ci": [round(float(np.percentile(full[idx].mean(axis=1), q)), 3) for q in (2.5, 97.5)],
            "minutes": round(mins, 1), "onsets": len(onsets)}


# --------------------------------------------------------------------------- trials


def starts(checks):
    """A new trial every 5 s (every 5th check), from 10 s into the part, as long as 60 s remain."""
    return [i for i in range(10, len(checks) - LEN, int(EVERY_S))]


def choose(c, cond, seed, si, roles=None, force=None):
    """The error made at check c (all names true there). Returns dict or None when no pair fits."""
    rng = np.random.default_rng([seed, si, CONDS.index(cond) if cond in CONDS else 9])
    cands = []
    for team, tc in c.teams.items():
        if cond.startswith("A") or (force and force[0] == "A"):
            for i in range(len(tc.trs)):
                for k in range(i + 1, len(tc.trs)):
                    d = float(np.hypot(*(tc.xy[i] - tc.xy[k])))
                    a, b = tc.names[tc.truth[i]], tc.names[tc.truth[k]]
                    if force:
                        if {a, b} == {force[1], force[2]}:
                            cands.append(("A", team, i, k, d))
                    elif cond == "A_rand" or d <= NEAR_M:
                        cands.append(("A", team, i, k, d))
        else:
            for i in range(len(tc.trs)):
                for j, y in enumerate(tc.names):
                    if y in c.on_names:
                        continue
                    d = float(np.hypot(*(tc.xy[i] - c.exit_xy[y]))) if np.isfinite(c.exit_xy[y]).all() else np.inf
                    if force:
                        if tc.names[tc.truth[i]] == force[1] and y == force[2]:
                            cands.append(("B", team, i, j, d))
                    elif cond == "B_rand" or d <= NEAR_M:
                        cands.append(("B", team, i, j, d))
    if not cands:
        return None
    kind, team, i, x, d = cands[0] if force else cands[rng.integers(len(cands))]
    tc = c.teams[team]
    if kind == "A":
        aff = {tc.trs[i]: int(tc.truth[x]), tc.trs[x]: int(tc.truth[i])}  # track -> wrong name index (swapped)
        slots = (tc.names[tc.truth[i]], tc.names[tc.truth[x]])
    else:
        aff = {tc.trs[i]: int(x)}
        slots = (tc.names[tc.truth[i]], tc.names[x])
    crowded = bool(tc.crowded[i] or (kind == "A" and tc.crowded[x]))
    return {"kind": kind, "team": team, "aff": aff, "slots": slots, "dist": d, "crowded": crowded}


def run_trial(checks, raw_cache, cfg: Config, si: int, err: dict, detail=False):
    """Check si+1 ... si+60 after the error made at check si."""
    team = err["team"]
    aff = err["aff"]
    st = {t: Stateful(cfg) for t in ("home", "away")}
    conf_prev = {}
    run_det = run_cor = 0
    det_t = cor_t = None
    left = False
    fp = 0
    trace = []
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
        S = team_scores(tc, cfg)
        raw = raw_flags(S, cur, cfg)
        conf = {}
        for t2, tc2 in c.teams.items():
            r2 = raw if t2 == team else raw_cache[ci][t2]
            conf.update(st[t2].step(tc2.trs, r2))
        flagged = all(conf.get(tr, -1) >= 0 for tr in aff)
        right = flagged and all(conf[tr] == tc.truth[tc.trs.index(tr)] for tr in aff)
        if det_t is None and flagged:
            det_t = k  # confirmed: it held at this check and the one before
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


def run_all(checks, cfg: Config, seeds=SEEDS, conds=CONDS):
    onsets, raw_cache = control(checks, cfg)
    trials = []
    for si in starts(checks):
        for cond in conds:
            for sd in seeds:
                err = choose(checks[si], cond, sd, si)
                if err is None:
                    continue
                r = run_trial(checks, raw_cache, cfg, si, err)
                r["cond"], r["seed"] = cond, sd
                trials.append(r)
    return trials, onsets


# --------------------------------------------------------------------------- summaries


def _ci(x, n_boot=N_BOOT, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [None, None]
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
    return [round(100 * float(np.percentile(x[idx].mean(axis=1), q)), 1) for q in (2.5, 97.5)]


def summarise(trials, onsets, checks):
    out = {"false_alarms": fa_rate(checks, onsets)}
    for cond in CONDS:
        T = [t for t in trials if t["cond"] == cond]
        if not T:
            out[cond] = {"n": 0}
            continue
        row = {"n": len(T), "left_pct": round(100 * np.mean([t["left"] for t in T]), 1)}
        for key in ("detected", "corrected"):
            v = np.array([np.inf if t[key] is None else t[key] for t in T], float)
            for a in CATCH_AT:
                hit = v <= a
                row[f"{key}_{a}s"] = round(100 * float(hit.mean()), 1)
                row[f"{key}_{a}s_ci"] = _ci(hit)
            fin = v[np.isfinite(v)]
            row[f"{key}_median_s"] = float(np.median(fin)) if len(fin) else None
        det = sum(t["detected"] is not None for t in T)
        fps = sum(t["fp"] for t in T)
        row["precision_pct"] = round(100 * det / (det + fps), 1) if det + fps else None
        row["missed_pct"] = round(100 * np.mean([t["detected"] is None and not t["left"] for t in T]), 1)
        row["curve"] = [round(100 * float(np.mean([t["detected"] is not None and t["detected"] <= s for t in T])), 1) for s in range(0, LEN + 1)]
        out[cond] = row
    return out


def objective(S):
    """Mean % detected within 10 s over the four error kinds (the tuning target)."""
    return float(np.mean([S[c]["detected_10s"] for c in CONDS if S[c].get("n")]))


def with_w(cfg, w: dict):
    return replace(cfg, w=tuple((k, float(w.get(k, 0.0))) for k in EVIDENCE))
