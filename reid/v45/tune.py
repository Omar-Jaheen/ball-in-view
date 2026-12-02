"""Validation tuning for the four additions (maps from frames [0, 60%), re-entries in [60%, 70%)).

V4.4 is fixed at its chosen settings; one addition at a time is added on top. Additions 2-4 are
scored per re-entry (no group step), like V2-V4.4's tuning; addition 1 lives inside the group
naming, so it is scored on the whole validation part with the group step. Selection = top-1,
ties broken by the mean log-probability of the truth (addition 1: by the smaller weight).
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from ..v3.model import v3_log_score
from ..v41.core import GATE_S
from ..v41.tune import ValidationSet
from ..v44.tune import _centre
from .model import G_HALF, Add45, assign_group45, gk_clue, mem_clue, tslot_clue

GRIDS = {
    "group": {"c_group": (0.0, 0.5, 1.0, 2.0, 4.0), "lt_dt": (1.0, 2.0, 3.0), "lt_d": (10.0, 15.0, 20.0)},
    "mem": {"c_mem": (0.0, 0.1, 0.25, 0.5, 1.0), "mem_sigma": (5.0, 10.0, 15.0), "mem_partner": (1.0, 2.0), "mem_margin": (0.5, math.inf)},
    "tslot": {"c_tslot": (0.0, 0.05, 0.1, 0.25, 0.5), "tslot_spread": (3.0, 5.0, 8.0), "tslot_min_away": (15.0, 20.0, 30.0), "tslot_margin": (0.5, math.inf)},
    "gk": {"c_gk": (0.0, 0.5, 1.0, 2.0, 4.0), "gk_margin": (5.0, 10.0, 15.0), "gk_gap": (0.5, math.inf)},
}
CLUE = {"mem": ("c_mem", "mem_margin"), "tslot": ("c_tslot", "tslot_margin"), "gk": ("c_gk", "gk_gap")}


def build_set45(log, models, p3) -> ValidationSet:
    """Same as reid/v41/tune.py build_set, from a replay45 run (so events carry their departure memory)."""
    res = log.results
    E = len(res)
    C = max(len(r.event.candidates) for r in res)
    ls3 = np.full((E, C), -np.inf)
    away = np.full((E, C), np.inf)
    qm = np.full(E, -1)
    truth = np.zeros(E, dtype=int)
    slots = []
    for i, r in enumerate(res):
        ev = r.event
        slots.append([c.slot for c in ev.candidates])
        for j, c in enumerate(ev.candidates):
            ls3[i, j] = v3_log_score(c, ev, models, p3)
            away[i, j] = c.time_away(ev.t)
            if c.slot == r.truth:
                truth[i] = j
            if r.decided and r.ranking and c.slot == r.ranking[0][0]:
                qm[i] = j
    return ValidationSet([r.event for r in res], ls3, away, slots, qm, truth)


def v44_scores(vs, A, facts, ch) -> np.ndarray:
    """V4.4's log scores per re-entry and candidate (same maths as reid/v44/tune.py score)."""
    fav_away, gap = facts
    t = np.where(np.isfinite(vs.away), vs.away, 1e9)
    x = np.maximum(t - GATE_S, 0.0)
    u = np.where(t < GATE_S, 0.0, ch["u_max"] * x / (x + ch["u_half"]))
    active = (fav_away >= GATE_S) & (gap <= ch["margin"])
    return vs.ls3 + active[:, None] * u * A.agree[:, None] * _centre(A.clue, A.has)


def clue_arrays(vs, fn) -> tuple[np.ndarray, np.ndarray]:
    E, C = vs.ls3.shape
    clue, has = np.zeros((E, C)), np.zeros((E, C), bool)
    for i, ev in enumerate(vs.events):
        if len(ev.candidates) < 2:
            continue
        d, h = fn(ev)
        for j, s in enumerate(vs.slots[i]):
            if s in h:
                clue[i, j] = d[s]
                has[i, j] = True
    return clue, has


def evaluate(vs, s: np.ndarray) -> tuple[float, float]:
    pick = np.where(vs.qm >= 0, vs.qm, np.argmax(s, axis=1))
    top1 = float(np.mean(pick == vs.truth))
    m = s.max(axis=1, keepdims=True)
    ln = s - (m + np.log(np.sum(np.exp(s - m), axis=1, keepdims=True)))
    ll = float(np.mean(np.maximum(ln[np.arange(len(vs.truth)), vs.truth], -50.0)))
    return top1, ll


def with_extra(vs, s44, facts, clue, has, w, margin):
    fav_away, gap = facts
    t = np.where(np.isfinite(vs.away), vs.away, 1e9)
    x = np.maximum(t - GATE_S, 0.0)
    g = np.where(t < GATE_S, 0.0, x / (x + G_HALF))
    active = (fav_away >= GATE_S) & (gap <= margin)
    return s44 + active[:, None] * w * g * _centre(clue, has)


def tune_clue(name, vs, s44, facts, ctx) -> tuple[dict, list]:
    grid = GRIDS[name]
    wk, mk = CLUE[name]
    shape_keys = [k for k in grid if k not in (wk, mk)]
    rows = []
    for shape in itertools.product(*(grid[k] for k in shape_keys)):
        p = dict(zip(shape_keys, shape))
        if name == "mem":
            fn = lambda ev, p=p: mem_clue(ev, ctx, p["mem_sigma"], p["mem_partner"])  # noqa: E731
        elif name == "tslot":
            fn = lambda ev, p=p: tslot_clue(ev, ctx, p["tslot_spread"], p["tslot_min_away"])  # noqa: E731
        else:
            fn = lambda ev, p=p: gk_clue(ev, ctx, p["gk_margin"])  # noqa: E731
        clue, has = clue_arrays(vs, fn)
        for w, mg in itertools.product(grid[wk], grid[mk]):
            t1, ll = evaluate(vs, with_extra(vs, s44, facts, clue, has, w, mg))
            rows.append({"addition": name, **p, wk: w, mk: mg, "top1": t1, "loglik": ll})
    best = max(rows, key=lambda r: (round(r["top1"], 9), r["loglik"], -r[wk]))
    return best, rows


def tune_group(log44, results44) -> tuple[dict, list]:
    """Addition 1 on the whole validation part: re-run only the joint naming of each group entry."""
    grid = GRIDS["group"]
    in_group = {ev.track for g in log44.groups for ev in g.events}
    base_right = sum(r.correct for r in results44 if r.event.track not in in_group)
    n = len(results44)
    rows = []
    for c, dt, d in itertools.product(grid["c_group"], grid["lt_dt"], grid["lt_d"]):
        add = Add45(c_group=c, lt_dt=dt, lt_d=d)
        right = base_right
        for g in log44.groups:
            picks = assign_group45(g.rankings, g.cands, g.fixed, add)
            right += sum(pk == tr if pk is not None else r[0][0] == tr for pk, tr, r in zip(picks, g.truths, g.rankings))
        rows.append({"addition": "group", "c_group": c, "lt_dt": dt, "lt_d": d, "top1": right / n, "loglik": 0.0})
    best = max(rows, key=lambda r: (round(r["top1"], 9), -r["c_group"], -r["lt_dt"], -r["lt_d"]))
    return best, rows
