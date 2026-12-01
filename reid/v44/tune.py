"""Validation tuning for V4.4, V4.4 + empty slot and the four "V4.3 + one fix" ablations.

Same rules as before: validation re-entries only (maps from frames [0, 60%)), each re-entry on its
own (no group step); best top-1, ties broken by the mean log-probability of the truth.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from ..v41.core import GATE_S
from ..v41.tune import ValidationSet

SMALL_U = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
BIG_U = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
U_HALF = (2.0, 5.0, 15.0, 30.0)
MARGINS = (0.1, 0.25, 0.5, math.inf)
C_SLOT = (0.25, 0.5, 1.0)


@dataclass
class Arrays:
    clue: np.ndarray  # [E, C]
    has: np.ndarray  # [E, C] bool
    agree: np.ndarray  # [E]
    slot: np.ndarray  # [E, C]
    slot_ok: np.ndarray  # [E, C] bool


def arrays(vs: ValidationSet, fn) -> Arrays:
    E, C = vs.ls3.shape
    a = Arrays(np.zeros((E, C)), np.zeros((E, C), bool), np.zeros(E), np.zeros((E, C)), np.zeros((E, C), bool))
    for i, ev in enumerate(vs.events):
        if len(ev.candidates) < 2:
            continue
        info = fn(ev)
        a.agree[i] = info.agree
        for j, s in enumerate(vs.slots[i]):
            a.clue[i, j] = info.clue.get(s, 0.0)
            a.has[i, j] = s in getattr(info, "has", info.clue.keys())
            if s in getattr(info, "slot", {}):
                a.slot[i, j] = info.slot[s]
                a.slot_ok[i, j] = True
    return a


def event_facts(vs: ValidationSet):
    ls = np.where(np.isfinite(vs.ls3), vs.ls3, -1e9)
    fav = np.argmax(ls, axis=1)
    fav_away = vs.away[np.arange(len(fav)), fav]
    srt = np.sort(ls, axis=1)
    gap = srt[:, -1] - srt[:, -2] if ls.shape[1] >= 2 else np.full(len(fav), np.inf)
    return fav_away, gap


def _centre(x, mask):
    n = mask.sum(axis=1, keepdims=True)
    mean = np.divide((x * mask).sum(axis=1, keepdims=True), n, out=np.zeros_like(n, dtype=float), where=n > 0)
    return np.where(mask, x - mean, 0.0)


def score(vs, A: Arrays, facts, u_max, u_half, center=True, event_gate=True, margin=math.inf, c_slot=0.0):
    fav_away, gap = facts
    t = np.where(np.isfinite(vs.away), vs.away, 1e9)
    x = np.maximum(t - GATE_S, 0.0)
    u = np.where(t < GATE_S, 0.0, u_max * x / (x + u_half)) if u_max else np.zeros_like(t)
    active = np.ones(len(gap), bool)
    if event_gate:
        active &= fav_away >= GATE_S
    if math.isfinite(margin):
        active &= gap <= margin
    clue = _centre(A.clue, A.has) if center else A.clue
    add = A.agree[:, None] * clue
    if c_slot:
        add = add + c_slot * _centre(A.slot, A.slot_ok)
    s = vs.ls3 + active[:, None] * u * add
    pick = np.where(vs.qm >= 0, vs.qm, np.argmax(s, axis=1))
    top1 = float(np.mean(pick == vs.truth))
    m = s.max(axis=1, keepdims=True)
    ln = s - (m + np.log(np.sum(np.exp(s - m), axis=1, keepdims=True)))
    ll = float(np.mean(np.maximum(ln[np.arange(len(vs.truth)), vs.truth], -50.0)))
    return top1, ll


def search(vs, cfg_arrays: list, facts, label: str, u_grid, flags: dict, margins=(math.inf,), c_slots=(0.0,)):
    """cfg_arrays: [(cfg description dict, Arrays)]."""
    rows = []
    for desc, A in cfg_arrays:
        for u_max, u_half, m, cs in itertools.product(u_grid, U_HALF, margins, c_slots):
            t1, ll = score(vs, A, facts, u_max, u_half, margin=m, c_slot=cs, **flags)
            rows.append({"version": label, **desc, "u_max": u_max, "u_half": u_half, "margin": m, "c_slot": cs, "top1": t1, "loglik": ll})
    best = max(rows, key=lambda r: (round(r["top1"], 9), r["loglik"]))
    return best, rows
