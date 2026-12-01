"""Tune V4.1 and V4.2 on VALIDATION only (maps/tables from frames [0, 60%), re-entries in [60%, 70%)).

Each re-entry is scored on its own (no group step), like V2-V4's tuning. Selection = top-1, ties
broken by the mean log-probability of the truth. V3's settings are kept.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from ..v3.model import V3Params, v3_log_score
from .core import GATE_S, GateParams, replay_clue

GRID_U = {"u_max": (0.0, 0.1, 0.25, 0.5, 1.0, 2.0), "u_half": (2.0, 5.0, 15.0, 30.0)}


@dataclass
class ValidationSet:
    events: list  # V4Event objects
    ls3: np.ndarray  # [E, C]
    away: np.ndarray  # [E, C]
    slots: list  # per event, candidate slots in column order
    qm: np.ndarray  # [E] quick-match column or -1
    truth: np.ndarray  # [E]


def build_set(view, key, teams, gk, models, p3: V3Params, start: int, end: int) -> ValidationSet:
    res = replay_clue(view, key, teams, gk, start, models, p3, None, GateParams(0.0), end=end, group=False).results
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


def clue_arrays(vs: ValidationSet, clue_fn) -> tuple[np.ndarray, np.ndarray]:
    """[E, C] log clues and [E] agreement factors for one clue configuration."""
    E, C = vs.ls3.shape
    clue = np.zeros((E, C))
    agree = np.zeros(E)
    for i, ev in enumerate(vs.events):
        if len(ev.candidates) < 2:
            continue
        info = clue_fn(ev)
        agree[i] = info.agree
        for j, s in enumerate(vs.slots[i]):
            clue[i, j] = info.clue.get(s, 0.0)
    return clue, agree


def score(vs: ValidationSet, clue: np.ndarray, agree: np.ndarray, u_max: float, u_half: float) -> tuple[float, float]:
    t = np.where(np.isfinite(vs.away), vs.away, 1e9)
    x = np.maximum(t - GATE_S, 0.0)
    u = np.where(t < GATE_S, 0.0, u_max * x / (x + u_half)) if u_max else np.zeros_like(t)
    s = vs.ls3 + u * agree[:, None] * clue
    pick = np.where(vs.qm >= 0, vs.qm, np.argmax(s, axis=1))
    top1 = float(np.mean(pick == vs.truth))
    m = s.max(axis=1, keepdims=True)
    ln = s - (m + np.log(np.sum(np.exp(s - m), axis=1, keepdims=True)))
    ll = float(np.mean(np.maximum(ln[np.arange(len(vs.truth)), vs.truth], -50.0)))
    return top1, ll


def search(vs: ValidationSet, configs: dict, label: str) -> tuple[dict, list[dict]]:
    """``configs``: name -> (cfg dict, clue_fn). Returns the best row and all rows."""
    rows = []
    for name, (cfg, fn) in configs.items():
        clue, agree = clue_arrays(vs, fn)
        for u_max, u_half in itertools.product(*GRID_U.values()):
            top1, ll = score(vs, clue, agree, u_max, u_half)
            rows.append({"version": label, **cfg, "u_max": u_max, "u_half": u_half, "top1": top1, "loglik": ll,
                         "share_full": float(np.mean(agree == 1)), "share_half": float(np.mean(agree == 0.5))})
    best = max(rows, key=lambda r: (round(r["top1"], 9), r["loglik"]))
    return best, rows
