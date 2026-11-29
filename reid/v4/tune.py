"""Tune the partner clue on VALIDATION only (same split as V2/V3).

Heatmaps and the partner model come from frames [0, 60%); the validation re-entries are in
[60%, 70%). The replay stops at 70 %, so the test part is never read. V3's own settings are kept
as they were (V4 = V3 + partner). Each event is scored on its own (no group step), like V2/V3's
tuning; selection = top-1, ties broken by the mean log-probability of the truth.

Searches:
* "V4"   partners from both teams (defined in advance as the main V4);
* "team" teammates only;  "opp" opponents only;
* "free" everything together (validation's free pick).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from ..data import AnswerKey, CameraView
from ..model import Grid, train_heatmaps
from ..v2.tune import validation_frames
from ..v3.model import V3Params, v3_log_score
from ..v3.replay import train_models
from .partner import WHO, PartnerCfg, PartnerModel, log_clue, train_partners
from .replay import V4Params, replay_v4

GRID_CFG = {"cell": (5.0, 10.0), "dist": (10.0, 20.0, math.inf), "who": WHO, "mix": (1.0, 0.5)}
GRID_U = {"u_max": (0.0, 0.1, 0.25, 0.5, 1.0, 2.0), "u_half": (2.0, 15.0, 60.0)}


@dataclass
class ValidationV4:
    ls3: np.ndarray  # [E, C] V3 log score (-inf padding)
    away: np.ndarray  # [E, C]
    clue: dict  # PartnerCfg -> [E, C] log clue
    qm: np.ndarray  # [E] index of the quick-match pick, -1 if none
    truth: np.ndarray  # [E]
    n_events: int
    build_end: int
    valid_end: int


def build_validation_v4(view: CameraView, key: AnswerKey, slot_teams: list[str], gk_slots: set[int], p3: V3Params) -> ValidationV4:
    build_end, valid_end = validation_frames(view.n_frames)
    abs_models = {c: train_heatmaps(view, key, len(slot_teams), build_end, Grid(c)) for c in {5.0, p3.cell}}
    models = train_models(view, key, slot_teams, gk_slots, build_end, {("abs", 5.0), (p3.variant, p3.cell)}, abs_models)
    pms: dict[float, PartnerModel] = {c: train_partners(view, key, slot_teams, build_end, c) for c in GRID_CFG["cell"]}
    res = replay_v4(view, key, slot_teams, gk_slots, build_end, models, None, V4Params(p3), end=valid_end, group=False).results
    E = len(res)
    C = max((len(r.event.candidates) for r in res), default=1)
    ls3 = np.full((E, C), -np.inf)
    away = np.full((E, C), np.inf)
    qm = np.full(E, -1)
    truth = np.zeros(E, dtype=int)
    cfgs = [PartnerCfg(*v) for v in itertools.product(*GRID_CFG.values())]
    clue = {c: np.zeros((E, C)) for c in cfgs}
    for i, r in enumerate(res):
        ev = r.event
        for j, c in enumerate(ev.candidates):
            ls3[i, j] = v3_log_score(c, ev, models, p3)
            away[i, j] = c.time_away(ev.t)
            if c.slot == r.truth:
                truth[i] = j
            if r.decided and r.ranking and c.slot == r.ranking[0][0]:
                qm[i] = j
            for cfg in cfgs:
                clue[cfg][i, j] = log_clue(pms[cfg.cell], c.slot, c.team, ev.entry_xy, ev.partners, cfg)
    return ValidationV4(ls3, away, clue, qm, truth, E, build_end, valid_end)


def evaluate_v4(vs: ValidationV4, cfg: PartnerCfg, u_max: float, u_half: float) -> tuple[float, float]:
    t = np.where(np.isfinite(vs.away), vs.away, 1e9)
    u = u_max * t / (t + u_half) if u_max else np.zeros_like(t)
    s = vs.ls3 + u * vs.clue[cfg]
    pick = np.where(vs.qm >= 0, vs.qm, np.argmax(s, axis=1))
    if not vs.n_events:
        return 0.0, 0.0
    top1 = float(np.mean(pick == vs.truth))
    m = s.max(axis=1, keepdims=True)
    ln = s - (m + np.log(np.sum(np.exp(s - m), axis=1, keepdims=True)))
    ll = float(np.mean(np.maximum(ln[np.arange(vs.n_events), vs.truth], -50.0)))
    return top1, ll


def tune_v4(vs: ValidationV4, p3: V3Params) -> dict:
    rows = []
    for cfg in vs.clue:
        for u_max, u_half in itertools.product(*GRID_U.values()):
            if u_max == 0 and (u_half != GRID_U["u_half"][0] or cfg != next(iter(vs.clue))):
                continue  # u = 0 is V3 whatever the rest: keep one row
            top1, ll = evaluate_v4(vs, cfg, u_max, u_half)
            rows.append({"cell": cfg.cell, "dist": cfg.dist, "who": cfg.who, "mix": cfg.mix, "u_max": u_max, "u_half": u_half, "top1": top1, "loglik": ll})

    def best(filter_):
        cand = [r for r in rows if filter_(r)]
        b = max(cand, key=lambda r: (round(r["top1"], 9), r["loglik"]))
        return V4Params(p3, b["u_max"], b["u_half"], PartnerCfg(b["cell"], b["dist"], b["who"], b["mix"])), b

    out = {"rows": rows, "v3_top1": next(r["top1"] for r in rows if r["u_max"] == 0)}
    out["v4"], out["v4_row"] = best(lambda r: r["who"] == "both" and r["u_max"] > 0)
    out["team"], out["team_row"] = best(lambda r: r["who"] == "team" and r["u_max"] > 0)
    out["opp"], out["opp_row"] = best(lambda r: r["who"] == "opp" and r["u_max"] > 0)
    out["free"], out["free_row"] = best(lambda r: True)
    return out
