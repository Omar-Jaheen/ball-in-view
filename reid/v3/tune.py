"""Fair tuning of V3's new settings on VALIDATION re-entries only (same split as V2).

Frames [0, 60%) build the heatmaps; re-entries in frames [60%, 70%) are the validation events.
The walk stops at 70%, so the test part is never read.

V2's own settings (speed, a, T) stay as V2's tuning chose them. Three searches, each scored by
top-1 on validation (one event at a time, like V2's tuning), ties broken by the mean log-probability
of the truth:

* V2 + fix A: t_cap and the velocity window; heatmap as V2.
* V2 + fix B: the best relative heatmap variant, with cell size, w_max and t_half; t_cap = 0.
* V3:         fix B's variant, then t_cap, window, cell, w_max and t_half together.
* free pick:  everything together, absolute heatmap allowed (reported as an extra row).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from ..data import AnswerKey, CameraView
from ..model import QM_BASE_M, QM_CAP_M, Grid, train_heatmaps
from ..v2.model import V2Params
from ..v2.tune import validation_frames
from .model import HALF_LENGTH, HALF_WIDTH, VARIANTS, V3Params, model_xy
from .replay import collect_groups, train_models
from .state import WINDOWS

GRID_A = {"t_cap": (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0), "window": WINDOWS}
GRID_B = {
    "variant": VARIANTS,
    "cell": (3.0, 5.0, 10.0),
    "w_max": (0.0, 0.25, 0.5, 1.0, 2.0, 4.0),
    "t_half": (2.0, 5.0, 15.0, 30.0, 60.0),
}


@dataclass
class ValidationSetV3:
    """Validation events as padded arrays [events, candidates]."""

    entry: np.ndarray  # [E, 2]
    exit_xy: np.ndarray  # [E, C, 2], NaN if never seen
    vel: dict[float, np.ndarray]  # window -> [E, C, 2]
    away: np.ndarray  # [E, C], inf if never seen
    log_heat: dict[tuple[str, float], np.ndarray]  # (variant, cell) -> [E, C]
    valid: np.ndarray  # [E, C]
    truth: np.ndarray  # [E]
    slots: np.ndarray  # [E, C]
    n_events: int
    build_end: int
    valid_end: int


def build_validation_v3(view: CameraView, key: AnswerKey, slot_teams: list[str], gk_slots: set[int], cells=GRID_B["cell"]) -> ValidationSetV3:
    build_end, valid_end = validation_frames(view.n_frames)
    wanted = {(v, c) for v in VARIANTS for c in cells}
    abs_models = {c: train_heatmaps(view, key, len(slot_teams), build_end, Grid(c)) for c in cells}
    models = train_models(view, key, slot_teams, gk_slots, build_end, wanted, abs_models)
    groups = collect_groups(view, key, slot_teams, gk_slots, build_end, end=valid_end)
    events = [(ev, tr) for g in groups for ev, tr in zip(g.events, g.truths)]
    E = len(events)
    C = max((len(ev.candidates) for ev, _ in events), default=1)
    entry = np.zeros((E, 2))
    exit_xy = np.full((E, C, 2), np.nan)
    vel = {w: np.zeros((E, C, 2)) for w in WINDOWS}
    away = np.full((E, C), np.inf)
    valid = np.zeros((E, C), dtype=bool)
    truth = np.zeros(E, dtype=np.int64)
    slots = np.full((E, C), -1, dtype=np.int64)
    log_heat = {k: np.zeros((E, C)) for k in wanted}
    for i, (ev, tr) in enumerate(events):
        entry[i] = ev.entry_xy
        for j, c in enumerate(ev.candidates):
            valid[i, j] = True
            slots[i, j] = c.slot
            if c.exit_xy is not None:
                exit_xy[i, j] = c.exit_xy
                away[i, j] = c.time_away(ev.t)
            for w in WINDOWS:
                vel[w][i, j] = c.velocity(w)
            for (variant, cell), m in models.items():
                log_heat[(variant, cell)][i, j] = math.log(m.prob_at(c.slot, model_xy(ev.entry_xy, ev.centres.get(c.team), variant)))
            if c.slot == tr:
                truth[i] = j
    return ValidationSetV3(entry, exit_xy, vel, away, log_heat, valid, truth, slots, E, build_end, valid_end)


def evaluate_setting_v3(vs: ValidationSetV3, p: V3Params) -> tuple[float, float, float]:
    """(top-1, mean log-prob of the truth, share decided by the quick match). Vectorised V3 rule."""
    t, ok = vs.away, vs.valid
    seen = np.isfinite(t)
    tt = np.where(seen, t, 0.0)
    if p.t_cap > 0:
        tau = p.t_cap * (1.0 - np.exp(-tt / p.t_cap))
    else:
        tau = np.zeros_like(tt)
    v = vs.vel[p.window]
    shifted = np.stack(
        [
            np.clip(vs.exit_xy[..., 0] + v[..., 0] * tau, -HALF_LENGTH, HALF_LENGTH),
            np.clip(vs.exit_xy[..., 1] + v[..., 1] * tau, -HALF_WIDTH, HALF_WIDTH),
        ],
        axis=-1,
    )
    moved = (tau > 0)[..., None] & ((v[..., 0] != 0) | (v[..., 1] != 0))[..., None]
    point = np.where(moved, shifted, vs.exit_xy)
    d = np.hypot(vs.entry[:, None, 0] - point[..., 0], vs.entry[:, None, 1] - point[..., 1])
    d = np.where(seen, d, np.inf)
    with np.errstate(invalid="ignore"):
        fits = ok & (t <= p.T) & (d <= np.minimum(QM_BASE_M + p.speed * t, QM_CAP_M))
        any_fit = fits.any(axis=1)
        qm_pick = np.argmin(np.where(fits, d, np.inf), axis=1)
        r = p.a + p.speed * tt
        log_close = np.where(seen, -0.5 * (d / r) ** 2, -4.5)
        tw = np.where(seen, t, 1e9)
        w = p.w_max * tw / (tw + p.t_half) if p.t_half > 0 else np.full_like(tw, p.w_max)
        log_s = np.where(ok, log_close + w * vs.log_heat[(p.variant, p.cell)], -np.inf)
    pick = np.where(any_fit, qm_pick, np.argmax(log_s, axis=1))
    if not vs.n_events:
        return 0.0, 0.0, 0.0
    top1 = float(np.mean(pick == vs.truth))
    m = log_s.max(axis=1, keepdims=True)
    log_norm = log_s - (m + np.log(np.sum(np.exp(log_s - m), axis=1, keepdims=True)))
    loglik = float(np.mean(np.maximum(log_norm[np.arange(vs.n_events), vs.truth], -50.0)))
    return top1, loglik, float(np.mean(any_fit))


def _search(vs, base: V3Params, grid: dict, stage: str) -> tuple[V3Params, list[dict]]:
    names = list(grid)
    rows = []
    for values in itertools.product(*(grid[n] for n in names)):
        p = V3Params(**{**base.as_dict(), **dict(zip(names, values))})
        top1, loglik, decided = evaluate_setting_v3(vs, p)
        rows.append({"stage": stage, **p.as_dict(), "top1": top1, "loglik": loglik, "qm_decided": decided})
    best = max(rows, key=lambda r: (round(r["top1"], 9), r["loglik"]))
    return V3Params(**{k: best[k] for k in V3Params().as_dict()}), rows


def tune_v3(vs: ValidationSetV3, v2: V2Params) -> dict:
    """The searches. Returns the chosen settings and every row tried.

    * "A":    fix A alone (absolute heatmap as V2).
    * "B_all": all three heatmap variants, t_cap = 0 (shows which variant validation prefers).
    * "B":    fix B switched on: the best RELATIVE variant (rel_xy or rel_x) with its own heatmap settings.
    * "V3":   both fixes on: B's variant, with t_cap, window, cell, w_max, t_half tuned together.
    * "free": every variant and every new setting together (validation's free pick; may switch fix B off).
    """
    base = V3Params.from_v2(v2)
    v2_top1, _, _ = evaluate_setting_v3(vs, base)
    pa, rows_a = _search(vs, base, GRID_A, "A")
    _, rows_ball = _search(vs, base, GRID_B, "B_all")
    pb, rows_b = _search(vs, base, {**GRID_B, "variant": ("rel_xy", "rel_x")}, "B")
    heat = {k: v for k, v in GRID_B.items() if k != "variant"}
    p3, rows_3 = _search(vs, V3Params(**{**base.as_dict(), "variant": pb.variant}), {**GRID_A, **heat}, "V3")
    pf, rows_f = _search(vs, base, {**GRID_A, **GRID_B}, "free")
    return {
        "v2": base,
        "v2_top1": v2_top1,
        "A": pa,
        "B": pb,
        "V3": p3,
        "free": pf,
        "rows": rows_a + rows_ball + rows_b + rows_3 + rows_f,
    }
