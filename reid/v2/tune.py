"""Fair tuning: choose V2's settings on VALIDATION re-entries only.

Frames [0, 60%) build the heatmaps; re-entries in frames [60%, 70%) are the validation
("practice") events. The test part (70%-100%) is never read: the replay stops at 70%.

The score for each setting is V2's top-1 accuracy on the validation events (quick match
with closest-fit, then the V2 score; one event at a time). Ties are broken by the
average log-probability V2 gives the true player (higher = more confident when right).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from ..data import AnswerKey, CameraView, split_frame
from ..model import QM_BASE_M, QM_CAP_M, Grid, HeatmapModel, train_heatmaps
from ..replay import empty_predict, replay
from .model import V2Params

BUILD_FRACTION = 0.60
VALID_FRACTION = 0.70

GRID = {
    "speed": (1.5, 2.0, 2.5, 3.0, 4.0, 5.0),
    "a": (1.0, 2.0, 3.0, 5.0),
    "w_max": (0.0, 0.25, 0.5, 1.0, 2.0, 4.0),
    "t_half": (2.0, 5.0, 15.0, 30.0, 60.0),
    "cell": (5.0, 10.0),
    "T": (2.0, 3.0, 5.0),
}


@dataclass
class ValidationSet:
    """Validation events as padded arrays [events, candidates]."""

    dist: np.ndarray  # metres from exit point to entry point (inf if never seen)
    away: np.ndarray  # seconds away (inf if never seen)
    log_heat: dict[float, np.ndarray]  # cell -> log heatmap prob at the entry cell
    valid: np.ndarray  # bool, real candidate (not padding)
    truth: np.ndarray  # index of the true player in each row
    n_events: int
    build_end: int
    valid_end: int


def validation_frames(n_frames: int) -> tuple[int, int]:
    return split_frame(n_frames, BUILD_FRACTION), split_frame(n_frames, VALID_FRACTION)


def build_validation(view: CameraView, key: AnswerKey, slot_teams: list[str], cells=GRID["cell"]) -> ValidationSet:
    build_end, valid_end = validation_frames(view.n_frames)
    models: dict[float, HeatmapModel] = {
        c: train_heatmaps(view, key, len(slot_teams), build_end, Grid(c)) for c in cells
    }
    results = replay(view, key, slot_teams, build_end, empty_predict, end=valid_end)
    E = len(results)
    C = max((len(r.event.candidates) for r in results), default=1)
    dist = np.full((E, C), np.inf)
    away = np.full((E, C), np.inf)
    valid = np.zeros((E, C), dtype=bool)
    truth = np.zeros(E, dtype=np.int64)
    log_heat = {c: np.zeros((E, C)) for c in cells}
    for i, r in enumerate(results):
        ev = r.event
        for j, cand in enumerate(ev.candidates):
            dist[i, j] = cand.distance(ev.entry_xy)
            away[i, j] = cand.time_away(ev.t)
            valid[i, j] = True
            for c in cells:
                log_heat[c][i, j] = math.log(models[c].prob_at(cand.slot, ev.entry_xy))
            if cand.slot == r.truth:
                truth[i] = j
    return ValidationSet(dist, away, log_heat, valid, truth, E, build_end, valid_end)


def evaluate_setting(vs: ValidationSet, p: V2Params) -> tuple[float, float, float]:
    """(top-1 accuracy, mean log-prob of the truth, share decided by the quick match)."""
    d, t, ok = vs.dist, vs.away, vs.valid
    rows = np.arange(vs.n_events)
    with np.errstate(invalid="ignore"):
        # Quick match (fix 2): fits if t <= T and d <= min(3 + speed*t, 25); closest fit wins.
        radius_qm = np.minimum(QM_BASE_M + p.speed * t, QM_CAP_M)
        fits = ok & (t <= p.T) & (d <= radius_qm)
        any_fit = fits.any(axis=1)
        qm_pick = np.argmin(np.where(fits, d, np.inf), axis=1)
        # V2 score (fix 1), in logs.
        r = p.a + p.speed * np.where(np.isfinite(t), t, 0.0)
        log_close = np.where(np.isfinite(d), -0.5 * (d / r) ** 2, -4.5)
        tt = np.where(np.isfinite(t), t, 1e9)
        w = p.w_max * tt / (tt + p.t_half) if p.t_half > 0 else np.full_like(tt, p.w_max)
        log_s = np.where(ok, log_close + w * vs.log_heat[p.cell], -np.inf)
    model_pick = np.argmax(log_s, axis=1)
    pick = np.where(any_fit, qm_pick, model_pick)
    top1 = float(np.mean(pick == vs.truth)) if vs.n_events else 0.0
    m = log_s.max(axis=1, keepdims=True)
    log_norm = log_s - (m + np.log(np.sum(np.exp(log_s - m), axis=1, keepdims=True)))
    loglik = float(np.mean(np.maximum(log_norm[rows, vs.truth], -50.0))) if vs.n_events else 0.0
    return top1, loglik, float(np.mean(any_fit)) if vs.n_events else 0.0


def grid_search(vs: ValidationSet, grid: dict = GRID) -> tuple[V2Params, list[dict]]:
    names = list(grid)
    rows = []
    for values in itertools.product(*(grid[n] for n in names)):
        p = V2Params(**dict(zip(names, values)))
        top1, loglik, decided = evaluate_setting(vs, p)
        rows.append({**p.as_dict(), "top1": top1, "loglik": loglik, "qm_decided": decided})
    best = max(rows, key=lambda r: (round(r["top1"], 9), r["loglik"]))
    return V2Params(**{n: best[n] for n in names}), rows
