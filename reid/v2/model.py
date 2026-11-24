"""V2 scoring: distance first, heatmap as a helper; a better quick match; group entries.

One line per formula:

* reach radius      r(t)      = a + speed * t              (how far he could jog in t seconds)
* closeness         c(d, t)   = exp(-0.5 * (d / r(t))^2)   (Gaussian: 1 at his exit point, ~0 far beyond r)
* heatmap weight    w(t)      = w_max * t / (t + t_half)   (0 just after leaving, -> w_max after long absences)
* score             s         = c(d, t) * heat_prob ^ w(t)
* quick match       fits if t <= T and d <= min(3 + speed * t, 25); 1+ fits -> the closest exit wins
* group entries     Hungarian assignment on -log(score), so no name is used twice
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np

from ..model import QM_BASE_M, QM_CAP_M, Candidate, HeatmapModel, Ranking, _rank

SCORE_FLOOR = 1e-300  # keeps log() finite in the assignment


@dataclass(frozen=True)
class V2Params:
    speed: float = 3.0  # m/s, realistic jogging speed (V1 used 8)
    a: float = 3.0  # m, radius at zero time away
    w_max: float = 1.0  # heatmap weight for very long absences
    t_half: float = 15.0  # s, time away at which the heatmap gets half of w_max
    cell: float = 5.0  # m, heatmap cell size
    T: float = 3.0  # s, quick-match time limit

    def as_dict(self) -> dict:
        return asdict(self)


def reach_radius(time_away: float, p: V2Params) -> float:
    return p.a + p.speed * max(time_away, 0.0)


def log_closeness(c: Candidate, entry_xy, t: float, p: V2Params) -> float:
    d = c.distance(entry_xy)
    if not math.isfinite(d):
        return -0.5 * 9.0  # never seen by the camera: as if 3 radii away
    r = reach_radius(c.time_away(t), p)
    return -0.5 * (d / r) ** 2


def closeness(c: Candidate, entry_xy, t: float, p: V2Params) -> float:
    return math.exp(log_closeness(c, entry_xy, t, p))


def heat_weight(time_away: float, p: V2Params) -> float:
    if not math.isfinite(time_away):
        return p.w_max
    t = max(time_away, 0.0)
    return p.w_max * t / (t + p.t_half) if (t + p.t_half) > 0 else 0.0


def v2_log_score(c: Candidate, entry_xy, t: float, model: HeatmapModel, p: V2Params) -> float:
    """log s = log closeness + w(t) * log heat_prob (computed in logs so far-away players never underflow)."""
    w = heat_weight(c.time_away(t), p)
    return log_closeness(c, entry_xy, t, p) + w * math.log(model.prob_at(c.slot, entry_xy))


def v2_score(c: Candidate, entry_xy, t: float, model: HeatmapModel, p: V2Params) -> float:
    return math.exp(v2_log_score(c, entry_xy, t, model, p))


def softmax_rank(log_scores: dict[int, float]) -> Ranking:
    """Turn log scores into probabilities that add up to 1, best first."""
    if not log_scores:
        return []
    top = max(log_scores.values())
    return _rank({s: math.exp(v - top) for s, v in log_scores.items()})


def predict_v2_score(entry_xy, t: float, candidates: list[Candidate], model: HeatmapModel, p: V2Params) -> Ranking:
    """Fix 1 on its own: rank every candidate by the V2 score."""
    return softmax_rank({c.slot: v2_log_score(c, entry_xy, t, model, p) for c in candidates})


# --------------------------------------------------------------------------- fix 2: quick match


def qm_radius_v2(time_away: float, speed: float) -> float:
    return min(QM_BASE_M + speed * time_away, QM_CAP_M)


def quick_match_v2_fits(entry_xy, t: float, candidates: list[Candidate], T: float, speed: float) -> list[Candidate]:
    fits = []
    for c in candidates:
        away = c.time_away(t)
        if away <= T and c.distance(entry_xy) <= qm_radius_v2(away, speed):
            fits.append(c)
    return fits


def quick_match_v2(entry_xy, t: float, candidates: list[Candidate], T: float, speed: float) -> int | None:
    """V1's rule with a realistic speed; if 2+ fit, the closest exit point wins (no model)."""
    fits = quick_match_v2_fits(entry_xy, t, candidates, T, speed)
    if not fits:
        return None
    return min(fits, key=lambda c: (c.distance(entry_xy), c.slot)).slot


def with_pick_first(pick: int, rest: Ranking) -> Ranking:
    """Put the quick-match pick first; the rest keep their order (tiny probabilities)."""
    return [(pick, 1.0)] + [(s, q * 1e-6) for s, q in rest if s != pick]


# --------------------------------------------------------------------------- fix 3: groups


def assign_group(score_rows: list[dict[int, float]]) -> list[int | None]:
    """Name a group of newcomers together.

    ``score_rows[i]`` maps candidate slot -> score for newcomer i (all rows share the same
    candidates). Solves the assignment that maximises the product of scores (= minimises the
    sum of -log score), so no name is used twice. A newcomer left without a name (more
    newcomers than candidates) gets None.
    """
    from scipy.optimize import linear_sum_assignment

    slots = sorted({s for row in score_rows for s in row})
    if not slots or not score_rows:
        return [None] * len(score_rows)
    cost = np.empty((len(score_rows), len(slots)))
    for i, row in enumerate(score_rows):
        for j, s in enumerate(slots):
            cost[i, j] = -math.log(max(row.get(s, 0.0), SCORE_FLOOR))
    rows, cols = linear_sum_assignment(cost)
    out: list[int | None] = [None] * len(score_rows)
    for i, j in zip(rows, cols):
        out[i] = slots[j]
    return out
