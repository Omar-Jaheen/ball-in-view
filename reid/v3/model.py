"""V3 scoring: V2's score with two changes.

Fix A, exit direction
* velocity at exit  v         = (last position - position ``window`` seconds earlier) / that time
                                (zero if he was in the camera for less than half the window)
* run-on time       tau(t)    = t_cap * (1 - exp(-t / t_cap))   (grows with time away, levels off at t_cap)
* predicted point   P         = exit point + v * tau(t), kept inside the pitch
* the reach circle (a + speed * t) and the quick match are centred on P instead of the exit point.
  t_cap = 0 gives tau = 0, so P = exit point: exactly V2.

Fix B, teammate-relative heatmaps
* team centre C     = average of the "team picture": teammates in the camera now + the exit points
                      of teammates out of the camera (goalkeeper left out). Built in state.py.
* variant "abs"     heatmap of (x, y)                  = V2
* variant "rel_xy"  heatmap of (x - Cx, y - Cy)
* variant "rel_x"   heatmap of (x - Cx, y)             (along the pitch relative, across the pitch absolute)

Score (as V2):  s = closeness(entry, P) * heat_prob(variant) ^ w(time away)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from ..model import QM_BASE_M, QM_CAP_M, Candidate, Grid, HeatmapModel
from ..replay import Event
from ..v2.model import V2Params, heat_weight, reach_radius, softmax_rank, with_pick_first

HALF_LENGTH = 52.5
HALF_WIDTH = 34.0
VARIANTS = ("abs", "rel_xy", "rel_x")
VARIANT_LABEL = {
    "abs": "absolute (V2)",
    "rel_xy": "relative in x and y",
    "rel_x": "relative in x only",
}


@dataclass(frozen=True)
class V3Params:
    # V2's settings (kept from V2's own tuning)
    speed: float = 2.0
    a: float = 5.0
    w_max: float = 0.25
    t_half: float = 15.0
    cell: float = 5.0
    T: float = 2.0
    # fix A
    t_cap: float = 0.0  # s; 0 = no shift (V2)
    window: float = 1.0  # s of positions used for the exit velocity
    # fix B
    variant: str = "abs"  # "abs" = V2

    def as_dict(self) -> dict:
        return asdict(self)

    def v2(self) -> V2Params:
        return V2Params(speed=self.speed, a=self.a, w_max=self.w_max, t_half=self.t_half, cell=self.cell, T=self.T)

    @classmethod
    def from_v2(cls, p: V2Params, **changes) -> "V3Params":
        return cls(**{**p.as_dict(), **changes})


@dataclass(frozen=True)
class V3Candidate(Candidate):
    """A V1 candidate plus his velocity when he left: ((window, vx, vy), ...)."""

    exit_v: tuple = ()

    def velocity(self, window: float) -> tuple[float, float]:
        for w, vx, vy in self.exit_v:
            if abs(w - window) < 1e-9:
                return vx, vy
        return 0.0, 0.0


@dataclass
class V3Event(Event):
    """A V1 event plus the team centres (from the team picture) at that moment."""

    centres: dict = field(default_factory=dict)  # team -> (x, y) or None


# --------------------------------------------------------------------------- fix A


def run_on_time(time_away: float, t_cap: float) -> float:
    """tau(t) = t_cap * (1 - exp(-t / t_cap)): about t for short absences, never more than t_cap."""
    if t_cap <= 0:
        return 0.0
    if not math.isfinite(time_away):
        return t_cap
    return t_cap * (1.0 - math.exp(-max(time_away, 0.0) / t_cap))


def clip_to_pitch(x: float, y: float) -> tuple[float, float]:
    return min(max(x, -HALF_LENGTH), HALF_LENGTH), min(max(y, -HALF_WIDTH), HALF_WIDTH)


def predicted_point(c: Candidate, t: float, p: V3Params) -> tuple[float, float] | None:
    """Where we expect him: exit point + velocity * tau(time away), inside the pitch."""
    if c.exit_xy is None:
        return None
    tau = run_on_time(c.time_away(t), p.t_cap)
    if tau == 0.0:
        return c.exit_xy  # exactly V2
    vx, vy = c.velocity(p.window) if isinstance(c, V3Candidate) else (0.0, 0.0)
    if vx == 0.0 and vy == 0.0:
        return c.exit_xy
    return clip_to_pitch(c.exit_xy[0] + vx * tau, c.exit_xy[1] + vy * tau)


def distance_v3(c: Candidate, entry_xy, t: float, p: V3Params) -> float:
    q = predicted_point(c, t, p)
    if q is None:
        return math.inf
    return math.hypot(entry_xy[0] - q[0], entry_xy[1] - q[1])


def log_closeness_v3(c: Candidate, entry_xy, t: float, p: V3Params) -> float:
    d = distance_v3(c, entry_xy, t, p)
    if not math.isfinite(d):
        return -0.5 * 9.0  # never seen by the camera: as if 3 radii away (as V2)
    r = reach_radius(c.time_away(t), p.v2())
    return -0.5 * (d / r) ** 2


# --------------------------------------------------------------------------- fix B


def model_xy(xy, centre, variant: str) -> tuple[float, float]:
    """The point the heatmap is looked up at. No centre known -> centre (0, 0), in training and test alike."""
    if variant == "abs":
        return float(xy[0]), float(xy[1])
    cx, cy = centre if centre is not None else (0.0, 0.0)
    if variant == "rel_xy":
        return float(xy[0]) - cx, float(xy[1]) - cy
    if variant == "rel_x":
        return float(xy[0]) - cx, float(xy[1])
    raise ValueError(variant)


def heatmaps_from_points(slots, xs, ys, n_slots: int, grid: Grid) -> HeatmapModel:
    """Count points per player per cell (the same counting as V1's train_heatmaps)."""
    counts = np.zeros((n_slots, grid.nx, grid.ny), dtype=np.float64)
    slots = np.asarray(slots, dtype=np.int64)
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    ok = np.isfinite(xs) & np.isfinite(ys)
    ix, iy = grid.cell_of(xs[ok], ys[ok])
    np.add.at(counts, (slots[ok], ix, iy), 1.0)
    return HeatmapModel(grid=grid, counts=counts)


# --------------------------------------------------------------------------- score


Models = dict  # (variant, cell) -> HeatmapModel


def v3_log_score(c: Candidate, ev: V3Event, models: Models, p: V3Params) -> float:
    w = heat_weight(c.time_away(ev.t), p.v2())
    xy = model_xy(ev.entry_xy, ev.centres.get(c.team), p.variant)
    heat = models[(p.variant, p.cell)].prob_at(c.slot, xy)
    return log_closeness_v3(c, ev.entry_xy, ev.t, p) + w * math.log(heat)


def predict_v3_score(ev: V3Event, candidates: list[Candidate], models: Models, p: V3Params):
    return softmax_rank({c.slot: v3_log_score(c, ev, models, p) for c in candidates})


def quick_match_v3(ev: V3Event, candidates: list[Candidate], p: V3Params) -> int | None:
    """V2's quick match, measured from the predicted point. Closest fit wins."""
    best = None
    for c in candidates:
        away = c.time_away(ev.t)
        if away > p.T:
            continue
        d = distance_v3(c, ev.entry_xy, ev.t, p)
        if d <= min(QM_BASE_M + p.speed * away, QM_CAP_M) and (best is None or (d, c.slot) < best):
            best = (d, c.slot)
    return None if best is None else best[1]


def rank_v3(ev: V3Event, models: Models, p: V3Params):
    """(ranking, decided by the quick match) for one newcomer."""
    rest = predict_v3_score(ev, ev.candidates, models, p)
    pick = quick_match_v3(ev, ev.candidates, p)
    if pick is not None:
        return with_pick_first(pick, rest), True
    return rest, False
