"""Re-entry prediction: the quick match rule, the heatmap model and the baselines.

Every predictor takes the same inputs -- the entry point, the entry time and the
list of candidates (players currently out of the camera, with where and when
they last left it) -- and returns the candidates ranked, best first, with a
probability for each.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .data import CameraView, AnswerKey

# Quick match: D = BASE + SPEED * time away, capped.
QM_BASE_M = 3.0
QM_SPEED_MPS = 8.0
QM_CAP_M = 25.0
HEATMAP_ALPHA = 0.5  # "add-a-little" count per cell


@dataclass(frozen=True)
class Candidate:
    """A player who is out of the camera when someone enters.

    ``exit_t``/``exit_xy`` are where and when he last left the camera (None if
    the camera has never shown him). Everything here is from the past.
    """

    slot: int
    team: str
    exit_t: float | None
    exit_xy: tuple[float, float] | None

    def time_away(self, t: float) -> float:
        return math.inf if self.exit_t is None else t - self.exit_t

    def distance(self, xy: tuple[float, float]) -> float:
        if self.exit_xy is None:
            return math.inf
        return math.hypot(xy[0] - self.exit_xy[0], xy[1] - self.exit_xy[1])


Ranking = list[tuple[int, float]]  # [(slot, probability)], best first


# --------------------------------------------------------------------------- grid


@dataclass(frozen=True)
class Grid:
    """The pitch (origin at the centre) cut into square cells of ``cell`` metres.

    The last row/column may be a partial cell. Points outside the pitch go into
    the nearest edge cell.
    """

    cell: float
    length: float = 105.0
    width: float = 68.0

    @property
    def nx(self) -> int:
        return int(math.ceil(self.length / self.cell - 1e-9))

    @property
    def ny(self) -> int:
        return int(math.ceil(self.width / self.cell - 1e-9))

    def cell_of(self, x, y):
        """(ix, iy) for scalars or arrays."""
        ix = np.floor((np.asarray(x, dtype=np.float64) + self.length / 2) / self.cell).astype(np.int64)
        iy = np.floor((np.asarray(y, dtype=np.float64) + self.width / 2) / self.cell).astype(np.int64)
        ix = np.clip(ix, 0, self.nx - 1)
        iy = np.clip(iy, 0, self.ny - 1)
        if ix.ndim == 0:
            return int(ix), int(iy)
        return ix, iy


# --------------------------------------------------------------------------- heatmaps


@dataclass
class HeatmapModel:
    grid: Grid
    counts: np.ndarray  # [S, nx, ny] in-camera frames per cell
    alpha: float = HEATMAP_ALPHA

    @property
    def frames_per_slot(self) -> np.ndarray:
        return self.counts.sum(axis=(1, 2))

    def prob(self, slot: int) -> np.ndarray:
        """P(cell | player): smoothed and normalised heatmap, [nx, ny]."""
        c = self.counts[slot] + self.alpha
        return c / c.sum()

    def prob_at(self, slot: int, xy: tuple[float, float]) -> float:
        ix, iy = self.grid.cell_of(xy[0], xy[1])
        c = self.counts[slot]
        return float((c[ix, iy] + self.alpha) / (c.sum() + self.alpha * c.size))


def train_heatmaps(
    view: CameraView,
    key: AnswerKey,
    n_slots: int,
    train_end: int,
    grid: Grid,
    alpha: float = HEATMAP_ALPHA,
) -> HeatmapModel:
    """Count each player's in-camera positions per cell over frames [0, train_end).

    Uses only the test view (so only in-camera positions exist) plus the answer
    key, which is allowed in training because training is labelled.
    """
    counts = np.zeros((n_slots, grid.nx, grid.ny), dtype=np.float64)
    end = int(view._starts[train_end])
    tracks = view.det_track[:end]
    x = view.det_x[:end]
    y = view.det_y[:end]
    ok = np.isfinite(x) & np.isfinite(y)
    slots = np.array([key.slot_of(t) for t in tracks], dtype=np.int64) if len(tracks) else np.zeros(0, np.int64)
    ix, iy = grid.cell_of(x[ok], y[ok])
    np.add.at(counts, (slots[ok], ix, iy), 1.0)
    return HeatmapModel(grid=grid, counts=counts, alpha=alpha)


# --------------------------------------------------------------------------- step 1


def qm_radius(time_away: float) -> float:
    return min(QM_BASE_M + QM_SPEED_MPS * time_away, QM_CAP_M)


def quick_match_fits(entry_xy, t: float, candidates: list[Candidate], max_away_s: float) -> list[Candidate]:
    """Candidates that left at most ``max_away_s`` ago and within D metres of the entry."""
    fits = []
    for c in candidates:
        away = c.time_away(t)
        if away <= max_away_s and c.distance(entry_xy) <= qm_radius(away):
            fits.append(c)
    return fits


def quick_match(entry_xy, t: float, candidates: list[Candidate], max_away_s: float) -> int | None:
    """The one fitting candidate's slot, or None when zero or 2+ fit."""
    fits = quick_match_fits(entry_xy, t, candidates, max_away_s)
    return fits[0].slot if len(fits) == 1 else None


# --------------------------------------------------------------------------- step 2 and baselines


def _rank(scores: dict[int, float]) -> Ranking:
    total = sum(scores.values())
    n = len(scores)
    if total <= 0 or not math.isfinite(total):
        probs = {s: 1.0 / n for s in scores} if n else {}
    else:
        probs = {s: v / total for s, v in scores.items()}
    # Ties keep slot order only for display; scoring treats ties fairly (see evaluate.topk_hit).
    return sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))


def predict_reentry(entry_xy, t: float, candidates: list[Candidate], model: HeatmapModel) -> Ranking:
    """Heatmap model: each candidate's heatmap value at the entry cell, normalised."""
    return _rank({c.slot: model.prob_at(c.slot, entry_xy) for c in candidates})


def predict_random(entry_xy, t: float, candidates: list[Candidate], model=None) -> Ranking:
    return _rank({c.slot: 1.0 for c in candidates})


def predict_last_seen(entry_xy, t: float, candidates: list[Candidate], model=None) -> Ranking:
    """Closest exit point wins. Score 1/(1+d) just to give a ranking with 'probabilities'."""
    return _rank({c.slot: 1.0 / (1.0 + c.distance(entry_xy)) for c in candidates})


def distance_score(c: Candidate, entry_xy, t: float) -> float:
    """Falls with distance from the exit point; the scale grows with time away (same D as quick match)."""
    d = c.distance(entry_xy)
    if not math.isfinite(d):
        return math.exp(-3.0)  # never seen by the camera: treat as 3 scales away
    return math.exp(-d / qm_radius(c.time_away(t)))


def predict_combined(entry_xy, t: float, candidates: list[Candidate], model: HeatmapModel) -> Ranking:
    """Heatmap probability x distance score."""
    return _rank({c.slot: model.prob_at(c.slot, entry_xy) * distance_score(c, entry_xy, t) for c in candidates})


def pipeline(entry_xy, t, candidates, model, max_away_s: float, step2=predict_reentry, restrict: bool = False) -> tuple[Ranking, bool]:
    """Quick match first; if it does not decide, the step-2 model.

    Returns (ranking, decided_by_quick_match). With ``restrict`` (an extra
    variant), when 2+ candidates fit the quick match the model ranks those first.
    """
    fits = quick_match_fits(entry_xy, t, candidates, max_away_s)
    if len(fits) == 1:
        pick = fits[0].slot
        rest = step2(entry_xy, t, [c for c in candidates if c.slot != pick], model)
        return [(pick, 1.0)] + [(s, p * 1e-6) for s, p in rest], True  # rest keeps its order
    if restrict and len(fits) >= 2:
        first = step2(entry_xy, t, fits, model)
        fit_slots = {c.slot for c in fits}
        rest = step2(entry_xy, t, [c for c in candidates if c.slot not in fit_slots], model)
        return first + [(s, p * 1e-6) for s, p in rest], False
    return step2(entry_xy, t, candidates, model), False
