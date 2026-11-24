"""Stage 3: the two baselines every method must beat.

* **Random**: shuffle the candidates (fixed seed) and take them in that order.
  Its expected accuracy is also computed exactly: top-1 = 1/n, top-3 = min(3, n)/n
  per entry with n candidates.
* **Nearest last-seen**: rank candidates by the distance between where the
  camera last saw them and where the player enters. Positions seen in an
  earlier period are mirrored (teams switch ends at half-time).

A method returns one row per predicted entry with ``ranking`` (real IDs, best
first) and ``predicted_real_id`` (the final answer). Inputs come only from
``InCameraHistory`` (rows the camera saw).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.reid import SEED, make_rng
from app.reid.entries import MatchEntries, align_to_period


def _predicted(built: MatchEntries) -> pd.DataFrame:
    return built.entries[built.entries.predicted]


def _result(entries: pd.DataFrame, rankings: list[tuple[int, ...]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": entries.match_id.to_numpy(),
            "entry_index": entries.index.to_numpy(),
            "ranking": rankings,
            "predicted_real_id": [r[0] if r else pd.NA for r in rankings],
        }
    )


def random_baseline(built: MatchEntries, train=None, seed: int = SEED) -> pd.DataFrame:
    """A seeded random order of the candidates for every entry."""
    rng = make_rng(seed + int(built.match_id))   # one fixed stream per match, independent of match order
    entries = _predicted(built)
    rankings = [tuple(int(c) for c in rng.permutation(list(cands))) for cands in entries.candidates]
    return _result(entries, rankings)


def random_expected(entries: pd.DataFrame) -> pd.DataFrame:
    """Exact expected top-1 / top-3 of random guessing, per entry."""
    n = entries.n_candidates.to_numpy(dtype=float)
    hit = entries.true_in_candidates.to_numpy(dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        top1 = np.where(hit & (n > 0), 1.0 / n, 0.0)
        top3 = np.where(hit & (n > 0), np.minimum(3.0, n) / n, 0.0)
    return pd.DataFrame({"top1": top1, "top3": top3}, index=entries.index)


def entry_position(built: MatchEntries, slot: int, frame: int) -> tuple[float, float]:
    """The entering player's position in the entry frame (he is in view there)."""
    window = built.history.entry_window(slot, frame, window=1)
    if window["x"].size == 0:  # pragma: no cover - an entry row is always in view
        return float("nan"), float("nan")
    return float(window["x"][0]), float(window["y"][0])


def nearest_last_seen(built: MatchEntries, train=None) -> pd.DataFrame:
    """Rank candidates by distance from their last in-camera position to the entry position."""
    entries = _predicted(built)
    rankings = []
    for row in entries.itertuples():
        ex, ey = entry_position(built, row.player_slot, row.frame_index)
        distances = []
        for candidate in row.candidates:
            seen = built.history.last_seen(candidate, row.frame_index)
            if seen is None:
                distances.append(np.inf)    # never seen by the camera: ranked last
                continue
            sx, sy = align_to_period(seen["x"], seen["y"], seen["period"], row.period)
            distances.append(float(np.hypot(sx - ex, sy - ey)))
        order = np.lexsort((np.asarray(row.candidates), np.asarray(distances)))  # ties -> lower real ID
        rankings.append(tuple(int(row.candidates[i]) for i in order))
    return _result(entries, rankings)


BASELINES = {
    "random": random_baseline,
    "nearest_last_seen": nearest_last_seen,
}
