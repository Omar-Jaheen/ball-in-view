"""Turn per-(entry, candidate) costs into answers, with the Hungarian algorithm for groups.

Every method (Kalman now, the trained model later) produces a cost for each
pair (entry, candidate): lower = more likely. Then:

* **ranking** of an entry = its candidates sorted by its own cost (used for top-3);
* **answer** (top-1):
  - alone: the cheapest candidate;
  - several same-team players entering in the same frame: the Hungarian
    algorithm (``scipy.optimize.linear_sum_assignment``) picks the
    combination with the lowest total cost, so two players never get the
    same real ID.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

NOT_ALLOWED = 1e9  # cost for a real ID that is not in that entry's candidate set


def pairs_frame(entries: pd.DataFrame) -> pd.DataFrame:
    """One row per (predicted entry, candidate): the skeleton every method fills with a cost."""
    entries = entries[entries.predicted]
    lengths = entries.candidates.map(len).to_numpy()
    return pd.DataFrame(
        {
            "entry_index": np.repeat(entries.index.to_numpy(), lengths),
            "group_id": np.repeat(entries.group_id.to_numpy(dtype=np.int64), lengths),
            "candidate": np.fromiter((c for cands in entries.candidates for c in cands), dtype=np.int64,
                                     count=int(lengths.sum())),
        }
    )


def assign(pairs: pd.DataFrame, cost: np.ndarray, match_id: int, hungarian: bool = True) -> pd.DataFrame:
    """Predictions (``entry_index``, ``ranking``, ``predicted_real_id``) from pair costs."""
    frame = pairs.assign(cost=np.asarray(cost, dtype=np.float64))
    frame = frame.sort_values(["entry_index", "cost", "candidate"], kind="stable")
    entry_ids = frame.entry_index.to_numpy()
    candidates = frame.candidate.to_numpy()
    starts = np.flatnonzero(np.r_[True, entry_ids[1:] != entry_ids[:-1]])
    stops = np.r_[starts[1:], len(frame)]
    index = entry_ids[starts]
    rankings = [tuple(int(c) for c in candidates[a:b]) for a, b in zip(starts, stops)]
    answer = dict(zip(index, (r[0] for r in rankings)))

    if hungarian:
        groups = frame.group_id.to_numpy()
        group_sizes = pd.Series(entry_ids[starts]).groupby(groups[starts]).size()
        multi = frame[frame.group_id.isin(group_sizes.index[group_sizes.to_numpy() > 1])]
        for _, part in multi.groupby("group_id", sort=True):
            rows = np.unique(part.entry_index.to_numpy())
            cols = np.unique(part.candidate.to_numpy())
            matrix = np.full((len(rows), len(cols)), NOT_ALLOWED)
            matrix[np.searchsorted(rows, part.entry_index), np.searchsorted(cols, part.candidate)] = part.cost
            row_ind, col_ind = linear_sum_assignment(matrix)
            for r, c in zip(row_ind, col_ind):
                if matrix[r, c] < NOT_ALLOWED:
                    answer[rows[r]] = int(cols[c])

    return pd.DataFrame(
        {
            "match_id": match_id,
            "entry_index": index,
            "ranking": rankings,
            "predicted_real_id": [answer[i] for i in index],
        }
    )
