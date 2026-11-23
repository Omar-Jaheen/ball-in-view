"""Stage 3: score predictions and run leave-one-match-out.

Metrics (per method, per test match and pooled over all test matches):

* top-1: the final answer is the true real ID.
* top-3: the true real ID is among the first 3 of the ranking.
* mean number of candidates (how hard the entry was).
* the same split by time out of view, and by group size (alone vs. 2+
  same-team players entering in one frame).

Re-entries are the main result. Substitutes' first appearances are scored in
their own table. An entry whose true ID is not a candidate counts as a miss.

Leave-one-match-out: for each match, a method may train on the OTHER matches
only and is scored on this one. Baselines simply ignore the training matches.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from app.reid.baselines import random_expected
from app.reid.entries import TIME_BUCKETS, MatchEntries

Method = Callable[[MatchEntries, list], pd.DataFrame]
BUCKET_ORDER = [label for _, _, label in TIME_BUCKETS]


def score(entries: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per predicted entry with ``top1`` / ``top3`` (0 or 1)."""
    pred = predictions.set_index("entry_index")
    rows = entries.loc[pred.index]
    truth = rows.true_real_id.astype(int).to_numpy()
    top1 = (pred.predicted_real_id.astype("Int64").to_numpy(na_value=-1) == truth).astype(float)
    top3 = np.array([t in tuple(r)[:3] for t, r in zip(truth, pred.ranking)], dtype=float)
    return pd.DataFrame(
        {
            "match_id": rows.match_id.to_numpy(),
            "kind": rows.kind.to_numpy(),
            "time_bucket": rows.time_bucket.to_numpy(),
            "group_size": rows.group_size.to_numpy(),
            "n_candidates": rows.n_candidates.to_numpy(),
            "top1": top1,
            "top3": top3,
        },
        index=pred.index,
    )


def leave_one_match_out(builts: list[MatchEntries], methods: dict[str, Method]) -> pd.DataFrame:
    """Per-entry scores of every method, each match scored by a method trained on the others."""
    scored = []
    for test in builts:
        train = [b for b in builts if b.match_id != test.match_id]
        for name, method in methods.items():
            result = score(test.entries, method(test, train))
            result.insert(0, "method", name)
            scored.append(result)
        # The exact expectation of random guessing, as a reference row.
        expected = test.entries[test.entries.predicted]
        exp = random_expected(expected)
        scored.append(
            pd.DataFrame(
                {
                    "method": "random (expected)", "match_id": expected.match_id.to_numpy(),
                    "kind": expected.kind.to_numpy(), "time_bucket": expected.time_bucket.to_numpy(),
                    "group_size": expected.group_size.to_numpy(), "n_candidates": expected.n_candidates.to_numpy(),
                    "top1": exp.top1.to_numpy(), "top3": exp.top3.to_numpy(),
                },
                index=expected.index,
            )
        )
    return pd.concat(scored)


def _agg(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    out = frame.groupby(keys, observed=True, sort=False).agg(
        n=("top1", "size"), top1=("top1", "mean"), top3=("top3", "mean"), candidates=("n_candidates", "mean")
    )
    out[["top1", "top3"]] = (100 * out[["top1", "top3"]]).round(1)
    out["candidates"] = out.candidates.round(2)
    return out


def accuracy_table(scores: pd.DataFrame, kind: str = "re_entry") -> pd.DataFrame:
    """Rows = method, columns = (metric, match) plus pooled 'all'."""
    data = scores[scores.kind == kind]
    per_match = _agg(data, ["method", "match_id"]).reset_index()
    pooled = _agg(data, ["method"]).reset_index().assign(match_id="all")
    table = pd.concat([per_match, pooled])
    table["match_id"] = table.match_id.astype(str)
    wide = table.pivot(index="method", columns="match_id", values=["top1", "top3", "n", "candidates"])
    order = [m for m in scores.method.unique()]
    return wide.reindex(order)


def bucket_table(scores: pd.DataFrame, kind: str = "re_entry", metric: str = "top1") -> pd.DataFrame:
    """Pooled accuracy by time out of view (rows = method, columns = bucket)."""
    data = scores[scores.kind == kind]
    table = _agg(data, ["method", "time_bucket"]).reset_index()
    wide = table.pivot(index="method", columns="time_bucket", values=metric)
    counts = data[data.method == data.method.iloc[0]].time_bucket.value_counts()
    wide.columns = [f"{c} (n={counts.get(c, 0)})" for c in wide.columns]
    ordered = [f"{c} (n={counts.get(c, 0)})" for c in BUCKET_ORDER if c in counts]
    return wide.reindex(index=list(scores.method.unique()), columns=ordered)


def group_table(scores: pd.DataFrame, kind: str = "re_entry") -> pd.DataFrame:
    """Pooled top-1 and top-3 for players entering alone vs. together with team-mates."""
    data = scores[scores.kind == kind].copy()
    data["entered"] = np.where(data.group_size.astype(int) > 1, "with team-mates", "alone")
    counts = data[data.method == data.method.iloc[0]].entered.value_counts()
    table = _agg(data, ["method", "entered"]).reset_index()
    table["entered"] = [f"{e} (n={counts.get(e, 0)})" for e in table.entered]
    wide = table.pivot(index="method", columns="entered", values=["top1", "top3"])
    return wide.reindex(list(scores.method.unique()))
