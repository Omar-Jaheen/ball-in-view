"""Stage 7: identity metrics for chained mode - ID switches and IDF1.

Simple picture
--------------
Every in-camera row (one player, one frame) has a **true** real ID and the
**label** our system gave that player at that moment (or "unknown" while it
is still waiting to decide). The labels can change in the middle of a stay
(swap repair, team re-anchoring), so each stay carries a *timeline*: a list of
``(from_frame, label)`` steps; label ``-1`` = unknown.

* **Frame accuracy**: share of rows whose label equals the true real ID.
* **ID switches** (as in the CLEAR-MOT benchmark): follow one true player
  through all his in-camera rows in time order and count how often his label
  changes (unknown rows are skipped). A perfect system has 0.
* **IDF1** (Ristani et al., 2016): first find the best one-to-one renaming
  between true IDs and labels (Hungarian on the row counts), then
  ``IDF1 = 2 * IDTP / (rows + labelled rows)`` where IDTP = rows whose label is
  the one matched to their true ID. It asks "how consistently is each player
  followed?", forgiving a permanent renaming, whereas frame accuracy demands
  the exact ID.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def row_labels(stays: pd.DataFrame, by_slot: dict, timelines: list[list[tuple[int, int]]]) -> pd.DataFrame:
    """One row per in-camera observation: ``frame``, ``truth``, ``label`` (label at that frame)."""
    frames, truth, labels = [], [], []
    for stay, row in enumerate(stays.itertuples()):
        f = by_slot[int(row.slot)]["frame_index"][int(row.start_idx):int(row.end_idx)]
        steps = sorted(timelines[stay], key=lambda step: step[0])   # stable: later changes at one frame win
        starts = np.array([s for s, _ in steps])
        values = np.array([v for _, v in steps], dtype=np.int64)
        position = np.searchsorted(starts, f, side="right") - 1      # the last step at or before each frame
        lab = np.where(position >= 0, values[np.maximum(position, 0)], -1)
        frames.append(f)
        truth.append(np.full(len(f), int(row.true_real_id)))
        labels.append(lab)
    return pd.DataFrame({
        "frame": np.concatenate(frames).astype(np.int64),
        "truth": np.concatenate(truth).astype(np.int64),
        "label": np.concatenate(labels).astype(np.int64),
    })


def id_metrics(rows: pd.DataFrame) -> dict[str, float]:
    """Frame accuracy, ID switches and IDF1 (with IDP / IDR) from :func:`row_labels` output."""
    n = len(rows)
    labelled = rows[rows.label >= 0]
    truths = np.unique(rows.truth)
    hyps = np.unique(labelled.label)
    counts = np.zeros((len(truths), len(hyps)))
    if len(hyps):
        np.add.at(counts, (np.searchsorted(truths, labelled.truth), np.searchsorted(hyps, labelled.label)), 1)
        r, c = linear_sum_assignment(-counts)
        idtp = float(counts[r, c].sum())
    else:
        idtp = 0.0
    ordered = labelled.sort_values(["truth", "frame"], kind="stable")
    same_player = ordered.truth.to_numpy()[1:] == ordered.truth.to_numpy()[:-1]
    changed = ordered.label.to_numpy()[1:] != ordered.label.to_numpy()[:-1]
    return {
        "rows": n,
        "unknown_rows_pct": 100.0 * (n - len(labelled)) / n if n else 0.0,
        "frame_accuracy_pct": 100.0 * float((rows.label == rows.truth).mean()) if n else 0.0,
        "id_switches": int((same_player & changed).sum()),
        "idf1_pct": 100.0 * 2 * idtp / (n + len(labelled)) if n else 0.0,
        "idp_pct": 100.0 * idtp / len(labelled) if len(labelled) else 0.0,
        "idr_pct": 100.0 * idtp / n if n else 0.0,
    }


def timelines_from_labels(stays: pd.DataFrame, labels: np.ndarray) -> list[list[tuple[int, int]]]:
    """Timelines for a replay where every stay keeps one label from its first frame (plain chained mode)."""
    return [[(int(start), int(label))] for start, label in zip(stays.start_frame, labels)]
