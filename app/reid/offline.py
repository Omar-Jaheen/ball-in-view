"""Stage 7, option 4: offline matching over the whole match (a hindsight reference).

Simple picture
--------------
Online, every re-entry is answered when it happens. Offline we wait until the
match is over and link all *stays* (continuous times in view) at once:

* Each real ID is a **chain of stays** in time order. It starts at a stay whose
  ID is known for free (kick-off, a starter's first entry), and every other
  stay must continue exactly one chain.
* Linking stay ``i`` -> stay ``j`` (j continues the player of i) costs the Kalman
  score of j's entry position given i's last observations (the same filter
  and fold-tuned parameters as approach A), or for the nearest-last-seen
  variant the distance from i's last position to j's entry.
* A link is allowed only if i ended at least one frame before j started
  (he must be out of view in between), and at most 600 s before (the longest
  gap in the data is 524 s). For a substitute's first appearance, the last stay
  of a team-mate whose tracking ends within +-2 s is allowed too (the same rule
  as online).
* Picking, for every stay, one predecessor so that no stay has two successors
  and the total cost is lowest is one **Hungarian assignment** per team (rows =
  all stays, columns = the stays to predict). Following the links back gives
  each stay the ID of the chain's first stay. A stay the assignment could only
  give a forbidden link stays *unknown* (-1). A continuation stay (see
  ``chained.py``) is linked to the previous stay of the same player.

This uses the whole match, including the future, so it is a reference for how
far better global decisions could go, not a live method. The XGBoost models are
not used here: their strongest inputs are ranks among the ~5 candidate players
of one entry, while offline every earlier stay (hundreds) is a possible
predecessor, so those inputs would be far outside what they were trained on.
"""

from __future__ import annotations

import time
from dataclasses import replace as dc_replace

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from app.reid.chain_plus import ChainPlus
from app.reid.entries import InCameraHistory, align_to_period
from app.reid.evaluate import score
from app.reid.id_metrics import id_metrics, row_labels, timelines_from_labels
from app.reid.kalman import HISTORY, KalmanMethod, KalmanParams, batch_costs, build_batch

LOOKBACK_S = 600.0
NOT_ALLOWED = 1e9
CHUNK = 250                      # entries per batch (memory)
OFFLINE_METHODS = ("Kalman + Hungarian", "Nearest last-seen")


class StayHistory:
    """In-camera rows looked up by stay number instead of real ID (no labels involved)."""

    COLUMNS = InCameraHistory.COLUMNS

    def __init__(self, base: InCameraHistory, stays: pd.DataFrame):
        self.base = base
        self.slot = stays.slot.to_numpy()
        self.lo = stays.start_idx.to_numpy()
        self.hi = stays.end_idx.to_numpy()

    def recent(self, stay: int, before_frame: int, n: int = 5) -> dict[str, np.ndarray]:
        arrays = self.base.by_slot[int(self.slot[stay])]
        stop = min(int(self.hi[stay]), int(np.searchsorted(arrays["frame_index"], before_frame, side="left")))
        start = max(int(self.lo[stay]), stop - n)
        return {col: arrays[col][start:max(start, stop)] for col in self.COLUMNS}

    def entry_window(self, slot: int, frame: int, window: int = 5) -> dict[str, np.ndarray]:
        return self.base.entry_window(slot, frame, window)


def allowed_links(chain: ChainPlus) -> dict[int, list[int]]:
    """Per entry to predict: the stays that may be its predecessor."""
    clock = chain.built.clock
    end_time = clock.reindex(chain.s_end).to_numpy()
    out = {}
    for index, row in chain.entries.iterrows():
        f, team = int(row.frame_index), str(row.team)
        ids = chain.team_stays[team]
        now = float(clock.at[f])
        ok = ids[(chain.s_end[ids] <= f - 2) & (end_time[ids] >= now - LOOKBACK_S)]
        links = set(int(i) for i in ok)
        for slot in chain.departing.get(index, []):         # substitutes: the team-mate walking off
            mine = ids[(chain.s_slot[ids] == slot) & (chain.s_start[ids] < f)]
            if mine.size:
                links.add(int(mine[np.argmax(chain.s_start[mine])]))
        links.discard(chain.entry_stay[index])
        out[int(index)] = sorted(links)
    return out


def link_costs(chain: ChainPlus, links: dict[int, list[int]], params: KalmanParams, kind: str) -> pd.DataFrame:
    """Cost of every allowed link: Kalman score ("kalman") or last-seen distance ("nearest")."""
    history = StayHistory(chain.history.base, chain.stays)
    indices = list(links)
    parts = []
    for start in range(0, len(indices), CHUNK):
        chunk = indices[start:start + CHUNK]
        entries = chain.entries.loc[chunk].copy()
        entries["candidates"] = [tuple(links[i]) for i in chunk]
        entries["predicted"] = True
        entries = entries[entries.candidates.map(len) > 0]
        if entries.empty:
            continue
        view = dc_replace(chain.built, entries=entries, history=history)
        batch = build_batch(view, chain.built.pitch, HISTORY)
        if kind == "kalman":
            cost = batch_costs(batch, params)
        else:
            rows = entries.loc[batch.pairs.entry_index.to_numpy()]
            lx, ly = align_to_period(batch.obs["x"][:, -1], batch.obs["y"][:, -1],
                                     np.nan_to_num(batch.obs["period"][:, -1]), rows.period.to_numpy())
            cost = np.hypot(batch.entry_xy[0] - lx, batch.entry_xy[1] - ly)
            cost = np.where(np.isnan(cost), NOT_ALLOWED / 10, cost)
        parts.append(batch.pairs.assign(cost=cost))
    return pd.concat(parts, ignore_index=True)


def solve(chain: ChainPlus, costs: pd.DataFrame) -> tuple[np.ndarray, dict[int, int]]:
    """Labels per stay and the chosen predecessor of every predicted stay (min-cost assignment per team)."""
    labels = chain.history.labels.copy()               # known stays keep their ID; predicted ones are -1
    predecessor = {}
    stay_of_entry = chain.entry_stay
    costs = costs.assign(target=[stay_of_entry[int(e)] for e in costs.entry_index])
    for team, ids in chain.team_stays.items():
        targets = np.array(sorted(s for s in chain.predicted_stays if chain.s_team[s] == team))
        if targets.size == 0:
            continue
        part = costs[costs.target.isin(targets)]
        rows = np.asarray(ids)
        matrix = np.full((len(rows), len(targets)), NOT_ALLOWED)
        matrix[np.searchsorted(rows, part.candidate.to_numpy()), np.searchsorted(targets, part.target.to_numpy())] = part.cost
        r, c = linear_sum_assignment(matrix)
        for a, b in zip(r, c):
            if matrix[a, b] < NOT_ALLOWED:                   # never follow a forbidden link: leave it unknown
                predecessor[int(targets[b])] = int(rows[a])
    predecessor.update(chain.continues)                  # an in-view run broken only by unknown/missing frames
    for stay in sorted(predecessor, key=lambda s: chain.s_start[s]):   # predecessors start earlier
        labels[stay] = labels[predecessor[stay]]
    return labels, predecessor


def run_offline(chain: ChainPlus, params: KalmanParams, kind: str = "kalman") -> dict:
    links = allowed_links(chain)
    costs = link_costs(chain, links, params, kind)
    labels, predecessor = solve(chain, costs)
    entries = chain.entries
    predictions = pd.DataFrame({
        "entry_index": entries.index.to_numpy(),
        "ranking": [(int(labels[chain.entry_stay[i]]),) for i in entries.index],
        "predicted_real_id": [int(labels[chain.entry_stay[i]]) for i in entries.index],
    })
    scores = score(entries, predictions)
    # Was the true predecessor (this player's previous stay) among the allowed links?
    true_label = chain.stays.true_real_id.to_numpy()
    reachable, linked_right = [], []
    for i in scores.index:
        stay = chain.entry_stay[i]
        before = np.flatnonzero((true_label == true_label[stay]) & (chain.s_start < chain.s_start[stay]))
        truth = int(before[np.argmax(chain.s_end[before])]) if before.size else None
        reachable.append(truth is not None and truth in links[int(i)])
        linked_right.append(truth is not None and predecessor.get(stay) == truth)
    scores["truth_in_candidates"] = reachable
    scores["abstained"] = False
    scores["delay_s"] = 0.0
    scores["swapped"] = False
    scores["linked_right"] = linked_right          # chose this player's own previous stay
    scores["minute"] = entries.loc[scores.index].play_time_s.to_numpy() / 60.0
    ids = id_metrics(row_labels(chain.stays, chain.history.base.by_slot, timelines_from_labels(chain.stays, labels)))
    return {"scores": scores, "id": ids, "counters": {"links": int(len(costs))}}


def offline_job(args) -> list[dict]:
    """One (test match, method): Kalman parameters tuned on the other matches, as in approach A."""
    from app.reid import improve

    match_ids, test_id, method_name, export_dir, data_dir = args
    improve._load(match_ids, export_dir, data_dir)
    builts = {m: improve._BUILTS[int(m)] for m in map(int, match_ids)}
    test = builts[test_id]
    train = [b for m, b in builts.items() if m != test_id]
    started = time.perf_counter()
    kalman = KalmanMethod({m: b.pitch for m, b in builts.items()})
    kalman(test, train)
    params = KalmanParams(**kalman.chosen[test_id]["params"])
    kind = "kalman" if method_name == "Kalman + Hungarian" else "nearest"
    measured = run_offline(ChainPlus(test, strict=True), params, kind)
    return [{"step": "offline", "method": method_name, "match_id": test_id, "train_matches": [b.match_id for b in train],
             "value": None, "options": {}, "inner_correct": {}, "runtime_s": time.perf_counter() - started, **measured}]
