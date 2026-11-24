"""Stage 7: chained mode with ways to stop or repair identity errors.

The plain chained replay (``chained.py``) files every stay under the answer
given when the player entered, forever. Here the same replay can use three
online options, alone or together (offline matching is in ``offline.py``):

1. **Abstain** (``abstain_margin``): turn each candidate's cost into a
   probability (``exp(-cost)``, normalised over the entry's candidates). If
   the best candidate is ahead of the second by less than the margin, the
   stay is labelled *unknown* and we wait. Every 0.5 s (15 frames) we look
   again: any candidate that has meanwhile been seen elsewhere (another stay
   of that label was in view during the wait) is removed, and the margin is
   recomputed (if that would cross off every candidate, the set is kept).
   We decide at the latest after 2 s (60 frames) or when the player leaves
   the view, whichever comes first.
2. **Swap repair** (``swap_penalty``): an ID that another player currently in
   view holds (from an earlier *prediction*) is also a candidate, at its cost
   plus a penalty. When it is scored, the holder's current stay is left out
   of that ID's history (it is the suspect). If it wins, the entering player
   takes it and the holder gets the entering player's best free alternative:
   the two labels are swapped.
3. **Team re-anchoring** (``anchor_margin``): every second, for a team with
   6+ labelled players in view, compare each player's position (mean of his
   last 3 s in view) with the average in-camera position of each label (its
   "role"), both relative to the team's centre. A Hungarian assignment finds
   the best permutation of the predicted labels; if it lowers the squared
   distance by more than the margin per relabelled player (m^2), the labels
   are permuted.

Labels given for free (kick-off, a starter's first entry) are never changed.
A continuation stay (see ``chained.py``) takes its previous stay's label when
it starts, and can then be swapped or re-anchored like any predicted label.
Every label change is recorded per stay as a timeline, so the identity
metrics (``id_metrics.py``) see the label each row had at that moment.
Only in-camera positions are used, as everywhere else.

With all options off this replay gives exactly the plain chained results
(checked in the tests).
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from app.reid.assign import assign
from app.reid.chained import Chain
from app.reid.entries import MatchEntries
from app.reid.features import build_features
from app.reid.kalman import KalmanMethod, KalmanParams, batch_costs, build_batch
from app.reid.model import ModelMethod

ABSTAIN_CHECK_FRAMES = 15      # look again every 0.5 s
ABSTAIN_MAX_FRAMES = 60        # decide at the latest after 2 s
ANCHOR_EVERY_FRAMES = 30       # team re-anchoring check once per second
ANCHOR_MIN_PLAYERS = 6
ANCHOR_WINDOW_FRAMES = 90      # a player's position = mean of his last 3 s in view


@dataclass(frozen=True)
class ChainOptions:
    abstain_margin: float = 0.0          # 0 = never abstain
    swap_penalty: float = math.inf       # inf = no swap repair
    anchor_margin: float = math.inf      # inf = no re-anchoring

    def label(self) -> str:
        parts = []
        if self.abstain_margin > 0:
            parts.append(f"abstain<{self.abstain_margin:g}")
        if math.isfinite(self.swap_penalty):
            parts.append(f"swap+{self.swap_penalty:g}")
        if math.isfinite(self.anchor_margin):
            parts.append(f"anchor>{self.anchor_margin:g}")
        return ", ".join(parts) or "plain"


OFF = ChainOptions()


# --------------------------------------------------------------------------- #
# Per-pair costs of a method (the same numbers the plain chained replay uses).
# --------------------------------------------------------------------------- #


def cost_function(method, test: MatchEntries, train: list[MatchEntries]):
    """``view -> (pairs, cost)`` for this fold, tuned / trained on ``train`` exactly as in plain mode."""
    if isinstance(method, KalmanMethod):
        if test.match_id not in method.chosen:
            method(test, train)
        params = KalmanParams(**method.chosen[test.match_id]["params"])

        def kalman_cost(view: MatchEntries):
            batch = build_batch(view, test.pitch, method.history)
            return batch.pairs, batch_costs(batch, params)

        return kalman_cost
    if isinstance(method, ModelMethod):
        if test.match_id not in method.fitted:
            method(test, train)
        params = method.fold_params(test, train)
        model, _ = method.fitted[test.match_id]

        def model_cost(view: MatchEntries):
            table = build_features(view, params)
            probability = model.predict_proba(table[method.columns])[:, 1]
            return table[["entry_index", "group_id", "candidate"]], -np.log(np.clip(probability, 1e-12, 1.0))

        return model_cost
    raise TypeError(f"no cost function for {method!r}")


def entry_margins(pairs: pd.DataFrame, cost: np.ndarray) -> dict[int, float]:
    """Per entry: probability of the best candidate minus that of the second (1.0 if only one)."""
    frame = pd.DataFrame({"entry_index": pairs.entry_index.to_numpy(), "cost": np.asarray(cost, dtype=float)})
    margins = {}
    for entry, group in frame.groupby("entry_index", sort=False):
        c = group.cost.to_numpy()
        q = np.exp(-(c - c.min()))
        q = np.sort(q / q.sum())[::-1]
        margins[int(entry)] = float(q[0] - q[1]) if len(q) > 1 else 1.0
    return margins


# --------------------------------------------------------------------------- #
# The replay.
# --------------------------------------------------------------------------- #


@dataclass
class PlusResult:
    predictions: pd.DataFrame        # entry_index, ranking, predicted_real_id, decided_frame, delay_s, ...
    entries: pd.DataFrame            # the entries as seen at decision time (candidates etc.)
    timelines: list                  # per stay: [(from_frame, label)]
    counters: dict = field(default_factory=dict)


class ChainPlus(Chain):
    """A chained replay with the Stage 7 options (see module docstring)."""

    def __init__(self, built: MatchEntries, strict: bool = True):
        super().__init__(built, strict=strict)
        st = self.stays
        self.s_start = st.start_frame.to_numpy()
        self.s_end = st.end_frame.to_numpy()
        self.s_slot = st.slot.to_numpy()
        self.s_lo = st.start_idx.to_numpy()
        self.s_hi = st.end_idx.to_numpy()
        self.s_team = st.team.to_numpy().astype(str)
        self.team_stays = {team: np.flatnonzero(self.s_team == team) for team in np.unique(self.s_team)}
        self.predicted_stays = set(self.entry_stay.values())
        self.timelines = [[(int(s), int(label))] for s, label in zip(self.s_start, self.history.labels)]
        self.first_frame = {int(i): int(f) for i, f in zip(self.entries.index, self.entries.frame_index)}
        self.deadline = {
            i: int(min(f + ABSTAIN_MAX_FRAMES, self.s_end[self.entry_stay[i]])) for i, f in self.first_frame.items()
        }
        self.counters = {"abstained": 0, "swaps": 0, "swaps_unresolved": 0, "anchor_checks": 0,
                         "anchor_fixes": 0, "anchor_relabels": 0}

    # ---- labels -----------------------------------------------------------
    def _unfile(self, stay: int) -> int:
        """Take a stay out of its label's history (no timeline entry). Returns the old label."""
        h = self.history
        old = int(h.labels[stay])
        if old >= 0:
            h.by_label[old].remove((int(self.s_start[stay]), int(stay)))
            h._role_cache.pop(old, None)
        h.labels[stay] = -1
        return old

    def _refile(self, stay: int, label: int) -> None:
        h = self.history
        h.labels[stay] = int(label)
        if label >= 0:
            h._file(int(stay))
            h._role_cache.pop(int(label), None)

    def _set(self, stay: int, label: int, frame: int) -> None:
        """Give a stay a (new) label from ``frame`` on."""
        self._unfile(stay)
        self._refile(stay, label)
        self.timelines[stay].append((int(frame), int(label)))

    def _give_continuation(self, stay: int, label: int) -> None:
        self._set(stay, label, int(self.s_start[stay]))
        if self.continues[stay] in self.predicted_stays:       # a predicted label carried on: still movable
            self.predicted_stays.add(stay)

    # ---- look-ups -----------------------------------------------------------
    def _stays_at(self, team: str, frame: int) -> np.ndarray:
        ids = self.team_stays[team]
        return ids[(self.s_start[ids] <= frame) & (self.s_end[ids] >= frame)]

    def _seen_between(self, team: str, lo: int, hi: int, own: int) -> set[int]:
        ids = self.team_stays[team]
        hit = ids[(self.s_start[ids] <= hi) & (self.s_end[ids] >= lo) & (ids != own)]
        return {int(label) for label in self.history.labels[hit] if label >= 0}

    def _position(self, stay: int, frame: int) -> tuple[float, float, int]:
        arrays = self.history.base.by_slot[int(self.s_slot[stay])]
        frames = arrays["frame_index"]
        hi = min(int(self.s_hi[stay]), int(np.searchsorted(frames, frame, side="right")))
        lo = max(int(self.s_lo[stay]), int(np.searchsorted(frames, frame - ANCHOR_WINDOW_FRAMES, side="left")))
        return float(arrays["x"][lo:hi].mean()), float(arrays["y"][lo:hi].mean()), int(arrays["period"][hi - 1])

    # ---- one decision -----------------------------------------------------
    def _decide(self, indices: list[int], now: int, cost_fn, opts: ChainOptions):
        rows = self.entries.loc[indices]
        team = str(rows.team.iloc[0])
        own = {self.entry_stay[i] for i in indices}
        holders: dict[int, int] = {}
        if math.isfinite(opts.swap_penalty):
            for stay in self._stays_at(team, now - 1):
                label = int(self.history.labels[stay])
                if label >= 0 and stay in self.predicted_stays and stay not in own:
                    holders[label] = int(stay)
        candidates, held = [], {}
        for i in indices:
            c = set(self.candidates(i))
            if now > self.first_frame[i]:
                remaining = c - self._seen_between(team, self.first_frame[i], now - 1, self.entry_stay[i])
                c = remaining or c          # crossing off everyone would leave nothing to choose: keep the set
            for label, stay in holders.items():
                if label not in c:
                    c.add(label)
                    held[(i, label)] = stay
            candidates.append(tuple(sorted(c)))

        view_entries = rows.copy()
        view_entries["candidates"] = candidates
        view_entries["n_candidates"] = [len(c) for c in candidates]
        view_entries["true_in_candidates"] = [int(t) in c for t, c in zip(rows.true_real_id, candidates)]
        view_entries["group_size"] = len(indices)
        view_entries["previous_label"] = [
            self._slot_label(int(slot), int(self.first_frame[i])) if kind == "re_entry" else -1
            for i, slot, kind in zip(indices, rows.player_slot, rows.kind)
        ]

        suspects = {stay: self._unfile(stay) for stay in set(held.values())}   # held IDs: history without the holder
        try:
            pairs, cost = cost_fn(dc_replace(self.built, entries=view_entries, history=self.history))
        finally:
            for stay, label in suspects.items():
                self._refile(stay, label)
        pairs = pairs.reset_index(drop=True)
        cost = np.asarray(cost, dtype=float).copy()
        if held:
            is_held = np.fromiter(((int(e), int(c)) in held for e, c in zip(pairs.entry_index, pairs.candidate)),
                                  dtype=bool, count=len(pairs))
            cost[is_held] += opts.swap_penalty

        margins = entry_margins(pairs, cost)
        # The deadline is checked first; an entry without any scored pair (margin unknown) commits too.
        commit = [i for i in indices
                  if opts.abstain_margin <= 0 or now >= self.deadline[i]
                  or margins.get(i, 1.0) >= opts.abstain_margin]
        wait = [i for i in indices if i not in commit]
        if not commit:
            return wait, None, None
        keep = pairs.entry_index.isin(commit).to_numpy()
        result = assign(pairs[keep], cost[keep], self.built.match_id, hungarian=True)

        answers = dict(zip(result.entry_index.astype(int), result.predicted_real_id.astype(int)))
        rankings = dict(zip(result.entry_index.astype(int), result.ranking))
        taken = set(answers.values())
        swapped = {}
        for entry in sorted(answers):
            label = answers[entry]
            if (entry, label) not in held:
                continue
            holder = held[(entry, label)]
            alternative = next((c for c in rankings[entry] if (entry, c) not in held and c not in taken), None)
            if alternative is None:
                self.counters["swaps_unresolved"] += 1
                alternative = -1                        # the holder becomes unknown rather than share an ID
            else:
                taken.add(alternative)
            self._set(holder, alternative, now)
            self.counters["swaps"] += 1
            swapped[entry] = alternative
        for entry, label in answers.items():
            self._set(self.entry_stay[entry], label, now)
        clock = self.built.clock
        result["decided_frame"] = now
        result["delay_s"] = [float(clock.at[now] - clock.at[self.first_frame[int(e)]]) for e in result.entry_index]
        result["abstained"] = [now > self.first_frame[int(e)] for e in result.entry_index]
        result["swapped"] = [int(e) in swapped for e in result.entry_index]
        result["margin"] = [margins[int(e)] for e in result.entry_index]
        return wait, result, view_entries.loc[commit]

    # ---- team re-anchoring ------------------------------------------------
    def _anchor(self, frame: int, opts: ChainOptions) -> None:
        for team in self.team_stays:
            stays = self._stays_at(team, frame)
            labels = self.history.labels[stays]
            stays, labels = stays[labels >= 0], labels[labels >= 0]
            if len(stays) < ANCHOR_MIN_PLAYERS:
                continue
            positions = np.array([self._position(int(s), frame) for s in stays])
            period = int(positions[0, 2])
            roles = np.array([self.history.role_mean(int(label), frame) for label in labels])
            ok = roles[:, 2] > 0
            movable = [k for k in range(len(stays)) if ok[k] and int(stays[k]) in self.predicted_stays]
            if len(movable) < 2:
                continue
            self.counters["anchor_checks"] += 1
            sign = 1.0 if period % 2 == 1 else -1.0       # role means are stored in odd-period coordinates
            p = positions[ok, :2] - positions[ok, :2].mean(axis=0)
            r = sign * roles[ok, :2]
            r = r - r.mean(axis=0)
            index_in_ok = {k: j for j, k in enumerate(np.flatnonzero(ok))}
            m = [index_in_ok[k] for k in movable]
            cost = ((p[m][:, None, :] - r[m][None, :, :]) ** 2).sum(axis=2)
            row, col = linear_sum_assignment(cost)
            changed = [(movable[a], movable[b]) for a, b in zip(row, col) if a != b]
            gain = float(np.trace(cost) - cost[row, col].sum())
            if len(changed) >= 2 and gain / len(changed) > opts.anchor_margin:
                new = {int(stays[a]): int(labels[b]) for a, b in changed}
                for stay in new:
                    self._unfile(stay)
                for stay, label in new.items():
                    self._refile(stay, label)
                    self.timelines[stay].append((int(frame), int(label)))
                self.counters["anchor_fixes"] += 1
                self.counters["anchor_relabels"] += len(new)

    # ---- the whole match ----------------------------------------------------
    def run_plus(self, cost_fn, opts: ChainOptions = OFF) -> PlusResult:
        heap, order = [], itertools.count()
        for _, rows in self.entries.groupby("group_id", sort=True):
            heapq.heappush(heap, (int(rows.frame_index.iloc[0]), 0, next(order), list(map(int, rows.index))))
        if self._pending:                                       # continuations: before any decision at that frame
            heapq.heappush(heap, (int(self.s_start[self._pending[0]]), -1, next(order), "inherit"))
        if math.isfinite(opts.anchor_margin):
            for frame in range(int(self.s_start.min()) + ANCHOR_EVERY_FRAMES, int(self.s_end.max()) + 1,
                               ANCHOR_EVERY_FRAMES):
                heapq.heappush(heap, (frame, 1, next(order), None))
        predictions, views = [], []
        while heap:
            frame, _, _, indices = heapq.heappop(heap)
            if isinstance(indices, str):
                self._inherit_until(frame)
                if self._pending:
                    heapq.heappush(heap, (int(self.s_start[self._pending[0]]), -1, next(order), "inherit"))
                continue
            if indices is None:
                self._anchor(frame, opts)
                continue
            wait, result, view = self._decide(indices, frame, cost_fn, opts)
            if result is not None:
                predictions.append(result)
                views.append(view)
            if wait:
                self.counters["abstained"] += sum(frame == self.first_frame[i] for i in wait)
                again = min(frame + ABSTAIN_CHECK_FRAMES, min(self.deadline[i] for i in wait))
                heapq.heappush(heap, (max(again, frame + 1) if again <= frame else again, 0, next(order), wait))
        return PlusResult(pd.concat(predictions, ignore_index=True), pd.concat(views), self.timelines,
                          dict(self.counters))
