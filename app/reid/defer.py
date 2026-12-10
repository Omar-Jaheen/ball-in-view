"""Phase 3, Stage 16: deferred decisions on top of (b) re-anchoring to roster zones. See CLAUDE.md.

Simple picture
--------------
When a player enters, the ranker scores the possible names. Its costs become probabilities over the entry's
candidates (as Stage 7): the *lead* is the best minus the second. If the lead is at least ``tau`` the name is
given at once (exactly as before). Otherwise:

* keep only the top ``K`` names; the player is shown as "unknown" meanwhile;
* every 0.5 s look again: cross off any of the K names seen on another player in view since the entry. A name
  seen on someone else since the entry is never given (two players would hold it at once): if all K are crossed
  off, the names become all the team's names not seen on anyone else since the entry (a fresh look); if none is
  left, the Stage 13 empty-list rule applies (unknown). Players of one group decided together must each get
  their own name: if their kept names cannot do that, they all take the fresh look for that step. Then score
  the remaining names again with the NEW frames: the
  entry is scored as if it had entered at ``t - 4`` (its 5-frame window ends at the check time t; time out of
  view, Kalman, reachability, team-mates in view and the candidates' histories are all taken at that moment);
* give the name as soon as the lead reaches ``tau``, only one name is left, ``D`` seconds have passed, or the
  player leaves the view.

Nothing after the check time t is used. With ``tau = 0`` ("off") this is exactly (b).
"""

from __future__ import annotations

from dataclasses import replace as dc_replace

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from app.reid import lineup as L
from app.reid.chain_plus import ChainOptions
from app.reid.entries import ENTRY_WINDOW

FPS = 30                         # frames per second (the 0.5 s look-again step is 15 frames, as Stage 7)
ENDED = ("at once", "clear lead", "one name left", "deadline", "left the view", "no name left")


def pseudo_frame(first: int, now: int) -> int:
    """The frame a re-check at ``now`` scores the entry at: its 5-frame window is [now - 4, now]; never before
    the entry itself (then the ordinary entry window, the existing allowed 5 frames)."""
    return max(int(first), int(now) - (ENTRY_WINDOW - 1))


class DeferChain(L.ZoneAnchorChain):
    """(b) re-anchoring to zones + deferred decisions (top K, lead ``tau``, at most ``d_s`` seconds)."""

    def __init__(self, obs, lineup, zones, w, k: int = 3, tau: float = 0.0, d_s: float = 0.0,
                 updated: bool = True, **kw):
        super().__init__(obs, lineup, zones, w, **kw)
        self.k, self.tau, self.d_s, self.updated = int(k), float(tau), float(d_s), bool(updated)
        if self.tau > 0:
            frames = int(round(self.d_s * FPS))
            self.deadline = {i: int(min(f + frames, self.s_end[self.entry_stay[i]]))
                             for i, f in self.first_frame.items()}
        self.kept: dict[int, tuple[int, ...]] = {}
        self._now = -1
        self._fresh: set[int] = set()
        self.fresh_looks = 0
        self.crossed: list[dict] = []           # tests / report: every crossed-off name with its evidence
        self.checks = []                        # tests: (entry, now, scored frame) of every re-check
        self.given = []                         # tests: names given after waiting, with the names seen elsewhere

    def options(self, margin: float) -> ChainOptions:
        return ChainOptions(abstain_margin=self.tau, anchor_margin=float(margin))

    # ---- the candidate set: the kept top K once an entry waits --------------------------------------------
    def candidates(self, index: int) -> tuple[int, ...]:
        i = int(index)
        if i not in self.kept:
            return super().candidates(index)
        now = self._now
        if now <= self.first_frame[i]:
            return self.kept[i]
        gone = self._seen_between(str(self.entries.at[index, "team"]), self.first_frame[i], now - 1, self.entry_stay[i])
        left = set(self.kept[i]) - gone
        if not left or i in self._fresh:               # a fresh look: the team's names not seen on anyone else since
            left = set(super().candidates(index)) - gone
        return tuple(sorted(left))

    @staticmethod
    def _matchable(sets: list[set]) -> bool:
        """Can every player get his own name from his set (a one-to-one assignment exists)?"""
        cols = sorted(set().union(*sets)) if sets else []
        if len(cols) < len(sets):
            return False
        m = np.ones((len(sets), len(cols)))
        for r, s in enumerate(sets):
            for c in s:
                m[r, cols.index(c)] = 0.0
        row, col = linear_sum_assignment(m)
        return bool((m[row, col] == 0).sum() == len(sets))

    # ---- one decision ---------------------------------------------------------------------------------------
    def _decide(self, indices, now, cost_fn, opts):
        if self.tau <= 0:
            return super()._decide(indices, now, cost_fn, opts)
        self._now = int(now)
        self._fresh = set()
        if len(indices) > 1 and any(int(i) in self.kept for i in indices):
            sets = [set(self.candidates(i)) for i in indices]
            if all(sets) and not self._matchable(sets):     # kept names cannot give everyone his own: fresh look
                self._fresh = {int(i) for i in indices if int(i) in self.kept}
                self.fresh_looks += 1
        seen = {}

        def wrapped(view):
            e = view.entries
            if self.updated:
                late = [i for i in e.index if now > self.first_frame[int(i)]]
                if late:
                    e = e.copy()
                    clock = self.built.clock
                    for i in late:
                        p = pseudo_frame(self.first_frame[int(i)], now)
                        self.checks.append((int(i), int(now), int(p)))
                        e.at[i, "frame_index"] = p
                        e.at[i, "play_time_s"] = float(clock.at[p])
                    view = dc_replace(view, entries=e)
            pairs, cost = cost_fn(view)
            seen["pairs"], seen["cost"] = pairs.reset_index(drop=True), np.asarray(cost, dtype=float)
            return pairs, cost

        # names crossed off at this look (evidence recorded before the decision changes any label)
        for i in indices:
            if int(i) in self.kept and now > self.first_frame[int(i)]:
                team = str(self.entries.at[i, "team"])
                gone = self._seen_between(team, self.first_frame[int(i)], now - 1, self.entry_stay[int(i)])
                for label in sorted(set(self.kept[int(i)]) & gone):
                    self.crossed.append({"entry_index": int(i), "now": int(now), "label": int(label),
                                         "evidence": self._evidence(team, int(label), self.first_frame[int(i)],
                                                                    now - 1, self.entry_stay[int(i)])})
        seen_since = {int(i): self._seen_between(str(self.entries.at[i, "team"]), self.first_frame[int(i)], now - 1,
                                                 self.entry_stay[int(i)])
                      for i in indices if now > self.first_frame[int(i)]}
        wait, result, view = super()._decide(indices, now, wrapped, opts)
        if result is not None:
            for e, ans in zip(result.entry_index.astype(int), result.predicted_real_id.astype(int)):
                if e in seen_since:
                    self.given.append({"entry_index": e, "now": int(now), "label": int(ans), "seen": seen_since[e]})
        if "pairs" in seen:
            pairs, cost = seen["pairs"], seen["cost"]
            for i in wait:
                if int(i) not in self.kept:
                    m = pairs.entry_index.to_numpy() == int(i)
                    c, lab = cost[m], pairs.candidate.to_numpy()[m].astype(int)
                    order = np.lexsort((lab, c))
                    self.kept[int(i)] = tuple(sorted(int(x) for x in lab[order][: self.k]))
        if result is not None and len(result):
            ended = []
            n_left = dict(zip(view.index.astype(int), view.n_candidates.astype(int))) if view is not None else {}
            late = np.array([now > self.first_frame[int(e)] for e in result.entry_index], dtype=bool)
            if late.any():                              # unknown after waiting (empty-list rule): it did wait
                clock = self.built.clock
                result = result.assign(abstained=result.abstained.astype(bool).to_numpy() | late,
                                       delay_s=[float(clock.at[now] - clock.at[self.first_frame[int(e)]])
                                                for e in result.entry_index])
            for e, ab, mg, ans in zip(result.entry_index.astype(int), result.abstained, result.margin,
                                      result.predicted_real_id.astype(int)):
                if ab and ans < 0:
                    ended.append("no name left")
                elif not ab:
                    ended.append("at once")
                elif n_left.get(int(e), 0) == 1:
                    ended.append("one name left")
                elif np.isfinite(mg) and mg >= self.tau:
                    ended.append("clear lead")
                elif now >= int(self.s_end[self.entry_stay[int(e)]]):
                    ended.append("left the view")
                else:
                    ended.append("deadline")
            result = result.assign(ended=ended)
        return wait, result, view

    def _evidence(self, team: str, label: int, lo: int, hi: int, own: int) -> list[int]:
        ids = self.team_stays[team]
        hit = ids[(self.s_start[ids] <= hi) & (self.s_end[ids] >= lo) & (ids != own)]
        return [int(s) for s in hit if int(self.history.labels[s]) == label]


def decisions(result) -> pd.DataFrame:
    """Per committed entry: delay (s), whether it waited, and how it ended ("at once" when not deferred)."""
    p = result.predictions
    ended = p["ended"] if "ended" in p else pd.Series("at once", index=p.index)
    return pd.DataFrame({"entry_index": p.entry_index.astype(int).to_numpy(), "delay_s": p.delay_s.astype(float).to_numpy(),
                         "abstained": p.abstained.astype(bool).to_numpy(), "ended": ended.fillna("at once").to_numpy()})
