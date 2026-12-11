"""Phase 3, Stage 17: steadier re-anchoring on top of (b) re-anchoring to roster zones. See CLAUDE.md.

Simple picture
--------------
Once a second (b) re-anchoring compares each team's labelled players on screen with the roster zones of their names
and, if a different order of the names fits clearly better (margin 100 m^2 per moved player), moves the names. The
error breakdown showed that half of the wrong-name time starts with such a move breaking a right name. Three knobs:

* ``W`` (position window, s): a player's position for the zone fit is his mean in-view position over the last W s of
  his current time on screen (frames up to the check only). W = 3 s is (b).
* ``P`` (patience): the team's proposal (the whole set of moves) is applied only if the same proposal came at P
  checks in a row; anything else (no proposal, another one) restarts the count; so does a move. P = 1 is (b).
* ``L`` (protect confident names): a player whose name came from his entry decision with lead >= L (the Stage 7
  lead recorded at that decision), the name being the ranker's first choice, cannot be moved by re-anchoring, for
  that time on screen only (a continuation of it included; a new entry decides again). L = None is (b).

With (W, P, L) = (3, 1, None) this is exactly (b).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.reid import lineup as L
from app.reid.chain_plus import ANCHOR_MIN_PLAYERS, ChainOptions

FPS = 30
BASE = (3.0, 1, None)                     # (W seconds, P checks, L lead) = (b)


class SteadyChain(L.ZoneAnchorChain):
    def __init__(self, obs, lineup, zones, w, window_s: float = 3.0, patience: int = 1, protect: float | None = None,
                 **kw):
        super().__init__(obs, lineup, zones, w, **kw)
        self.window_s, self.patience, self.protect = float(window_s), int(patience), protect
        self.window_frames = int(round(self.window_s * FPS))
        self.lead_at: dict[int, tuple[float, bool, int]] = {}   # stay -> (lead, first choice, decided frame)
        self.protected: set[int] = set()
        self._streak: dict[str, tuple[dict, int]] = {}         # team -> (last proposal, checks in a row)
        self.anchor_log: list[tuple[int, int]] = []             # (stay, frame) of every re-anchoring move
        self.proposals: list[dict] = []                         # tests: every proposal and whether it was applied
        self.windows: list[tuple[int, int, int, int]] = []      # tests: (stay, frame, first, last frame used)
        self.guarded_checks = 0                                 # checks with at least one protected player

    @staticmethod
    def options(margin: float) -> ChainOptions:
        return ChainOptions(anchor_margin=float(margin))

    # ---- position over the last W s of the current time on screen ------------------------------------------
    def _position(self, stay: int, frame: int):
        arrays = self.history.base.by_slot[int(self.s_slot[stay])]
        frames = arrays["frame_index"]
        hi = min(int(self.s_hi[stay]), int(np.searchsorted(frames, frame, side="right")))
        lo = max(int(self.s_lo[stay]), int(np.searchsorted(frames, frame - self.window_frames, side="left")))
        if len(self.windows) < 20000:
            self.windows.append((int(stay), int(frame), int(frames[lo]), int(frames[hi - 1])))
        return float(arrays["x"][lo:hi].mean()), float(arrays["y"][lo:hi].mean()), int(arrays["period"][hi - 1])

    # ---- the lead of each entry decision, recorded when it is made ---------------------------------------
    def _decide(self, indices, now, cost_fn, opts):
        wait, result, view = super()._decide(indices, now, cost_fn, opts)
        if result is not None and len(result):
            for e, ans, mg, rk in zip(result.entry_index.astype(int), result.predicted_real_id.astype(int),
                                      result.margin, result.ranking):
                stay = int(self.entry_stay[int(e)])
                first = bool(len(rk) and int(rk[0]) == int(ans) and ans >= 0)
                self.lead_at[stay] = (float(mg), first, int(now))
                if self.protect is not None and first and float(mg) >= float(self.protect):
                    self.protected.add(stay)
        return wait, result, view

    def _give_continuation(self, stay: int, label: int) -> None:
        super()._give_continuation(stay, label)
        if self.continues[stay] in self.protected:           # same time on screen (no new entry decision)
            self.protected.add(int(stay))

    # ---- re-anchoring with patience and protection ---------------------------------------------------------
    def _anchor(self, frame: int, opts) -> None:
        self._now = int(frame)
        for team in self.team_stays:
            proposal = self._proposal(str(team), frame, opts)
            last, count = self._streak.get(str(team), ({}, 0))
            count = count + 1 if proposal and proposal == last else (1 if proposal else 0)
            apply = bool(proposal) and count >= self.patience
            if proposal:
                self.proposals.append({"team": str(team), "frame": int(frame), "proposal": dict(proposal),
                                       "count": count, "applied": apply})
            if not apply:
                self._streak[str(team)] = (proposal, count)
                continue
            self._streak[str(team)] = ({}, 0)
            for stay in proposal:
                self._unfile(stay)
            for stay, label in proposal.items():
                self._refile(stay, label)
                self.timelines[stay].append((int(frame), int(label)))
                self.anchor_log.append((int(stay), int(frame)))
            self.counters["anchor_fixes"] += 1
            self.counters["anchor_relabels"] += len(proposal)

    def _proposal(self, team: str, frame: int, opts) -> dict:
        """(b)'s move for one team at this check ({stay: new name}), or {} (same test and tie-break as (b))."""
        stays = self._stays_at(team, frame)
        labels = self.history.labels[stays]
        keep = np.array([int(l) >= 0 and self.lineup.side.get(int(l)) == str(team) for l in labels], dtype=bool)
        stays, labels = stays[keep], labels[keep]
        if len(stays) < ANCHOR_MIN_PLAYERS:
            return {}
        order = np.lexsort((stays, labels))
        stays, labels = stays[order], labels[order]
        positions = np.array([self._position(int(s), frame) for s in stays])
        period = int(positions[0, 2])
        target, has = self.targets(labels, str(team), period)
        movable = [k for k in range(len(stays)) if int(stays[k]) in self.predicted_stays]
        guarded = [k for k in movable if int(stays[k]) in self.protected]
        movable = [k for k in movable if int(stays[k]) not in self.protected]
        if len(movable) < 2:
            return {}
        p = positions[:, :2]
        shift = np.median(p - target, axis=0)                 # protected players still count in the shift
        self.counters["anchor_checks"] += 1
        self.zone_used += int((~has[movable]).sum())
        m = movable
        cost = ((p[m][:, None, :] - (target[m] + shift)[None, :, :]) ** 2).sum(axis=2)
        row, col = linear_sum_assignment(cost + L.TIE_COST * (1.0 - np.eye(len(m))))
        changed = [(m[a], m[b]) for a, b in zip(row, col) if a != b]
        gain = float(np.trace(cost) - cost[row, col].sum())
        self.guarded_checks += int(bool(guarded))
        if len(changed) >= 2 and gain / len(changed) > opts.anchor_margin:
            return {int(stays[a]): int(labels[b]) for a, b in changed}
        return {}
