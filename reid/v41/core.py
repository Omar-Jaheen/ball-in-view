"""Shared by V4.1 and V4.2: time gate, agreement rule, and the replay.

Score of candidate X at a re-entry:

    log score = V3 log score + u(t) * agreement * clue(X)

* u(t)       = 0 if X's time away t < 5 s, else u_max * (t - 5) / (t - 5 + u_half)   (never seen: u_max)
* agreement  = from the 3 voters nearest to the entry: each "points at" the candidate he favours most.
               all 3 point at the same one -> 1; two point at the same one -> 0.5; otherwise -> 0.
               (Fewer than 2 pointing voters -> 0.)  0 means exactly V3 for this re-entry.
* clue(X)    = the version's log clue (V4.1: offset partner maps; V4.2: zone company).

The rest is V3's pipeline: only candidate -> him; quick match (closest fit); newcomers of one team on
the same frame named together (Hungarian). With u_max = 0 the answers are exactly V3's.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from ..data import AnswerKey, CameraView
from ..v2.model import assign_group, softmax_rank, with_pick_first
from ..v2.replay import RunLog, V2Result
from ..v3.model import V3Candidate, V3Params, quick_match_v3, v3_log_score
from ..v3.state import WINDOWS, CameraState
from ..v4.replay import V4Event

GATE_S = 5.0


def gated_u(time_away: float, u_max: float, u_half: float) -> float:
    if u_max == 0:
        return 0.0
    if not math.isfinite(time_away):
        return u_max
    if time_away < GATE_S:
        return 0.0
    x = time_away - GATE_S
    return u_max * x / (x + u_half) if (x + u_half) > 0 else 0.0


def agreement(points: list) -> float:
    """``points``: what each of the (up to) 3 nearest voters points at (a slot, or None = no opinion)."""
    pts = [p for p in points[:3] if p is not None]
    if len(pts) < 2:
        return 0.0
    top = Counter(pts).most_common(1)[0][1]
    if top == 3:
        return 1.0
    if top == 2:
        return 0.5
    return 0.0


@dataclass
class ClueInfo:
    clue: dict  # candidate slot -> log clue (0 = neutral)
    points: list  # what the 3 nearest voters point at
    voters: list = field(default_factory=list)  # details for the worked examples

    @property
    def agree(self) -> float:
        return agreement(self.points)


ClueFn = Callable[[V4Event], ClueInfo]


@dataclass(frozen=True)
class GateParams:
    u_max: float = 0.0
    u_half: float = 15.0


def score_logs(ev: V4Event, models, p3: V3Params, info: ClueInfo | None, g: GateParams) -> dict:
    logs = {}
    for c in ev.candidates:
        s = v3_log_score(c, ev, models, p3)
        if info is not None and g.u_max > 0:
            u = gated_u(c.time_away(ev.t), g.u_max, g.u_half)
            if u:
                s += u * info.agree * info.clue.get(c.slot, 0.0)
        logs[c.slot] = s
    return logs


def replay_clue(
    view: CameraView,
    key: AnswerKey,
    slot_teams: list[str],
    gk_slots: set[int],
    start: int,
    models: dict,
    p3: V3Params,
    clue_fn: ClueFn | None,
    g: GateParams,
    *,
    end: int | None = None,
    group: bool = True,
) -> RunLog:
    """Independent scoring (the truth is revealed after each re-entry), same loop as reid/v4/replay.py."""
    end = view.n_frames if end is None else end
    team_known = view.team_known
    state = CameraState(slot_teams, gk_slots, WINDOWS)
    log = RunLog()
    prev_t = None
    for f in range(end):
        tracks, xy, teams = view.frame(f)
        t = float(view.time_s[f])
        now = {int(tr): i for i, tr in enumerate(tracks)}
        state.close_exits(now, prev_t)
        state.move(now, xy, t)
        centres = state.centres()
        new = [tr for tr in now if tr not in state.seen]
        if new and f >= start and f > 0:
            in_cam = {n for n in state.active.values() if n is not None}
            pool = [
                V3Candidate(slot=s, team=slot_teams[s], exit_t=state.exit_t[s], exit_xy=state.exit_xy[s], exit_v=state.exit_v[s])
                for s in range(state.n_slots)
                if s not in in_cam
            ]
            # voters: players already named and on screen; this frame's newcomers are not in it yet
            partners = tuple((n, state.hist[tr][-1][1], state.hist[tr][-1][2]) for tr, n in state.active.items() if n is not None)
            by_team: dict = {}
            for tr in new:
                by_team.setdefault(str(teams[now[tr]]) if team_known else None, []).append(tr)
            for team, members in by_team.items():
                cands = [c for c in pool if team is None or c.team == team]
                events, rankings, decided = [], [], []
                for tr in members:
                    i = now[tr]
                    ev = V4Event(
                        track=tr, frame=f, frame_index=int(view.frame_index[f]), t=t,
                        entry_xy=(float(xy[i, 0]), float(xy[i, 1])), team=team, candidates=cands,
                        camera_held=bool(view.camera_held[f]), same_frame_entries=len(new),
                        centres=dict(centres), partners=partners,
                    )
                    info = clue_fn(ev) if (clue_fn is not None and g.u_max > 0 and len(cands) >= 2) else None
                    ev.info = info
                    rest = softmax_rank(score_logs(ev, models, p3, info, g))
                    pick = quick_match_v3(ev, cands, p3)
                    r = with_pick_first(pick, rest) if pick is not None else rest
                    events.append(ev)
                    rankings.append(r)
                    decided.append(pick is not None)
                if group and len(members) >= 2 and cands:
                    picks = assign_group([dict(r) for r in rankings])
                    rankings = [r if pk is None else with_pick_first(pk, r) for r, pk in zip(rankings, picks)]
                slots = {c.slot for c in cands}
                for tr, ev, r, d in zip(members, events, rankings, decided):
                    truth = key.slot_of(tr)
                    log.results.append(V2Result(ev, truth, r, d, len(members), truth in slots))
        for tr in new:
            state.reveal(tr, key.slot_of(tr), t, xy[now[tr]])
        prev_t = t
    return log


def nearest(partners, entry, k: int | None = None, radius: float | None = None):
    """On-screen players sorted by distance to the entry: [(d, slot, x, y)], optionally only within ``radius``, at most ``k``."""
    out = sorted((math.hypot(entry[0] - x, entry[1] - y), p, x, y) for p, x, y in partners if p is not None)
    if radius is not None:
        out = [o for o in out if o[0] <= radius]
    return out if k is None else out[:k]
