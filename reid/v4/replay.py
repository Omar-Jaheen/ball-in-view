"""V4 replay: V3's pipeline with the partner clue, in independent or chained scoring.

One loop for both modes (same order of steps as V3's walker, reid/v3/state.py):
1. close tracks that ended (exit point, time and velocity stored under the name the system believes);
2. move continuing tracks;
3. team picture -> team centres; on-screen players with their believed names -> partners;
4. name the newcomers (only candidate / quick match / V4 score; same-frame teammates jointly);
5. reveal: independent mode = the truth (like V1-V3); chained mode = the system's own guess.
Before ``start`` the names are always the truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..data import AnswerKey, CameraView
from ..v2.model import assign_group, softmax_rank, with_pick_first
from ..v2.replay import RunLog, V2Result
from ..v3.model import V3Candidate, V3Event, V3Params, quick_match_v3, v3_log_score
from ..v3.state import WINDOWS, CameraState
from .partner import PartnerCfg, PartnerModel, log_clue


@dataclass(frozen=True)
class V4Params:
    v3: V3Params
    u_max: float = 0.0  # partner-clue weight for long absences; 0 = exactly V3
    u_half: float = 15.0  # s, time away at which the weight reaches half of u_max
    partner: PartnerCfg = PartnerCfg()

    def as_dict(self) -> dict:
        return {**self.v3.as_dict(), "u_max": self.u_max, "u_half": self.u_half,
                "partner_cell": self.partner.cell, "partner_dist": self.partner.dist, "partner_who": self.partner.who,
                "partner_mix": self.partner.mix}


@dataclass
class V4Event(V3Event):
    partners: tuple = field(default_factory=tuple)  # (slot, x, y) of on-screen players, system's names


def partner_weight(time_away: float, p: V4Params) -> float:
    """u(t) = u_max * t / (t + u_half): grows with time away like V2/V3's heatmap weight."""
    if p.u_max == 0:
        return 0.0
    if not math.isfinite(time_away):
        return p.u_max
    t = max(time_away, 0.0)
    return p.u_max * t / (t + p.u_half) if (t + p.u_half) > 0 else 0.0


def v4_log_score(c, ev: V4Event, models, pm: PartnerModel | None, p: V4Params) -> float:
    s = v3_log_score(c, ev, models, p.v3)
    u = partner_weight(c.time_away(ev.t), p)
    if u == 0.0 or pm is None:
        return s
    return s + u * log_clue(pm, c.slot, c.team, ev.entry_xy, ev.partners, p.partner)


def rank_v4(ev: V4Event, models, pm, p: V4Params):
    rest = softmax_rank({c.slot: v4_log_score(c, ev, models, pm, p) for c in ev.candidates})
    pick = quick_match_v3(ev, ev.candidates, p.v3)
    if pick is not None:
        return with_pick_first(pick, rest), True
    return rest, False


def replay_v4(
    view: CameraView,
    key: AnswerKey,
    slot_teams: list[str],
    gk_slots: set[int],
    start: int,
    models: dict,
    pm: PartnerModel | None,
    p: V4Params,
    *,
    mode: str = "independent",
    end: int | None = None,
    sample_every: int = 30,
    group: bool = True,
) -> RunLog:
    if mode not in ("independent", "chained"):
        raise ValueError(mode)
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
        names: dict[int, int | None] = {}
        if new and f >= start and f > 0:
            in_cam = {n for n in state.active.values() if n is not None}
            pool = [
                V3Candidate(slot=s, team=slot_teams[s], exit_t=state.exit_t[s], exit_xy=state.exit_xy[s], exit_v=state.exit_v[s])
                for s in range(state.n_slots)
                if s not in in_cam
            ]
            partners = tuple((n, state.hist[tr][-1][1], state.hist[tr][-1][2]) for tr, n in state.active.items() if n is not None)
            by_team: dict[str | None, list[int]] = {}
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
                    r, d = rank_v4(ev, models, pm, p)
                    events.append(ev)
                    rankings.append(r)
                    decided.append(d)
                if group and len(members) >= 2 and cands:
                    picks = assign_group([dict(r) for r in rankings])
                    rankings = [r if pk is None else with_pick_first(pk, r) for r, pk in zip(rankings, picks)]
                slots = {c.slot for c in cands}
                for tr, ev, r, d in zip(members, events, rankings, decided):
                    truth = key.slot_of(tr)
                    log.results.append(V2Result(ev, truth, r, d, len(members), truth in slots))
                    names[tr] = (r[0][0] if r else None) if mode == "chained" else truth
        for tr in new:
            state.reveal(tr, names[tr] if tr in names else key.slot_of(tr), t, xy[now[tr]])
        if f >= start and (f - start) % sample_every == 0:
            wrong = sum(1 for tr, n in state.active.items() if n != key.slot_of(tr))
            log.naming.append((t, len(state.active), wrong))
        prev_t = t
    return log
