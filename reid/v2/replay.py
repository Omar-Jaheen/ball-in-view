"""V2 replay: methods, group entries, and the two scoring modes.

* ``independent`` (like V1): after each event the system is told the truth, so every
  event starts from correct names.
* ``chained`` (honest): the system keeps its OWN names. A wrong name sticks: that
  player's later exit is stored under the wrong name, candidates are the players
  the system believes are out, and the true player may still be believed "in camera".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from ..data import AnswerKey, CameraView
from ..model import (
    Candidate,
    HeatmapModel,
    Ranking,
    pipeline,
    predict_last_seen,
    predict_random,
    predict_reentry,
    quick_match_fits,
)
from ..replay import Event
from .model import V2Params, assign_group, predict_v2_score, quick_match_v2, with_pick_first

V1_T = 3.0
V1_CELL = 5.0


@dataclass
class Context:
    models: dict[float, HeatmapModel]  # cell size -> heatmaps
    params: V2Params


@dataclass(frozen=True)
class Method:
    key: str
    label: str
    rank: Callable[[Event, Context], tuple[Ranking, bool]]  # -> (ranking, decided by quick match)
    group: bool = False  # name same-frame entries together (fix 3)


# --------------------------------------------------------------------------- the methods


def _random(ev, ctx):
    return predict_random(ev.entry_xy, ev.t, ev.candidates), False


def _last_seen(ev, ctx):
    return predict_last_seen(ev.entry_xy, ev.t, ev.candidates), False


def _v1(ev, ctx):
    """V1 pipeline exactly as in V1: quick match (8 m/s, T = 3 s), else the heatmap (5 m cells)."""
    return pipeline(ev.entry_xy, ev.t, ev.candidates, ctx.models[V1_CELL], V1_T, step2=predict_reentry)


def _fix1(ev, ctx):
    """V1 quick match, but the V2 score (distance first, heatmap helper) instead of the heatmap."""
    p, model = ctx.params, ctx.models[ctx.params.cell]
    rest = predict_v2_score(ev.entry_xy, ev.t, ev.candidates, model, p)
    fits = quick_match_fits(ev.entry_xy, ev.t, ev.candidates, V1_T)
    if len(fits) == 1:
        return with_pick_first(fits[0].slot, rest), True
    return rest, False


def _fix2(ev, ctx):
    """V2 quick match (tuned speed and T, closest fit wins), else V1's heatmap."""
    p = ctx.params
    rest = predict_reentry(ev.entry_xy, ev.t, ev.candidates, ctx.models[V1_CELL])
    pick = quick_match_v2(ev.entry_xy, ev.t, ev.candidates, p.T, p.speed)
    if pick is not None:
        return with_pick_first(pick, rest), True
    return rest, False


def _v2(ev, ctx):
    p, model = ctx.params, ctx.models[ctx.params.cell]
    rest = predict_v2_score(ev.entry_xy, ev.t, ev.candidates, model, p)
    pick = quick_match_v2(ev.entry_xy, ev.t, ev.candidates, p.T, p.speed)
    if pick is not None:
        return with_pick_first(pick, rest), True
    return rest, False


METHODS = {
    "random": Method("random", "Random", _random),
    "last_seen": Method("last_seen", "Last seen", _last_seen),
    "v1": Method("v1", "V1 pipeline", _v1),
    "fix1": Method("fix1", "V1 + fix 1 (distance-first score)", _fix1),
    "fix2": Method("fix2", "V1 + fix 2 (better quick match)", _fix2),
    "fix3": Method("fix3", "V1 + fix 3 (group entries)", _v1, group=True),
    "v2": Method("v2", "V2 full", _v2, group=True),
    # Extra ablation: V2 with one fix taken away.
    "v2_no1": Method("v2_no1", "V2 without fix 1", _fix2, group=True),
    "v2_no2": Method("v2_no2", "V2 without fix 2", _fix1, group=True),
    "v2_no3": Method("v2_no3", "V2 without fix 3", _v2),
}


# --------------------------------------------------------------------------- replay


@dataclass
class V2Result:
    event: Event
    truth: int
    ranking: Ranking
    decided: bool  # this method's quick match decided
    group_size: int  # newcomers of the same team (setting a) on this frame
    truth_in_candidates: bool

    @property
    def guess(self) -> int | None:
        return self.ranking[0][0] if self.ranking else None

    @property
    def correct(self) -> bool:
        return self.guess == self.truth


@dataclass
class RunLog:
    results: list[V2Result] = field(default_factory=list)
    # (time s, tracks on screen, tracks with a wrong name) sampled through the scored part
    naming: list[tuple[float, int, int]] = field(default_factory=list)


def _reorder(ranking: Ranking, pick: int | None) -> Ranking:
    if pick is None:
        return ranking
    return with_pick_first(pick, ranking)


def replay_v2(
    view: CameraView,
    key: AnswerKey,
    slot_teams: list[str],
    start: int,
    method: Method,
    ctx: Context,
    *,
    mode: str = "independent",
    end: int | None = None,
    sample_every: int = 30,
) -> RunLog:
    """Walk frames 0..end-1; score re-entries on frames [start, end).

    Before ``start`` names are always the truth (training part, kick-off).
    """
    if mode not in ("independent", "chained"):
        raise ValueError(mode)
    end = view.n_frames if end is None else end
    team_known = view.team_known
    n_slots = len(slot_teams)

    active: dict[int, int | None] = {}  # track -> name the system believes
    last_xy: dict[int, tuple[float, float]] = {}
    exit_t: list[float | None] = [None] * n_slots
    exit_xy: list[tuple[float, float] | None] = [None] * n_slots
    seen: set[int] = set()
    log = RunLog()
    prev_t = None

    for f in range(end):
        tracks, xy, teams = view.frame(f)
        t = float(view.time_s[f])
        now = {int(tr): i for i, tr in enumerate(tracks)}

        for tr in [tr for tr in active if tr not in now]:
            name = active.pop(tr)
            pos = last_xy.pop(tr)
            if name is not None:  # the exit is stored under the name the system believes
                exit_t[name] = prev_t
                exit_xy[name] = pos

        new = [tr for tr in now if tr not in seen]
        if new:
            names: dict[int, int | None] = {}
            if f >= start and f > 0:
                in_cam = {n for n in active.values() if n is not None}
                pool = [
                    Candidate(slot=s, team=slot_teams[s], exit_t=exit_t[s], exit_xy=exit_xy[s])
                    for s in range(n_slots)
                    if s not in in_cam
                ]
                groups: dict[str | None, list[int]] = {}
                for tr in new:
                    team = str(teams[now[tr]]) if team_known else None
                    groups.setdefault(team, []).append(tr)
                for team, members in groups.items():
                    candidates = [c for c in pool if team is None or c.team == team]
                    events, rankings, decided = [], [], []
                    for tr in members:
                        i = now[tr]
                        ev = Event(
                            track=tr,
                            frame=f,
                            frame_index=int(view.frame_index[f]),
                            t=t,
                            entry_xy=(float(xy[i, 0]), float(xy[i, 1])),
                            team=team,
                            candidates=candidates,
                            camera_held=bool(view.camera_held[f]),
                            same_frame_entries=len(new),
                        )
                        ranking, dec = method.rank(ev, ctx)
                        events.append(ev)
                        rankings.append(ranking)
                        decided.append(dec)
                    if method.group and len(members) >= 2 and candidates:
                        picks = assign_group([dict(r) for r in rankings])
                        rankings = [_reorder(r, pk) for r, pk in zip(rankings, picks)]
                    cand_slots = {c.slot for c in candidates}
                    for tr, ev, ranking, dec in zip(members, events, rankings, decided):
                        truth = key.slot_of(tr)
                        log.results.append(
                            V2Result(ev, truth, ranking, dec, len(members), truth in cand_slots)
                        )
                        names[tr] = (ranking[0][0] if ranking else None) if mode == "chained" else truth
            for tr in new:
                seen.add(tr)
                active[tr] = names[tr] if tr in names else key.slot_of(tr)

        for tr, i in now.items():
            last_xy[tr] = (float(xy[i, 0]), float(xy[i, 1]))
        if f >= start and (f - start) % sample_every == 0:
            wrong = sum(1 for tr, n in active.items() if n != key.slot_of(tr))
            log.naming.append((t, len(active), wrong))
        prev_t = t
    return log
