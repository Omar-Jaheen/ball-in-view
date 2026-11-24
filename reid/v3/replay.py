"""V3 replay (independent scoring only, like V1): collect the test events once, then score each method.

In independent mode the system is told the truth after each event, so the events (entry point,
candidates, exit points, exit velocities, team centres) are the same for every method. We collect
them once with the shared walker (state.py) and then rank them with each method's settings.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..data import AnswerKey, CameraView
from ..model import HeatmapModel
from ..v2.model import assign_group, with_pick_first
from ..v2.replay import V2Result
from .model import V3Candidate, V3Event, V3Params, rank_v3, heatmaps_from_points, model_xy
from .state import WINDOWS, training_points, walk


@dataclass
class Group:
    """Newcomers of one team (or all newcomers, team unknown) on one frame."""

    frame: int
    team: str | None
    events: list[V3Event]
    truths: list[int]


def collect_groups(
    view: CameraView,
    key: AnswerKey,
    slot_teams: list[str],
    gk_slots: set[int],
    start: int,
    end: int | None = None,
    windows=WINDOWS,
) -> list[Group]:
    team_known = view.team_known
    groups: list[Group] = []
    for fr in walk(view, key, slot_teams, gk_slots, end, windows):
        if not fr.new or fr.f < start or fr.f == 0:
            continue
        st = fr.state
        in_cam = {n for n in st.active.values() if n is not None}
        pool = [
            V3Candidate(slot=s, team=slot_teams[s], exit_t=st.exit_t[s], exit_xy=st.exit_xy[s], exit_v=st.exit_v[s])
            for s in range(st.n_slots)
            if s not in in_cam
        ]
        by_team: dict[str | None, list[int]] = {}
        for tr in fr.new:
            team = str(fr.teams[fr.now[tr]]) if team_known else None
            by_team.setdefault(team, []).append(tr)
        for team, members in by_team.items():
            candidates = [c for c in pool if team is None or c.team == team]
            events = []
            for tr in members:
                i = fr.now[tr]
                events.append(
                    V3Event(
                        track=tr,
                        frame=fr.f,
                        frame_index=int(view.frame_index[fr.f]),
                        t=fr.t,
                        entry_xy=(float(fr.xy[i, 0]), float(fr.xy[i, 1])),
                        team=team,
                        candidates=candidates,
                        camera_held=bool(view.camera_held[fr.f]),
                        same_frame_entries=len(fr.new),
                        centres=dict(fr.centres),
                    )
                )
            groups.append(Group(fr.f, team, events, [key.slot_of(tr) for tr in members]))
    return groups


def score_groups(groups: list[Group], models: dict, p: V3Params, group: bool = True) -> list[V2Result]:
    """Rank every event with settings ``p``; name same-frame newcomers jointly (V2's fix 3)."""
    out: list[V2Result] = []
    for g in groups:
        rankings, decided = [], []
        for ev in g.events:
            r, d = rank_v3(ev, models, p)
            rankings.append(r)
            decided.append(d)
        cands = g.events[0].candidates
        if group and len(g.events) >= 2 and cands:
            picks = assign_group([dict(r) for r in rankings])
            rankings = [r if pk is None else with_pick_first(pk, r) for r, pk in zip(rankings, picks)]
        slots = {c.slot for c in cands}
        for ev, truth, r, d in zip(g.events, g.truths, rankings, decided):
            out.append(V2Result(ev, truth, r, d, len(g.events), truth in slots))
    return out


# --------------------------------------------------------------------------- heatmaps


def train_models(
    view: CameraView,
    key: AnswerKey,
    slot_teams: list[str],
    gk_slots: set[int],
    end: int,
    wanted: set[tuple[str, float]],
    abs_models: dict[float, HeatmapModel] | None = None,
) -> dict[tuple[str, float], HeatmapModel]:
    """Heatmaps for each (variant, cell) in ``wanted`` from frames [0, end).

    "abs" reuses V1's train_heatmaps (passed in as ``abs_models``) so it is exactly V2's heatmap.
    """
    from ..model import Grid, train_heatmaps

    models: dict[tuple[str, float], HeatmapModel] = {}
    pts = None
    for variant, cell in sorted(wanted):
        if variant == "abs":
            m = (abs_models or {}).get(cell)
            models[(variant, cell)] = m if m is not None else train_heatmaps(view, key, len(slot_teams), end, Grid(cell))
            continue
        if pts is None:
            pts = training_points(view, key, slot_teams, gk_slots, end)
        models[(variant, cell)] = relative_heatmaps(pts, len(slot_teams), Grid(cell), variant)
    return models


def relative_heatmaps(pts: dict, n_slots: int, grid, variant: str) -> HeatmapModel:
    xs, ys = [], []
    for x, y, cx, cy in zip(pts["x"], pts["y"], pts["cx"], pts["cy"]):
        centre = None if (cx != cx) else (cx, cy)  # NaN -> no centre known
        mx, my = model_xy((x, y), centre, variant)
        xs.append(mx)
        ys.append(my)
    return heatmaps_from_points(pts["slot"], xs, ys, n_slots, grid)
