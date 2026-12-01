"""V4.4: V4.3's learned structure with four scoring fixes, and the optional empty-slot clue.

score(X) = V3(X) + u(t_X) * [ agreement * centred partner clue(X) + c_slot * centred slot clue(X) ]

Fix 1, COMPARE: the partner clue is centred over the candidates that have one (clue - their mean);
       candidates without voters get 0. Adding the same number to every clue changes nothing.
Fix 2, ONE GATE: if V3's favourite left less than 5 s ago, nobody gets a partner term (V3 decides).
       Otherwise each candidate's u(t) is as before (0 below 5 s, then u_max (t-5)/(t-5+u_half)).
Fix 3, SMALL WEIGHT: u_max in a small range, and optionally only when V3's top two are within a
       margin m of each other (a near-tie).
Fix 4, BETTER ORDER: ahead/behind only between players in different lines; both axes only against
       a direct opponent; no left/right between teammates of the same line.
Empty slot: X's learned role slot (median position relative to the team centre, oriented to the
       team's attack) vs the newcomer's position relative to the current team centre:
       log N(entry | slot_X, spread_X), centred over all candidates (one owner per slot).
u_max = 0 gives exactly V3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..data import AnswerKey, CameraView
from ..v2.model import assign_group, softmax_rank, with_pick_first
from ..v2.replay import RunLog, V2Result
from ..v3.model import V3Candidate, V3Params, quick_match_v3, v3_log_score
from ..v3.state import WINDOWS, CameraState, training_points
from ..v4.replay import V4Event
from ..v41.core import GATE_S, ClueInfo, gated_u, nearest
from ..v42.company import CompanyModel
from ..v43.clue import Clue43Cfg, is_crowded
from ..v43.structure import Structure

ORDER_MARGIN = 2.0


# --------------------------------------------------------------------------- fix 4: order


def order_vote44(st: Structure, x: int, p: int, px: float, py: float, entry, better: bool) -> float | None:
    """V4.3's order vote, or (better=True) only the axes that carry information for this pair."""
    rx, rp = st.roles[x], st.roles[p]
    if better:
        opponent = p in st.partners[x]["opponents"]
        axes = []
        if opponent:
            axes = ["y", "x"]
        elif rx.line != rp.line:
            axes = ["x"]  # across lines: ahead / behind only
        # same line, same team: no order (left/right between line neighbours confused Blind and de Jong)
    else:
        axes = ["y", "x"]
    v, used = 0.0, False
    for axis in axes:
        delta = entry[1] - py if axis == "y" else entry[0] - px
        if abs(delta) < ORDER_MARGIN:
            continue
        q = st.pairs.p_order(x, p, axis, delta > 0)
        if q is None:
            continue
        v += math.log(q / st.pairs.typical_order(p, axis, delta > 0))
        used = True
    return v if used else None


def clue44(ev, st: Structure, cm: CompanyModel, cfg: Clue43Cfg, better_order: bool) -> ClueInfo:
    """V4.3's structural clue (same voters, company, crowd, agreement); order per fix 4 when asked.
    Returns ClueInfo with an extra ``has`` set: candidates that got at least one vote."""
    cc = cfg.company
    z = cm.zone(*ev.entry_xy)
    crowded = cfg.crowd_factor != 1.0 and is_crowded(ev, cfg)
    cf = cfg.crowd_factor if crowded else 1.0
    on = nearest(ev.partners, ev.entry_xy, radius=cfg.dist)
    clue, rows, by_voter, has = {}, [], {}, set()
    for c in ev.candidates:
        x = c.slot
        company_ok = cm.N[z, x] >= cc.min_n
        num = den = 0.0
        for d, p, px, py in (v for v in on if st.is_partner(x, v[1])):
            if p == x:
                continue
            vote, parts = 0.0, {}
            if cfg.a and company_ok:
                lift = cm.lift(z, x, p, cc.alpha)
                if lift is not None and lift > 0:
                    parts["company"], parts["lift"] = math.log(lift), lift
                    vote += cfg.a * parts["company"]
            if cfg.b:
                ov = order_vote44(st, x, p, px, py, ev.entry_xy, better_order)
                if ov is not None:
                    parts["order"] = ov
                    vote += cfg.b * ov
            if not parts or ("company" not in parts and "order" not in parts):
                continue
            w = math.exp(-d / 20.0) if cc.dist_weight else 1.0
            by_voter.setdefault(p, {})[x] = vote
            rows.append({"voter": p, "cand": x, "d": d, "w": w, "vote": vote, **parts})
            num += w * vote
            den += w
        clue[x] = cf * (num / den) if den > 0 else 0.0
        if den > 0:
            has.add(x)
    union = sorted({(d, p) for d, p, _, _ in on if p in by_voter})
    points = []
    for _, p in union[:3]:
        vs = by_voter[p]
        if len(vs) >= 2:
            points.append(max(vs, key=lambda s: (vs[s], -s)))
        elif len(vs) == 1 and next(iter(vs.values())) > 0:
            points.append(next(iter(vs)))
        else:
            points.append(None)
    info = ClueInfo(clue, points, rows)
    info.has, info.crowded, info.crowd_factor = has, crowded, cf
    info.slot = {}
    return info


# --------------------------------------------------------------------------- empty slot


@dataclass
class SlotModel:
    fwd: np.ndarray  # [S] median metres ahead of the team centre
    left: np.ndarray  # [S] median metres to the team's left
    sf: np.ndarray  # [S] spread ahead/behind (robust std, at least 3 m)
    sl: np.ndarray  # [S] spread left/right
    attack: dict  # team -> +1 / -1 (from the learned goalkeeper)
    teams: list


def train_slots(view: CameraView, key: AnswerKey, slot_teams: list[str], gk_for_team_picture: set[int], end: int, st: Structure) -> SlotModel:
    pts = training_points(view, key, slot_teams, gk_for_team_picture, end)
    S = len(slot_teams)
    ok = np.isfinite(pts["cx"])
    f = np.zeros(S), np.zeros(S), np.full(S, 10.0), np.full(S, 10.0)
    fwd, left, sf, sl = f
    for s in range(S):
        d = st.attack_dir[slot_teams[s]]
        m = ok & (pts["slot"] == s)
        if not np.any(m):
            continue
        rf = d * (pts["x"][m] - pts["cx"][m])
        rl = d * (pts["y"][m] - pts["cy"][m])
        fwd[s], left[s] = np.median(rf), np.median(rl)
        sf[s] = max(3.0, 1.4826 * np.median(np.abs(rf - fwd[s])))
        sl[s] = max(3.0, 1.4826 * np.median(np.abs(rl - left[s])))
    return SlotModel(fwd, left, sf, sl, dict(st.attack_dir), list(slot_teams))


def slot_clue(ev, sm: SlotModel) -> dict:
    """log density of the entry under each candidate's role slot (relative to his team's current centre)."""
    out = {}
    for c in ev.candidates:
        centre = ev.centres.get(c.team)
        if centre is None:
            continue
        d = sm.attack[c.team]
        rf = d * (ev.entry_xy[0] - centre[0])
        rl = d * (ev.entry_xy[1] - centre[1])
        x = c.slot
        out[x] = -0.5 * ((rf - sm.fwd[x]) / sm.sf[x]) ** 2 - 0.5 * ((rl - sm.left[x]) / sm.sl[x]) ** 2 - math.log(sm.sf[x] * sm.sl[x])
    return out


# --------------------------------------------------------------------------- scoring


@dataclass(frozen=True)
class Score44:
    u_max: float = 0.0
    u_half: float = 5.0
    center: bool = True  # fix 1
    event_gate: bool = True  # fix 2
    margin: float = math.inf  # fix 3: near-tie only (inf = always)
    c_slot: float = 0.0  # empty slot weight (0 = off)


def centred(values: dict, keys) -> dict:
    keys = [k for k in keys if k in values]
    if not keys:
        return {}
    mean = sum(values[k] for k in keys) / len(keys)
    return {k: values[k] - mean for k in keys}


def score_logs44(ev, models, p3: V3Params, info: ClueInfo | None, sp: Score44) -> dict:
    ls3 = {c.slot: v3_log_score(c, ev, models, p3) for c in ev.candidates}
    if info is None or sp.u_max == 0 or len(ev.candidates) < 2:
        return ls3
    fav = max(ev.candidates, key=lambda c: (ls3[c.slot], -c.slot))
    if sp.event_gate and fav.time_away(ev.t) < GATE_S:
        return ls3
    if math.isfinite(sp.margin):
        top = sorted(ls3.values(), reverse=True)
        if top[0] - top[1] > sp.margin:
            return ls3
    clue = centred(info.clue, getattr(info, "has", info.clue.keys())) if sp.center else dict(info.clue)
    slot = centred(getattr(info, "slot", {}), [c.slot for c in ev.candidates]) if sp.c_slot else {}
    out = {}
    for c in ev.candidates:
        u = gated_u(c.time_away(ev.t), sp.u_max, sp.u_half)
        add = info.agree * clue.get(c.slot, 0.0) + sp.c_slot * slot.get(c.slot, 0.0)
        out[c.slot] = ls3[c.slot] + u * add
    return out


def replay44(view, key, slot_teams, gk_slots, start, models, p3, clue_fn, sp: Score44, *, end=None, group=True) -> RunLog:
    """Same loop as reid/v41/core.py replay_clue (independent scoring), with V4.4's scoring."""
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
            pool = [V3Candidate(slot=s, team=slot_teams[s], exit_t=state.exit_t[s], exit_xy=state.exit_xy[s], exit_v=state.exit_v[s])
                    for s in range(state.n_slots) if s not in in_cam]
            partners = tuple((n, state.hist[tr][-1][1], state.hist[tr][-1][2]) for tr, n in state.active.items() if n is not None)
            by_team: dict = {}
            for tr in new:
                by_team.setdefault(str(teams[now[tr]]) if team_known else None, []).append(tr)
            for team, members in by_team.items():
                cands = [c for c in pool if team is None or c.team == team]
                events, rankings, decided = [], [], []
                for tr in members:
                    i = now[tr]
                    ev = V4Event(track=tr, frame=f, frame_index=int(view.frame_index[f]), t=t, entry_xy=(float(xy[i, 0]), float(xy[i, 1])),
                                 team=team, candidates=cands, camera_held=bool(view.camera_held[f]), same_frame_entries=len(new),
                                 centres=dict(centres), partners=partners)
                    info = clue_fn(ev) if (clue_fn is not None and sp.u_max > 0 and len(cands) >= 2) else None
                    ev.info = info
                    rest = softmax_rank(score_logs44(ev, models, p3, info, sp))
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


def make_clue_fn(st, cm, cfg: Clue43Cfg, better_order: bool, sm: SlotModel | None = None):
    def fn(ev):
        info = clue44(ev, st, cm, cfg, better_order)
        if sm is not None:
            info.slot = slot_clue(ev, sm)
        return info
    return fn
