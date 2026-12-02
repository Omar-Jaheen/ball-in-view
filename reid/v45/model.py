"""V4.5 = V4.4 + four additions. Each addition is off when its weight is 0 (then exactly V4.4).

Score of candidate X at a re-entry (independent of the additions, V4.4 first):

    V4.4(X) = V3(X) + u(t_X) * agreement * centred partner clue(X)          (reid/v44/model.py)
    V4.5(X) = V4.4(X) + sum over additions k of  c_k * g(t_X) * centred clue_k(X)

* one gate for the whole event: V3's favourite left less than 5 s ago -> no extra clue at all;
* an addition can also be limited to V3's near-ties (gap between V3's top two <= its margin);
* g(t) = 0 below 5 s, then (t - 5) / (t - 5 + 2): the same shape as V4.4's weight, at most 1;
* every clue is centred over the candidates it has a value for (only differences count).

Addition 1, LEFT TOGETHER: when 2+ teammates enter on the same frame they are named together
  (Hungarian). The joint naming gets a bonus  c_group * B  for name sets whose players left the
  camera together (same team, exit times within dt s, exit points within D m):
      B = (pairs that left together) / (newcomers - 1)  +  1 if the names are one whole departure group.
  Newcomers settled by the quick match, or whose favourite left < 5 s ago, keep their own name.
Addition 2, MEMORY OF DEPARTURES: when a player leaves, remember the named players within 10 m of
  his exit point (both teams). At a re-entry: clue(X) = sum over X's remembered players now on
  screen of  k * exp(-0.5 (d / sigma)^2),  d = their distance to the entry, k = partner_boost for
  X's structural partners, else 1.
Addition 3, TIGHTER EMPTY SLOT: only candidates away longer than ``min_away`` s whose role slot
  (team centre + learned offset) has no on-screen teammate within EMPTY_R m:
      clue(X) = -0.5 (distance(entry, slot_X) / spread)^2.
Addition 4, GOALKEEPER RULE: each goalkeeper's area = the box holding 96 % of his on-camera
  training positions. clue(GK) = +1 if the entry is inside the box widened by ``margin`` m, else -1;
  outfield candidates 0 (centred over all candidates).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..data import AnswerKey, CameraView
from ..v2.model import SCORE_FLOOR, assign_group, softmax_rank, with_pick_first
from ..v2.replay import RunLog, V2Result
from ..v3.model import V3Candidate, V3Params, quick_match_v3, v3_log_score
from ..v3.state import WINDOWS, CameraState, training_points
from ..v4.replay import V4Event
from ..v41.core import GATE_S, gated_u
from ..v44.model import Score44, SlotModel, centred, score_logs44

MEM_RADIUS = 10.0  # m, who was next to him when he left
EMPTY_R = 8.0  # m, a role slot is "empty" if no on-screen teammate is this close to it
G_HALF = 2.0  # s, the new clues' weight shape (same u_half as V4.4)
TOP_OPTIONS = 5  # names tried per newcomer in the "left together" joint naming


@dataclass(frozen=True)
class Add45:
    # 1. left together
    c_group: float = 0.0
    lt_dt: float = 2.0
    lt_d: float = 15.0
    # 2. memory of departures
    c_mem: float = 0.0
    mem_sigma: float = 10.0
    mem_partner: float = 2.0
    mem_margin: float = math.inf
    # 3. tighter empty slot
    c_tslot: float = 0.0
    tslot_spread: float = 5.0
    tslot_min_away: float = 20.0
    tslot_margin: float = math.inf
    # 4. goalkeeper rule
    c_gk: float = 0.0
    gk_margin: float = 10.0
    gk_gap: float = math.inf

    def only(self, k: str) -> "Add45":
        """This addition alone (the others' weights set to 0)."""
        z = {"group": "c_group", "mem": "c_mem", "tslot": "c_tslot", "gk": "c_gk"}
        return replace(self, **{v: 0.0 for kk, v in z.items() if kk != k})


# --------------------------------------------------------------------------- learned from training


@dataclass
class GkAreas:
    box: dict  # goalkeeper slot -> (xmin, xmax, ymin, ymax) of his on-camera training positions
    n: dict  # goalkeeper slot -> number of positions used
    last_frame: int  # last training frame used (for the "training only" test)


def train_gk_areas(view: CameraView, key: AnswerKey, slot_teams, gk_for_team_picture, end: int, st) -> GkAreas:
    """Goalkeepers are the LEARNED ones (V4.3's roles), positions from frames [0, end) on camera only."""
    pts = training_points(view, key, slot_teams, gk_for_team_picture, end)
    box, n = {}, {}
    for r in st.roles:
        if not r.gk:
            continue
        m = pts["slot"] == r.slot
        if m.sum() < 30:
            continue
        x, y = pts["x"][m], pts["y"][m]
        box[r.slot] = (float(np.percentile(x, 2)), float(np.percentile(x, 98)), float(np.percentile(y, 2)), float(np.percentile(y, 98)))
        n[r.slot] = int(m.sum())
    return GkAreas(box, n, int(pts["frame"].max()) if len(pts["frame"]) else -1)


def in_area(box, xy, margin: float) -> bool:
    x0, x1, y0, y1 = box
    return x0 - margin <= xy[0] <= x1 + margin and y0 - margin <= xy[1] <= y1 + margin


@dataclass
class Ctx45:
    """What the additions need besides the event: learned structure, slots, goalkeeper areas."""
    st: object
    sm: SlotModel
    gk: GkAreas
    slot_teams: list


# --------------------------------------------------------------------------- the three per-candidate clues


def g_weight(t: float) -> float:
    return gated_u(t, 1.0, G_HALF)


def mem_clue(ev, ctx: Ctx45, sigma: float, partner_boost: float) -> tuple[dict, set]:
    on = {p: (x, y) for p, x, y in ev.partners if p is not None}
    out, has = {}, set()
    for c in ev.candidates:
        mem = (getattr(ev, "memory", None) or {}).get(c.slot)
        if mem is None:  # never left the camera: no memory
            continue
        v = 0.0
        for p, _ in mem:
            if p in on:
                d = math.hypot(on[p][0] - ev.entry_xy[0], on[p][1] - ev.entry_xy[1])
                k = partner_boost if ctx.st.is_partner(c.slot, p) else 1.0
                v += k * math.exp(-0.5 * (d / sigma) ** 2)
        out[c.slot] = v
        has.add(c.slot)
    return out, has


def slot_xy(c, ev, sm: SlotModel):
    centre = ev.centres.get(c.team)
    if centre is None:
        return None
    d = sm.attack[c.team]
    return centre[0] + d * sm.fwd[c.slot], centre[1] + d * sm.left[c.slot]


def tslot_clue(ev, ctx: Ctx45, spread: float, min_away: float) -> tuple[dict, set]:
    out, has = {}, set()
    for c in ev.candidates:
        if not c.time_away(ev.t) > min_away:
            continue
        P = slot_xy(c, ev, ctx.sm)
        if P is None:
            continue
        taken = any(p is not None and ctx.slot_teams[p] == c.team and math.hypot(x - P[0], y - P[1]) <= EMPTY_R for p, x, y in ev.partners)
        if taken:
            continue
        d = math.hypot(ev.entry_xy[0] - P[0], ev.entry_xy[1] - P[1])
        out[c.slot] = -0.5 * (d / spread) ** 2
        has.add(c.slot)
    return out, has


def gk_clue(ev, ctx: Ctx45, margin: float) -> tuple[dict, set]:
    out = {c.slot: 0.0 for c in ev.candidates}
    for c in ev.candidates:
        if c.slot in ctx.gk.box:
            out[c.slot] = 1.0 if in_area(ctx.gk.box[c.slot], ev.entry_xy, margin) else -1.0
    return out, set(out)


def extra_clues(ev, ctx: Ctx45 | None, add: Add45) -> dict:
    """name -> (clue dict, has set, weight, margin) for the additions that are on."""
    out = {}
    if ctx is None:
        return out
    if add.c_mem:
        out["mem"] = (*mem_clue(ev, ctx, add.mem_sigma, add.mem_partner), add.c_mem, add.mem_margin)
    if add.c_tslot:
        out["tslot"] = (*tslot_clue(ev, ctx, add.tslot_spread, add.tslot_min_away), add.c_tslot, add.tslot_margin)
    if add.c_gk:
        out["gk"] = (*gk_clue(ev, ctx, add.gk_margin), add.c_gk, add.gk_gap)
    return out


def score_logs45(ev, models, p3: V3Params, info, sp: Score44, ctx: Ctx45 | None, add: Add45) -> dict:
    base = score_logs44(ev, models, p3, info, sp)  # exactly V4.4
    extras = extra_clues(ev, ctx, add) if len(ev.candidates) >= 2 else {}
    if not extras:
        return base
    ls3 = {c.slot: v3_log_score(c, ev, models, p3) for c in ev.candidates}
    fav = max(ev.candidates, key=lambda c: (ls3[c.slot], -c.slot))
    if fav.time_away(ev.t) < GATE_S:  # the one gate
        return base
    top = sorted(ls3.values(), reverse=True)
    gap = top[0] - top[1]
    out = dict(base)
    terms = {}
    for name, (clue, has, w, margin) in extras.items():
        if gap > margin:
            continue
        cen = centred(clue, has)
        for c in ev.candidates:
            v = w * g_weight(c.time_away(ev.t)) * cen.get(c.slot, 0.0)
            out[c.slot] += v
            terms.setdefault(name, {})[c.slot] = v
    ev.terms45 = terms
    return out


def gate_open(ev, models, p3) -> bool:
    ls3 = {c.slot: v3_log_score(c, ev, models, p3) for c in ev.candidates}
    fav = max(ev.candidates, key=lambda c: (ls3[c.slot], -c.slot))
    return fav.time_away(ev.t) >= GATE_S


# --------------------------------------------------------------------------- addition 1: left together


def left_together(a, b, dt: float, dmax: float) -> bool:
    if a.exit_t is None or b.exit_t is None or a.exit_xy is None or b.exit_xy is None:
        return False
    return abs(a.exit_t - b.exit_t) <= dt and math.hypot(a.exit_xy[0] - b.exit_xy[0], a.exit_xy[1] - b.exit_xy[1]) <= dmax


def departure_groups(cands, dt: float, dmax: float) -> list[set]:
    """Connected groups of candidates who left together (singletons left out)."""
    by = {c.slot: c for c in cands}
    parent = {s: s for s in by}

    def root(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    cl = list(cands)
    for i, a in enumerate(cl):
        for b in cl[i + 1:]:
            if a.team == b.team and left_together(a, b, dt, dmax):
                parent[root(a.slot)] = root(b.slot)
    groups = {}
    for s in by:
        groups.setdefault(root(s), set()).add(s)
    return [g for g in groups.values() if len(g) >= 2]


def group_bonus(names, cands_by_slot, groups, dt, dmax) -> float:
    k = len(names)
    if k < 2:
        return 0.0
    pairs = sum(1 for i, a in enumerate(names) for b in names[i + 1:]
                if a is not None and b is not None and left_together(cands_by_slot[a], cands_by_slot[b], dt, dmax))
    whole = 1.0 if any(set(names) == g for g in groups) else 0.0
    return pairs / (k - 1) + whole


def assign_group45(rankings, cands, fixed: list[bool], add: Add45) -> list:
    """V4.4's Hungarian naming; with c_group > 0, the joint naming with the left-together bonus."""
    picks = assign_group([dict(r) for r in rankings])
    if add.c_group == 0:
        return picks
    groups = departure_groups(cands, add.lt_dt, add.lt_d)
    if not groups:
        return picks
    by = {c.slot: c for c in cands}
    opts = []
    for r, pk, fx in zip(rankings, picks, fixed):
        if fx:
            opts.append([r[0][0]] if r else [None])
            continue
        o = [s for s, _ in r[:TOP_OPTIONS]]
        if pk is not None and pk not in o:
            o.append(pk)
        opts.append(o or [None])
    logp = [{s: math.log(max(q, SCORE_FLOOR)) for s, q in r} for r in rankings]

    def value(names):
        return sum(logp[i].get(s, math.log(SCORE_FLOOR)) for i, s in enumerate(names) if s is not None) + \
            add.c_group * group_bonus(names, by, groups, add.lt_dt, add.lt_d)

    best, best_v = list(picks), value(list(picks)) if len(set(p for p in picks if p is not None)) == len([p for p in picks if p is not None]) else -math.inf

    def rec(i, cur, used):
        nonlocal best, best_v
        if i == len(opts):
            v = value(cur)
            if v > best_v + 1e-12:
                best, best_v = list(cur), v
            return
        for s in opts[i]:
            if s is not None and s in used:
                continue
            cur.append(s)
            rec(i + 1, cur, used | ({s} if s is not None else set()))
            cur.pop()

    rec(0, [], set())
    return best


# --------------------------------------------------------------------------- replay (independent or chained)


@dataclass
class Group45:
    events: list
    rankings: list  # before the joint naming
    fixed: list
    truths: list
    cands: list


@dataclass
class RunLog45(RunLog):
    groups: list = field(default_factory=list)


def replay45(view, key, slot_teams, gk_slots, start, models, p3, clue_fn, sp: Score44, ctx: Ctx45 | None, add: Add45, *,
             end=None, group=True, mode="independent", sample_every=30) -> RunLog45:
    """V4.4's loop (reid/v44/model.py replay44) plus departure memory, the additions and chained mode.
    With Add45() (all weights 0) and mode "independent" it gives exactly replay44."""
    if mode not in ("independent", "chained"):
        raise ValueError(mode)
    end = view.n_frames if end is None else end
    team_known = view.team_known
    state = CameraState(slot_teams, gk_slots, WINDOWS)
    memory: dict[int, tuple] = {}  # slot -> ((p, distance at exit), ...) from his last exit
    log = RunLog45()
    prev_t = None
    any_extra = add.c_mem or add.c_tslot or add.c_gk
    for f in range(end):
        tracks, xy, teams = view.frame(f)
        t = float(view.time_s[f])
        now = {int(tr): i for i, tr in enumerate(tracks)}
        # departure memory: positions on the previous frame (the past only), names the system believes
        leaving = [tr for tr in state.active if tr not in now and state.active[tr] is not None]
        if leaving:
            last = {tr: (state.active[tr], state.hist[tr][-1][1], state.hist[tr][-1][2]) for tr in state.active if state.active[tr] is not None}
            for tr in leaving:
                n, x0, y0 = last[tr]
                memory[n] = tuple((p, math.hypot(px - x0, py - y0)) for tr2, (p, px, py) in last.items()
                                  if tr2 != tr and p != n and math.hypot(px - x0, py - y0) <= MEM_RADIUS)
        state.close_exits(now, prev_t)
        state.move(now, xy, t)
        centres = state.centres()
        new = [tr for tr in now if tr not in state.seen]
        names: dict[int, int | None] = {}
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
                    ev.memory = {c.slot: memory.get(c.slot) for c in cands if c.exit_t is not None}
                    info = clue_fn(ev) if (clue_fn is not None and sp.u_max > 0 and len(cands) >= 2) else None
                    ev.info = info
                    logs = score_logs45(ev, models, p3, info, sp, ctx, add) if any_extra else score_logs44(ev, models, p3, info, sp)
                    rest = softmax_rank(logs)
                    pick = quick_match_v3(ev, cands, p3)
                    r = with_pick_first(pick, rest) if pick is not None else rest
                    events.append(ev)
                    rankings.append(r)
                    decided.append(pick is not None)
                if group and len(members) >= 2 and cands:
                    fixed = [d or (len(cands) >= 2 and not gate_open(ev, models, p3)) for ev, d in zip(events, decided)]
                    log.groups.append(Group45(events, [list(r) for r in rankings], fixed, [key.slot_of(tr) for tr in members], cands))
                    picks = assign_group45(rankings, cands, fixed, add)
                    rankings = [r if pk is None else with_pick_first(pk, r) for r, pk in zip(rankings, picks)]
                slots = {c.slot for c in cands}
                for tr, ev, r, d in zip(members, events, rankings, decided):
                    truth = key.slot_of(tr)
                    log.results.append(V2Result(ev, truth, r, d, len(members), truth in slots))
                    names[tr] = (r[0][0] if r else None) if mode == "chained" else truth
        for tr in new:
            state.reveal(tr, names[tr] if tr in names else key.slot_of(tr), t, xy[now[tr]])
        if mode == "chained" and f >= start and (f - start) % sample_every == 0:
            wrong = sum(1 for tr, n in state.active.items() if n != key.slot_of(tr))
            log.naming.append((t, len(state.active), wrong))
        prev_t = t
    return log
