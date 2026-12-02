"""V5 = V4.4 + a hard goalkeeper filter + zone partners. Each part switched off gives exactly V4.4.

Part 1, GOALKEEPER FILTER (no bonus anywhere): each learned goalkeeper's area is the box holding
  96 % of his on-camera training positions (V4.5's box, reid/v45/model.py). If the entry is farther
  than ``gk_margin`` m outside that box, the goalkeeper is removed from the candidate list, for the
  quick match and the score alike. A goalkeeper is never removed if he would be the last candidate.

Part 2, ZONE PARTNERS: V4.4 lets X's structural partners (the same list everywhere) vote. V5 learns,
  for every player X and every zone Z of the pitch (grid 9x4 or 6x3), X's top-k partners IN THAT ZONE
  from training frames only (teammates and opponents):
      lift(Z, X, P)      = how often P is within 20 m of X while X is in Z, compared with usual
                           (V4.2's company table, same smoothing),
      share(Z, X, P)     = the raw rate: frames with P within 20 m / frames of X in Z,
      stability(Z, X, P) = 1 / (1 + sd of their distance / 10 m), over those near frames,
      strength(Z, X, P)  = lift * stability.
  Partners = the k strongest P with lift > 1 (and at least MIN_NEAR near frames).
  If X has fewer than ``min_n`` sampled frames in Z, he falls back to his overall structural partners.
  At a re-entry in zone Z: for each candidate X, only X's zone partners who are ON SCREEN within
  ``dist`` m of the entry vote. vote = log lift(Z, X, P); weight = strength * exp(-d / 20 m).
      clue(X) = crowd factor * weighted mean of the votes      (0 and "no clue" if nobody votes)
  A partner who is not on screen says nothing (he is not evidence against X).
  Then exactly V4.4: centred over candidates with a clue, one time gate, near-tie margin, small
  weight u(t), agreement, crowd.

  AGREEMENT (V5): the 3 voters nearest to the entry (over all candidates' voters) each "point at"
  the candidate he gives the highest lift, BUT ONLY IF that lift is above 1. Otherwise he has no
  opinion. 3 of 3 point at the same player -> 1 (full push); 2 -> 0.5 (half push); else 0 (no push).
  (V4.4's rule differs in one detail: a voter with votes for 2+ candidates always points at his
  highest vote, even below lift 1.)
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

from ..data import AnswerKey, CameraView
from ..v2.model import assign_group, softmax_rank, with_pick_first
from ..v2.replay import RunLog, V2Result
from ..v3.model import V3Candidate, quick_match_v3
from ..v3.state import WINDOWS, CameraState
from ..v4.replay import V4Event
from ..v41.core import ClueInfo, nearest
from ..v42.company import HALF_L, HALF_W, STEP, CompanyModel, _zones
from ..v43.clue import Clue43Cfg, is_crowded
from ..v44.model import Score44, clue44, score_logs44
from ..v45.model import GkAreas, in_area

RADIUS = 20.0  # m, "near" for the zone company table
MIN_NEAR = 10  # sampled frames P must be near X in Z to be a zone partner
SEGMENT_S = 120.0  # s, the stable chained metric resets the names to the truth this often
MIN_SEGMENT_S = 60.0  # s, a final piece shorter than this is left out of the segment average


@dataclass(frozen=True)
class Cfg5:
    gk_filter: bool = False
    gk_margin: float = 10.0
    zone: bool = False
    grid: tuple = (9, 4)
    k: int = 4
    min_n: float = 100.0
    use_stability: bool = True


# --------------------------------------------------------------------------- part 1: goalkeeper filter


def gk_filter(cands, entry_xy, gk: GkAreas | None, margin: float) -> tuple[list, list]:
    """(kept candidates, removed goalkeeper slots). Removes only goalkeepers whose area is far from the entry."""
    if gk is None:
        return list(cands), []
    far = [c.slot for c in cands if c.slot in gk.box and not in_area(gk.box[c.slot], entry_xy, margin)]
    kept = [c for c in cands if c.slot not in far]
    if not kept:  # never empty the list
        return list(cands), []
    return kept, far


# --------------------------------------------------------------------------- part 2: zone partners


@dataclass
class ZoneModel:
    grid: tuple
    cm: CompanyModel  # N[Z, X], C[Z, X, P], typical[Z, P] (V4.2's table, radius 20 m)
    sd: np.ndarray  # [Z, X, P] sd of the distance on the near frames (nan if none)
    partners: dict  # (Z, X) -> [(P, lift, share, stability, strength)], strongest first; missing = fall back
    last_frame: int  # last training frame used
    alpha: float = 50.0

    def zone(self, x: float, y: float) -> int:
        return self.cm.zone(x, y)

    def zone_rc(self, z: int) -> tuple[int, int]:
        """(column, row), 1-based, as shown in the report."""
        return z // self.grid[1] + 1, z % self.grid[1] + 1


def train_zones(view: CameraView, key: AnswerKey, n_slots: int, end: int, grid=(9, 4), k: int = 4, min_n: float = 100.0,
                alpha: float = 50.0, use_stability: bool = True, step: int = STEP) -> ZoneModel:
    """One pass over training frames [0, end) on camera (the past only)."""
    Z, S = grid[0] * grid[1], n_slots
    N = np.zeros((Z, S))
    C = np.zeros((Z, S, S))
    D1 = np.zeros((Z, S, S))
    D2 = np.zeros((Z, S, S))
    last = -1
    for f in range(0, end, step):
        tracks, xy, _ = view.frame(f)
        if len(tracks) == 0:
            continue
        ok = np.isfinite(xy).all(axis=1)
        slots = np.array([key.slot_of(t) for t in tracks])[ok]
        xy = xy[ok]
        if len(slots) == 0:
            continue
        last = f
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        np.fill_diagonal(d, np.inf)
        z = _zones(xy, grid)
        np.add.at(N, (z, slots), 1.0)
        xi, pi = np.nonzero(d <= RADIUS)
        idx = (z[xi], slots[xi], slots[pi])
        np.add.at(C, idx, 1.0)
        np.add.at(D1, idx, d[xi, pi])
        np.add.at(D2, idx, d[xi, pi] ** 2)
    num = C.sum(axis=1)
    den = N.sum(axis=1, keepdims=True) - N
    typical = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    cm = CompanyModel(grid, RADIUS, N, C, typical)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = D1 / C
        sd = np.sqrt(np.maximum(D2 / C - mean ** 2, 0.0))
    return pick_partners(ZoneModel(grid, cm, sd, {}, last, alpha), k, min_n, use_stability)


def pick_partners(zm: ZoneModel, k: int, min_n: float, use_stability: bool = True) -> ZoneModel:
    """X's top-k partners in each zone where X has at least ``min_n`` sampled frames (same counts, new choice)."""
    cm, sd = zm.cm, zm.sd
    Z, S = cm.N.shape
    partners = {}
    for zz in range(Z):
        for x in range(S):
            if cm.N[zz, x] < min_n:
                continue
            rows = []
            for p in range(S):
                if p == x or cm.C[zz, x, p] < MIN_NEAR:
                    continue
                lift = cm.lift(zz, x, p, zm.alpha)
                if lift is None or lift <= 1.0:
                    continue
                stab = 1.0 / (1.0 + sd[zz, x, p] / 10.0) if use_stability else 1.0
                rows.append((p, float(lift), float(cm.C[zz, x, p] / cm.N[zz, x]), float(stab), float(lift * stab)))
            rows.sort(key=lambda r: (-r[4], r[0]))
            partners[(zz, x)] = rows[:k]
    return ZoneModel(zm.grid, cm, sd, partners, zm.last_frame, zm.alpha)


def zone_clue(ev, st, zm: ZoneModel, cfg43: Clue43Cfg) -> ClueInfo:
    """The zone-partner clue for every candidate (see the module docstring). Same ClueInfo as V4.4."""
    z = zm.zone(*ev.entry_xy)
    crowded = cfg43.crowd_factor != 1.0 and is_crowded(ev, cfg43)
    cf = cfg43.crowd_factor if crowded else 1.0
    on = nearest(ev.partners, ev.entry_xy, radius=cfg43.dist)
    clue, rows, lifts, has = {}, [], {}, set()
    for c in ev.candidates:
        x = c.slot
        zp = zm.partners.get((z, x))
        if zp is None:  # too little data for X in this zone: his overall structural partners
            mine = {p: None for p in range(len(st.roles)) if st.is_partner(x, p)}
            source = "structural"
        else:
            mine = {p: s for p, _, _, _, s in zp}
            source = "zone"
        num = den = 0.0
        for d, p, px, py in on:
            if p == x or p not in mine:
                continue
            lift = zm.cm.lift(z, x, p, zm.alpha)
            if lift is None or lift <= 0:
                continue
            strength = mine[p] if mine[p] is not None else 1.0
            w = strength * math.exp(-d / 20.0)
            vote = math.log(lift)
            n = zm.cm.N[z, x]
            rows.append({"voter": p, "cand": x, "d": d, "w": w, "vote": vote, "lift": lift, "strength": strength, "source": source,
                         "share": float(zm.cm.C[z, x, p] / n) if n > 0 else None, "usual": float(zm.cm.typical[z, p]), "zone": z})
            lifts.setdefault(p, {})[x] = lift
            num += w * vote
            den += w
        clue[x] = cf * (num / den) if den > 0 else 0.0
        if den > 0:
            has.add(x)
    union = sorted({(d, p) for d, p, _, _ in on if p in lifts})
    points = []
    for _, p in union[:3]:
        ls = lifts[p]
        best = max(ls, key=lambda s: (ls[s], -s))
        points.append(best if ls[best] > 1.0 else None)  # a voter only points if his lift is above 1
    info = ClueInfo(clue, points, rows)
    info.has, info.crowded, info.crowd_factor, info.slot, info.zone = has, crowded, cf, {}, z
    return info


def make_clue_fn5(st, cm, cfg43: Clue43Cfg, zm: ZoneModel | None):
    """V4.4's clue (zm None) or the zone-partner clue."""
    if zm is None:
        return lambda ev: clue44(ev, st, cm, cfg43, True)
    return lambda ev: zone_clue(ev, st, zm, cfg43)


# --------------------------------------------------------------------------- replay


@dataclass
class RunLog5(RunLog):
    removed: list = field(default_factory=list)  # (track, [goalkeeper slots removed])
    segments: list = field(default_factory=list)  # (segment index, t0, t1)
    identity: list = field(default_factory=list)  # (t, segment, on-screen players, correctly named)


def replay5(view, key, slot_teams, gk_slots, start, models, p3, clue_fn, sp: Score44, gk: GkAreas | None = None, gk_margin: float = 10.0, *,
            end=None, group=True, mode="independent", segment_s=SEGMENT_S, sample_every=5) -> RunLog5:
    """V4.4's loop (reid/v44/model.py replay44) with the goalkeeper filter (gk not None) and three modes:
    "independent" (names = truth after each re-entry, as V4.4), "chained" (the system keeps its own names),
    "segments" (chained, but every ``segment_s`` s of the test part all names reset to the truth).
    With gk None and mode "independent" it gives exactly replay44."""
    if mode not in ("independent", "chained", "segments"):
        raise ValueError(mode)
    end = view.n_frames if end is None else end
    team_known = view.team_known
    state = CameraState(slot_teams, gk_slots, WINDOWS)
    ref = CameraState(slot_teams, gk_slots, WINDOWS) if mode == "segments" else None  # always fed the truth
    log = RunLog5()
    prev_t = None
    t_start = None
    seg = -1
    for f in range(end):
        tracks, xy, teams = view.frame(f)
        t = float(view.time_s[f])
        now = {int(tr): i for i, tr in enumerate(tracks)}
        if ref is not None and f >= start:
            if t_start is None:
                t_start = t
            s_now = int((t - t_start) // segment_s)
            if s_now != seg:  # new segment: every name back to the truth
                seg = s_now
                state = copy.deepcopy(ref)
                log.segments.append((seg, t_start + seg * segment_s, t_start + (seg + 1) * segment_s))
        for stt in (state,) if ref is None else (state, ref):
            stt.close_exits(now, prev_t)
            stt.move(now, xy, t)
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
                cands0 = [c for c in pool if team is None or c.team == team]
                events, rankings, decided, cand_sets = [], [], [], []
                for tr in members:
                    i = now[tr]
                    exy = (float(xy[i, 0]), float(xy[i, 1]))
                    cands, removed = gk_filter(cands0, exy, gk, gk_margin)
                    if removed:
                        log.removed.append((tr, removed))
                    ev = V4Event(track=tr, frame=f, frame_index=int(view.frame_index[f]), t=t, entry_xy=exy,
                                 team=team, candidates=cands, camera_held=bool(view.camera_held[f]), same_frame_entries=len(new),
                                 centres=dict(centres), partners=partners)
                    ev.removed = removed
                    info = clue_fn(ev) if (clue_fn is not None and sp.u_max > 0 and len(cands) >= 2) else None
                    ev.info = info
                    rest = softmax_rank(score_logs44(ev, models, p3, info, sp))
                    pick = quick_match_v3(ev, cands, p3)
                    r = with_pick_first(pick, rest) if pick is not None else rest
                    events.append(ev)
                    rankings.append(r)
                    decided.append(pick is not None)
                    cand_sets.append({c.slot for c in cands})
                if group and len(members) >= 2 and cands0:
                    picks = assign_group([dict(r) for r in rankings])
                    rankings = [r if pk is None else with_pick_first(pk, r) for r, pk in zip(rankings, picks)]
                for tr, ev, r, d, slots in zip(members, events, rankings, decided, cand_sets):
                    truth = key.slot_of(tr)
                    log.results.append(V2Result(ev, truth, r, d, len(members), truth in slots))
                    names[tr] = truth if mode == "independent" else (r[0][0] if r else None)
        for tr in new:
            state.reveal(tr, names[tr] if tr in names else key.slot_of(tr), t, xy[now[tr]])
            if ref is not None:
                ref.reveal(tr, key.slot_of(tr), t, xy[now[tr]])
        if mode != "independent" and f >= start and (f - start) % sample_every == 0 and state.active:
            right = sum(1 for tr, n in state.active.items() if n == key.slot_of(tr))
            log.identity.append((t, seg, len(state.active), right))
            log.naming.append((t, len(state.active), len(state.active) - right))
        prev_t = t
    return log


def segment_scores(log: RunLog5) -> list[dict]:
    """Per segment: re-entries, chained top-1, and identity accuracy (% of on-screen player-time correctly named)."""
    seg_of = {}
    for s, t0, t1 in log.segments:
        seg_of[s] = (t0, t1)
    out = []
    t_end = max((t for t, *_ in log.identity), default=None)
    for s, (t0, t1) in sorted(seg_of.items()):
        if t_end is not None and t_end - t0 < MIN_SEGMENT_S:  # the last few seconds of the half are not a segment
            continue
        res = [r for r in log.results if t0 <= r.event.t < t1]
        ids = [(n, k) for t, sg, n, k in log.identity if sg == s]
        tot = sum(n for n, _ in ids)
        out.append({"segment": s, "t0": t0, "t1": t1, "events": len(res), "right": sum(r.correct for r in res),
                    "top1": (sum(r.correct for r in res) / len(res)) if res else None,
                    "identity": (sum(k for _, k in ids) / tot) if tot else None})
    return out


def zone_partner_table(zm: ZoneModel, x: int, z: int) -> list[dict]:
    rows = zm.partners.get((z, x))
    if rows is None:
        return []
    return [{"slot": p, "lift": round(l, 2), "share": round(sh, 3), "usual": round(float(zm.cm.typical[z, p]), 3),
             "stability": round(stb, 2), "strength": round(s, 2)} for p, l, sh, stb, s in rows]


__all__ = ["Cfg5", "ZoneModel", "train_zones", "zone_clue", "make_clue_fn5", "gk_filter", "replay5", "segment_scores",
           "zone_partner_table", "pick_partners", "HALF_L", "HALF_W", "SEGMENT_S"]
