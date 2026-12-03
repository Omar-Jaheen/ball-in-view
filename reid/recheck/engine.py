"""The re-check engine: BASE naming at the entry, evidence over time, and the re-check methods R0-R4.

BASE = V4.4 + goalkeeper hard filter (V5's filter, margin 10 m): at the entry it names newcomers exactly as
reid/v5/model.py replay5 with the goalkeeper filter (zone partners are NOT a one-frame vote here).

Evidence (collected every SAMPLE frames from in-camera positions up to the current frame only):
  E1 exit point + running direction: V3's log closeness at the entry                  (entry decisions only)
  E2 role over time: mean log team-relative heatmap of the candidate at the player's positions
  E3 structural partners: V4.4's company clue (structural voters within 20 m, crowd factor), averaged over time
  E4 departure memory: players near the candidate when he last left, now around this player (Gaussian, 5 m)
  E5 left together: other newcomers of the same team (entered within 3 s) whose current names left together
     with the candidate (exit times within 1 s, exit points within 20 m: Run A's validation choice) (entry decisions only)
  E6 empty slot: the candidate's role slot (team centre + learned offset) has no other teammate within 8 m and
     this player is near it: -0.5 (distance / 5 m)^2, averaged
  E7 goalkeeper filter: a keeper whose area is > 10 m from the player's position is not a candidate
  E8 movement fingerprint: Gaussian log-likelihood of the player's 4 movement features over the window
     (only after e8_min seconds)
  E9 zone partners over time: the candidate's zone partners (learned per 9x4 zone) near this player
     (circle 8 / 10 m or nearest 1-2), in the zone where the player is now, where the candidate left, or both

Score of candidate X for one player = sum_k w_k * centred E_k(X)  (centred over the candidates that have a
value; a candidate without a value gets 0: an absent partner is not evidence against him).

Methods (each on top of the previous one):
  R0 BASE, no re-check.
  R1 watch him: W s after the entry, confirm or change the name (change if another candidate is better by m1).
  R2 every K s, re-score all on-screen names of a team together (Hungarian; off-screen teammates' names allowed),
     over the last L s with E2, E3, E4, E7, E8, E9 (E6 in R4). Each player's current name gets a "stay" bonus m2,
     so a swap happens only when it gains more than m2 for every player it changes.
  R3 keep two guesses: when BASE's top two are within ``tie`` (log), keep both open and decide as soon as the
     evidence separates them by m3 (or after W3 s).
  R4 R3 + E6 (empty slot) with its own weight.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from ..v2.model import assign_group, softmax_rank, with_pick_first
from ..v2.replay import V2Result
from ..v3.model import V3Candidate, log_closeness_v3, quick_match_v3
from ..v3.state import WINDOWS, CameraState
from ..v4.replay import V4Event
from ..v43.clue import in_box
from ..v44.model import score_logs44
from ..v45.model import in_area, left_together
from ..v5.model import gk_filter
from .learn import SAMPLE, movement_features

EVIDENCE = ("e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9")
R1_EVIDENCE = ("e1", "e2", "e3", "e4", "e5", "e7", "e8", "e9")  # + e6 in R4
R2_EVIDENCE = ("e2", "e3", "e4", "e7", "e8", "e9")  # + e6 in R4
MEM_RADIUS = 10.0
MEM_SIGMA = 5.0
LT_DT, LT_D = 1.0, 20.0  # Run A's validation choice for "left together"
PEER_S = 3.0  # newcomers within 3 s count as entering together (E5)
EMPTY_R = 8.0
SLOT_SPREAD = 5.0
GK_MARGIN = 10.0
KEEP_S = 15.0  # s of samples kept per player
CROWD_R, CROWD_N, CROWD_F = 15.0, 4, 0.5  # V4.4's crowd rule
HOLD_S = 3.0  # injected errors: caught = right names kept this long


@dataclass(frozen=True)
class Method:
    name: str = "R0"
    w: tuple = (("e1", 1.0), ("e2", 1.0), ("e3", 1.0), ("e4", 1.0), ("e5", 1.0), ("e6", 0.0), ("e7", 1.0), ("e8", 1.0), ("e9", 1.0))
    r1: bool = False
    W: float = 5.0
    m1: float = 0.5
    r2: bool = False
    K: float = 3.0
    L: float = 5.0
    m2: float = 1.0
    r3: bool = False
    tie: float = 0.5
    W3: float = 10.0
    m3: float = 0.5
    e9: str = "r10"
    e9_zone: str = "here"
    e8_min: float = 4.0
    only: tuple = ()  # evidence ablation: keep only these (empty = all)
    drop: tuple = ()  # evidence ablation: switch these off
    w2: tuple = ()  # R2's own evidence weights (tuned for naming on-screen teammates together); empty = w

    def _mask(self, w: dict) -> dict:
        if self.only:
            w = {k: (v if k in self.only else 0.0) for k, v in w.items()}
        for k in self.drop:
            w[k] = 0.0
        return w

    @property
    def weights2(self) -> dict:
        return self._mask(dict(self.w2) if self.w2 else dict(self.w))

    @property
    def weights(self) -> dict:
        w = dict(self.w)
        if self.only:
            w = {k: (v if k in self.only else 0.0) for k, v in w.items()}
        for k in self.drop:
            w[k] = 0.0
        return w

    @property
    def needs_evidence(self) -> bool:
        return self.r1 or self.r2 or self.r3

    def with_w(self, **kw) -> "Method":
        w = dict(self.w)
        w.update(kw)
        if self.w2:
            w2 = dict(self.w2)
            w2.update(kw)
            return replace(self, w=tuple(w.items()), w2=tuple(w2.items()))
        return replace(self, w=tuple(w.items()))


@dataclass
class TrackInfo:
    team: str | None
    t_in: float
    f_in: int
    cands: list  # slots that were candidates at the entry (after the goalkeeper filter)
    e1: dict  # slot -> log closeness at the entry
    exits: dict  # slot -> (exit_t, exit_xy) at the entry (for E5)
    base_rank: list  # BASE ranking [(slot, p)]
    truth: int
    samples: deque = field(default_factory=lambda: deque())  # (t, x, y)
    snaps: deque = field(default_factory=lambda: deque())  # (t, {evidence: vector})


@dataclass
class Core:
    """Everything that is copied when names are reset to the truth (segments, injection trials)."""
    cs: CameraState
    mem: np.ndarray  # [S, S] 1 if P was within 10 m of X at X's last exit
    info: dict  # track -> TrackInfo


class Engine:
    def __init__(self, ctx, method: Method, *, truth_names: bool = False, record: bool = True):
        self.ctx, self.m, self.truth_names, self.record = ctx, method, truth_names, record
        S = ctx.L.n_slots
        self.core = Core(CameraState(ctx.slot_teams, ctx.gk_slots, WINDOWS), np.zeros((S, S)), {})
        self.prev_t = None
        self.due_r1: list = []  # (t_due, track)
        self.keep2: dict = {}  # track -> (a, b, t_end)
        self.last_r2 = {}
        self.entries: list = []  # dicts, measured entries
        self.changes: list = []  # (t, track, old, new, truth, by)
        self.identity: list = []  # (t, n_on, n_right)
        self.measure_from = math.inf
        self.pending = []  # entries still waiting for their +5 s / +10 s check
        self.on_change = None
        self.decisions: list = []  # optional: evidence at R1 decisions (for tuning)
        self.keep_decisions = False

    # ------------------------------------------------------------------ state helpers
    @property
    def cs(self):
        return self.core.cs

    def reset_from(self, other: "Engine"):
        """Names back to the truth: copy the truth engine's state; pending re-checks are dropped."""
        self.core = copy.deepcopy(other.core)
        self.due_r1, self.keep2 = [], {}
        self.last_r2 = {}
        self.prev_t = other.prev_t

    def name_of(self, tr):
        return self.cs.active.get(tr)

    def set_name(self, tr, new, by, t):
        old = self.cs.active.get(tr)
        if new == old:
            return
        if new is not None and any(n == new for tr2, n in self.cs.active.items() if tr2 != tr):
            return  # never two players with the same name
        self.cs.active[tr] = new
        truth = self.core.info[tr].truth if tr in self.core.info else None
        if self.record and t >= self.measure_from:
            self.changes.append((t, tr, old, new, truth, by))

    # ------------------------------------------------------------------ one frame
    def step(self, f, t, tracks, xy, teams, now, rng=None):
        ctx, m, core = self.ctx, self.m, self.core
        cs = core.cs
        # departure memory (positions on the previous frame: the past only; names the system believes)
        leaving = [tr for tr in cs.active if tr not in now and cs.active[tr] is not None]
        if leaving:
            last = {tr: (cs.active[tr], cs.hist[tr][-1][1], cs.hist[tr][-1][2]) for tr in cs.active if cs.active[tr] is not None}
            for tr in leaving:
                n, x0, y0 = last[tr]
                core.mem[n, :] = 0.0
                for tr2, (p, px, py) in last.items():
                    if tr2 != tr and p != n and math.hypot(px - x0, py - y0) <= MEM_RADIUS:
                        core.mem[n, p] = 1.0
        cs.close_exits(now, self.prev_t)
        for tr in [tr for tr in core.info if tr not in now and tr not in cs.active]:
            del core.info[tr]
            self.keep2.pop(tr, None)
        cs.move(now, xy, t)
        centres = cs.centres()
        new = [tr for tr in now if tr not in cs.seen]
        names = {}
        if new and f > 0:
            names = self.name_newcomers(f, t, new, xy, teams, now, centres)
        for tr in new:
            cs.reveal(tr, names.get(tr, ctx.key.slot_of(tr)), t, xy[now[tr]])
            if tr not in core.info:
                core.info[tr] = TrackInfo(str(teams[now[tr]]) if ctx.team_known else None, t, f, [], {}, {}, [], ctx.key.slot_of(tr))
        if f % SAMPLE == 0:
            self.snapshot(t, xy, now, centres)
            if m.needs_evidence and not self.truth_names:
                self.recheck(t)
            if self.record and t >= self.measure_from:
                self.measure(t)
        self.prev_t = t

    # ------------------------------------------------------------------ BASE naming at the entry
    def name_newcomers(self, f, t, new, xy, teams, now, centres):
        ctx, cs, core = self.ctx, self.cs, self.core
        if self.truth_names:
            for tr in new:
                core.info[tr] = TrackInfo(str(teams[now[tr]]) if ctx.team_known else None, t, f, [], {}, {}, [], ctx.key.slot_of(tr))
            return {tr: ctx.key.slot_of(tr) for tr in new}
        in_cam = {n for n in cs.active.values() if n is not None}
        pool = [V3Candidate(slot=s, team=ctx.slot_teams[s], exit_t=cs.exit_t[s], exit_xy=cs.exit_xy[s], exit_v=cs.exit_v[s])
                for s in range(cs.n_slots) if s not in in_cam]
        partners = tuple((n, cs.hist[tr][-1][1], cs.hist[tr][-1][2]) for tr, n in cs.active.items() if n is not None)
        by_team = {}
        for tr in new:
            by_team.setdefault(str(teams[now[tr]]) if ctx.team_known else None, []).append(tr)
        names = {}
        for team, members in by_team.items():
            cands0 = [c for c in pool if team is None or c.team == team]
            evs, ranks, dec, sets = [], [], [], []
            for tr in members:
                i = now[tr]
                exy = (float(xy[i, 0]), float(xy[i, 1]))
                cands, _ = gk_filter(cands0, exy, ctx.L.gk, GK_MARGIN)
                ev = V4Event(track=tr, frame=f, frame_index=int(ctx.view.frame_index[f]), t=t, entry_xy=exy, team=team, candidates=cands,
                             camera_held=bool(ctx.view.camera_held[f]), same_frame_entries=len(new), centres=dict(centres), partners=partners)
                info = ctx.clue_fn(ev) if len(cands) >= 2 else None
                ev.info = info
                rest = softmax_rank(score_logs44(ev, ctx.models, ctx.p3, info, ctx.sp))
                pick = quick_match_v3(ev, cands, ctx.p3)
                r = with_pick_first(pick, rest) if pick is not None else rest
                evs.append(ev)
                ranks.append(r)
                dec.append(pick is not None)
                sets.append(cands)
            if len(members) >= 2 and cands0:
                picks = assign_group([dict(r) for r in ranks])
                ranks = [r if pk is None else with_pick_first(pk, r) for r, pk in zip(ranks, picks)]
            for tr, ev, r, d, cands in zip(members, evs, ranks, dec, sets):
                truth = ctx.key.slot_of(tr)
                name = truth if self.truth_names else (r[0][0] if r else None)
                names[tr] = name
                e1 = {c.slot: log_closeness_v3(c, ev.entry_xy, t, ctx.p3) for c in cands}
                exits = {c.slot: (c.exit_t, c.exit_xy) for c in cands}
                core.info[tr] = TrackInfo(team, t, f, [c.slot for c in cands], e1, exits, list(r), truth)
                if self.truth_names:
                    continue
                if self.m.r3 and not d and len(r) >= 2 and math.log(max(r[0][1], 1e-12)) - math.log(max(r[1][1], 1e-12)) < self.m.tie:
                    self.keep2[tr] = (r[0][0], r[1][0], t + self.m.W3)
                elif self.m.r1 and len(cands) >= 2:
                    self.due_r1.append((t + self.m.W, tr))
                if self.record and t >= self.measure_from:
                    self.pending.append(len(self.entries))
                    self.entries.append({"track": tr, "t": t, "truth": truth, "entry": name, "at5": None, "at10": None, "at": {}, "decided": d,
                                         "result": V2Result(ev, truth, r, d, len(members), truth in {c.slot for c in cands})})
        return names

    # ------------------------------------------------------------------ evidence
    def snapshot(self, t, xy, now, centres):
        ctx, cs, core = self.ctx, self.cs, self.core
        L = ctx.L
        trs = [tr for tr in cs.active if tr in now]
        for tr in trs:
            inf = core.info.get(tr)
            if inf is None:
                continue
            _, x, y = cs.hist[tr][-1]
            inf.samples.append((t, x, y))
            while inf.samples and inf.samples[0][0] < t - KEEP_S:
                inf.samples.popleft()
        if not self.m.needs_evidence or self.truth_names:
            return
        S = L.n_slots
        pts = np.array([[cs.hist[tr][-1][1], cs.hist[tr][-1][2]] for tr in trs]) if trs else np.zeros((0, 2))
        nm = [cs.active[tr] for tr in trs]
        D = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1]) if len(trs) else np.zeros((0, 0))
        w = {k: (self.m.weights.get(k) or self.m.weights2.get(k)) for k in EVIDENCE}
        for i, tr in enumerate(trs):
            inf = core.info.get(tr)
            if inf is None:
                continue
            x, y = pts[i]
            vec = {}
            others = [j for j in range(len(trs)) if j != i and nm[j] is not None]
            od = D[i, others] if others else np.zeros(0)
            on = np.array([nm[j] for j in others], dtype=int)
            team = inf.team
            c = centres.get(team) if team is not None else None
            # E2
            if w.get("e2"):
                rx, ry = (x - c[0], y - c[1]) if c is not None else (x, y)
                ix, iy = L.heat_grid.cell_of(rx, ry)
                vec["e2"] = L.heat_log[:, ix, iy]
            # E3
            if w.get("e3"):
                z = L.zone(x, y, L.cm_grid)
                sel = od <= 20.0
                if sel.any():
                    P, wv = on[sel], np.exp(-od[sel] / 20.0)
                    mask = L.partner[:, P] & L.company_ok[z][:, None]
                    num = (mask * wv * L.logL[z][:, P]).sum(axis=1)
                    den = (mask * wv).sum(axis=1)
                    crowded = in_box(x, y) or int((od <= CROWD_R).sum()) >= CROWD_N
                    v = np.full(S, np.nan)
                    ok = den > 0
                    v[ok] = (CROWD_F if crowded else 1.0) * num[ok] / den[ok]
                    vec["e3"] = v
            # E4 (weights of the on-screen players; the memory is applied at the decision)
            if w.get("e4"):
                g = np.zeros(S)
                np.add.at(g, on, np.exp(-0.5 * (od / MEM_SIGMA) ** 2))
                vec["e4"] = g
            # E9
            if w.get("e9"):
                o = self.m.e9
                if o.startswith("r"):
                    near = on[od <= float(o[1:])]
                else:
                    near = on[np.argsort(od)[: int(o[2:])]] if len(od) else on[:0]
                v = np.full(S, np.nan)
                if len(near):
                    ZP = L.ZP[o]
                    zh = L.zone(x, y)
                    here = ZP[zh][:, near].sum(axis=1)
                    zx = None
                    if self.m.e9_zone == "here":
                        val = here
                    else:
                        zx = np.array([L.zone(*cs.exit_xy[s]) if cs.exit_xy[s] is not None else zh for s in range(S)])
                        ex = ZP[zx, np.arange(S)][:, near].sum(axis=1)
                        val = ex if self.m.e9_zone == "exit" else 0.5 * (here + ex)
                    has = (ZP[zh][:, near] != 0).any(axis=1)
                    if self.m.e9_zone != "here":
                        has = has | (ZP[zx, np.arange(S)][:, near] != 0).any(axis=1)
                    v[has] = val[has]
                vec["e9"] = v
            # E6
            if w.get("e6") and c is not None and team is not None:
                v = np.full(S, np.nan)
                d = L.slots.attack[team]
                mates = [pts[j] for j in range(len(trs)) if j != i and core.info.get(trs[j]) is not None and core.info[trs[j]].team == team]
                for s in range(S):
                    if ctx.slot_teams[s] != team:
                        continue
                    px, py = c[0] + d * L.slots.fwd[s], c[1] + d * L.slots.left[s]
                    if any(math.hypot(q[0] - px, q[1] - py) <= EMPTY_R for q in mates):
                        continue
                    v[s] = -0.5 * (math.hypot(x - px, y - py) / SLOT_SPREAD) ** 2
                vec["e6"] = v
            inf.snaps.append((t, vec))
            while inf.snaps and inf.snaps[0][0] < t - KEEP_S:
                inf.snaps.popleft()

    def scores(self, tr, cands, t0, t1, allowed, entry=False, w=None):
        """dict slot -> (total, {evidence: centred value}) for one player over the window [t0, t1]."""
        ctx, core = self.ctx, self.core
        inf = core.info[tr]
        w = self.m.weights if w is None else w
        cands = list(cands)
        if w.get("e7") and "e7" in allowed and inf.samples:
            _, x, y = inf.samples[-1]
            cands = [s for s in cands if s not in ctx.L.gk.box or in_area(ctx.L.gk.box[s], (x, y), GK_MARGIN)] or cands
        idx = np.array(cands, dtype=int)
        raw = {}
        snaps = [v for (ts, v) in inf.snaps if t0 - 1e-6 <= ts <= t1 + 1e-6]
        for k in ("e2", "e3", "e6", "e9"):
            if k in allowed and w.get(k):
                arr = [v[k][idx] for v in snaps if k in v]
                if arr:
                    raw[k] = _nanmean(np.array(arr))
        if "e4" in allowed and w.get("e4"):
            arr = [v["e4"] for v in snaps if "e4" in v]
            if arr:
                g = np.mean(arr, axis=0)
                M = core.mem[idx]
                val = M @ g
                has = M.sum(axis=1) > 0
                raw["e4"] = np.where(has, val, np.nan)
        if "e8" in allowed and w.get("e8"):
            smp = [s for s in inf.samples if t0 - 1e-6 <= s[0] <= t1 + 1e-6]
            if smp and smp[-1][0] - smp[0][0] >= self.m.e8_min - 1e-6:
                fv = movement_features([s[0] for s in smp], [s[1] for s in smp], [s[2] for s in smp])
                if fv is not None:
                    mu, sd = ctx.L.fp_mean[idx], ctx.L.fp_sd[idx]
                    raw["e8"] = -0.5 * (((fv - mu) / sd) ** 2).sum(axis=1)
        if entry and "e1" in allowed and w.get("e1"):
            raw["e1"] = np.array([inf.e1.get(s, np.nan) for s in cands])
        if entry and "e5" in allowed and w.get("e5"):
            peers = [(tr2, i2) for tr2, i2 in core.info.items() if tr2 != tr and i2.team == inf.team and abs(i2.t_in - inf.t_in) <= PEER_S
                     and self.cs.active.get(tr2) is not None]
            if peers:
                vals = []
                for s in cands:
                    a = inf.exits.get(s)
                    cnt = 0.0
                    for tr2, i2 in peers:
                        y2 = self.cs.active.get(tr2)
                        b = i2.exits.get(y2) or inf.exits.get(y2)
                        if a and b and a[0] is not None and b[0] is not None and a[1] is not None and b[1] is not None:
                            if abs(a[0] - b[0]) <= LT_DT and math.hypot(a[1][0] - b[1][0], a[1][1] - b[1][1]) <= LT_D:
                                cnt += 1.0
                    vals.append(cnt)
                raw["e5"] = np.array(vals)
        tot = np.zeros(len(cands))
        parts = {}
        for k, v in raw.items():
            ok = ~np.isnan(v)
            if not ok.any():
                continue
            cen = np.zeros(len(cands))
            cen[ok] = v[ok] - v[ok].mean()
            parts[k] = cen
            tot += w[k] * cen
        return {s: (float(tot[i]), {k: float(p[i]) for k, p in parts.items()}) for i, s in enumerate(cands)}

    def allowed(self, which):
        base = R1_EVIDENCE if which == "entry" else R2_EVIDENCE
        w = self.m.weights if which == "entry" else self.m.weights2
        return set(base) | ({"e6"} if w.get("e6") else set())

    # ------------------------------------------------------------------ the re-checks
    def recheck(self, t):
        m, cs, core = self.m, self.cs, self.core
        # R3: keep two guesses
        for tr, (a, b, t_end) in list(self.keep2.items()):
            if tr not in cs.active:
                del self.keep2[tr]
                continue
            inf = core.info[tr]
            if t - inf.t_in < 1.0 and t < t_end:
                continue
            sc = self.scores(tr, [a, b], inf.t_in, t, self.allowed("entry"), entry=True)
            if a not in sc or b not in sc:  # the goalkeeper filter removed one of the two
                self.set_name(tr, a if a in sc else b, "R3", t)
                del self.keep2[tr]
                continue
            diff = sc[a][0] - sc[b][0]
            if abs(diff) > m.m3 or t >= t_end:
                if self.keep_decisions == "all":
                    self.decisions.append(("R3", t, tr, inf.truth, cs.active.get(tr), a if diff >= 0 else b, sc))
                best = a if diff >= 0 else b
                self.set_name(tr, best, "R3", t)
                del self.keep2[tr]
        # R1: watch him
        if m.r1:
            due = [(td, tr) for td, tr in self.due_r1 if td <= t]
            self.due_r1 = [(td, tr) for td, tr in self.due_r1 if td > t]
            for _, tr in due:
                if tr not in cs.active or tr not in core.info:
                    continue
                inf = core.info[tr]
                held = {n for tr2, n in cs.active.items() if tr2 != tr and n is not None}
                cands = [s for s in inf.cands if s not in held]
                cur = cs.active[tr]
                if cur is not None and cur not in cands:
                    cands.append(cur)
                if len(cands) < 2:
                    continue
                sc = self.scores(tr, cands, inf.t_in, t, self.allowed("entry"), entry=True)
                if self.keep_decisions == "all":
                    self.decisions.append(("R1", t, tr, inf.truth, cur, None, sc))
                elif self.keep_decisions:
                    self.decisions.append((tr, inf.truth, cur, sc))
                best = max(sc, key=lambda s: (sc[s][0], -s))
                if cur not in sc or sc[best][0] - sc[cur][0] > m.m1:
                    self.set_name(tr, best, "R1", t)
        # R2: re-check all names of a team together
        if m.r2:
            for team in self.ctx.teams:
                if t - self.last_r2.get(team, -math.inf) < m.K - 1e-6:
                    continue
                self.last_r2[team] = t
                self.r2_team(team, t)

    def r2_team(self, team, t):
        from scipy.optimize import linear_sum_assignment

        m, cs, core, ctx = self.m, self.cs, self.core, self.ctx
        trs = [tr for tr, n in cs.active.items() if n is not None and tr in core.info and core.info[tr].team == team
               and len([s for s in core.info[tr].samples if s[0] >= t - m.L]) >= 3 and tr not in self.keep2]
        if len(trs) < 1:
            return
        held = {n for n in cs.active.values() if n is not None}
        names = sorted({cs.active[tr] for tr in trs} | {s for s in range(cs.n_slots) if ctx.slot_teams[s] == team and s not in held})
        if len(names) < 2:
            return
        M = np.full((len(trs), len(names)), -1e6)
        allsc = {}
        for i, tr in enumerate(trs):
            sc = self.scores(tr, names, t - m.L, t, self.allowed("mid"), w=m.weights2)
            allsc[tr] = sc
            for j, s in enumerate(names):
                if s in sc:
                    M[i, j] = sc[s][0]
        # each player's current name gets a "stay" bonus of m2: a swap must gain more than m2 for EVERY player it changes
        for i, tr in enumerate(trs):
            M[i, names.index(cs.active[tr])] += m.m2
        cur = sum(M[i, names.index(cs.active[tr])] for i, tr in enumerate(trs))
        rows, cols = linear_sum_assignment(-M)
        new = M[rows, cols].sum()
        if new - cur > 1e-9:
            assign = {trs[i]: names[j] for i, j in zip(rows, cols)}
            # apply: first free every changed name, then set (no duplicates on the way)
            changed = [tr for tr in trs if assign[tr] != cs.active[tr]]
            olds = {tr: cs.active[tr] for tr in changed}
            if self.keep_decisions == "all":
                for tr in changed:
                    self.decisions.append(("R2", t, tr, self.core.info[tr].truth, olds[tr], assign[tr], allsc[tr]))
            for tr in changed:
                cs.active[tr] = None
            for tr in changed:
                cs.active[tr] = olds[tr]
                self.set_name_free(tr, assign[tr], "R2", t, olds)

    def set_name_free(self, tr, new, by, t, olds):
        old = self.cs.active.get(tr)
        self.cs.active[tr] = new
        if self.record and t >= self.measure_from and new != old:
            self.changes.append((t, tr, old, new, self.core.info[tr].truth, by))
        if self.on_change is not None:
            self.on_change(tr, old, new)

    # ------------------------------------------------------------------ measures
    def measure(self, t):
        cs, core = self.cs, self.core
        n = len(cs.active)
        right = sum(1 for tr, nm in cs.active.items() if tr in core.info and nm == core.info[tr].truth)
        self.identity.append((t, n, right))
        keep = []
        for i in self.pending:
            e = self.entries[i]
            for k, dt in (("at5", 5.0), ("at10", 10.0)):
                if e[k] is None and t >= e["t"] + dt:
                    e[k] = ("gone",) if e["track"] not in cs.active else (cs.active[e["track"]],)
            for sec in range(1, 11):
                if sec not in e["at"] and t >= e["t"] + sec:
                    e["at"][sec] = None if e["track"] not in cs.active else cs.active[e["track"]]
            if e["at10"] is None:
                keep.append(i)
        self.pending = keep


def _nanmean(a: np.ndarray) -> np.ndarray:
    """Column means ignoring NaN; NaN where a column has no value."""
    ok = ~np.isnan(a)
    n = ok.sum(axis=0)
    s = np.where(ok, a, 0.0).sum(axis=0)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


# --------------------------------------------------------------------------- drivers


@dataclass
class Ctx:
    view: object
    key: object
    slot_teams: list
    gk_slots: set
    models: dict
    p3: object
    sp: object
    clue_fn: object
    L: object
    team_known: bool = True
    teams: tuple = ("away", "home")


def run_segments(ctx, method, start, end, seg_s=120.0, offset=0.0, record_decisions=False, min_seg_s=60.0):
    """Chained inside segments: every ``seg_s`` s from start + offset, all names reset to the truth.
    Returns the system engine (with its measures) and the segment boundaries (t0, t1)."""
    view = ctx.view
    ref = Engine(ctx, Method("R0"), truth_names=True, record=False)
    sysm = Engine(ctx, method)
    sysm.keep_decisions = record_decisions
    t_start = float(view.time_s[start]) + offset
    t_end = float(view.time_s[end - 1])
    bounds = []
    tb = t_start
    while tb + min_seg_s <= t_end and (not bounds or tb < t_end):  # a final piece shorter than min_seg_s is not a segment
        bounds.append((tb, min(tb + seg_s, t_end)))
        tb += seg_s
    sysm.measure_from = t_start
    nxt, on = 0, False
    for f in range(end):
        tracks, xy, teams = view.frame(f)
        t = float(view.time_s[f])
        now = {int(tr): i for i, tr in enumerate(tracks)}
        if nxt < len(bounds) and t >= bounds[nxt][0]:
            sysm.reset_from(ref)  # names back to the truth (the system runs only from the first segment on)
            nxt, on = nxt + 1, True
        if on and nxt <= len(bounds) and t >= bounds[-1][1]:
            break
        ref.step(f, t, tracks, xy, teams, now)
        if on:
            sysm.step(f, t, tracks, xy, teams, now)
    return sysm, bounds


def segment_stats(eng, bounds):
    out = []
    for i, (t0, t1) in enumerate(bounds):
        ids = [(n, k) for t, n, k in eng.identity if t0 <= t < t1]
        tot = sum(n for n, _ in ids)
        ent = [e for e in eng.entries if t0 <= e["t"] < t1]
        ch = [c for c in eng.changes if t0 <= c[0] < t1]
        out.append({"segment": i, "t0": t0, "t1": t1, "identity": (sum(k for _, k in ids) / tot) if tot else None,
                    "entries": len(ent), "entry_right": sum(e["entry"] == e["truth"] for e in ent),
                    "changes": len(ch), "changes_right": sum(c[3] == c[4] for c in ch)})
    return out
