"""Phase 3, Stage 14: a learned wrong-name checker (second XGBoost) on top of the own-label chained replay.

Simple picture
--------------
Every second (the same clock as team re-anchoring), for each team, the checker looks at every visible
player who has a name and gives P(name wrong). Everything it uses comes from the system's own labels and
in-view positions (the Stage 13 rules): nothing from the truth, nothing from off-camera rows, nothing after
the check frame. The truth is joined to the recorded rows only afterwards, to train and score.

Inputs (one row per visible named player per second; odd-half coordinates, relative to the team):

* **Role fit** of the player's last 5 s of positions to the name's usual role, three ways: the whole match
  so far, the last 5 minutes, and the *clean anchor* (a free kick-off name's role from its free-labelled time
  only, before that team's first decision; "missing" for other names). The team's shift (median of
  player minus role over the named team-mates) is removed first. The player's own time on screen is left out of
  his own name's role. Each fit also has its rank and gap among the visible team-mates.
* **Re-anchoring's view**: the Stage 7 cost (squared distance of the 3-s position to the name's role, both
  centred on the team) gives this player's gain under the team-wide best matching, and whether that matching
  would move him; the best gain from swapping names with a visible team-mate, and from taking a name of the
  team that is off screen.
* **Goalkeeper check**: distance of the player, and of the name's role, to the team's own goal (side read from
  the kick-off positions), and whether each is the deepest of the team.
* **Movement style**: mean / top speed and sprint share (> 7 m/s) over the last 5 s vs the name's history over
  the last 5 minutes.
* **How the name was given**: free kick-off, ranker decision (its margin, share and group size), re-anchoring,
  checker relabel, continuation, or preset (harness start); time since given.
* **Empty candidate lists** of that team since the name was given (count, time since the last one).
* **Context**: named team-mates in view, team names off screen, minute, half.

Uses (``Spec``):

* ``anchored``: Stage 13 re-anchoring (the baseline), unchanged.
* ``C1`` gate: re-anchoring may move only players with P(name wrong) >= tau.
* ``C2`` re-match: no Stage 7 re-anchoring; every second, per team, the players with P >= tau (predicted names
  only, as in Stage 7) are re-matched to their names plus the team's off-screen names with
  cost = -log(1 - P(name wrong | player, name)) + role distance / the team's median role distance;
  relabel if the gain per relabelled player is at least g.
* ``patience`` (C3): act only if the same proposal (the same moves) came at the previous check too.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from dataclasses import replace as dc_replace

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from app.reid import chained_final as F
from app.reid.chain_plus import ANCHOR_EVERY_FRAMES, ANCHOR_MIN_PLAYERS, ANCHOR_WINDOW_FRAMES, ChainOptions, ChainPlus

CHECK_FRAMES = ANCHOR_EVERY_FRAMES       # once per second
POS_FRAMES = 150                         # a player's position = mean of his last 5 s in view
RECENT_S = 300.0                         # recent role / movement history: last 5 minutes
SPRINT_MS = 7.0
GOAL_X = 52.5
MIN_ROLE_ROWS = 30                       # a role needs 1 s of rows
MIN_CLEAN_ROWS = 30
MIN_SHIFT = 2
CHECKER_PARAMS = {"max_depth": 6, "n_estimators": 400, "learning_rate": 0.05}
MISSING_COST = 10.0
# Stage 14 (committed results) used a recent-window sum that stopped at the first stay of a name ending before
# the 5-minute window. A name's stays are filed by START, so with two overlapping holders of one name it could
# stop early and skip rows inside the window (and the stop depended on the internal key order). Fixed
# 2026-12-09 for Stage 14b and later: stays outside the window are skipped, never used as a stop point.
# LEGACY_RECENT = True reproduces the committed Stage 14 results (set by ``python -m app.reid checker``).
LEGACY_RECENT = False

PROVENANCE = ("free", "ranker", "anchor", "checker", "continuation", "preset")
INPUTS = (
    "d_whole", "rank_whole", "gap_whole", "d_recent", "rank_recent", "gap_recent",
    "d_clean", "rank_clean", "gap_clean",
    "anchor_gain", "anchor_moves", "swap_gain", "offscreen_gain",
    "player_goal_dist", "label_goal_dist", "player_deepest", "label_deepest",
    "speed_mean", "speed_max", "sprint_share", "label_speed", "label_sprint", "d_speed", "d_sprint",
    *[f"given_{p}" for p in PROVENANCE], "given_margin", "given_share", "given_group", "since_given_s",
    "empty_since", "since_empty_s", "n_named_visible", "n_offscreen_names", "minute", "period",
)
COL = {name: i for i, name in enumerate(INPUTS)}
LABEL_DEPENDENT = ("d_whole", "rank_whole", "gap_whole", "d_recent", "rank_recent", "gap_recent", "d_clean",
                   "rank_clean", "gap_clean", "swap_gain", "offscreen_gain", "label_goal_dist", "label_deepest",
                   "label_speed", "label_sprint", "d_speed", "d_sprint")


@dataclass(frozen=True)
class Spec:
    mode: str                   # "anchored", "C1", "C2"
    margin: float = math.inf    # Stage 7 margin (anchored, C1)
    tau: float = 1.0
    gain: float = 0.0
    patience: bool = False

    def name(self) -> str:
        if self.mode == "anchored":
            return "anchored"
        base = f"{self.mode} tau={self.tau:g}" + (f" g={self.gain:g}" if self.mode == "C2" else "")
        return ("C3 (" + base + ")") if self.patience else base

    def options(self) -> ChainOptions:
        # the check runs on re-anchoring's clock; C2 needs the clock without a Stage 7 margin
        return ChainOptions(anchor_margin=self.margin if math.isfinite(self.margin) else 1e18)


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested).
# --------------------------------------------------------------------------- #


def fit_rank_gap(d_cur: np.ndarray, who: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rank (share of the OTHER named team-mates with a smaller fit distance) and gap (d - their median).

    ``d_cur``: current fit of every named visible team-mate; ``who``: index of the player of each row in
    ``d_cur``; ``d``: the row's fit distance (own name, or a hypothetical name)."""
    rank = np.full(len(d), np.nan)
    gap = np.full(len(d), np.nan)
    for r, (i, x) in enumerate(zip(who, d)):
        if not np.isfinite(x):
            continue
        others = np.delete(d_cur, i)
        others = others[np.isfinite(others)]
        if others.size == 0:
            continue
        rank[r] = float(np.mean(others < x))
        gap[r] = float(x - np.median(others))
    return rank, gap


def swap_gains(C: np.ndarray, own: np.ndarray, offscreen: np.ndarray, rows: np.ndarray,
               labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best gain of a swap with a visible team-mate and of taking an off-screen name, for player rows[r] holding
    name column labels[r]. ``C``: players x names cost; ``own``: each player's own name column."""
    sw = np.full(len(rows), np.nan)
    off = np.full(len(rows), np.nan)
    for r, (p, l) in enumerate(zip(rows, labels)):
        base = C[p, l]
        if not np.isfinite(base):
            continue
        best = -np.inf
        for q in range(C.shape[0]):
            b = own[q]
            if q == p or b == l or not np.isfinite(C[q, b]):
                continue
            g = base + C[q, b] - C[p, b] - C[q, l]
            if np.isfinite(g) and g > best:
                best = g
        if np.isfinite(best):
            sw[r] = best
        cand = [C[p, m] for m in offscreen if m != l and np.isfinite(C[p, m])]
        if cand:
            off[r] = base - min(cand)
    return sw, off


def rematch(cost: np.ndarray, own: np.ndarray, min_gain: float) -> dict[int, int]:
    """Whole-team re-match: players (rows) x names (columns); ``own[i]``: the column of row i's name.
    Returns {row: new column} if the Hungarian gain per moved player is at least ``min_gain``, else {}."""
    if cost.shape[0] == 0:
        return {}
    c = np.where(np.isfinite(cost), cost, 1e6)
    rows, cols = linear_sum_assignment(c)
    moves = {int(r): int(k) for r, k in zip(rows, cols) if k != own[r]}
    if not moves:
        return {}
    gain = float(sum(c[r, own[r]] for r in rows) - c[rows, cols].sum())
    return moves if gain / len(moves) >= min_gain else {}


def patience_ok(previous: dict | None, proposal: dict) -> bool:
    """C3: act only when the same proposal ({stay: new name}) came at the previous check too."""
    return bool(proposal) and previous == proposal


def predict(model, X: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return np.empty(0)
    return model.get_booster().inplace_predict(np.asarray(X, dtype=np.float32), predict_type="value")


# --------------------------------------------------------------------------- #
# Per-match pre-computation (label-free; cached on the Observed view).
# --------------------------------------------------------------------------- #


def _match_cache(obs: F.Observed) -> dict:
    c = getattr(obs, "_checker_cache", None)
    if c is not None:
        return c
    built = obs.built
    hist = built.history
    speed = {}
    for slot, a in hist.by_slot.items():
        fr, t = a["frame_index"], a["play_time_s"]
        ok = np.r_[False, (np.diff(fr) == 1) & (np.diff(a["period"]) == 0)]
        dt = np.r_[1.0, np.diff(t)]
        v = np.zeros(len(fr))
        dist = np.r_[0.0, np.hypot(np.diff(a["x"]), np.diff(a["y"]))]
        good = ok & (dt > 0)
        v[good] = dist[good] / dt[good]
        v = np.minimum(v, 12.0)                                   # tracking jumps
        m = good.astype(float)
        speed[int(slot)] = (np.cumsum(v * m), np.cumsum(m), np.cumsum((v > SPRINT_MS) * m), v, good)
    # own goal side per team: the team's mean x on screen at the kick-off frame (period 1 = odd coordinates)
    p = built.players
    kick = int(p.frame_index.min())
    k = p[(p.frame_index == kick) & (p.in_synthetic_cam == 1)]
    side = {}
    for team, g in k.groupby("team", observed=True):
        side[str(team)] = float(np.sign(g.x.mean())) if len(g) else np.nan
    teams = list(obs.team_ids)
    for t in teams:
        if not np.isfinite(side.get(t, np.nan)) or side.get(t) == 0:
            other = [side.get(u) for u in teams if u != t and np.isfinite(side.get(u, np.nan))]
            side[t] = -other[0] if other else np.nan
    # clean anchor: each free name's role from its free-labelled time before its team's first decision
    first_decision = built.entries.groupby("team", observed=True).frame_index.min().to_dict()
    clean = {}
    for key, label in obs.free.items():
        a = hist.by_slot.get(int(key))
        if a is None:
            continue
        team = str(p.loc[p.player_slot == int(key), "team"].iloc[0])
        until = first_decision.get(team, np.inf)
        first_period = a["period"][0]
        keep = (a["frame_index"] < until) & (a["period"] == first_period)
        if keep.sum() >= MIN_CLEAN_ROWS:
            sign = 1.0 if first_period % 2 == 1 else -1.0
            clean[int(label)] = (float(np.mean(a["x"][keep] * sign)), float(np.mean(a["y"][keep] * sign)))
    c = {"speed": speed, "goal_side": side, "clean": clean}
    obs._checker_cache = c
    return c


# --------------------------------------------------------------------------- #
# The replay with the checker.
# --------------------------------------------------------------------------- #


class CheckedChain(F.LabelChain):
    """``LabelChain`` + the once-per-second check. With ``Spec('anchored', m)`` and no checker the labels are
    exactly those of the Stage 13 re-anchored replay (tested); ``record`` keeps every checked row."""

    def __init__(self, obs, spec: Spec, checker=None, record: bool = False, **kw):
        super().__init__(obs, **kw)
        self.spec, self.checker, self.record = spec, checker, record
        self.cache = _match_cache(obs)
        self.rows: list = []
        self.row_stay: list = []
        self.row_frame: list = []
        self.previous: dict = {}
        self.check_frames: list = []
        self.counters.update({"checks": 0, "checker_relabels": 0, "c3_held": 0})
        preset = set(kw.get("preset") or {})
        self.prov = {}
        for s in range(len(self.stays)):
            if s in preset:
                self.prov[s] = ("preset", int(kw["start_frame"]), np.nan, np.nan, np.nan)
            elif self.history.labels[s] >= 0:
                self.prov[s] = ("free", int(self.s_start[s]), np.nan, np.nan, np.nan)
        self._stats = {}

    # ---- provenance hooks ----------------------------------------------------
    def _unfile(self, stay):
        old = super()._unfile(stay)
        if old >= 0:
            self._stats.pop(int(old), None)
        return old

    def _refile(self, stay, label):
        super()._refile(stay, label)
        if label >= 0:
            self._stats.pop(int(label), None)

    def _give_continuation(self, stay, label):
        super()._give_continuation(stay, label)
        prev = self.prov.get(self.continues[stay], ("continuation", 0, np.nan, np.nan, np.nan))
        self.prov[stay] = ("continuation", int(self.s_start[stay]), prev[2], prev[3], prev[4])

    def _decide(self, indices, now, cost_fn, opts):
        captured = []

        def wrapped(view):
            pairs, cost = cost_fn(view)
            captured.append((pairs.reset_index(drop=True), np.asarray(cost, dtype=float)))
            return pairs, cost
        wait, result, view = super()._decide(indices, now, wrapped, opts)
        if result is not None:
            share = {}
            for pairs, cost in captured:
                for e, g in pd.DataFrame({"e": pairs.entry_index.to_numpy(), "c": cost,
                                          "k": pairs.candidate.to_numpy()}).groupby("e"):
                    q = np.exp(-(g.c.to_numpy() - g.c.min()))
                    share[int(e)] = dict(zip(g.k.to_numpy().astype(int), q / q.sum()))
            for r in result.itertuples():
                e, lab = int(r.entry_index), int(r.predicted_real_id)
                if lab < 0:
                    continue
                s = self.entry_stay[e]
                self.prov[s] = ("ranker", int(now), float(r.margin), float(share.get(e, {}).get(lab, np.nan)),
                                float(len(indices)))
        return wait, result, view

    # ---- label look-ups (own labels only; rows before ``before``) -----------
    def _partial(self, stay, before, lo_t=None):
        slot = int(self.s_slot[stay])
        a = self.history.base.by_slot[slot]
        lo = int(self.s_lo[stay])
        hi = min(int(self.s_hi[stay]), int(np.searchsorted(a["frame_index"], before, side="left")))
        if lo_t is not None:
            lo = max(lo, int(np.searchsorted(a["play_time_s"], lo_t, side="left")))
        if hi <= lo:
            return np.zeros(6)
        cx, cy = self.history.cumsum[slot]
        cs, cm, cp, _, _ = self.cache["speed"][slot]
        d = lambda c: float(c[hi - 1] - (c[lo - 1] if lo else 0.0))
        return np.array([d(cx), d(cy), float(hi - lo), d(cs), d(cm), d(cp)])

    def _whole(self, label, before):
        """Sums over every row filed under ``label`` before ``before`` (running cache; queries go forward)."""
        stays = self.history._stays_before(label, before)
        c = self._stats.get(int(label))
        if c is None or before < c[0]:
            c = [before, 0, np.zeros(6)]
        c[0] = before
        while c[1] < len(stays) and self.s_end[stays[c[1]][1]] < before:
            c[2] = c[2] + self._partial(stays[c[1]][1], before)
            c[1] += 1
        self._stats[int(label)] = c
        total = c[2].copy()
        for _, s in stays[c[1]:]:
            total += self._partial(s, before)
        return total

    def _recent(self, label, before, now):
        lo_t = now - RECENT_S
        total = np.zeros(6)
        for _, s in reversed(self.history._stays_before(label, before)):
            a = self.history.base.by_slot[int(self.s_slot[s])]
            if a["play_time_s"][int(self.s_hi[s]) - 1] < lo_t and self.s_end[s] < before:
                if LEGACY_RECENT:
                    break                                # Stage 14 (committed results): early stop
                continue                                 # ended before the window: skip, keep looking
            total += self._partial(s, before, lo_t)
        return total

    def _player(self, stay, f):
        slot = int(self.s_slot[stay])
        a = self.history.base.by_slot[slot]
        fr = a["frame_index"]
        hi = min(int(self.s_hi[stay]), int(np.searchsorted(fr, f, side="right")))
        lo5 = max(int(self.s_lo[stay]), int(np.searchsorted(fr, f - POS_FRAMES, side="left")))
        lo3 = max(int(self.s_lo[stay]), int(np.searchsorted(fr, f - ANCHOR_WINDOW_FRAMES, side="left")))
        sign = 1.0 if a["period"][hi - 1] % 2 == 1 else -1.0
        _, _, _, v, good = self.cache["speed"][slot]
        g = good[lo5:hi]
        vv = v[lo5:hi][g]
        return {"p5": np.array([a["x"][lo5:hi].mean(), a["y"][lo5:hi].mean()]) * sign,
                "p3": np.array([a["x"][lo3:hi].mean(), a["y"][lo3:hi].mean()]) * sign,
                "p3_raw": (float(a["x"][lo3:hi].mean()), float(a["y"][lo3:hi].mean())),
                "period": int(a["period"][hi - 1]), "sign": sign,
                "speed_mean": float(vv.mean()) if vv.size else np.nan,
                "speed_max": float(vv.max()) if vv.size else np.nan,
                "sprint": float(np.mean(vv > SPRINT_MS)) if vv.size else np.nan,
                "t": float(a["play_time_s"][hi - 1])}

    # ---- one check of one team -------------------------------------------------
    def team_state(self, team: str, f: int):
        stays = self._stays_at(team, f)
        labels = self.history.labels[stays]
        named = stays[labels >= 0]
        if named.size == 0:
            return None
        lab = self.history.labels[named].astype(int)
        names = np.array(sorted(set(self.obs.team_ids[team]) | set(lab.tolist())), dtype=int)
        col = {int(n): i for i, n in enumerate(names)}
        own = np.array([col[int(x)] for x in lab])
        held = {int(x) for x in self.history.labels[stays] if x >= 0}
        offscreen = np.array([col[n] for n in names if int(n) not in held], dtype=int)
        pl = [self._player(int(s), f) for s in named]
        now = pl[0]["t"]
        whole = np.array([self._whole(int(n), f) for n in names])           # n_names x 6
        recent = np.array([self._recent(int(n), f, now) for n in names])
        own_whole = np.array([self._partial(int(s), f) for s in named])     # player's own rows (to leave out)
        own_recent = np.array([self._partial(int(s), f, now - RECENT_S) for s in named])
        P, N = len(named), len(names)

        def roles(sums, own_sums):
            r = np.full((P, N, 3), np.nan)
            for i in range(P):
                s = sums.copy()
                s[own[i]] = s[own[i]] - own_sums[i]
                n = s[:, 2]
                ok = n >= MIN_ROLE_ROWS
                r[i, ok, 0] = s[ok, 0] / n[ok]
                r[i, ok, 1] = s[ok, 1] / n[ok]
                r[i, :, 2] = n
            return r
        R_whole, R_recent = roles(whole, own_whole), roles(recent, own_recent)
        clean = self.cache["clean"]
        R_clean = np.full((P, N, 3), np.nan)
        for j, n in enumerate(names):
            if int(n) in clean:
                R_clean[:, j, 0], R_clean[:, j, 1] = clean[int(n)]
                R_clean[:, j, 2] = MIN_CLEAN_ROWS
        p5 = np.array([x["p5"] for x in pl])

        def fits(R):
            idx = np.arange(P)
            rr = R[idx, own, :2]
            ok = np.isfinite(rr[:, 0])
            if ok.sum() < MIN_SHIFT:
                return np.full((P, N), np.nan)
            shift = np.median(p5[ok] - rr[ok], axis=0)
            return np.hypot(p5[:, None, 0] - (R[:, :, 0] + shift[0]), p5[:, None, 1] - (R[:, :, 1] + shift[1]))
        D = {"whole": fits(R_whole), "recent": fits(R_recent), "clean": fits(R_clean)}
        # Stage 7 cost: 3-s position vs whole-match role (incl. own rows), both centred on the team
        p3 = np.array([x["p3"] for x in pl])
        role_all = np.full((N, 2), np.nan)
        okn = whole[:, 2] > 0
        role_all[okn] = whole[okn, :2] / whole[okn, 2:3]
        okp = np.isfinite(role_all[own, 0])
        C = np.full((P, N), np.nan)
        anchor_gain = np.full(P, np.nan)
        anchor_moves = np.zeros(P)
        if okp.sum() >= 2:
            pc = p3 - p3[okp].mean(axis=0)
            rc = role_all - role_all[own[okp]].mean(axis=0)
            C = ((pc[:, None, :] - rc[None, :, :]) ** 2).sum(axis=2)
            sub = np.flatnonzero(okp)
            m = C[np.ix_(sub, own[sub])]
            r_, c_ = linear_sum_assignment(m)
            for a_, b_ in zip(r_, c_):
                anchor_gain[sub[a_]] = m[a_, a_] - m[a_, b_]
                anchor_moves[sub[a_]] = float(a_ != b_)
        # goalkeeper
        gs = self.cache["goal_side"].get(team, np.nan)
        goal = np.array([gs * GOAL_X, 0.0])
        pgd = np.hypot(*(p5 - goal).T) if np.isfinite(gs) else np.full(P, np.nan)
        lgd = np.hypot(role_all[:, 0] - goal[0], role_all[:, 1] - goal[1]) if np.isfinite(gs) else np.full(N, np.nan)
        player_deepest = np.zeros(P)
        if np.isfinite(pgd).any():
            player_deepest[int(np.nanargmin(pgd))] = 1.0
        label_deepest = np.zeros(N)
        if np.isfinite(lgd).any():
            label_deepest[int(np.nanargmin(lgd))] = 1.0
        # movement history of each name (last 5 minutes, own rows left out for the own name)
        def label_speed(i, j):
            s = recent[j] - (own_recent[i] if j == own[i] else 0.0)
            return (s[3] / s[4], s[5] / s[4]) if s[4] >= MIN_ROLE_ROWS else (np.nan, np.nan)
        # provenance and empty lists
        empties = [r["frame"] for r in getattr(self, "empty_log", []) if r["team"] == team]
        clock = self.obs.built.clock
        return {"team": team, "f": f, "now": now, "named": named, "names": names, "own": own,
                "offscreen": offscreen, "players": pl, "D": D, "C": C, "anchor_gain": anchor_gain,
                "anchor_moves": anchor_moves, "pgd": pgd, "lgd": lgd, "player_deepest": player_deepest,
                "label_deepest": label_deepest, "label_speed": label_speed, "empties": empties, "clock": clock}

    def features(self, st, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Input rows for (player rows[r], name column cols[r]); own name when cols == st['own'][rows]."""
        n = len(rows)
        X = np.full((n, len(INPUTS)), np.nan, dtype=np.float64)
        own = st["own"]
        for key in ("whole", "recent", "clean"):
            D = st["D"][key]
            d = D[rows, cols]
            d_cur = D[np.arange(len(own)), own]
            rank, gap = fit_rank_gap(d_cur, rows, d)
            X[:, COL[f"d_{key}"]], X[:, COL[f"rank_{key}"]], X[:, COL[f"gap_{key}"]] = d, rank, gap
        X[:, COL["anchor_gain"]] = st["anchor_gain"][rows]
        X[:, COL["anchor_moves"]] = st["anchor_moves"][rows]
        sw, off = swap_gains(st["C"], own, st["offscreen"], rows, cols)
        X[:, COL["swap_gain"]], X[:, COL["offscreen_gain"]] = sw, off
        X[:, COL["player_goal_dist"]] = st["pgd"][rows]
        X[:, COL["label_goal_dist"]] = st["lgd"][cols]
        X[:, COL["player_deepest"]] = st["player_deepest"][rows]
        X[:, COL["label_deepest"]] = st["label_deepest"][cols]
        pl = st["players"]
        clock = st["clock"]
        for r, (i, j) in enumerate(zip(rows, cols)):
            p = pl[i]
            X[r, COL["speed_mean"]], X[r, COL["speed_max"]], X[r, COL["sprint_share"]] = (
                p["speed_mean"], p["speed_max"], p["sprint"])
            ls, lsp = st["label_speed"](i, j)
            X[r, COL["label_speed"]], X[r, COL["label_sprint"]] = ls, lsp
            X[r, COL["d_speed"]] = p["speed_mean"] - ls
            X[r, COL["d_sprint"]] = p["sprint"] - lsp
            stay = int(st["named"][i])
            kind, frame, margin, share, group = self.prov.get(stay, ("preset", st["f"], np.nan, np.nan, np.nan))
            for k in PROVENANCE:
                X[r, COL[f"given_{k}"]] = float(kind == k)
            X[r, COL["given_margin"]], X[r, COL["given_share"]], X[r, COL["given_group"]] = margin, share, group
            since = st["now"] - float(clock.at[int(frame)]) if int(frame) in clock.index else np.nan
            X[r, COL["since_given_s"]] = since
            ev = [e for e in st["empties"] if frame <= e <= st["f"]]
            X[r, COL["empty_since"]] = len(ev)
            X[r, COL["since_empty_s"]] = st["now"] - float(clock.at[int(ev[-1])]) if ev else np.nan
            X[r, COL["period"]] = p["period"]
        X[:, COL["n_named_visible"]] = len(own)
        X[:, COL["n_offscreen_names"]] = len(st["offscreen"])
        X[:, COL["minute"]] = st["now"] / 60.0
        return X

    # ---- the check (runs on re-anchoring's once-per-second clock) ---------------
    def _anchor(self, frame: int, opts) -> None:
        self.counters["checks"] += 1
        self.check_frames.append(int(frame))
        states = {t: self.team_state(t, frame) for t in self.team_stays} if (
            self.record or self.spec.mode != "anchored") else {}
        P = {}
        for t, st in states.items():
            if st is None:
                continue
            rows = np.arange(len(st["own"]))
            X = self.features(st, rows, st["own"])
            if self.record:
                self.rows.append(X.astype(np.float32))
                self.row_stay.append(st["named"].astype(np.int64))
                self.row_frame.append(np.full(len(rows), int(frame), dtype=np.int64))
            if self.checker is not None:
                P[t] = predict(self.checker, X)
        if self.spec.mode == "anchored":
            before = self.history.labels.copy()
            ChainPlus._anchor(self, frame, opts)
            self._mark(before, frame, "anchor")
            return
        for t, st in states.items():
            if st is None:
                continue
            if self.spec.mode == "C1":
                prop = self._gated_anchor(t, frame, P[t], st)
            else:
                prop = self._rematch(st, P[t])
            self._act(t, prop, frame, "anchor" if self.spec.mode == "C1" else "checker")

    def _mark(self, before, frame, kind):
        for s in np.flatnonzero(before != self.history.labels):
            if self.history.labels[s] >= 0:
                self.prov[int(s)] = (kind, int(frame), np.nan, np.nan, np.nan)

    def _act(self, team, proposal: dict, frame: int, kind: str) -> None:
        if self.spec.patience:
            ok = patience_ok(self.previous.get(team), proposal)
            if proposal and not ok:
                self.counters["c3_held"] += 1
            self.previous[team] = proposal
            if not ok:
                return
            self.previous[team] = {}
        if not proposal:
            return
        for s in proposal:
            self._unfile(s)
        for s, label in proposal.items():
            self._refile(s, label)
            self.timelines[s].append((int(frame), int(label)))
            self.prov[s] = (kind, int(frame), np.nan, np.nan, np.nan)
        self.counters["checker_relabels" if kind == "checker" else "anchor_relabels"] += len(proposal)

    def _gated_anchor(self, team, frame, p_wrong, st) -> dict:
        """Stage 7 re-anchoring for one team, but only players with P(name wrong) >= tau may move."""
        allow = {int(s) for s, p in zip(st["named"], p_wrong) if p >= self.spec.tau}
        stays = self._stays_at(team, frame)
        labels = self.history.labels[stays]
        stays, labels = stays[labels >= 0], labels[labels >= 0]
        if len(stays) < ANCHOR_MIN_PLAYERS:
            return {}
        positions = np.array([self._position(int(s), frame) for s in stays])
        period = int(positions[0, 2])
        roles = np.array([self.history.role_mean(int(label), frame) for label in labels])
        ok = roles[:, 2] > 0
        movable = [k for k in range(len(stays)) if ok[k] and int(stays[k]) in self.predicted_stays
                   and int(stays[k]) in allow]
        if len(movable) < 2:
            return {}
        sign = 1.0 if period % 2 == 1 else -1.0
        p = positions[ok, :2] - positions[ok, :2].mean(axis=0)
        r = sign * roles[ok, :2]
        r = r - r.mean(axis=0)
        index_in_ok = {k: j for j, k in enumerate(np.flatnonzero(ok))}
        m = [index_in_ok[k] for k in movable]
        cost = ((p[m][:, None, :] - r[m][None, :, :]) ** 2).sum(axis=2)
        row, col = linear_sum_assignment(cost)
        changed = [(movable[a], movable[b]) for a, b in zip(row, col) if a != b]
        gain = float(np.trace(cost) - cost[row, col].sum())
        if len(changed) >= 2 and gain / len(changed) > self.spec.margin:
            return {int(stays[a]): int(labels[b]) for a, b in changed}
        return {}

    def _rematch(self, st, p_wrong) -> dict:
        """C2: re-match the doubted players (predicted names, P >= tau) to their names + the team's off-screen
        names; cost = -log(1 - P(name wrong | player, name)) + role distance / team median role distance."""
        mov = [i for i, (s, p) in enumerate(zip(st["named"], p_wrong))
               if p >= self.spec.tau and int(s) in self.predicted_stays]
        if not mov:
            return {}
        own = st["own"]
        cols = sorted(set(int(own[i]) for i in mov) | set(int(c) for c in st["offscreen"]))
        rows_ = np.repeat(np.array(mov), len(cols))
        cols_ = np.tile(np.array(cols), len(mov))
        X = self.features(st, rows_, cols_)
        pw = predict(self.checker, X).reshape(len(mov), len(cols))
        D = st["D"]["whole"]
        d_cur = D[np.arange(len(own)), own]
        scale = max(1.0, float(np.nanmedian(d_cur))) if np.isfinite(d_cur).any() else 1.0
        dist = D[np.ix_(mov, cols)] / scale
        cost = -np.log(np.clip(1.0 - pw, 1e-6, 1.0)) + np.where(np.isfinite(dist), dist, MISSING_COST)
        own_col = np.array([cols.index(int(own[i])) for i in mov])
        moves = rematch(cost, own_col, self.spec.gain)
        return {int(st["named"][mov[r]]): int(st["names"][cols[k]]) for r, k in moves.items()}

    def recorded(self):
        if not self.rows:
            return np.empty((0, len(INPUTS)), np.float32), np.empty(0, np.int64), np.empty(0, np.int64)
        return np.vstack(self.rows), np.concatenate(self.row_stay), np.concatenate(self.row_frame)


# --------------------------------------------------------------------------- #
# Running, training data, the checker model.
# --------------------------------------------------------------------------- #


def run(obs, ranker, setting, blocks, spec: Spec, checker=None, record=False):
    chain = CheckedChain(obs, spec, checker=checker, record=record)
    result = chain.run_plus(F.label_cost_fn(ranker, setting, chain, blocks), spec.options())
    return chain, result


def real_rows(obs, chain) -> dict:
    """(b) rows of one replay with truth joined after the replay (scoring table only)."""
    X, stay, frame = chain.recorded()
    truth = F.truth_of_stays(obs, chain.stays)
    label = np.array([_label_at(chain, int(s), int(f)) for s, f in zip(stay, frame)], dtype=np.int64)
    return {"X": X, "y": (label != truth[stay]).astype(np.int8), "stay": stay, "frame": frame, "label": label,
            "truth": truth[stay]}


def _label_at(chain, stay, frame) -> int:
    lab = -1
    for fr, l in sorted(chain.timelines[stay], key=lambda s: s[0]):
        if fr <= frame:
            lab = l
    return lab


def real_row_meta(obs, chain, rows, gk_ids: set) -> pd.DataFrame:
    """Report only: for wrong rows, where the true holder of the shown name is (truth read after the replay)."""
    truth_all = F.truth_of_stays(obs, chain.stays)
    out = []
    for s, f, lab, t, y in zip(rows["stay"], rows["frame"], rows["label"], rows["truth"], rows["y"]):
        where = "right"
        if y:
            team = chain.s_team[s]
            owner = [int(q) for q in chain._stays_at(team, int(f)) if truth_all[q] == lab and q != s]
            if not owner:
                where = "owner off screen"
            else:
                a, b = chain._player(int(s), int(f))["p5"], chain._player(owner[0], int(f))["p5"]
                where = "owner on screen <= 10 m" if np.hypot(*(a - b)) <= 10 else "owner on screen > 10 m"
        out.append((where, bool({int(lab), int(t)} & gk_ids)))
    return pd.DataFrame(out, columns=["where", "goalkeeper"])


def injection_starts(obs, every_s: float, length_s: float) -> list[float]:
    p = obs.built.players
    clock = obs.built.clock
    out = []
    for _, g in p.groupby("period"):
        t0, t1 = float(clock.at[int(g.frame_index.min())]), float(clock.at[int(g.frame_index.max())])
        t = t0 + 10.0
        while t + length_s <= t1:
            out.append(t)
            t += every_s
    return out


def injected_rows(harness, ranker, setting, blocks, margin, every_s, length_s=30.0, conds=None, rng_seed=0):
    """(a) rows: harness injections (seed 0) every ``every_s`` over the whole match, 30-s windows, re-anchoring
    on; at each check moment with a wrong name, up to 3 right names of that moment are kept per wrong one."""
    from app.reid import inject

    conds = conds or inject.CONDS
    rng = np.random.default_rng(rng_seed)
    parts = []
    for i, t in enumerate(injection_starts(harness.obs, every_s, length_s)):
        f = harness.frame_at(t)
        f_end = harness.frame_at(t + length_s)
        for cond in conds:
            new, preset, post, origin = harness.split_state(f)
            screen = harness.on_screen(new, post, origin, f)
            info = harness.inject(cond, 0, i, screen, f, harness.obs.team_ids)
            if info is None:
                continue
            preset.update(info["changes"])
            chain = CheckedChain(harness.obs, Spec("anchored", margin), record=True, stays=new, start_frame=f,
                                 preset=preset, end_frame=f_end)
            chain.run_window(F.label_cost_fn(ranker, setting, chain, blocks), ChainOptions(anchor_margin=margin),
                             f, f_end)
            X, stay, frame = chain.recorded()
            if not len(X):
                continue
            truth = harness.truth[origin][stay]
            label = np.array([_label_at(chain, int(s), int(fr)) for s, fr in zip(stay, frame)])
            y = (label != truth).astype(np.int8)
            keep = np.zeros(len(y), dtype=bool)
            for fr in np.unique(frame[y == 1]):
                at = frame == fr
                w = np.flatnonzero(at & (y == 1))
                r = np.flatnonzero(at & (y == 0))
                keep[w] = True
                if r.size:
                    keep[rng.choice(r, size=min(r.size, 3 * w.size), replace=False)] = True
            parts.append({"X": X[keep], "y": y[keep], "kind": info["kind"], "cond": cond,
                          "distance": info["distance"], "goalkeeper": bool(set(info["ids"]) & harness.goalkeepers)})
    if not parts:
        return {"X": np.empty((0, len(INPUTS)), np.float32), "y": np.empty(0, np.int8), "meta": pd.DataFrame()}
    meta = pd.DataFrame([{k: p[k] for k in ("kind", "cond", "distance", "goalkeeper")} | {"n": len(p["y"])}
                         for p in parts])
    return {"X": np.vstack([p["X"] for p in parts]), "y": np.concatenate([p["y"] for p in parts]),
            "meta": meta.loc[meta.index.repeat(meta.n)].drop(columns="n").reset_index(drop=True)}


def weights(y_real: np.ndarray, y_inj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Real 2 : injected 1 in total; within each source right and wrong names weigh the same."""
    def one(y, total):
        w = np.zeros(len(y))
        for c in (0, 1):
            n = int((y == c).sum())
            if n:
                w[y == c] = total / 2.0 / n
        return w
    return one(y_real, 2.0), one(y_inj, 1.0)


def fit_checker(X_real, y_real, X_inj, y_inj, seed: int, params: dict | None = None):
    from xgboost import XGBClassifier

    w_real, w_inj = weights(y_real, y_inj)
    X = np.vstack([X_real, X_inj]).astype(np.float32)
    y = np.concatenate([y_real, y_inj])
    w = np.concatenate([w_real, w_inj])
    w = w * (len(w) / w.sum())
    p = dict(CHECKER_PARAMS, **(params or {}))
    model = XGBClassifier(objective="binary:logistic", tree_method="hist", random_state=seed, n_jobs=4,
                          eval_metric="logloss", **p)
    model.fit(X, y, sample_weight=w)
    return model


def check_training_matches(outer_fold: int, matches) -> None:
    """The checker for outer fold k must never see a row of a fold-k match."""
    from app.reid import splits

    bad = [m for m in matches if splits.fold_of(m) == outer_fold]
    if bad:
        raise ValueError(f"checker for fold {outer_fold} would see test matches {bad}")


def check_cross_fitted(match: int, ranker_train) -> None:
    if match in set(ranker_train):
        raise ValueError(f"the ranker that replays match {match} was trained on it")
