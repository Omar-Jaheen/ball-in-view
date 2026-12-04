"""E10 formation: V4.3's learned formation (reid/v43/structure.py, unchanged), relearned from the first 60 % only.

a) Line and lane. From training, each player has a role: a line (defence / midfield / attack; the goalkeeper is
   his own line) and a lane (left wing ... right wing), from his median position relative to the team centre.
   During a check, the player's mean position relative to his team centre over the last L s is put in the nearest
   line and lane of his team (by the training medians), and a name scores
       -(|line seen - line of the name| + |lane seen - lane of the name|).
b) Pairwise order. From training (both players on camera, every 3rd frame; V4.3's pair statistics), for every pair
   of teammates: the share of frames where A is LEFT of B and where A is AHEAD of B, measured between the two
   players directly and turned to the team's attacking direction. A pair is STABLE on an axis when that share is
   >= threshold or <= 1 - threshold (threshold 0.7 / 0.8 / 0.9 tuned on validation), with at least 50 frames together.
   During a check, for player i with name X and teammate k with name Y on screen: over the last L s the share of
   samples with i left of (ahead of) k is compared with the stable order of X vs Y:
       agreement = -|share seen - expected (1 or 0)|  (0 = keeps the order, -1 = breaks it every time)
   A name that breaks stable orders scores lower.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..v43.structure import MIN_PAIR, learn_structure

THRESHOLDS = (0.7, 0.8, 0.9)
MIN_SHARED = 3  # samples in common (0.5 s) before an observed order counts


@dataclass
class Formation:
    team: list  # slot -> team
    attack: dict  # team -> +1 / -1
    line: np.ndarray  # [S] line index (goalkeeper -1)
    lane: np.ndarray  # [S]
    fwd: np.ndarray  # [S] median metres ahead of the team centre
    left: np.ndarray  # [S]
    line_centres: dict  # team -> {line: mean fwd}
    lane_centres: dict  # team -> {lane: mean left}
    p_left: np.ndarray  # [S, S] share of together-frames with A left of B (attacking direction)
    p_ahead: np.ndarray  # [S, S]
    together: np.ndarray  # [S, S] frames together
    end: int  # last training frame (exclusive)

    def expected(self, thr: float):
        """(E_left, E_ahead): +1 if A is (stably) left of / ahead of B, -1 if right of / behind, 0 if not stable."""
        ok = self.together >= MIN_PAIR
        same = np.equal.outer(np.array(self.team), np.array(self.team))
        out = []
        for p in (self.p_left, self.p_ahead):
            e = np.zeros_like(p)
            e[ok & same & (p >= thr)] = 1.0
            e[ok & same & (p <= 1 - thr)] = -1.0
            np.fill_diagonal(e, 0.0)
            out.append(e)
        return out[0], out[1]

    def stable_share(self, thr: float) -> dict:
        ok = (self.together >= MIN_PAIR) & np.equal.outer(np.array(self.team), np.array(self.team))
        np.fill_diagonal(ok, False)
        El, Ea = self.expected(thr)
        n = int(ok.sum() // 2)
        return {"pairs_with_data": n, "stable_left_pct": round(100 * float((El[ok] != 0).mean()), 1) if n else None,
                "stable_ahead_pct": round(100 * float((Ea[ok] != 0).mean()), 1) if n else None,
                "stable_either_pct": round(100 * float(((El != 0) | (Ea != 0))[ok].mean()), 1) if n else None}


def learn_formation(view, key, slot_teams, gk_slots, end) -> Formation:
    st = learn_structure(view, key, slot_teams, gk_slots, end)
    S = len(slot_teams)
    ps = st.pairs
    tog = ps.together
    with np.errstate(invalid="ignore", divide="ignore"):
        left_pitch = np.where(tog > 0, ps.left / tog, 0.5)
        ahead_pitch = np.where(tog > 0, ps.ahead / tog, 0.5)
    d = np.array([st.attack_dir[slot_teams[s]] for s in range(S)])
    # turn to the attacking direction of A's team (same team pairs only are used): d = -1 flips both axes
    p_left = np.where(d[:, None] > 0, left_pitch, 1 - left_pitch)
    p_ahead = np.where(d[:, None] > 0, ahead_pitch, 1 - ahead_pitch)
    roles = st.roles
    line = np.array([r.line for r in roles])
    lane = np.array([r.lane for r in roles])
    fwd = np.array([r.forward for r in roles])
    left = np.array([r.left for r in roles])
    lc, nc = {}, {}
    for team in sorted(set(slot_teams)):
        mem = [s for s in range(S) if slot_teams[s] == team]
        lc[team] = {int(li): float(np.mean([fwd[s] for s in mem if line[s] == li])) for li in sorted({int(line[s]) for s in mem})}
        nc[team] = {int(la): float(np.mean([left[s] for s in mem if lane[s] == la and line[s] >= 0])) for la in sorted({int(lane[s]) for s in mem if line[s] >= 0})}
    return Formation(list(slot_teams), dict(st.attack_dir), line, lane, fwd, left, lc, nc, p_left, p_ahead, tog, end)


def observed_line_lane(F: Formation, team: str, fwd_seen: float, left_seen: float) -> tuple[int, int]:
    lines = F.line_centres[team]
    lanes = F.lane_centres[team]
    li = min(lines, key=lambda k: abs(lines[k] - fwd_seen))
    la = min(lanes, key=lambda k: abs(lanes[k] - left_seen))
    return li, la


def e10a(F: Formation, names: list, line_seen: int, lane_seen: int) -> np.ndarray:
    """-(line steps + lane steps) for every name; the goalkeeper's lane is the centre."""
    out = np.zeros(len(names))
    for j, s in enumerate(names):
        out[j] = -(abs(int(F.line[s]) - line_seen) + abs(int(F.lane[s]) - lane_seen))
    return out


def e10b_unary(O_left, O_ahead, O_cnt, El, Ea, names, cur):
    """[n players, n names]: agreement of each player (under each name) with the other on-screen teammates' CURRENT names."""
    n = len(cur)
    nm = np.array(names)
    cs = nm[cur]  # current name of every player
    valid = (O_cnt >= MIN_SHARED) & ~np.eye(n, dtype=bool)  # [i, k]
    out = np.zeros((n, len(nm)))
    for O, E in ((O_left, El), (O_ahead, Ea)):
        Ek = E[np.ix_(nm, cs)]  # [name j, player k]: expected order of name j vs player k's current name
        Ek = np.where(nm[:, None] == cs[None, :], 0.0, Ek)  # a name vs itself: nothing to compare
        pos = -np.abs(O - 1.0)[:, None, :]  # [i, 1, k]
        neg = -np.abs(O)[:, None, :]
        v = np.where(Ek[None] > 0, pos, np.where(Ek[None] < 0, neg, 0.0))  # [i, j, k]
        out += (v * valid[:, None, :]).sum(axis=2)
    return out


def pair_term(O_left, O_ahead, O_cnt, El, Ea, i, k, X, Y):
    """Agreement of the order between players i and k with names X (for i) and Y (for k)."""
    if O_cnt[i, k] < MIN_SHARED:
        return 0.0
    v = 0.0
    for O, E in ((O_left[i, k], El[X, Y]), (O_ahead[i, k], Ea[X, Y])):
        if E > 0:
            v -= abs(O - 1.0)
        elif E < 0:
            v -= abs(O)
    return v
