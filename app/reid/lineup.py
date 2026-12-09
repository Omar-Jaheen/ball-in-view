"""Phase 3, Stage 15: line-up roles from the roster (Rosters/<id>.json). See CLAUDE.md.

Simple picture
--------------
* **What is read from the roster**: for each player only *started* (starter or substitute), the *position
  group* (GK, LB, LCB, ... CF) and so whether he is the goalkeeper. The shirt number is used only to join the
  roster to the kick-off line-up of the tracking export. Nothing from Event Data is read here.
* **Label -> position group**: labels 1-22 are the kick-off numbering of the tracking export (starters only,
  ``initial_players.csv``). A label keeps its starter's group for the whole match; a substitute who takes it
  later is never looked up (no substitution information reaches the system).
* **Zones** (learned on training matches only): each group's typical position *relative to its team*,
  oriented so the team attacks to +x (mirrored for the half). Relative to the team means: the team shift at a
  moment is the MEDIAN over visible labelled team-mates of (position - zone of his label), as in Stage 9b-3,
  so the camera (who is visible) and a few wrong names on screen barely move it. A group's expected point is
  its zone + the shift.
* **Attack direction** per team (tracking only): at the first-half kick-off frame every player is in his own
  half; the team defends the side where the median x of its in-view players lies (at least
  ``KICKOFF_MIN_PLAYERS``). Fallbacks, in order: the other team's direction reversed; the first
  ``FALLBACK_WINDOW_S`` s of the first half (the team with the lower mean in-view x defends -x).
* **Ranker inputs** (variant a): the entering player's distance to each candidate's expected point (in units
  of the zone's spread), rank and gap within the entry, "candidate is the goalkeeper".
* **Re-anchoring targets** (variant b): ``(1 - w) * own learned role + w * zone``; a label without own role
  history uses its zone alone; the team shift is the median as above (instead of the visible centre).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from app.reid import chained_final as F
from app.reid.chain_plus import ANCHOR_MIN_PLAYERS

# ---- fixed before any Stage 15 result (CLAUDE.md) ---------------------------------------------------------- #
KICKOFF_MIN_PLAYERS = 3        # in-view players of the team at the first-half kick-off frame
FALLBACK_WINDOW_S = 60.0       # second fallback: first 60 s of the first half
MIN_SHIFT_TEAMMATES = 2        # team shift missing below this (as Stage 9b-3)
SAMPLE_EVERY_S = 1.0           # zone fit: one sample per second of play
MIN_PLAYER_MATCHES = 10        # a group needs this many player-matches in the training matches, else its parent
PARENT = {"DM": "CM", "AM": "CM", "LM": "LW", "RM": "RW", "LWB": "LB", "RWB": "RB", "MCB": "CB"}
CB_POOL = ("LCB", "MCB", "RCB")   # "CB" = pooled centre-back zone
ITERATIONS = 10
SPREAD_FLOOR_M = 1.0
LINEUP_INPUTS = ["d_lineup", "rank_d_lineup", "gap_d_lineup", "cand_gk"]
W_GRID = (0.25, 0.5, 1.0)
TIE_COST = 1e-6                # m^2 added for a name change inside the assignment (tie-break only)


# --------------------------------------------------------------------------- #
# Roster and kick-off numbering.
# --------------------------------------------------------------------------- #


def read_roster(m: int, dataset=None) -> list[dict]:
    """Roster rows reduced to the allowed fields: side, shirt (join key only), started, group."""
    from app.data_source import Dataset

    ds = dataset or Dataset(None)
    raw = ds._read_json(f"Rosters/{int(m)}.json")
    meta = ds._metadata_object(ds._read_json(f"Metadata/{int(m)}.json"), "Metadata")
    side = {str((meta.get("homeTeam") or {}).get("id")): "home", str((meta.get("awayTeam") or {}).get("id")): "away"}
    out = []
    for r in raw:
        s = side.get(str((r.get("team") or {}).get("id")))
        if s is None:
            continue
        out.append({"side": s, "shirt": str(r.get("shirtNumber", "")), "started": bool(r.get("started")),
                    "group": r.get("positionGroupType")})
    return out


def kickoff_numbering(m: int, export_root: Path | None = None) -> pd.DataFrame:
    """Starters of the tracking export's kick-off line-up: label (initial app ID), side, shirt."""
    from app.reid.data import DEFAULT_EXPORT_ROOT

    ip = pd.read_csv(Path(export_root or DEFAULT_EXPORT_ROOT) / str(int(m)) / "initial_players.csv")
    st = ip[ip.starter.astype(bool)]
    return pd.DataFrame({"label": st.initial_app_player_id.astype(int).to_numpy(), "side": st.team.astype(str).to_numpy(),
                         "shirt": st.jersey.astype(str).to_numpy()})


def label_groups(numbering: pd.DataFrame, roster: list[dict]) -> dict[int, str]:
    """Label -> position group of the roster STARTER with that side and shirt (kick-off numbering only)."""
    starters = {(r["side"], r["shirt"]): r["group"] for r in roster if r["started"]}
    out = {}
    for row in numbering.itertuples():
        g = starters.get((row.side, row.shirt))
        if g is None:
            raise ValueError(f"label {row.label} ({row.side} #{row.shirt}) is not a roster starter")
        out[int(row.label)] = str(g)
    if sorted(out) != list(range(1, 23)):
        raise ValueError(f"kick-off labels are not 1-22: {sorted(out)}")
    for s in ("home", "away"):
        gs = [out[int(r.label)] for r in numbering.itertuples() if r.side == s]
        if len(gs) != 11 or gs.count("GK") != 1:
            raise ValueError(f"{s}: {len(gs)} starters, {gs.count('GK')} goalkeepers")
    return out


def attack_directions(players: pd.DataFrame, clock: pd.Series) -> tuple[dict, dict]:
    """``{team: +1 if the team attacks +x in odd periods else -1}`` and the rule used per team."""
    p1 = players[(players.period == 1) & (players.in_synthetic_cam == 1)]
    kickoff = int(players[players.period == 1].frame_index.min())
    at = p1[p1.frame_index == kickoff]
    teams = sorted(players.team.astype(str).unique())
    sign, how = {}, {}
    for t in teams:
        x = at[at.team.astype(str) == t]
        if x.player_slot.nunique() >= KICKOFF_MIN_PLAYERS:
            sign[t] = 1 if float(np.median(x.x)) < 0 else -1
            how[t] = "kick-off frame"
    if len(sign) == 2 and sign[teams[0]] == sign[teams[1]]:
        sign, how = {}, {}                                           # inconsistent: use the window fallback
    if len(sign) == 1:
        (t0, s0), = sign.items()
        other = next(t for t in teams if t != t0)
        sign[other], how[other] = -s0, "other team reversed"
    if not sign:
        t_play = clock.reindex(p1.frame_index.to_numpy()).to_numpy()
        w = p1[t_play <= float(clock.at[kickoff]) + FALLBACK_WINDOW_S]
        mx = w.groupby(w.team.astype(str)).x.mean()
        if len(mx) != 2:
            raise ValueError("attack direction: no in-view players of both teams in the fallback window")
        low = mx.idxmin()
        for t in teams:
            sign[t], how[t] = (1 if t == low else -1), f"first {FALLBACK_WINDOW_S:g} s"
    return sign, how


@dataclass
class Lineup:
    match_id: int
    groups: dict                      # label -> group (kick-off starters)
    side: dict                        # label -> team side
    attack: dict                      # team -> +1 / -1
    attack_how: dict                  # team -> rule used

    def factor(self, team: str, period) -> np.ndarray:
        """Multiply oriented coordinates by this to get pitch coordinates (and vice versa)."""
        per = np.where(np.asarray(period) % 2 == 1, 1.0, -1.0)
        return self.attack[str(team)] * per


def lineup_for(m: int, built, roster: list[dict] | None = None, numbering: pd.DataFrame | None = None) -> Lineup:
    numbering = kickoff_numbering(m) if numbering is None else numbering
    roster = read_roster(m) if roster is None else roster
    groups = label_groups(numbering, roster)
    side = {int(r.label): str(r.side) for r in numbering.itertuples()}
    attack, how = attack_directions(built.players, built.clock)
    return Lineup(int(m), groups, side, attack, how)


def own_tags(m: int, roster: list[dict], export_root: Path | None = None) -> dict[int, str]:
    """TRAINING ONLY (zone fit): player_slot -> that person's own roster group (substitutes included)."""
    from app.reid.data import DEFAULT_EXPORT_ROOT

    ip = pd.read_csv(Path(export_root or DEFAULT_EXPORT_ROOT) / str(int(m)) / "initial_players.csv")
    tag = {(r["side"], r["shirt"]): r["group"] for r in roster}
    return {int(r.player_slot): tag[(str(r.team), str(r.jersey))] for r in ip.itertuples()
            if (str(r.team), str(r.jersey)) in tag and tag[(str(r.team), str(r.jersey))]}


# --------------------------------------------------------------------------- #
# Zones (training matches only).
# --------------------------------------------------------------------------- #


@dataclass
class Zones:
    mean: dict                        # group -> (x, y), oriented, team-relative
    spread: dict                      # group -> (sx, sy)
    counts: dict                      # group -> player-matches in the training matches
    use: dict = field(default_factory=dict)   # group -> group whose zone is used
    matches: tuple = ()

    def of(self, group: str) -> str:
        if group in self.use:
            return self.use[group]
        if self.counts.get(group, 0) >= MIN_PLAYER_MATCHES:
            return group
        if group in PARENT:
            return PARENT[group]
        if self.counts.get(group, 0) > 0:
            return group
        raise KeyError(f"group {group} has no zone")

    def arrays(self, groups) -> tuple[np.ndarray, np.ndarray]:
        g = [self.of(x) for x in groups]
        return (np.array([self.mean[x] for x in g], float).reshape(-1, 2),
                np.array([self.spread[x] for x in g], float).reshape(-1, 2))


def zone_samples(m: int, built, lineup: Lineup, tags: dict[int, str]) -> pd.DataFrame:
    """In-view rows, one frame per second of play, oriented: key (frame, team), group (own tag), ox, oy, slot."""
    p = built.players
    p = p[(p.in_synthetic_cam == 1) & (p.period <= 2)]
    t = built.clock.reindex(p.frame_index.to_numpy()).to_numpy()
    sec = np.floor(t / SAMPLE_EVERY_S)
    first = pd.Series(p.frame_index.to_numpy()).groupby(sec).transform("min").to_numpy()
    p = p[p.frame_index.to_numpy() == first]
    g = p.player_slot.map(tags)
    p = p[g.notna().to_numpy()]
    g = g[g.notna()].to_numpy()
    team = p.team.astype(str).to_numpy()
    f = np.array([lineup.attack[x] for x in team]) * np.where(p.period.to_numpy() % 2 == 1, 1.0, -1.0)
    return pd.DataFrame({"match": int(m), "frame": p.frame_index.to_numpy(), "team": team, "slot": p.player_slot.to_numpy(),
                         "group": g, "ox": p.x.to_numpy(float) * f, "oy": p.y.to_numpy(float) * f})


def _loo_median(key: np.ndarray, vx: np.ndarray, vy: np.ndarray, min_others: int):
    """Leave-one-out median over the other rows with the same key (NaN if fewer than ``min_others``)."""
    order = np.argsort(key, kind="stable")
    k = key[order]
    start = np.r_[0, np.flatnonzero(k[1:] != k[:-1]) + 1]
    size = np.diff(np.r_[start, len(k)])
    gid = np.repeat(np.arange(len(start)), size)
    pos = np.arange(len(k)) - start[gid]
    width = int(size.max())
    out = []
    for v in (vx, vy):
        grid = np.full((len(start), width), np.nan)
        grid[gid, pos] = v[order]
        res = np.full(len(k), np.nan)
        for c in range(width):
            g2 = grid.copy()
            g2[:, c] = np.nan
            with np.errstate(all="ignore"):
                import warnings

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(g2, axis=1)
            rows = pos == c
            res[rows] = med[gid[rows]]
        res[(size[gid] - 1) < min_others] = np.nan
        back = np.empty_like(res)
        back[order] = res
        out.append(back)
    return out


def fit_zones(samples: pd.DataFrame) -> Zones:
    s = samples.reset_index(drop=True)
    key = s.groupby(["match", "frame", "team"], sort=False).ngroup().to_numpy()
    ox, oy, g = s.ox.to_numpy(), s.oy.to_numpy(), s.group.to_numpy()
    groups = sorted(set(g))
    mean = {x: (float(ox[g == x].mean()), float(oy[g == x].mean())) for x in groups}
    w = np.array([np.sum(g == x) for x in groups], float)
    gauge = (np.average([mean[x][0] for x in groups], weights=w), np.average([mean[x][1] for x in groups], weights=w))
    shx = shy = None
    for _ in range(ITERATIONS):
        zx = np.array([mean[x][0] for x in g])
        zy = np.array([mean[x][1] for x in g])
        shx, shy = _loo_median(key, ox - zx, oy - zy, MIN_SHIFT_TEAMMATES)
        ok = ~np.isnan(shx)
        new = {}
        for x in groups:
            r = ok & (g == x)
            new[x] = (float((ox[r] - shx[r]).mean()), float((oy[r] - shy[r]).mean())) if r.any() else mean[x]
        cx = np.average([new[x][0] for x in groups], weights=w) - gauge[0]
        cy = np.average([new[x][1] for x in groups], weights=w) - gauge[1]
        mean = {x: (new[x][0] - cx, new[x][1] - cy) for x in groups}
    ok = ~np.isnan(shx)
    spread = {}
    for x in groups:
        r = ok & (g == x)
        rx = ox[r] - shx[r] - mean[x][0]
        ry = oy[r] - shy[r] - mean[x][1]
        spread[x] = (max(float(rx.std()), SPREAD_FLOOR_M) if r.sum() > 1 else 10.0,
                     max(float(ry.std()), SPREAD_FLOOR_M) if r.sum() > 1 else 10.0)
    pool = ok & np.isin(g, CB_POOL)
    if pool.any():
        px, py = ox[pool] - shx[pool], oy[pool] - shy[pool]
        mean["CB"] = (float(px.mean()), float(py.mean()))
        spread["CB"] = (max(float(px.std()), SPREAD_FLOOR_M), max(float(py.std()), SPREAD_FLOOR_M))
    counts = s.groupby("group").apply(lambda d: d[["match", "slot"]].drop_duplicates().shape[0]).to_dict()
    counts["CB"] = sum(counts.get(x, 0) for x in CB_POOL)
    z = Zones(mean, spread, {k: int(v) for k, v in counts.items()}, matches=tuple(sorted(set(s.match))))
    z.use = {x: z.of(x) for x in list(groups)}
    return z


# --------------------------------------------------------------------------- #
# Ranker inputs (variant a).
# --------------------------------------------------------------------------- #


def teammates(view, table: pd.DataFrame, lineup: Lineup) -> pd.DataFrame:
    """Per entry: visible labelled team-mates at the entry frame (entering players excluded): label, x, y.

    ``view.players.real_id`` = the labels in use (own labels in a chained replay; true IDs in training)."""
    entries = view.entries
    idx = np.unique(table.entry_index.to_numpy())
    rows = entries.loc[idx]
    p = view.players
    vis = p[(p.in_synthetic_cam == 1) & p.frame_index.isin(np.unique(rows.frame_index.to_numpy()))]
    entering = pd.MultiIndex.from_arrays([entries.frame_index.to_numpy(np.int64), entries.player_slot.to_numpy(np.int64)])
    key = pd.MultiIndex.from_arrays([vis.frame_index.to_numpy(np.int64), vis.player_slot.to_numpy(np.int64)])
    vis = vis[~key.isin(entering)]
    lab = pd.to_numeric(vis.real_id, errors="coerce").fillna(-1).astype(np.int64).to_numpy()
    team = vis.team.astype(str).to_numpy()
    good = np.array([lineup.side.get(int(l)) == t for l, t in zip(lab, team)], dtype=bool)
    v = pd.DataFrame({"frame": vis.frame_index.to_numpy(np.int64)[good], "team": team[good], "label": lab[good],
                      "x": vis.x.to_numpy(float)[good], "y": vis.y.to_numpy(float)[good]})
    e = pd.DataFrame({"entry_index": idx, "frame": rows.frame_index.to_numpy(np.int64),
                      "team": rows.team.astype(str).to_numpy(), "period": rows.period.to_numpy()})
    return e.merge(v, on=["frame", "team"], how="left")


def lineup_inputs(table: pd.DataFrame, tm: pd.DataFrame, lineup: Lineup, zones: Zones) -> pd.DataFrame:
    """The four inputs per (entry, candidate) row of ``table`` (same row order)."""
    meta = tm.drop_duplicates("entry_index").set_index("entry_index")[["team", "period"]]
    have = tm.dropna(subset=["label"])
    if len(have):
        lab = have.label.astype(int).to_numpy()
        zm, _ = zones.arrays([lineup.groups[int(l)] for l in lab])
        fac = np.array([lineup.attack[t] for t in have.team]) * np.where(have.period.to_numpy() % 2 == 1, 1.0, -1.0)
        res = pd.DataFrame({"entry_index": have.entry_index.to_numpy(),
                            "rx": have.x.to_numpy() - zm[:, 0] * fac, "ry": have.y.to_numpy() - zm[:, 1] * fac})
        agg = res.groupby("entry_index").agg(sx=("rx", "median"), sy=("ry", "median"), n=("rx", "size"))
    else:
        agg = pd.DataFrame(columns=["sx", "sy", "n"], dtype=float)
    ei = table.entry_index.to_numpy()
    cand = table.candidate.to_numpy().astype(int)
    known = np.array([int(c) in lineup.groups for c in cand], dtype=bool)
    gk = np.array([1.0 if lineup.groups.get(int(c)) == "GK" else 0.0 for c in cand])
    zm, zs = zones.arrays([lineup.groups[int(c)] if k else "CM" for c, k in zip(cand, known)])
    team = meta.team.reindex(ei).to_numpy()
    period = meta.period.reindex(ei).to_numpy()
    fac = np.array([lineup.attack[t] for t in team]) * np.where(period % 2 == 1, 1.0, -1.0)
    shx = agg.sx.reindex(ei).to_numpy(float).copy()
    shy = agg.sy.reindex(ei).to_numpy(float).copy()
    n = agg.n.reindex(ei).fillna(0).to_numpy(float)
    shx[n < MIN_SHIFT_TEAMMATES] = np.nan
    shy[n < MIN_SHIFT_TEAMMATES] = np.nan
    px, py = zm[:, 0] * fac + shx, zm[:, 1] * fac + shy
    d = np.hypot((table.entry_x.to_numpy(float) - px) / zs[:, 0], (table.entry_y.to_numpy(float) - py) / zs[:, 1])
    d[~known] = np.nan
    ds = pd.Series(d, index=table.index)
    return pd.DataFrame({"d_lineup": ds, "rank_d_lineup": ds.groupby(ei).rank(method="min"),
                         "gap_d_lineup": ds - ds.groupby(ei).transform("min"), "cand_gk": gk}, index=table.index)


def lineup_matrix(view, table, lineup: Lineup, zones: Zones) -> np.ndarray:
    return lineup_inputs(table, teammates(view, table, lineup), lineup, zones)[LINEUP_INPUTS].to_numpy(np.float32)


def lineup_cost_fn(model, setting: dict, chain, blocks, lineup: Lineup, zones: Zones, record: list | None = None):
    """Variant (a): the final model's inputs (own labels) + the four line-up inputs (own labels)."""
    def cost_fn(view):
        table = F.label_table(view, chain)
        lview = dc_replace(view, players=chain.label_players(view.entries.frame_index.to_numpy()))
        X = np.hstack([F.matrix(table, blocks), lineup_matrix(lview, table, lineup, zones)])
        if record is not None:
            record.append(table.assign(_X=list(X)))
        from app.reid.ranking import pair_costs, predict_scores

        scores = predict_scores(model, X, setting["trees"])
        cost = pair_costs(scores, table.entry_index.to_numpy(), True, setting["temperature"])
        return table[["entry_index", "group_id", "candidate"]], cost
    return cost_fn


# --------------------------------------------------------------------------- #
# Re-anchoring with zone targets (variant b).
# --------------------------------------------------------------------------- #


class ZoneAnchorChain(F.LabelChain):
    """Stage 13 re-anchoring with targets ``(1 - w) * own role + w * zone`` and a median team shift."""

    def __init__(self, obs, lineup: Lineup, zones: Zones, w: float, **kw):
        super().__init__(obs, **kw)
        self.lineup, self.zones, self.w = lineup, zones, float(w)
        self.zone_used = 0

    def targets(self, labels, team: str, period: int):
        zm, _ = self.zones.arrays([self.lineup.groups[int(l)] for l in labels])
        fac = self.lineup.factor(team, period)
        zone = zm * fac
        sign = 1.0 if period % 2 == 1 else -1.0
        roles = np.array([self.history.role_mean(int(l), self._now) for l in labels], float).reshape(-1, 3)
        own = sign * roles[:, :2]
        has = roles[:, 2] > 0
        return np.where(has[:, None], (1.0 - self.w) * own + self.w * zone, zone), has

    def _anchor(self, frame: int, opts) -> None:
        self._now = int(frame)
        for team in self.team_stays:
            stays = self._stays_at(team, frame)
            labels = self.history.labels[stays]
            keep = np.array([int(l) >= 0 and self.lineup.side.get(int(l)) == str(team) for l in labels], dtype=bool)
            stays, labels = stays[keep], labels[keep]
            if len(stays) < ANCHOR_MIN_PLAYERS:
                continue
            order = np.lexsort((stays, labels))                 # canonical order (by label): ties never depend
            stays, labels = stays[order], labels[order]         # on internal keys or person links
            positions = np.array([self._position(int(s), frame) for s in stays])
            period = int(positions[0, 2])
            target, has = self.targets(labels, str(team), period)
            movable = [k for k in range(len(stays)) if int(stays[k]) in self.predicted_stays]
            if len(movable) < 2:
                continue
            p = positions[:, :2]
            res = p - target
            shift = np.median(res, axis=0)                     # at least ANCHOR_MIN_PLAYERS rows
            self.counters["anchor_checks"] += 1
            self.zone_used += int((~has[movable]).sum())
            m = movable
            cost = ((p[m][:, None, :] - (target[m] + shift)[None, :, :]) ** 2).sum(axis=2)
            # labels of one group share a zone (identical targets at w = 1): on a tie keep the current names, so
            # the answer never depends on the order of the stays
            row, col = linear_sum_assignment(cost + TIE_COST * (1.0 - np.eye(len(m))))
            changed = [(m[a], m[b]) for a, b in zip(row, col) if a != b]
            gain = float(np.trace(cost) - cost[row, col].sum())
            if len(changed) >= 2 and gain / len(changed) > opts.anchor_margin:
                new = {int(stays[a]): int(labels[b]) for a, b in changed}
                for stay in new:
                    self._unfile(stay)
                for stay, label in new.items():
                    self._refile(stay, label)
                    self.timelines[stay].append((int(frame), int(label)))
                self.counters["anchor_fixes"] += 1
                self.counters["anchor_relabels"] += len(new)


def write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=1, default=str))
