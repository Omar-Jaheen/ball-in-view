"""Phase 3, Stage 13: the final artificial intelligence only model in chained mode, with own labels only.

Simple picture
--------------
In chained mode the system runs a whole match on its own earlier answers. Here
the test match is first turned into what the system can actually observe
(:func:`observe`):

* only rows **in view** (``in_synthetic_cam == 1``), with team, position and the
  app's display ID;
* **no true identity**: ``real_id`` is -1 everywhere, and ``player_slot`` (the
  tracked person) is replaced by a *display key*: one key per continuous time on
  screen of one display ID (two times on screen share a key only when the gap
  between them had no known out-of-view frame, i.e. the app kept the same display
  ID across missing or unknown frames: a *continuation*);
* **no substitution information**: a substitute's first entry is an entry like any other.

The only labels the system gets for free are the display IDs (1-22) of the players
**on screen at the first-half kick-off frame**. Every other time on screen that is
not a continuation is an entry the system must name: a starter's later first entry,
every player at the second-half start, substitutes, and re-entries.

Candidates for an entry of team T at frame f: the team's 11 IDs (from the line-up
numbering) minus the labels the system has on T's players in view at f-1. All
inputs, including the Phase 2 team-shape and recent-role inputs, are computed from
the labels the system has given (``ChainedHistory``), never from true identities.
The truth is kept in a separate scoring table (:class:`Observed`.score) that the
replay never receives; it is joined after the replay.

For the report-only "true-identity" check (R2) the same model runs in Phase 1's
chained replay with the Phase 2 inputs computed from the true identities, as the
existing code would do.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import time
from bisect import bisect_right
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from pathlib import Path

import numpy as np
import pandas as pd

from app.reid import SEED, splits
from app.reid import compare_features as cf
from app.reid.assign import assign
from app.reid.chain_plus import ChainOptions, ChainPlus, OFF
from app.reid.chained import ChainedHistory, build_stays
from app.reid.entries import ENTRY_WINDOW, InCameraHistory, MatchEntries
from app.reid.features import FEATURE_SETS, build_features
from app.reid.kalman import KalmanParams
from app.reid.ranking import pair_costs, predict_scores

PHASE3_DIR = Path(__file__).resolve().parents[2] / "reports" / "phase3"
FS = "ai_only"
SEEDS = (42, 43, 44)
MARGINS = (math.inf, 200.0, 100.0, 50.0, 25.0)        # inf = off (plain chained); fixed before any result
FALLBACK_MARGINS = (math.inf, 100.0, 50.0, 25.0)      # stop rule: used if the timing run projects > 12 h
TUNE_SEED = 42
KEY_BASE = 100_000


# --------------------------------------------------------------------------- #
# 1. What the system can observe.
# --------------------------------------------------------------------------- #


@dataclass
class Observed:
    match_id: int
    built: MatchEntries            # label-free view: in-view rows only, player_slot = display key, real_id = -1
    team_ids: dict                 # team -> the team's 11 IDs (line-up numbering 1-22)
    free: dict                     # display key -> free label (players on screen at the first-half kick-off frame)
    continuation_keys: set         # keys with more than one time on screen (gap of missing/unknown frames only)
    score: pd.DataFrame            # truth per time on screen (NEVER passed to the replay)
    frame_rows: dict = field(default_factory=dict)   # per-frame arrays of the in-view rows (label view)


def _runs(players: pd.DataFrame) -> pd.DataFrame:
    """Continuous in-view runs (tracker continuity: consecutive frames, same period), and whether each run
    continues an earlier one: the same display ID shown again in the same period with no frame in between
    where that display ID was known to be out of view (only missing or unknown frames). The display ID, not
    the tracked person, links the two runs."""
    p = players
    cam = p.in_synthetic_cam.to_numpy()
    slot = p.player_slot.to_numpy(np.int64)
    frame = p.frame_index.to_numpy(np.int64)
    period = p.period.to_numpy(np.int64)
    app = p.app_player_id.to_numpy(np.int64)
    seen = np.flatnonzero(cam == 1)
    s, f, per, a = slot[seen], frame[seen], period[seen], app[seen]
    new = np.r_[True, (s[1:] != s[:-1]) | (f[1:] != f[:-1] + 1) | (per[1:] != per[:-1])]   # tracker continuity
    starts = np.flatnonzero(new)
    stops = np.r_[starts[1:], len(seen)]
    zero = cam == 0
    zero_frames_by_app = pd.Series(frame[zero]).groupby(app[zero]).apply(np.sort).to_dict() if zero.any() else {}
    rows = []
    for lo, hi in zip(starts, stops):
        rows.append({"slot": int(s[lo]), "start_frame": int(f[lo]), "end_frame": int(f[hi - 1]),
                     "period": int(per[lo]), "app_id": int(a[lo]), "end_app_id": int(a[hi - 1]),
                     "rows": int(hi - lo)})
    runs = pd.DataFrame(rows).sort_values(["start_frame", "slot"]).reset_index(drop=True)
    last_by_app: dict[int, dict] = {}
    cont = []
    for r in runs.itertuples():
        before = last_by_app.get(r.app_id)
        ok = False
        if before is not None and before["period"] == r.period and before["end_frame"] < r.start_frame:
            z = zero_frames_by_app.get(r.app_id, np.empty(0, dtype=np.int64))
            ok = not np.any((z > before["end_frame"]) & (z < r.start_frame))
        cont.append(ok)
        last_by_app[r.end_app_id] = {"period": r.period, "end_frame": r.end_frame, "index": r.Index}
    runs["continues"] = cont
    runs["previous_run"] = [last_by_app_index for last_by_app_index in _previous_runs(runs)]
    return runs


def _previous_runs(runs: pd.DataFrame) -> list:
    """Index of the run each continuation continues (the latest earlier run ending with the same display ID)."""
    last: dict[int, int] = {}
    out = []
    for r in runs.itertuples():
        out.append(last.get(r.app_id, -1) if r.continues else -1)
        last[r.end_app_id] = r.Index
    return out


def observe(built: MatchEntries, key_seed: int | None = None) -> Observed:
    """The label-free view of one match (see module docstring). ``key_seed`` shuffles the display keys (tests)."""
    p = built.players
    runs = _runs(p)
    # display keys: a new key for every run that is not a continuation (order: start frame, display ID)
    order = np.lexsort((runs.app_id.to_numpy(), runs.start_frame.to_numpy()))
    key_of_run = np.full(len(runs), -1, dtype=np.int64)
    n_keys = 0
    for i in order:
        r = runs.iloc[i]
        if r.continues:
            key_of_run[i] = key_of_run[int(r.previous_run)]
        else:
            key_of_run[i] = n_keys
            n_keys += 1
    perm = np.arange(n_keys) if key_seed is None else np.random.default_rng(key_seed).permutation(n_keys)
    runs["key"] = KEY_BASE + perm[key_of_run]

    # in-view rows with the key, no identity
    seen = p[p.in_synthetic_cam == 1]
    run_of_row = np.empty(len(seen), dtype=np.int64)
    by_slot_runs = {k: g for k, g in runs.groupby("slot")}
    slot_arr = seen.player_slot.to_numpy(np.int64)
    frame_arr = seen.frame_index.to_numpy(np.int64)
    for k, g in by_slot_runs.items():
        mask = slot_arr == k
        starts = g.start_frame.to_numpy()
        pos = np.searchsorted(starts, frame_arr[mask], side="right") - 1
        run_of_row[mask] = g.index.to_numpy()[pos]
    obs_players = pd.DataFrame({
        "frame_index": frame_arr, "period": seen.period.to_numpy(np.int64), "team": seen.team.astype(str).to_numpy(),
        "player_slot": runs.key.to_numpy()[run_of_row], "app_player_id": seen.app_player_id.to_numpy(np.int64),
        "real_id": np.full(len(seen), -1, dtype=np.int64), "in_synthetic_cam": np.ones(len(seen), dtype=np.int8),
        "x": seen.x.to_numpy(np.float64), "y": seen.y.to_numpy(np.float64),
    }).sort_values(["player_slot", "frame_index"]).reset_index(drop=True)
    history = InCameraHistory(obs_players, built.clock)

    first_frame = int(p.frame_index.min())
    kick = int(p[p.period == p.period.min()].frame_index.min())
    team_ids = {}
    starters = p[p.initial_app_player_id.notna()]
    for team, g in starters.groupby("team", observed=True):
        ids = sorted({int(v) for v in g.initial_app_player_id.unique() if 1 <= int(v) <= 22})
        team_ids[str(team)] = tuple(ids)

    # entries: every key's first run, except runs on screen at the kick-off frame
    team_of_slot = p.groupby("player_slot", observed=True).team.first().astype(str)
    firsts = runs[~runs.continues]
    free = {int(r.key): int(r.app_id) for r in firsts.itertuples() if r.start_frame == kick}
    todo = firsts[firsts.start_frame != kick].copy()
    todo["team"] = team_of_slot.reindex(todo.slot).to_numpy()
    todo = todo.sort_values(["start_frame", "team", "key"]).reset_index(drop=True)
    clock = built.clock
    ent = pd.DataFrame({
        "match_id": built.match_id, "frame_index": todo.start_frame.to_numpy(np.int64),
        "period": todo.period.to_numpy(np.int64), "team": todo.team.to_numpy(),
        "player_slot": todo.key.to_numpy(np.int64), "app_player_id": todo.app_id.to_numpy(np.int64),
        "true_real_id": -1, "kind": "entry",
        "play_time_s": clock.reindex(todo.start_frame.to_numpy()).to_numpy(np.float64),
        "predicted": True,
    })
    ent["group_id"] = ent.groupby(["frame_index", "team"], sort=True).ngroup().astype("Int64")
    ent["group_size"] = ent.group_id.map(ent.groupby("group_id").size()).astype("Int64")
    ent["candidates"] = [()] * len(ent)
    ent["candidates_added_by_departure"] = [()] * len(ent)
    ent["decision_delay_s"] = 0.0
    ent["n_candidates"] = 0
    ent["true_in_candidates"] = False
    ent["last_seen_frame"] = pd.array([pd.NA] * len(ent), dtype="Int64")
    ent["time_out_s"] = np.nan
    ent["time_bucket"] = ""
    obs_built = MatchEntries(built.match_id, ent, history, obs_players, built.clock, built.frames, built.pitch, None)

    # truth, for scoring only
    real = p.set_index(["player_slot", "frame_index"]).real_id
    true_id = real.reindex(list(zip(runs.slot, runs.start_frame))).to_numpy(np.int64)
    kinds = built.entries.set_index(["player_slot", "frame_index"])
    match_kind = kinds.kind.reindex(list(zip(runs.slot, runs.start_frame)))
    period_first = set(p.groupby("period").frame_index.min().astype(int))
    kind = []
    for r, k in zip(runs.itertuples(), match_kind.to_numpy()):
        if r.start_frame == kick and not r.continues:
            kind.append("kickoff")
        elif r.continues:
            kind.append("continuation")
        elif isinstance(k, str):
            kind.append(k)
        elif r.start_frame in period_first:
            kind.append("period_start")
        else:
            kind.append("other")
    t_out = kinds.time_out_s.reindex(list(zip(runs.slot, runs.start_frame))).to_numpy(np.float64)
    score = pd.DataFrame({"key": runs.key.to_numpy(), "start_frame": runs.start_frame.to_numpy(),
                          "end_frame": runs.end_frame.to_numpy(), "slot": runs.slot.to_numpy(),
                          "team": team_of_slot.reindex(runs.slot).to_numpy(), "true_real_id": true_id,
                          "kind": kind, "time_out_s": t_out,
                          "play_time_s": clock.reindex(runs.start_frame.to_numpy()).to_numpy(np.float64)})
    if first_frame != kick:
        raise ValueError(f"match {built.match_id}: first frame {first_frame} is not the first-half kick-off {kick}")

    order = np.argsort(obs_players.frame_index.to_numpy(), kind="stable")
    fr = obs_players.frame_index.to_numpy()[order]
    frame_rows = {"order": order, "frames": fr}
    return Observed(int(built.match_id), obs_built, team_ids, free,
                    set(int(k) for k in runs.key[runs.continues]), score, frame_rows)


# --------------------------------------------------------------------------- #
# 2. The replay with own labels only.
# --------------------------------------------------------------------------- #


def _history(obs: Observed, stays: pd.DataFrame, labels: np.ndarray) -> ChainedHistory:
    """``ChainedHistory`` with the per-key running sums computed once per observed match (harness speed)."""
    cached = getattr(obs, "_cumsum", None)
    if cached is None:
        h = ChainedHistory(obs.built.history, stays, labels)
        obs._cumsum = h.cumsum
        return h
    h = ChainedHistory.__new__(ChainedHistory)
    h.base = obs.built.history
    h.slot, h.start, h.end = stays.slot.to_numpy(), stays.start_frame.to_numpy(), stays.end_frame.to_numpy()
    h.lo, h.hi = stays.start_idx.to_numpy(), stays.end_idx.to_numpy()
    h.labels = np.asarray(labels, dtype=np.int64).copy()
    h.by_label = {}
    for stay in np.flatnonzero(h.labels >= 0):
        h._file(int(stay))
    h.cumsum = cached
    h._role_cache = {}
    return h


class EmptyListRule:
    """Stage 13 rule (fixed before any result): an entry whose candidate list is empty gets no label.

    The entering player stays "unknown" (-1) for that time on screen (a continuation of it stays unknown too);
    it is scored as wrong and its rows count as unlabelled. Every such case is logged (entry, frame, team and the
    labels on that team's players in view one frame earlier) so the report can give its cause; the log is never
    read by a decision. With a finite swap penalty (Stage 16) the held labels are candidates, so the base rule runs.
    """

    def _decide(self, indices, now, cost_fn, opts):
        if not hasattr(self, "empty_log"):
            self.empty_log = []
        if math.isfinite(opts.swap_penalty):
            return super()._decide(indices, now, cost_fn, opts)
        empty = [i for i in indices if not self.candidates(i)]
        if not empty:
            return super()._decide(indices, now, cost_fn, opts)
        for i in empty:
            held = [(int(s), int(self.history.labels[s])) for s in self.covering[i]]
            self.empty_log.append({"entry_index": int(i), "frame": int(now), "team": str(self.entries.at[i, "team"]),
                                   "held": held})
            self._set(self.entry_stay[i], -1, now)
        rest = [i for i in indices if i not in empty]
        wait, result, view = (super()._decide(rest, now, cost_fn, opts) if rest else ([], None, None))
        rows = self.entries.loc[empty]
        unknown = pd.DataFrame({"match_id": self.built.match_id, "entry_index": np.array(empty, dtype=np.int64),
                                "ranking": [()] * len(empty), "predicted_real_id": -1, "decided_frame": now,
                                "delay_s": 0.0, "abstained": False, "swapped": False, "margin": np.nan})
        view_empty = rows.copy()
        view_empty["candidates"] = [()] * len(empty)
        view_empty["n_candidates"] = 0
        view_empty["group_size"] = len(indices)
        if result is None:
            return wait, unknown, view_empty
        return wait, pd.concat([result, unknown], ignore_index=True), pd.concat([view, view_empty])


class TruthChain(EmptyListRule, ChainPlus):
    """R2 (report only): Phase 1's replay on the true built, with the same empty-list rule."""


class LabelChain(EmptyListRule, ChainPlus):
    """``ChainPlus`` on an :class:`Observed` view: free labels only at kick-off, no truth, no substitution info.

    ``preset`` (harness only): ``{stay: label}`` for stays that start before ``start_frame``; those stays are
    movable (as if predicted) and entries before ``start_frame`` are dropped. ``stays`` may be given (harness:
    a stay split at the injection frame).
    """

    def __init__(self, obs: Observed, stays: pd.DataFrame | None = None, start_frame: int | None = None,
                 preset: dict | None = None, end_frame: int | None = None):
        built = obs.built
        self.obs = obs
        self.built = built
        self.strict = False
        self.stays = build_stays(built) if stays is None else stays
        st = self.stays
        entries = built.entries
        if start_frame is not None:
            entries = entries[entries.frame_index >= start_frame]
        if end_frame is not None:
            entries = entries[entries.frame_index < end_frame]
        self.entries = entries.copy()
        key_to_stay = {(int(s), int(f)): i for i, (s, f) in enumerate(zip(st.slot, st.start_frame))}
        self.entry_stay = {int(i): key_to_stay[(int(k), int(f))]
                           for i, k, f in zip(self.entries.index, self.entries.player_slot, self.entries.frame_index)}
        labels = np.full(len(st), -1, dtype=np.int64)
        preset = dict(preset or {})
        first_of_key = st.reset_index().groupby("slot")["index"].min()
        for i, label in preset.items():
            labels[int(i)] = int(label)
        if start_frame is None:
            for k, label in obs.free.items():
                labels[int(first_of_key[k])] = int(label)
        # continuations: a later stay of the same key that is not an entry and has no label yet
        entry_stays = set(self.entry_stay.values())
        self.continues = {}
        for k, g in st.groupby("slot", sort=False):
            order = g.sort_values("start_frame").index.to_numpy()
            for previous, stay in zip(order[:-1], order[1:]):
                if int(stay) not in entry_stays and labels[stay] < 0:
                    self.continues[int(stay)] = int(previous)
        self._pending = sorted(self.continues, key=lambda s: (int(st.start_frame.iat[s]), s))
        self.history = _history(obs, st, labels)
        # candidates: the team's 11 IDs minus labels in view at f-1 (no truth, no departures)
        team_arr = st.team.to_numpy().astype(str)
        start, end = st.start_frame.to_numpy(), st.end_frame.to_numpy()
        bounds = getattr(obs, "_period_bounds", None)
        if bounds is None:
            g = built.players.groupby("period").frame_index.min().sort_index()
            bounds = obs._period_bounds = (g.to_numpy(np.int64), g.index.to_numpy(np.int64))
        period_arr = bounds[1][np.searchsorted(bounds[0], start, side="right") - 1]
        self.covering, self.present, self.departing = {}, {}, {}
        for index, row in self.entries.iterrows():
            f, team = int(row.frame_index), str(row.team)
            ids = np.flatnonzero(team_arr == team)
            ids = ids[period_arr[ids] == int(row.period)]           # nobody is "in view at f-1" across half-time
            self.covering[index] = ids[(start[ids] <= f - 1) & (end[ids] >= f - 1)]
            self.present[index] = set(obs.team_ids[team])
            self.departing[index] = []
        # ChainPlus state
        self.s_start, self.s_end = start, end
        self.s_slot = st.slot.to_numpy()
        self.s_lo, self.s_hi = st.start_idx.to_numpy(), st.end_idx.to_numpy()
        self.s_team = team_arr
        self.team_stays = {t: np.flatnonzero(team_arr == t) for t in np.unique(team_arr)}
        self.predicted_stays = set(entry_stays) | set(preset)
        self.timelines = [[(int(s), int(label))] for s, label in zip(start, labels)]
        self.first_frame = {int(i): int(f) for i, f in zip(self.entries.index, self.entries.frame_index)}
        self.deadline = {i: int(f) for i, f in self.first_frame.items()}     # no abstaining in Stage 13
        self.counters = {"abstained": 0, "swaps": 0, "swaps_unresolved": 0, "anchor_checks": 0,
                         "anchor_fixes": 0, "anchor_relabels": 0}
        self.free_count = int((labels >= 0).sum()) if start_frame is None else 0
        self.window = None

    def label_players(self, frames) -> pd.DataFrame:
        """In-view rows at ``frames`` with the label each one has NOW (the label view; -1 = no label)."""
        fr = self.obs.frame_rows
        rows = []
        for f in np.unique(np.asarray(frames, dtype=np.int64)):
            lo, hi = np.searchsorted(fr["frames"], [f, f + 1])
            rows.append(fr["order"][lo:hi])
        idx = np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)
        p = self.built.players.iloc[idx]
        stay = self._stay_of(p.player_slot.to_numpy(), p.frame_index.to_numpy())
        out = p.copy()
        out["real_id"] = np.where(stay >= 0, self.history.labels[np.maximum(stay, 0)], -1)
        return out

    def _stay_of(self, keys, frames) -> np.ndarray:
        if not hasattr(self, "_key_stays"):
            self._key_stays = {}
            for i, (k, s) in enumerate(zip(self.s_slot, self.s_start)):
                self._key_stays.setdefault(int(k), []).append((int(s), i))
            for v in self._key_stays.values():
                v.sort()
        out = np.full(len(keys), -1, dtype=np.int64)
        for j, (k, f) in enumerate(zip(keys, frames)):
            lst = self._key_stays.get(int(k), [])
            pos = bisect_right(lst, (int(f), 1 << 62)) - 1
            if pos >= 0 and self.s_end[lst[pos][1]] >= f:
                out[j] = lst[pos][1]
        return out

    def run_window(self, cost_fn, opts: ChainOptions, start: int, end: int):
        """Harness: run from ``start`` (inclusive) to ``end`` (exclusive); anchoring every second from start."""
        import heapq
        import itertools

        from app.reid.chain_plus import ANCHOR_EVERY_FRAMES
        heap, order = [], itertools.count()
        for _, rows in self.entries[self.entries.frame_index < end].groupby("group_id", sort=True):
            heapq.heappush(heap, (int(rows.frame_index.iloc[0]), 0, next(order), list(map(int, rows.index))))
        if math.isfinite(opts.anchor_margin):
            for frame in range(start + ANCHOR_EVERY_FRAMES, end, ANCHOR_EVERY_FRAMES):
                heapq.heappush(heap, (frame, 1, next(order), None))
        pending = [s for s in self._pending if self.s_start[s] < end]
        self._pending = pending
        if pending:
            heapq.heappush(heap, (int(self.s_start[pending[0]]), -1, next(order), "inherit"))
        predictions = []
        while heap:
            frame, _, _, indices = heapq.heappop(heap)
            if isinstance(indices, str):
                self._inherit_until(frame)
                if self._pending:
                    heapq.heappush(heap, (int(self.s_start[self._pending[0]]), -1, next(order), "inherit"))
                continue
            if indices is None:
                self._anchor(frame, opts)
                continue
            _, result, _ = self._decide(indices, frame, cost_fn, opts)
            if result is not None:
                predictions.append(result)
        return predictions


# --------------------------------------------------------------------------- #
# 3. The final model's costs (own labels) and the true-identity version (R2).
# --------------------------------------------------------------------------- #


def final_blocks() -> list[str]:
    from app.reid import compare_models as cm

    return list(cf.base_blocks(FS, cm.BLOCK)) + [cm.BLOCK]


def matrix(table: pd.DataFrame, blocks: list[str]) -> np.ndarray:
    """The final model's 55 inputs, in the training order (BlockArrays): Phase 1 inputs, then each block."""
    parts = [table[FEATURE_SETS[FS]].to_numpy(np.float32)]
    for b in blocks:
        parts.append(cf.BLOCK_FUNCS[b](table)[cf.BLOCK_INPUTS[b][FS]].to_numpy(np.float32))
    return np.hstack(parts)


def recent_role(h: ChainedHistory, label: int, frame: int, now: float) -> tuple[float, float, int]:
    """Mean in-view position (odd-period coordinates) of the rows filed under ``label`` in the last 5 minutes."""
    sx = sy = 0.0
    n = 0
    lo_t = now - cf.RECENT_WINDOW_S
    for _, stay in h._stays_before(label, frame):
        slot = int(h.slot[stay])
        arrays = h.base.by_slot[slot]
        fr, t = arrays["frame_index"], arrays["play_time_s"]
        lo = int(h.lo[stay])
        hi = min(int(h.hi[stay]), int(np.searchsorted(fr, frame, side="left")))
        if hi <= lo or t[hi - 1] < lo_t:
            continue
        a = max(lo, int(np.searchsorted(t, lo_t, side="left")))
        if hi <= a:
            continue
        cx, cy = h.cumsum[slot]
        sx += cx[hi - 1] - (cx[a - 1] if a else 0.0)
        sy += cy[hi - 1] - (cy[a - 1] if a else 0.0)
        n += hi - a
    if n < cf.MIN_RECENT_FRAMES:
        return np.nan, np.nan, 0
    return sx / n, sy / n, n


def recent_profile_labels(view, table: pd.DataFrame) -> pd.DataFrame:
    """``compare_features.recent_profile`` with every look-up through the system's labels (``view.players`` =
    the label view, ``view.history`` = ChainedHistory). ``after_sub`` (report subgroup only) is not computed."""
    h = view.history
    entries = view.entries
    rows = entries.loc[table.entry_index.to_numpy()]
    frame = rows.frame_index.to_numpy(np.int64)
    now = rows.play_time_s.to_numpy(float)
    sign = np.where(rows.period.to_numpy() % 2 == 1, 1.0, -1.0)
    team = rows.team.to_numpy()
    p = view.players
    vis = p[(p.in_synthetic_cam == 1) & p.frame_index.isin(np.unique(frame))]
    entering = set(zip(entries.frame_index.to_numpy(np.int64), entries.player_slot.to_numpy(np.int64)))
    keep = np.array([(f, s) not in entering for f, s in zip(vis.frame_index.to_numpy(np.int64),
                                                             vis.player_slot.to_numpy(np.int64))], dtype=bool)
    vis = vis[keep]
    visible = {k: (g.real_id.to_numpy(np.int64), g.x.to_numpy(float), g.y.to_numpy(float))
               for k, g in vis.groupby(["frame_index", "team"], observed=True)}

    def role_of(label, f, t):
        px, py, pn = h.role_mean(int(label), int(f))
        x, y, n = recent_role(h, int(label), int(f), float(t)) if label >= 0 else (np.nan, np.nan, 0)
        return (x, y, n, px, py, pn) if n else (px, py, 0, px, py, pn)

    per_entry = {}
    for i, f, t, sg, tm in zip(table.entry_index.to_numpy(), frame, now, sign, team):
        if i in per_entry:
            continue
        rid, x, y = visible.get((int(f), tm), (np.empty(0, np.int64), np.empty(0), np.empty(0)))
        dx, dy = [], []
        for r, px, py in zip(rid, x, y):
            if r < 0:
                continue
            rx, ry, _, _, _, pn = role_of(r, f, t)
            if pn >= cf.MIN_ROLE_FRAMES:
                dx.append(px - rx * sg)
                dy.append(py - ry * sg)
        shift = (np.median(dx), np.median(dy)) if len(dx) >= cf.MIN_SHIFT_TEAMMATES else (np.nan, np.nan)
        per_entry[i] = (shift, len(dx))
    n = len(table)
    d_rrole, d_rshape, recent_n, recent_move, rshape_n = (np.full(n, np.nan) for _ in range(5))
    slot_x, slot_y = np.full(n, np.nan), np.full(n, np.nan)
    ex, ey = table.entry_x.to_numpy(float), table.entry_y.to_numpy(float)
    for j, (i, c, f, t, sg) in enumerate(zip(table.entry_index.to_numpy(), table.candidate.to_numpy(), frame, now,
                                             sign)):
        (shx, shy), k = per_entry[i]
        rshape_n[j] = k
        rx, ry, rn, px, py, pn = role_of(c, f, t)
        recent_n[j] = rn
        if pn == 0:
            continue
        recent_move[j] = float(np.hypot(rx - px, ry - py))
        d_rrole[j] = float(np.hypot(ex[j] - rx * sg, ey[j] - ry * sg))
        slot_x[j], slot_y[j] = rx * sg, ry * sg
        if not np.isnan(shx):
            d_rshape[j] = float(np.hypot(ex[j] - (rx * sg + shx), ey[j] - (ry * sg + shy)))
            slot_x[j], slot_y[j] = rx * sg + shx, ry * sg + shy
    return pd.DataFrame({"d_rrole": d_rrole, "d_rshape": d_rshape, "recent_n": recent_n, "recent_move": recent_move,
                         "rshape_n": rshape_n, "after_sub": np.nan, "slot_x": slot_x, "slot_y": slot_y},
                        index=table.index)


def label_table(view, chain: LabelChain) -> pd.DataFrame:
    """Pair table with Phase 1 inputs + team-shape + recent-role columns, all from the system's labels."""
    table = build_features(view, KalmanParams())
    lview = dc_replace(view, players=chain.label_players(view.entries.frame_index.to_numpy()))
    shape = cf.shape_profile(lview, table)
    recent = recent_profile_labels(lview, table)
    return table.assign(**{c: shape[c].to_numpy() for c in cf.SHAPE_COLS},
                        **{c: recent[c].to_numpy() for c in cf.RECENT_COLS})


def ranker_cost(model, setting: dict, table: pd.DataFrame, blocks: list[str]):
    X = matrix(table, blocks)
    scores = predict_scores(model, X, setting["trees"])
    cost = pair_costs(scores, table.entry_index.to_numpy(), True, setting["temperature"])
    return table[["entry_index", "group_id", "candidate"]], cost


def label_cost_fn(model, setting: dict, chain: LabelChain, blocks: list[str], record: list | None = None):
    """``view -> (pairs, cost)`` for the final model with own-label inputs. ``record`` collects X (tests)."""
    def cost_fn(view):
        table = label_table(view, chain)
        if record is not None:
            record.append(table.assign(_X=list(matrix(table, blocks))))
        return ranker_cost(model, setting, table, blocks)
    return cost_fn


def phase1_cost_fn(model):
    """The Phase 1 (Stage 7) artificial intelligence only classifier: Phase 1 inputs, cost = -log p."""
    def cost_fn(view):
        table = build_features(view, KalmanParams())
        p = model.predict_proba(table[FEATURE_SETS[FS]])[:, 1]
        return table[["entry_index", "group_id", "candidate"]], -np.log(np.clip(p, 1e-12, 1.0))
    return cost_fn


class _FrameSlicer:
    """True players rows at given frames (fast), for the R2 true-identity inputs."""

    def __init__(self, players: pd.DataFrame):
        self.order = np.argsort(players.frame_index.to_numpy(), kind="stable")
        self.frames = players.frame_index.to_numpy()[self.order]
        self.players = players

    def at(self, frames) -> pd.DataFrame:
        idx = []
        for f in np.unique(np.asarray(frames, dtype=np.int64)):
            lo, hi = np.searchsorted(self.frames, [f, f + 1])
            idx.append(self.order[lo:hi])
        return self.players.iloc[np.concatenate(idx)]


def truth_cost_fn(model, setting: dict, true_built: MatchEntries, blocks: list[str]):
    """R2 (report only): Phase 1 chained replay + Phase 2 team-shape / recent-role inputs from TRUE identities."""
    slicer = _FrameSlicer(true_built.players)
    rr = cf.RecentRoles(true_built)

    def cost_fn(view):
        table = build_features(view, KalmanParams())
        tb = dc_replace(true_built, entries=view.entries, players=slicer.at(view.entries.frame_index.to_numpy()))
        shape = cf.shape_profile(tb, table)
        original = cf.RecentRoles
        cf.RecentRoles = lambda _b: rr
        try:
            recent = cf.recent_profile(tb, table)
        finally:
            cf.RecentRoles = original
        table = table.assign(**{c: shape[c].to_numpy() for c in cf.SHAPE_COLS},
                             **{c: recent[c].to_numpy() for c in cf.RECENT_COLS})
        return ranker_cost(model, setting, table, blocks)
    return cost_fn


# --------------------------------------------------------------------------- #
# 4. Scoring one replay (truth joined only here).
# --------------------------------------------------------------------------- #


def score_label_run(obs: Observed, chain: LabelChain, predictions: pd.DataFrame) -> pd.DataFrame:
    """Per decided entry: truth, kind, correct, top-3 (from the separate scoring table)."""
    sc = obs.score.set_index(["key", "start_frame"])
    e = obs.built.entries.loc[predictions.entry_index.to_numpy()]
    truth = sc.reindex(list(zip(e.player_slot, e.frame_index)))
    tid = truth.true_real_id.to_numpy(np.int64)
    ranking = predictions.ranking.to_list()
    rank = np.array([r.index(t) + 1 if t in r else 0 for r, t in zip(ranking, tid)])
    return pd.DataFrame({
        "match_id": obs.match_id, "entry_index": predictions.entry_index.to_numpy(),
        "kind": truth.kind.to_numpy(), "true_real_id": tid,
        "predicted": predictions.predicted_real_id.to_numpy(np.int64),
        "correct": (predictions.predicted_real_id.to_numpy() == tid).astype(int),
        "top3": ((rank >= 1) & (rank <= 3)).astype(int),
        "truth_in_candidates": (rank >= 1).astype(int),
        "time_out_s": truth.time_out_s.to_numpy(), "minute": truth.play_time_s.to_numpy() / 60.0,
        "group_size": e.group_size.to_numpy(dtype=int), "frame": e.frame_index.to_numpy(),
    })


def truth_of_stays(obs: Observed, stays: pd.DataFrame) -> np.ndarray:
    """True ID per stay (a stay split by the harness keeps its run's truth). Scoring only."""
    runs_by_key = {k: g.sort_values("start_frame") for k, g in obs.score.groupby("key")}
    out = []
    for k, f in zip(stays.slot, stays.start_frame):
        g = runs_by_key[int(k)]
        pos = np.searchsorted(g.start_frame.to_numpy(), f, side="right") - 1
        out.append(int(g.true_real_id.iat[pos]))
    return np.array(out, dtype=np.int64)


def label_rows(obs: Observed, chain: LabelChain) -> pd.DataFrame:
    """Per in-view row: frame, truth, label at that frame (for IDF1 etc.)."""
    from app.reid.id_metrics import row_labels

    st = chain.stays.copy()
    st["true_real_id"] = truth_of_stays(obs, st)
    rows = row_labels(st, obs.built.history.by_slot, chain.timelines)
    return rows.assign(play_time_s=obs.built.clock.reindex(rows.frame.to_numpy()).to_numpy())


# --------------------------------------------------------------------------- #
# 5. Models per fold.
# --------------------------------------------------------------------------- #


def model_path(tag: str) -> Path:
    return PHASE3_DIR / f"stage13_model_{tag}.pkl"


def train_models(train_ids, seeds, caches, rebuild, log=print) -> dict:
    """Final-model setting (Stage 11) trained on ``train_ids`` (true labels of the training matches)."""
    from app.reid import compare_models as cm
    from app.reid.final_test import final_settings, fit

    s = final_settings()[("xgboost", FS)]
    arr = cm.final_arrays(caches, rebuild, list(train_ids), KalmanParams(), log)
    X, y, qid = cm.stack(arr, FS)
    out = {seed: fit("xgboost", X, y, qid, s, seed) for seed in seeds}
    return {"setting": s, "models": out, "inputs": int(X.shape[1])}


def train_phase1(train_ids, caches):
    from app.reid.model import make_classifier

    table = pd.concat([caches[m].tables[KalmanParams()] for m in train_ids], ignore_index=True)
    model, backend = make_classifier()
    if backend != "xgboost":
        raise SystemExit("XGBoost is required")
    model.fit(table[FEATURE_SETS[FS]], table.label)
    return model


def run_label(obs: Observed, cost_maker, opts: ChainOptions):
    chain = LabelChain(obs)
    result = chain.run_plus(cost_maker(chain), opts)
    return chain, result


EMPTY_CAUSES = ("substitute on, replaced player still on screen", "earlier wrong labels", "other")


def empty_causes(chain, truth_of_stay: np.ndarray, truth_of_entry: dict) -> list[dict]:
    """Cause of each empty candidate list (scoring only; after the replay).

    * earlier wrong labels: a player of that team in view one frame earlier carried a wrong label;
    * substitute on, replaced player still on screen: all those labels were right and the entering player's
      true ID was one of them (two people with the same real ID on screen: a substitute and the man he replaces);
    * other: anything else.
    """
    out = []
    for r in getattr(chain, "empty_log", []):
        wrong = any(lab >= 0 and lab != int(truth_of_stay[s]) for s, lab in r["held"])
        t = int(truth_of_entry[r["entry_index"]])
        if wrong:
            cause = EMPTY_CAUSES[1]
        elif t in {lab for _, lab in r["held"]}:
            cause = EMPTY_CAUSES[0]
        else:
            cause = EMPTY_CAUSES[2]
        out.append({"entry_index": r["entry_index"], "frame": r["frame"], "team": r["team"], "truth": t,
                    "cause": cause, "held": len(r["held"])})
    return out


def summary_of_run(obs: Observed, chain: LabelChain, result) -> dict:
    from app.reid.chain_metrics import run_metrics

    scored = score_label_run(obs, chain, result.predictions)
    rows = label_rows(obs, chain)
    truth = truth_of_stays(obs, chain.stays)
    scored["slot"] = obs.score.set_index(["key", "start_frame"]).slot.reindex(
        list(zip(obs.built.entries.player_slot.reindex(scored.entry_index), scored.frame))).to_numpy()
    empty = empty_causes(chain, truth, dict(zip(scored.entry_index.astype(int), scored.true_real_id.astype(int))))
    kind = dict(zip(scored.entry_index.astype(int), scored.kind))
    for r in empty:
        r["kind"] = kind[r["entry_index"]]
    return {"entries": scored, "metrics": run_metrics(scored, rows, chain.timelines, truth, obs.built.clock,
                                                       obs.built.players),
            "counters": dict(result.counters), "free_labels": chain.free_count, "empty": empty}


def summary_of_truth_run(true_built: MatchEntries, chain: ChainPlus, result) -> dict:
    """R2: the Phase 1 replay (true built); same metrics. Free labels = Phase 1's (kick-off + first entries)."""
    from app.reid.chain_metrics import run_metrics
    from app.reid.id_metrics import row_labels

    pred = result.predictions.set_index("entry_index")
    e = result.entries.loc[pred.index]
    truth = e.true_real_id.astype(int).to_numpy()
    ranking = pred.ranking.to_list()
    rank = np.array([r.index(t) + 1 if t in r else 0 for r, t in zip(ranking, truth)])
    scored = pd.DataFrame({
        "match_id": int(true_built.match_id), "entry_index": pred.index.to_numpy(), "kind": e.kind.to_numpy(),
        "true_real_id": truth, "predicted": pred.predicted_real_id.to_numpy(np.int64),
        "correct": (pred.predicted_real_id.to_numpy() == truth).astype(int),
        "top3": ((rank >= 1) & (rank <= 3)).astype(int), "truth_in_candidates": (rank >= 1).astype(int),
        "time_out_s": e.time_out_s.to_numpy(dtype=float), "minute": e.play_time_s.to_numpy(dtype=float) / 60.0,
        "group_size": e.group_size.to_numpy(dtype=int), "frame": e.frame_index.to_numpy(),
        "slot": e.player_slot.to_numpy()})
    rows = row_labels(chain.stays, true_built.history.by_slot, chain.timelines)
    rows = rows.assign(play_time_s=true_built.clock.reindex(rows.frame.to_numpy()).to_numpy())
    st_truth = chain.stays.true_real_id.to_numpy()
    empty = empty_causes(chain, st_truth, dict(zip(scored.entry_index.astype(int), scored.true_real_id.astype(int))))
    kind = dict(zip(scored.entry_index.astype(int), scored.kind))
    for r in empty:
        r["kind"] = kind[r["entry_index"]]
    labels0 = np.array([steps[0][1] for steps in chain.timelines])
    free = int(((labels0 >= 0) & ~np.isin(np.arange(len(labels0)), list(chain.predicted_stays))).sum())
    return {"entries": scored, "metrics": run_metrics(scored, rows, chain.timelines,
                                                       chain.stays.true_real_id.to_numpy(), true_built.clock,
                                                       true_built.players[true_built.players.in_synthetic_cam == 1]),
            "counters": dict(result.counters), "free_labels": free, "empty": empty}


def main(argv=None) -> int:
    from app.reid.stage13 import main as stage13_main

    return stage13_main(argv)


# --------------------------------------------------------------------------- #
# 6. Checks (tests and the --check command only; they read the scoring table on purpose).
# --------------------------------------------------------------------------- #


def oracle_cost_fn(obs: Observed, chain: LabelChain, blocks: list[str], record: list | None = None):
    """Answers the truth (cost 0 for the true ID). For checks only: it reads the scoring table."""
    sc = obs.score.set_index(["key", "start_frame"])

    def cost_fn(view):
        table = label_table(view, chain)
        if record is not None:
            record.append(table.assign(_X=list(matrix(table, blocks))))
        e = view.entries.loc[table.entry_index]
        truth = sc.reindex(list(zip(e.player_slot, e.frame_index))).true_real_id.to_numpy()
        cost = np.where(table.candidate.to_numpy() == truth, 0.0, 1.0)
        return table[["entry_index", "group_id", "candidate"]], cost
    return cost_fn


def holder_changes(true_built: MatchEntries) -> dict:
    """Play time at which each real ID changed holder (substitutions, from the truth); for the check only."""
    p = true_built.players
    first = p.groupby(["real_id", "player_slot"], observed=True).frame_index.min().reset_index()
    out = {}
    for rid, g in first.groupby("real_id"):
        frames = sorted(g.frame_index.tolist())[1:]
        out[int(rid)] = [float(true_built.clock.at[int(f)]) for f in frames]
    return out


def equivalence(obs: Observed, true_built: MatchEntries, stored_X: np.ndarray, stored_pairs: pd.DataFrame,
                blocks: list[str]) -> dict:
    """Oracle replay with own labels vs the stored true-history inputs (re-entries).

    Every differing pair must be explained by a design decision of Stage 13; anything else is a failure:
    (a) the entry's group contains a starter's later first entry (predicted now, free before);
    (b) recent-role inputs within 5 minutes after the candidate's ID changed holder (no substitution info);
    (c) the pair is at or after the first entry the oracle could not name (truth not a candidate: the
        departing player still on screen holds the ID), after which labels and history differ;
    (d) the entering player's 5-frame window for an entry in the last 5 frames of a period (Phase 1's window
        ran on into the next period because frame numbers are continuous; the own-label one stops).
    """
    record: list = []
    chain = LabelChain(obs)
    res = chain.run_plus(oracle_cost_fn(obs, chain, blocks, record), OFF)
    scored = score_label_run(obs, chain, res.predictions)
    misses = scored[scored.truth_in_candidates == 0]
    first_miss = int(misses.frame.min()) if len(misses) else np.inf
    tab = pd.concat(record, ignore_index=True)
    e = obs.built.entries.loc[tab.entry_index]
    sc = obs.score.set_index(["key", "start_frame"]).reindex(list(zip(e.player_slot, e.frame_index)))
    real = true_built.entries.reset_index().set_index(["player_slot", "frame_index"])["index"]
    tab["true_entry"] = real.reindex(list(zip(sc.slot.to_numpy(), e.frame_index.to_numpy()))).to_numpy()
    tab["kind"] = sc.kind.to_numpy()
    tab["frame"] = e.frame_index.to_numpy()
    tab["now"] = e.play_time_s.to_numpy()
    kinds_by_entry = pd.Series(sc.kind.to_numpy(), index=tab.entry_index.to_numpy())
    group_of = obs.built.entries.group_id
    first_entry_groups = set(group_of.loc[kinds_by_entry[kinds_by_entry == "first_entry"].index.unique()])
    tab["group_has_first_entry"] = group_of.reindex(tab.entry_index).isin(first_entry_groups).to_numpy()
    tab = tab[tab.kind == "re_entry"]
    stored = pd.DataFrame({"true_entry": stored_pairs.entry_index.to_numpy(),
                           "candidate": stored_pairs.candidate.to_numpy(), "_row": np.arange(len(stored_pairs))})
    stored = stored[true_built.entries.kind.reindex(stored.true_entry).to_numpy() == "re_entry"]
    m = tab.merge(stored, on=["true_entry", "candidate"], how="outer", indicator=True)
    stored_frame = true_built.entries.frame_index.reindex(m.true_entry.to_numpy()).to_numpy()
    after_miss = stored_frame >= first_miss
    unmatched = m[(m._merge != "both") & ~after_miss]
    both = m[m._merge == "both"].copy()
    mine = np.vstack(both._X.to_numpy())
    theirs = stored_X[both._row.to_numpy().astype(int)]
    same = np.isclose(mine, theirs, rtol=1e-5, atol=1e-5, equal_nan=True)
    names = list(FEATURE_SETS[FS]) + [c for b in blocks for c in cf.BLOCK_INPUTS[b][FS]]
    recent_cols = np.array([n in cf.BLOCK_INPUTS["recent"][FS] for n in names])
    changes = holder_changes(true_built)
    # a holder change of ANY same-team ID within 5 minutes moves the recent-role team shift too
    team_ids = {t: ids for t, ids in obs.team_ids.items()}
    team_of_entry = obs.built.entries.team.reindex(both.entry_index.astype(int)).to_numpy()
    recent_window = np.array([
        any(now - cf.RECENT_WINDOW_S <= t <= now for rid in team_ids[tm] for t in changes.get(rid, []))
        for now, tm in zip(both.now.to_numpy(), team_of_entry)])
    period_end = true_built.players.groupby("period").frame_index.max()
    entry_period = true_built.entries.period.reindex(both.true_entry.astype(int)).to_numpy()
    near_end = both.frame.to_numpy() > period_end.reindex(entry_period).to_numpy() - ENTRY_WINDOW
    window_cols = np.array([n in ("entry_speed", "entry_window_frames", "cos_entry_vs_last_velocity")
                            for n in names])
    a = both.group_has_first_entry.to_numpy().astype(bool)
    c = both.frame.to_numpy() >= first_miss
    explained = np.where(a[:, None] | c[:, None], True, np.where(recent_cols[None, :] & recent_window[:, None],
                                                                 True, same))
    explained |= window_cols[None, :] & near_end[:, None]     # (d) Phase 1's window ran on past half-time
    bad_rows = ~explained.all(axis=1)
    return {"pairs_compared": int(len(both)), "pairs_identical": int(same.all(axis=1).sum()),
            "pairs_differing": int((~same.all(axis=1)).sum()),
            "explained_group_with_first_entry": int((a & ~same.all(axis=1)).sum()),
            "explained_after_first_oracle_miss": int((c & ~a & ~same.all(axis=1)).sum()),
            "explained_recent_role_or_half_time_window": int((~a & ~c & ~same.all(axis=1)).sum() - bad_rows.sum()),
            "first_oracle_miss_frame": None if not np.isfinite(first_miss) else int(first_miss),
            "unexplained_pairs": int(bad_rows.sum()),
            "unexplained_columns": {names[j]: int((~explained[:, j]).sum()) for j in range(len(names))
                                    if (~explained[:, j]).any()},
            "unmatched_pairs_before_first_miss": int(len(unmatched)),
            "oracle_misses": misses.kind.value_counts().to_dict(),
            "oracle_empty_lists": [dict(r, kind=k) for r, k in zip(
                empty_causes(chain, truth_of_stays(obs, chain.stays),
                             dict(zip(scored.entry_index.astype(int), scored.true_real_id.astype(int)))),
                [dict(zip(scored.entry_index.astype(int), scored.kind))[r["entry_index"]]
                 for r in getattr(chain, "empty_log", [])])]}
