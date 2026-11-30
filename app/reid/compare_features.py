"""Phase 2, Stage 9b: comparison features on top of the Stage 9a/9a-ext winners.

Stage 9b-1, the reachability block
----------------------------------
Could the candidate have got from where the camera last saw him to the entry
point in the time he was out of view? All new inputs are computed from two
existing inputs of the same entry's candidates (``d_last``, ``time_out_s``),
so they use nothing the model could not already see:

* ``req_speed``: d_last / time out (time floored at one frame): the average
  speed needed to get from the last-seen position to the entry point;
* ``rank_req_speed``: its rank among this entry's candidates (1 = easiest to reach);
* ``gap_req_speed``: required speed minus the lowest one of this entry;
* ``reachable``: required speed <= 9 m/s (a sprint limit fixed in advance, not tuned);
* ``n_reachable``: number of reachable candidates of this entry.

Substitutes entering for the first time have no last-seen position: their
inputs are missing (XGBoost handles missing values).

Check before evaluating: the share of re-entries whose TRUE player is marked
"not reachable" (should be close to 0%; above 1% the run stops).

Evaluation: the winner of each feature set (9a-ext if kept, else 9a), with the
settings chosen in each outer fold, refit with and without the block on the
same 5 folds and 3 seeds (settings carried over, not re-tuned, to isolate the
effect of the inputs); same statistics and decision rule as Stage 9a.

    python -m app.reid compare-features --check          (not-reachable share and leak tests)
    python -m app.reid compare-features --outer 0        (one outer fold; 0-4)
    python -m app.reid compare-features --combine

Stage 9b-2, the direction and recency block (``--block dirrec``)
-----------------------------------------------------------------
Rank and gap within the entry, the same treatment distance already has, for
two inputs that Stage 8 found most often favoured the truth but were outvoted:

* ``rank_cos_dir``, ``gap_cos_dir``: ``cos_last_velocity_to_entry`` (1 = most
  directly heading to the entry; gap to the best). Fixed in advance: a candidate
  whose last observed speed is below 1 m/s has no direction (missing), because
  the direction of a near-standing player is noise;
* ``rank_time_out``, ``gap_time_out``: ``time_out_s`` (1 = left most recently);
* Hybrid only: ``rank_mahalanobis``, ``gap_mahalanobis`` (Kalman surprise distance).

Built on top of what 9b-1 kept (AI only: + reachability; Hybrid: without it),
settings carried over; same leak tests, statistics and decision rule.

    python -m app.reid compare-features --block dirrec --check | --outer K | --combine

Stage 9b-4, the player speed profile (``--block speed``)
--------------------------------------------------------
For each candidate, from the in-camera frames BEFORE the entry frame of the
person who holds that real ID at the entry (after a substitution: the sub's own
frames only, never the replaced starter's): speed between consecutive in-camera
frames (exactly 1 frame apart, same period), values above 12 m/s dropped;
mean, std (floored at 0.1 m/s) and 95th percentile (0.05 m/s histogram), and
the number of values (missing profile below 30 values). Pair inputs:

* ``speed_z`` = (entering speed - his mean) / his std, with its rank (on |z|,
  1 = closest to his usual speed) and gap. The entering speed is ``entry_speed``
  (the existing 5-frame entry window, the decision point); leak test cut at the
  end of that window;
* ``req_ratio`` = required speed (reachability) / his 95th percentile, with its
  rank (1 = easiest) and gap; ``n_frames``. These use nothing after the entry
  frame; leak test cut at the entry frame.

    python -m app.reid compare-features --block speed --check | --outer K | --combine

Stage 9b-3, team shape and holes (``--block shape``)
----------------------------------------------------
Where does the candidate belong in his team's shape right now? His usual slot
is his average in-camera position before the entry (``role_mean``, mirrored to
the entry's half). The team's current shift is the median, over teammates
visible at the entry frame (players entering at that frame excluded, at least
30 role frames each, at least 2 of them), of (position now - his usual slot).
Expected slot now = usual slot + shift. Inputs (all fixed in advance):

* ``d_shape`` (entry point to expected slot) with rank and gap;
* ``slot_open``: expected slot to the nearest visible teammate (large = hole),
  with rank (1 = most open);
* ``hole_score`` = slot_open - d_shape (big hole close to the entry) with rank and gap;
* ``shape_n``: visible teammates behind the shift;
* ``slot_in_view`` (expected slot inside the camera triangle at the entry frame)
  and ``slot_to_edge`` (signed distance to the nearest edge, negative inside):
  a slot outside the view always looks open, these separate real holes.

Everything uses frames before the entry plus visible positions and the camera
triangle AT the entry frame; leak test cut at the entry frame.

    python -m app.reid compare-features --block shape --check | --outer K | --combine

Stage 9b-5, role by game phase (``--block zone``)
-------------------------------------------------
The 9b-3 shift moves every slot by the same amount; a player's place WITHIN the
team also changes with the ball (full-backs push up when the ball is in the
opponents' third, a winger tucks in when it is on the far side). Ball zones:
thirds of the length x thirds of the width = 9 zones, from the camera's ball
position mirrored to odd-period coordinates like ``role_mean``. Zone role = the
candidate's average in-camera position before the entry, over frames with the
ball in the entry frame's zone; at least 300 such frames, else his plain usual
slot (fallback). The team shift is redone with the visible teammates' zone
roles (same median rule as 9b-3). Inputs: ``d_zrole`` and ``d_zshape`` (zone
role without / with the zone-based shift), each with rank and gap; ``zone_n``
(0 = fallback); ``zone_move`` (zone role to plain slot).

    python -m app.reid compare-features --block zone --check | --outer K | --combine

Stage 9b-6, recent role (``--block recent``)
--------------------------------------------
The usual slot averages the whole match so far; tactical changes and
substitutions make it stale. Recent role = the average in-camera position over
the last 5 minutes of play before the entry frame, from the frames of the
person HOLDING that real ID at the entry (after a substitution: only the sub's
own frames, never the replaced starter's), mirrored like ``role_mean``; at
least 300 such frames, else the plain usual slot (fallback). The team shift is
redone with the visible teammates' recent roles (same median rule as 9b-3).
Inputs: ``d_rrole`` and ``d_rshape`` (recent role without / with the shift),
each with rank and gap; ``recent_n`` (0 = fallback); ``recent_move``.
Window chosen from coverage and drift measured on 3812 before any results.

    python -m app.reid compare-features --block recent --check | --outer K | --combine
"""

from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import pandas as pd

from app.reid import SEED, splits
from app.reid.errors import (ERROR_TYPES, PHASE2_DIR, add_tables, build_caches, classify_errors, entry_table,
                             fine_bucket, group_label)
from app.reid.features import FEATURE_SETS, FEATURES
from app.reid.kalman import KalmanParams
from app.reid.ranking import (CLEAR_P, SEEDS, Arrays, compare, fit_model, paired, pair_costs, predict_scores,
                              score_entries, stacked, stage9a_path, subgroups)

SPRINT_LIMIT = 9.0             # m/s, fixed in advance
MIN_TIME_S = 1 / 29.97         # one frame
MAX_NOT_REACHABLE_PCT = 1.0
LOW_SPEED = 1.0                # m/s: below this the last direction is treated as missing (fixed in advance)
BLOCKS = {"reach": ["req_speed", "rank_req_speed", "gap_req_speed", "reachable", "n_reachable"]}
BLOCK = "reach"
WITH = "W+reach"
WINNER = "W"
ORDER = ("reach", "dirrec", "speed", "shape", "zone", "recent", "blend", "group")   # evaluation order; builds on earlier kept ones
_DIR = ["rank_cos_dir", "gap_cos_dir", "rank_time_out", "gap_time_out"]
BLOCK_INPUTS = {
    "reach": {fs: BLOCKS["reach"] for fs in FEATURE_SETS},
    "dirrec": {"ai_only": _DIR, "hybrid": _DIR + ["rank_mahalanobis", "gap_mahalanobis"]},
}
LABELS = {"reach": (WINNER, WITH), "dirrec": ("W9b1", "W9b1+dirrec"), "speed": ("W9b2", "W9b2+speed")}

# Stage 9b-4 speed profile, all fixed in advance.
MAX_SPEED = 12.0               # m/s: frame-to-frame speeds above this are dropped as tracking errors
MIN_VALUES = 30                # speed values needed for a profile (about 1 s)
STD_FLOOR = 0.1                # m/s
HIST_BIN = 0.05                # m/s, histogram used for the 95th percentile
SPEED_Z = ["speed_z", "rank_speed_z", "gap_speed_z"]          # uses the entry window (decision point)
PROFILE_INPUTS = ["req_ratio", "rank_req_ratio", "gap_req_ratio", "n_frames"]   # nothing after the entry frame
PROFILE_COLS = ["prof_mean", "prof_std", "prof_p95", "prof_n"]
BLOCK_INPUTS["speed"] = {fs: SPEED_Z + PROFILE_INPUTS for fs in FEATURE_SETS}
EARLY_COLS = {"speed": PROFILE_COLS + PROFILE_INPUTS}         # leak test cut at the entry frame


def block_path(outer: int | None = None, block: str = BLOCK):
    return PHASE2_DIR / (f"stage9b_{block}.pkl" if outer is None else f"stage9b_{block}_outer{outer}.pkl")


def check_path(block: str = BLOCK):
    return PHASE2_DIR / f"stage9b_{block}_check.pkl"


# --------------------------------------------------------------------------- #
# The new inputs (pure function of an existing feature table).
# --------------------------------------------------------------------------- #


def reach_block(table: pd.DataFrame) -> pd.DataFrame:
    """Reachability inputs per (entry, candidate) from ``d_last`` and ``time_out_s`` only."""
    entry = table.entry_index.to_numpy()
    seconds = np.maximum(table.time_out_s.to_numpy(dtype=float), MIN_TIME_S)
    req = pd.Series(table.d_last.to_numpy(dtype=float) / seconds, index=table.index)
    by = req.groupby(entry)
    reachable = pd.Series(np.where(req.isna(), np.nan, (req <= SPRINT_LIMIT).astype(float)), index=table.index)
    return pd.DataFrame({
        "req_speed": req,
        "rank_req_speed": by.rank(method="min"),
        "gap_req_speed": req - by.transform("min"),
        "reachable": reachable,
        "n_reachable": reachable.groupby(entry).transform("sum"),
    }, index=table.index)


def dirrec_block(table: pd.DataFrame) -> pd.DataFrame:
    """Rank and gap within the entry for direction (missing below LOW_SPEED), time out and Mahalanobis distance."""
    entry = table.entry_index.to_numpy()
    slow = table.last_speed.to_numpy(dtype=float) < LOW_SPEED
    cos = np.where(slow, np.nan, table.cos_last_velocity_to_entry.to_numpy(dtype=float))
    out = {}
    for name, values, higher_is_better in (("cos_dir", cos, True),
                                           ("time_out", table.time_out_s.to_numpy(dtype=float), False),
                                           ("mahalanobis", table.mahalanobis.to_numpy(dtype=float), False)):
        s = pd.Series(values, index=table.index)
        by = s.groupby(entry)
        out[f"rank_{name}"] = by.rank(method="min", ascending=not higher_is_better)
        out[f"gap_{name}"] = (by.transform("max") - s) if higher_is_better else (s - by.transform("min"))
    return pd.DataFrame(out, index=table.index)


def _slot_speeds(arrays: dict) -> tuple[np.ndarray, np.ndarray]:
    """Speeds between consecutive in-camera frames of one person (frame of the later row, speed in m/s)."""
    fi, t, per = arrays["frame_index"], arrays["play_time_s"], arrays["period"]
    if fi.size < 2:
        return np.empty(0, np.int64), np.empty(0)
    dt = np.diff(t)
    ok = (np.diff(fi) == 1) & (np.diff(per) == 0) & (dt > 0)
    v = np.hypot(np.diff(arrays["x"]), np.diff(arrays["y"])) / np.where(ok, dt, 1.0)
    keep = ok & (v <= MAX_SPEED)
    return fi[1:][keep], v[keep]


def speed_profile(built, table: pd.DataFrame) -> pd.DataFrame:
    """Per (entry, candidate): the speed profile of the person holding that real ID at the entry frame, from his
    in-camera frames before the entry frame. Columns PROFILE_COLS, indexed like ``table``."""
    entry_frame = built.entries.frame_index.reindex(table.entry_index.to_numpy()).to_numpy(np.int64)
    candidate = table.candidate.to_numpy(np.int64)
    at = built.players[built.players.frame_index.isin(np.unique(entry_frame))]
    holder = dict(zip(zip(at.frame_index.to_numpy(np.int64), at.real_id.to_numpy(np.int64)),
                      at.player_slot.to_numpy(np.int64)))
    slot = np.array([holder.get((f, c), -1) for f, c in zip(entry_frame, candidate)], dtype=np.int64)
    n = len(table)
    out = {k: np.full(n, np.nan) for k in PROFILE_COLS}
    out["prof_n"] = np.zeros(n)
    n_bins = int(round(MAX_SPEED / HIST_BIN)) + 1
    for s in np.unique(slot[slot >= 0]):
        arrays = built.history.by_slot.get(int(s))
        if arrays is None:
            continue
        frames, v = _slot_speeds(arrays)
        rows = np.flatnonzero(slot == s)
        counts = np.searchsorted(frames, entry_frame[rows], side="left")   # values strictly before the entry
        out["prof_n"][rows] = counts
        c1, c2 = np.concatenate([[0.0], np.cumsum(v)]), np.concatenate([[0.0], np.cumsum(v * v)])
        bins = np.minimum((v / HIST_BIN).astype(np.int64), n_bins - 1)
        hist, done = np.zeros(n_bins), 0
        for r in rows[np.argsort(counts, kind="stable")]:
            c = int(out["prof_n"][r])
            if c > done:
                hist += np.bincount(bins[done:c], minlength=n_bins)
                done = c
            if c < MIN_VALUES:
                continue
            mean = c1[c] / c
            out["prof_mean"][r] = mean
            out["prof_std"][r] = max(np.sqrt(max(c2[c] / c - mean * mean, 0.0)), STD_FLOOR)
            out["prof_p95"][r] = (int(np.searchsorted(np.cumsum(hist), 0.95 * c)) + 0.5) * HIST_BIN
    return pd.DataFrame(out, index=table.index)


def speed_block(table: pd.DataFrame) -> pd.DataFrame:
    """Pair inputs from the speed profile (``table`` must carry PROFILE_COLS)."""
    entry = table.entry_index.to_numpy()
    z = (table.entry_speed.to_numpy(dtype=float) - table.prof_mean.to_numpy(dtype=float)) \
        / table.prof_std.to_numpy(dtype=float)
    seconds = np.maximum(table.time_out_s.to_numpy(dtype=float), MIN_TIME_S)
    ratio = table.d_last.to_numpy(dtype=float) / seconds / table.prof_p95.to_numpy(dtype=float)
    az, r = pd.Series(np.abs(z), index=table.index), pd.Series(ratio, index=table.index)
    return pd.DataFrame({
        "speed_z": z,
        "rank_speed_z": az.groupby(entry).rank(method="min"),
        "gap_speed_z": az - az.groupby(entry).transform("min"),
        "req_ratio": ratio,
        "rank_req_ratio": r.groupby(entry).rank(method="min"),
        "gap_req_ratio": r - r.groupby(entry).transform("min"),
        "n_frames": table.prof_n.to_numpy(dtype=float),
    }, index=table.index)


MIN_ROLE_FRAMES = 30           # a visible teammate needs this many role frames to count for the shift
MIN_SHIFT_TEAMMATES = 2        # shift missing below this
SHAPE_COLS = ["d_shape", "slot_open", "slot_in_view", "slot_to_edge", "shape_n"]     # precomputed per pair
SHAPE_INPUTS = ["d_shape", "rank_d_shape", "gap_d_shape", "slot_open", "rank_slot_open", "hole_score",
                "rank_hole_score", "gap_hole_score", "shape_n", "slot_in_view", "slot_to_edge"]
BLOCK_INPUTS["shape"] = {fs: SHAPE_INPUTS for fs in FEATURE_SETS}
LABELS["shape"] = ("W9b2", "W9b2+shape")
EARLY_COLS["shape"] = SHAPE_INPUTS                           # everything: cut at the entry frame


def _in_triangle(px, py, frames: pd.DataFrame, frame_index) -> np.ndarray:
    """1.0 if the point is inside that frame's camera triangle, 0.0 outside, NaN for a missing point."""
    f = frames.set_index("frame_index").reindex(np.asarray(frame_index))
    ax, ay = f.cam_tip_x.to_numpy(float), f.cam_tip_y.to_numpy(float)
    bx, by = f.cam_left_x.to_numpy(float), f.cam_left_y.to_numpy(float)
    cx, cy = f.cam_right_x.to_numpy(float), f.cam_right_y.to_numpy(float)
    d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by)
    d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy)
    d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay)
    inside = ~(((d1 < 0) | (d2 < 0) | (d3 < 0)) & ((d1 > 0) | (d2 > 0) | (d3 > 0)))
    return np.where(np.isnan(px) | np.isnan(py) | np.isnan(ax), np.nan, inside.astype(float))


def shape_profile(built, table: pd.DataFrame) -> pd.DataFrame:
    """Per (entry, candidate): expected slot given the team's current shift, and its holes/camera inputs."""
    from app.reid.features import edge_distances

    entries = built.entries
    rows = entries.loc[table.entry_index.to_numpy()]
    frame = rows.frame_index.to_numpy(np.int64)
    sign = np.where(rows.period.to_numpy() % 2 == 1, 1.0, -1.0)
    team = rows.team.to_numpy()
    p = built.players
    vis = p[(p.in_synthetic_cam == 1) & p.frame_index.isin(np.unique(frame))]
    entering = set(zip(entries.frame_index.to_numpy(np.int64), entries.player_slot.to_numpy(np.int64)))
    keep = np.array([(f, s) not in entering for f, s in zip(vis.frame_index.to_numpy(np.int64),
                                                             vis.player_slot.to_numpy(np.int64))], dtype=bool)
    vis = vis[keep]
    visible = {k: (g.real_id.to_numpy(np.int64), g.x.to_numpy(float), g.y.to_numpy(float))
               for k, g in vis.groupby(["frame_index", "team"], observed=True)}
    per_entry = {}
    for i, f, t, sg in zip(table.entry_index.to_numpy(), frame, team, sign):
        if i in per_entry:
            continue
        rid, x, y = visible.get((int(f), t), (np.empty(0, np.int64), np.empty(0), np.empty(0)))
        dx, dy = [], []
        for r, px, py in zip(rid, x, y):
            rx, ry, n = built.history.role_mean(int(r), int(f))
            if n >= MIN_ROLE_FRAMES:
                dx.append(px - rx * sg)
                dy.append(py - ry * sg)
        shift = (np.median(dx), np.median(dy)) if len(dx) >= MIN_SHIFT_TEAMMATES else (np.nan, np.nan)
        per_entry[i] = (shift, len(dx), x, y)
    n = len(table)
    sx, sy, slot_x, slot_y, open_, count = (np.full(n, np.nan) for _ in range(6))
    for j, (i, c, f, sg) in enumerate(zip(table.entry_index.to_numpy(), table.candidate.to_numpy(), frame, sign)):
        (shx, shy), k, x, y = per_entry[i]
        count[j] = k
        rx, ry, m = built.history.role_mean(int(c), int(f))
        if m == 0 or np.isnan(shx):
            continue
        slot_x[j], slot_y[j] = rx * sg + shx, ry * sg + shy
        if x.size:
            open_[j] = float(np.min(np.hypot(x - slot_x[j], y - slot_y[j])))
    d_shape = np.hypot(table.entry_x.to_numpy(float) - slot_x, table.entry_y.to_numpy(float) - slot_y)
    in_view = _in_triangle(slot_x, slot_y, built.frames, frame)
    edge = edge_distances(np.nan_to_num(slot_x), np.nan_to_num(slot_y), built.frames, frame).min(axis=1)
    to_edge = np.where(np.isnan(in_view), np.nan, np.where(in_view == 1, -edge, edge))
    return pd.DataFrame({"d_shape": d_shape, "slot_open": open_, "slot_in_view": in_view, "slot_to_edge": to_edge,
                         "shape_n": count}, index=table.index)


def shape_block(table: pd.DataFrame) -> pd.DataFrame:
    """Pair inputs from the shape profile (``table`` must carry SHAPE_COLS)."""
    entry = table.entry_index.to_numpy()
    d = pd.Series(table.d_shape.to_numpy(float), index=table.index)
    o = pd.Series(table.slot_open.to_numpy(float), index=table.index)
    h = o - d
    return pd.DataFrame({
        "d_shape": d, "rank_d_shape": d.groupby(entry).rank(method="min"),
        "gap_d_shape": d - d.groupby(entry).transform("min"),
        "slot_open": o, "rank_slot_open": o.groupby(entry).rank(method="min", ascending=False),
        "hole_score": h, "rank_hole_score": h.groupby(entry).rank(method="min", ascending=False),
        "gap_hole_score": h.groupby(entry).transform("max") - h,
        "shape_n": table.shape_n.to_numpy(float), "slot_in_view": table.slot_in_view.to_numpy(float),
        "slot_to_edge": table.slot_to_edge.to_numpy(float),
    }, index=table.index)


MIN_ZONE_FRAMES = 300          # frames in the entry's ball zone needed for a zone role (else the plain slot)
N_THIRDS = 3                   # zones: thirds of the length x thirds of the width
ZONE_COLS = ["d_zrole", "d_zshape", "zone_n", "zone_move", "zshape_n"]
ZONE_INPUTS = ["d_zrole", "rank_d_zrole", "gap_d_zrole", "d_zshape", "rank_d_zshape", "gap_d_zshape", "zone_n",
               "zone_move"]
BLOCK_INPUTS["zone"] = {fs: ZONE_INPUTS for fs in FEATURE_SETS}
LABELS["zone"] = ("W9b3", "W9b3+zone")
EARLY_COLS["zone"] = ZONE_INPUTS                             # everything: cut at the entry frame


def ball_zone(bx, by, pitch: dict) -> np.ndarray:
    """Zone 0-8 (x third * 3 + y third) of a ball position already mirrored to odd-period coordinates."""
    length, width = float(pitch["length"]), float(pitch["width"])
    zx = np.clip(np.floor((np.asarray(bx, float) + length / 2) / (length / N_THIRDS)), 0, N_THIRDS - 1)
    zy = np.clip(np.floor((np.asarray(by, float) + width / 2) / (width / N_THIRDS)), 0, N_THIRDS - 1)
    return np.where(np.isnan(zx) | np.isnan(zy), -1, zx * N_THIRDS + zy).astype(np.int64)


class ZoneRoles:
    """Per real ID: cumulative in-camera position sums per ball zone (odd-period coordinates)."""

    def __init__(self, built):
        balls = built.frames.set_index("frame_index")[["camera_ball_x", "camera_ball_y"]]
        self.built, self.balls = built, balls
        self.sums = {}
        for rid, a in built.history.by_real_id.items():
            sign = np.where(a["period"] % 2 == 1, 1.0, -1.0)
            b = balls.reindex(a["frame_index"])
            zone = ball_zone(b.camera_ball_x.to_numpy() * sign, b.camera_ball_y.to_numpy() * sign, built.pitch)
            one = np.zeros((zone.size, N_THIRDS ** 2))
            one[np.arange(zone.size)[zone >= 0], zone[zone >= 0]] = 1.0
            pad = np.zeros((1, N_THIRDS ** 2))
            self.sums[int(rid)] = (a["frame_index"],
                                   np.vstack([pad, np.cumsum(one, axis=0)]),
                                   np.vstack([pad, np.cumsum(one * (a["x"] * sign)[:, None], axis=0)]),
                                   np.vstack([pad, np.cumsum(one * (a["y"] * sign)[:, None], axis=0)]))

    def entry_zone(self, frame: int, period: int) -> int:
        sign = 1.0 if period % 2 == 1 else -1.0
        b = self.balls.loc[int(frame)]
        return int(ball_zone(b.camera_ball_x * sign, b.camera_ball_y * sign, self.built.pitch))

    def role(self, rid: int, frame: int, zone: int) -> tuple[float, float, int, float, float, int]:
        """(zone x, zone y, zone frames or 0 if fallback, plain x, plain y, plain frames); odd-period coordinates."""
        px, py, pn = self.built.history.role_mean(int(rid), int(frame))
        data = self.sums.get(int(rid))
        if data is None or zone < 0:
            return px, py, 0, px, py, pn
        frames, count, sx, sy = data
        k = int(np.searchsorted(frames, frame, side="left"))
        n = int(count[k, zone])
        if n < MIN_ZONE_FRAMES:
            return px, py, 0, px, py, pn
        return sx[k, zone] / n, sy[k, zone] / n, n, px, py, pn


def zone_profile(built, table: pd.DataFrame) -> pd.DataFrame:
    """Per (entry, candidate): zone role without / with the zone-based team shift."""
    zr = ZoneRoles(built)
    entries = built.entries
    rows = entries.loc[table.entry_index.to_numpy()]
    frame = rows.frame_index.to_numpy(np.int64)
    period = rows.period.to_numpy()
    sign = np.where(period % 2 == 1, 1.0, -1.0)
    team = rows.team.to_numpy()
    p = built.players
    vis = p[(p.in_synthetic_cam == 1) & p.frame_index.isin(np.unique(frame))]
    entering = set(zip(entries.frame_index.to_numpy(np.int64), entries.player_slot.to_numpy(np.int64)))
    keep = np.array([(f, s) not in entering for f, s in zip(vis.frame_index.to_numpy(np.int64),
                                                             vis.player_slot.to_numpy(np.int64))], dtype=bool)
    vis = vis[keep]
    visible = {k: (g.real_id.to_numpy(np.int64), g.x.to_numpy(float), g.y.to_numpy(float))
               for k, g in vis.groupby(["frame_index", "team"], observed=True)}
    per_entry = {}
    for i, f, t, sg, per in zip(table.entry_index.to_numpy(), frame, team, sign, period):
        if i in per_entry:
            continue
        zone = zr.entry_zone(f, per)
        rid, x, y = visible.get((int(f), t), (np.empty(0, np.int64), np.empty(0), np.empty(0)))
        dx, dy = [], []
        for r, px, py in zip(rid, x, y):
            zx, zy, _, _, _, pn = zr.role(int(r), int(f), zone)
            if pn >= MIN_ROLE_FRAMES:
                dx.append(px - zx * sg)
                dy.append(py - zy * sg)
        shift = (np.median(dx), np.median(dy)) if len(dx) >= MIN_SHIFT_TEAMMATES else (np.nan, np.nan)
        per_entry[i] = (zone, shift, len(dx))
    n = len(table)
    d_zrole, d_zshape, zone_n, zone_move, zshape_n = (np.full(n, np.nan) for _ in range(5))
    ex, ey = table.entry_x.to_numpy(float), table.entry_y.to_numpy(float)
    for j, (i, c, f, sg) in enumerate(zip(table.entry_index.to_numpy(), table.candidate.to_numpy(), frame, sign)):
        zone, (shx, shy), k = per_entry[i]
        zshape_n[j] = k
        zx, zy, zn, px, py, pn = zr.role(int(c), int(f), zone)
        zone_n[j] = zn
        if pn == 0:
            continue
        zone_move[j] = float(np.hypot(zx - px, zy - py))
        d_zrole[j] = float(np.hypot(ex[j] - zx * sg, ey[j] - zy * sg))
        if not np.isnan(shx):
            d_zshape[j] = float(np.hypot(ex[j] - (zx * sg + shx), ey[j] - (zy * sg + shy)))
    return pd.DataFrame({"d_zrole": d_zrole, "d_zshape": d_zshape, "zone_n": zone_n, "zone_move": zone_move,
                         "zshape_n": zshape_n}, index=table.index)


def zone_block(table: pd.DataFrame) -> pd.DataFrame:
    """Pair inputs from the zone profile (``table`` must carry ZONE_COLS)."""
    entry = table.entry_index.to_numpy()
    out = {}
    for name in ("d_zrole", "d_zshape"):
        d = pd.Series(table[name].to_numpy(float), index=table.index)
        out[name] = d
        out[f"rank_{name}"] = d.groupby(entry).rank(method="min")
        out[f"gap_{name}"] = d - d.groupby(entry).transform("min")
    out["zone_n"] = table.zone_n.to_numpy(float)
    out["zone_move"] = table.zone_move.to_numpy(float)
    return pd.DataFrame(out, index=table.index)[ZONE_INPUTS]


RECENT_WINDOW_S = 300.0        # last 5 minutes of play before the entry (fixed before any results)
MIN_RECENT_FRAMES = 300        # in-camera frames in the window needed for a recent role (else the plain slot)
SUB_GROUP_S = 600.0            # report subgroup: entries within 10 min after a substitution in that team
RECENT_COLS = ["d_rrole", "d_rshape", "recent_n", "recent_move", "rshape_n", "after_sub"]
RECENT_INPUTS = ["d_rrole", "rank_d_rrole", "gap_d_rrole", "d_rshape", "rank_d_rshape", "gap_d_rshape", "recent_n",
                 "recent_move"]                                # after_sub is a report subgroup, never an input
BLOCK_INPUTS["recent"] = {fs: RECENT_INPUTS for fs in FEATURE_SETS}
LABELS["recent"] = ("W9b3", "W9b3+recent")
EARLY_COLS["recent"] = RECENT_INPUTS


class RecentRoles:
    """Recent role of one person (a slot): mean in-camera position over the window before a frame."""

    def __init__(self, built):
        self.built = built
        self.sums = {}
        for slot, a in built.history.by_slot.items():
            t = a["play_time_s"].astype(float)
            if np.any(np.diff(t) < 0):
                raise ValueError(f"slot {slot}: play clock not monotonic")
            sign = np.where(a["period"] % 2 == 1, 1.0, -1.0)
            self.sums[int(slot)] = (a["frame_index"], t, np.concatenate([[0.0], np.cumsum(a["x"] * sign)]),
                                    np.concatenate([[0.0], np.cumsum(a["y"] * sign)]))

    def role(self, slot: int, frame: int, now: float) -> tuple[float, float, int]:
        """(x, y, frames) over frames in [now - window, entry frame); (nan, nan, 0) below MIN_RECENT_FRAMES."""
        data = self.sums.get(int(slot))
        if data is None:
            return np.nan, np.nan, 0
        frames, t, sx, sy = data
        stop = int(np.searchsorted(frames, frame, side="left"))
        start = int(np.searchsorted(t[:stop], now - RECENT_WINDOW_S, side="left"))
        n = stop - start
        if n < MIN_RECENT_FRAMES:
            return np.nan, np.nan, 0
        return (sx[stop] - sx[start]) / n, (sy[stop] - sy[start]) / n, n


def substitution_times(built) -> dict:
    """Play time of each substitution per team (from the roster: a real ID changing holder); report use only."""
    p = built.players
    first = p.groupby(["team", "real_id", "player_slot"], observed=True).frame_index.min().reset_index()
    clock = built.clock
    out: dict = {}
    for (team, rid), g in first.groupby(["team", "real_id"], observed=True):
        for f in g.sort_values("frame_index").frame_index.iloc[1:]:
            out.setdefault(team, []).append(float(clock.loc[int(f)]))
    return {t: np.sort(v) for t, v in out.items()}


def recent_profile(built, table: pd.DataFrame) -> pd.DataFrame:
    """Per (entry, candidate): recent role of the current holder, without / with the recent-role team shift."""
    rr = RecentRoles(built)
    entries = built.entries
    rows = entries.loc[table.entry_index.to_numpy()]
    frame = rows.frame_index.to_numpy(np.int64)
    now = rows.play_time_s.to_numpy(float)
    sign = np.where(rows.period.to_numpy() % 2 == 1, 1.0, -1.0)
    team = rows.team.to_numpy()
    p = built.players
    at = p[p.frame_index.isin(np.unique(frame))]
    holder = dict(zip(zip(at.frame_index.to_numpy(np.int64), at.real_id.to_numpy(np.int64)),
                      at.player_slot.to_numpy(np.int64)))
    vis = at[at.in_synthetic_cam == 1]
    entering = set(zip(entries.frame_index.to_numpy(np.int64), entries.player_slot.to_numpy(np.int64)))
    keep = np.array([(f, s) not in entering for f, s in zip(vis.frame_index.to_numpy(np.int64),
                                                             vis.player_slot.to_numpy(np.int64))], dtype=bool)
    vis = vis[keep]
    visible = {k: (g.real_id.to_numpy(np.int64), g.player_slot.to_numpy(np.int64), g.x.to_numpy(float),
                   g.y.to_numpy(float)) for k, g in vis.groupby(["frame_index", "team"], observed=True)}
    subs = substitution_times(built)

    def role_of(rid, slot, f, t):
        """(x, y, recent frames or 0, plain x, plain y, plain frames), odd-period coordinates."""
        px, py, pn = built.history.role_mean(int(rid), int(f))
        x, y, n = rr.role(int(slot), int(f), float(t)) if slot >= 0 else (np.nan, np.nan, 0)
        return (x, y, n, px, py, pn) if n else (px, py, 0, px, py, pn)

    per_entry = {}
    for i, f, t, sg, tm in zip(table.entry_index.to_numpy(), frame, now, sign, team):
        if i in per_entry:
            continue
        rid, slots, x, y = visible.get((int(f), tm), (np.empty(0, np.int64),) * 2 + (np.empty(0),) * 2)
        dx, dy = [], []
        for r, sl, px, py in zip(rid, slots, x, y):
            rx, ry, _, _, _, pn = role_of(r, sl, f, t)
            if pn >= MIN_ROLE_FRAMES:
                dx.append(px - rx * sg)
                dy.append(py - ry * sg)
        shift = (np.median(dx), np.median(dy)) if len(dx) >= MIN_SHIFT_TEAMMATES else (np.nan, np.nan)
        times = subs.get(tm, np.empty(0))
        after = float(np.any((times <= t) & (times > t - SUB_GROUP_S)))
        per_entry[i] = (shift, len(dx), after)
    n = len(table)
    d_rrole, d_rshape, recent_n, recent_move, rshape_n, after_sub = (np.full(n, np.nan) for _ in range(6))
    slot_x, slot_y = np.full(n, np.nan), np.full(n, np.nan)          # expected slot, entry-period coordinates
    ex, ey = table.entry_x.to_numpy(float), table.entry_y.to_numpy(float)
    for j, (i, c, f, t, sg) in enumerate(zip(table.entry_index.to_numpy(), table.candidate.to_numpy(), frame, now,
                                             sign)):
        (shx, shy), k, after = per_entry[i]
        rshape_n[j], after_sub[j] = k, after
        rx, ry, rn, px, py, pn = role_of(c, holder.get((int(f), int(c)), -1), f, t)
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
                         "rshape_n": rshape_n, "after_sub": after_sub, "slot_x": slot_x, "slot_y": slot_y},
                        index=table.index)


def recent_block(table: pd.DataFrame) -> pd.DataFrame:
    """Pair inputs from the recent profile (``table`` must carry RECENT_COLS)."""
    entry = table.entry_index.to_numpy()
    out = {}
    for name in ("d_rrole", "d_rshape"):
        d = pd.Series(table[name].to_numpy(float), index=table.index)
        out[name] = d
        out[f"rank_{name}"] = d.groupby(entry).rank(method="min")
        out[f"gap_{name}"] = d - d.groupby(entry).transform("min")
    out["recent_n"] = table.recent_n.to_numpy(float)
    out["recent_move"] = table.recent_move.to_numpy(float)
    return pd.DataFrame(out, index=table.index)[RECENT_INPUTS]


FADE_TAU_S = 2.0               # 9b-7: a run fades out with this time constant (fixed in advance)
BLEND_TAU_S = 10.0             # 9b-7: weight on the motion point = exp(-time out / 10 s) (fixed in advance)
MOTION_KINDS = ("velocity", "no velocity", "other half", "never seen")
BLEND_COLS = ["bx_ai", "by_ai", "bx_k", "by_k", "blend_w", "motion_kind", "mx_ai", "my_ai", "kx", "ky",
              "slot_x", "slot_y"]
BLEND_INPUTS = {"ai_only": ["d_blend", "rank_d_blend", "gap_d_blend"],
                "hybrid": ["d_kblend", "rank_d_kblend", "gap_d_kblend"]}
BLOCK_INPUTS["blend"] = BLEND_INPUTS
LABELS["blend"] = ("W9b6", "W9b6+blend")
EARLY_COLS["blend"] = BLEND_INPUTS["ai_only"] + BLEND_INPUTS["hybrid"]


def hybrid_kalman() -> KalmanParams:
    """The Kalman settings 9a stored for the Hybrid model (the same in every outer and inner fold; checked)."""
    found = set()
    for k in range(splits.N_FOLDS):
        with open(stage9a_path(k), "rb") as handle:
            stored = pickle.load(handle)
        found |= {KalmanParams(**stored["kalman_outer"]), *(KalmanParams(**p) for p in stored["kalman_inner"])}
    if len(found) != 1:
        raise NotImplementedError(f"9a Kalman settings differ between folds: {found}")
    return found.pop()


def faded_motion(lx, ly, vx, vy, dt):
    """Last position + velocity faded out with FADE_TAU_S: at most v * FADE_TAU_S further."""
    reach = FADE_TAU_S * (1.0 - np.exp(-np.asarray(dt, float) / FADE_TAU_S))
    return lx + vx * reach, ly + vy * reach


def blend_weight(dt):
    """Weight on the motion point; the expected slot gets 1 - w."""
    return np.exp(-np.asarray(dt, float) / BLEND_TAU_S)


def blend_points(mx, my, sx, sy, w, pitch: dict):
    """w * motion + (1 - w) * slot, clipped to the pitch. No motion -> the slot; no slot -> the motion."""
    no_m, no_s = np.isnan(mx), np.isnan(sx)
    w = np.where(no_m, 0.0, np.where(no_s, 1.0, w))
    px = w * np.nan_to_num(mx) + (1 - w) * np.nan_to_num(sx)
    py = w * np.nan_to_num(my) + (1 - w) * np.nan_to_num(sy)
    both = no_m & no_s
    hx, hy = float(pitch["length"]) / 2, float(pitch["width"]) / 2
    return np.where(both, np.nan, np.clip(px, -hx, hx)), np.where(both, np.nan, np.clip(py, -hy, hy))


def blend_profile(built, table: pd.DataFrame, kalman: KalmanParams | None = None) -> pd.DataFrame:
    """Per (entry, candidate): the motion-to-slot points (AI only: faded motion; Hybrid: Kalman prediction)."""
    from app.reid.entries import align_to_period
    from app.reid.features import VELOCITY_SPAN_S
    from app.reid.kalman import build_batch, run_filter

    kalman = kalman or hybrid_kalman()
    slot = recent_profile(built, table)
    batch = build_batch(built, built.pitch)
    obs = batch.obs
    t_last, p_last = obs["t"][:, -1], obs["period"][:, -1]
    seen = ~np.isnan(t_last)
    entry_period = batch.target["period"]
    lx, ly = align_to_period(obs["x"][:, -1], obs["y"][:, -1], np.nan_to_num(p_last), entry_period)
    vx, vy = np.full(len(t_last), np.nan), np.full(len(t_last), np.nan)
    for col in range(obs["t"].shape[1] - 1):          # same velocity rule as last_speed (features.py)
        t_col = obs["t"][:, col]
        ok = seen & np.isnan(vx) & ~np.isnan(t_col) & (obs["period"][:, col] == p_last) \
            & (t_last - t_col <= VELOCITY_SPAN_S) & (t_last - t_col > 0)
        dt_v = np.where(ok, t_last - t_col, 1.0)
        vx = np.where(ok, (obs["x"][:, -1] - obs["x"][:, col]) / dt_v, vx)
        vy = np.where(ok, (obs["y"][:, -1] - obs["y"][:, col]) / dt_v, vy)
    other = seen & (p_last != entry_period)
    kind = np.where(~seen, 3, np.where(other, 2, np.where(np.isnan(vx), 1, 0)))
    vx = np.where(seen & ((kind == 2) | (kind == 1)), 0.0, vx)     # other half or no velocity: no run to carry on
    vy = np.where(seen & ((kind == 2) | (kind == 1)), 0.0, vy)
    dt = np.where(seen, batch.target["t"] - t_last, np.nan)
    mx, my = faded_motion(lx, ly, vx, vy, np.nan_to_num(dt))
    mx, my = np.where(seen, mx, np.nan), np.where(seen, my, np.nan)
    pred = run_filter(obs, batch.target, kalman, batch.pitch)
    w = np.where(seen, blend_weight(np.nan_to_num(dt)), 0.0)
    out = pd.DataFrame({"mx_ai": mx, "my_ai": my, "kx": pred["x"], "ky": pred["y"], "blend_w": w,
                        "motion_kind": kind.astype(float)},
                       index=pd.MultiIndex.from_arrays([batch.pairs.entry_index, batch.pairs.candidate]))
    out = out.reindex(pd.MultiIndex.from_arrays([table.entry_index, table.candidate]))
    out.index = table.index
    out["slot_x"], out["slot_y"] = slot.slot_x.to_numpy(), slot.slot_y.to_numpy()
    out["bx_ai"], out["by_ai"] = blend_points(out.mx_ai.to_numpy(), out.my_ai.to_numpy(), out.slot_x.to_numpy(),
                                              out.slot_y.to_numpy(), out.blend_w.to_numpy(), built.pitch)
    kw = np.where(np.isnan(out.kx.to_numpy()), 0.0, out.blend_w.to_numpy())
    out["bx_k"], out["by_k"] = blend_points(out.kx.to_numpy(), out.ky.to_numpy(), out.slot_x.to_numpy(),
                                            out.slot_y.to_numpy(), kw, built.pitch)
    return out[BLEND_COLS]


def blend_block(table: pd.DataFrame) -> pd.DataFrame:
    """d_blend (AI only point) and d_kblend (Hybrid point), each with rank and gap (``table`` carries BLEND_COLS)."""
    entry = table.entry_index.to_numpy()
    ex, ey = table.entry_x.to_numpy(float), table.entry_y.to_numpy(float)
    out = {}
    for name, (bx, by) in (("d_blend", ("bx_ai", "by_ai")), ("d_kblend", ("bx_k", "by_k"))):
        d = pd.Series(np.hypot(ex - table[bx].to_numpy(float), ey - table[by].to_numpy(float)), index=table.index)
        out[name] = d
        out[f"rank_{name}"] = d.groupby(entry).rank(method="min")
        out[f"gap_{name}"] = d - d.groupby(entry).transform("min")
    return pd.DataFrame(out, index=table.index)[EARLY_COLS["blend"]]


GROUP_PARTNERS = 3             # 9b-8: partner c' among the other entering player's 3 nearest-slot candidates
GROUP_COLS = ["grp_order", "grp_dist", "grp_same_edge"]
GROUP_INPUTS = ["grp_order", "rank_grp_order", "grp_dist", "rank_grp_dist", "gap_grp_dist"]
BLOCK_INPUTS["group"] = {fs: GROUP_INPUTS for fs in FEATURE_SETS}
LABELS["group"] = ("W9b6", "W9b6+group")
EARLY_COLS["group"] = GROUP_INPUTS


def group_values(ee, se, partners):
    """Order and distance consistency of one (entry e, candidate c) with the other entering players.

    ee: entry point of e; se: expected slot of c; partners: list of (entry point of e', slots (k, 2) of the
    partner pool of e'). Partner c' = the pool slot whose offset best matches the entry offset."""
    orders, dists = [], []
    for ep, pool in partners:
        if not len(pool):
            continue
        entry_off = ee - ep
        slot_off = se[None, :] - pool
        best = int(np.argmin(np.hypot(*(slot_off - entry_off).T)))
        orders.append(float(np.dot(slot_off[best], entry_off) > 0))
        dists.append(abs(float(np.hypot(*slot_off[best])) - float(np.hypot(*entry_off))))
    if not orders:
        return np.nan, np.nan
    return float(np.mean(orders)), float(np.mean(dists))


def group_profile(built, table: pd.DataFrame) -> pd.DataFrame:
    """Per (entry, candidate): grp_order, grp_dist (NaN when entering alone); grp_same_edge (report only)."""
    slot = recent_profile(built, table)
    t = pd.DataFrame({"entry_index": table.entry_index.to_numpy(), "candidate": table.candidate.to_numpy(),
                      "group_id": table.group_id.to_numpy(), "ex": table.entry_x.to_numpy(float),
                      "ey": table.entry_y.to_numpy(float), "edge": table.entry_edge.to_numpy(float),
                      "sx": slot.slot_x.to_numpy(), "sy": slot.slot_y.to_numpy(),
                      "d": slot.d_rshape.to_numpy()}, index=table.index)
    order = np.full(len(t), np.nan)
    dist = np.full(len(t), np.nan)
    same_edge = np.full(len(t), np.nan)
    pos = {ix: j for j, ix in enumerate(t.index)}
    for _, g in t[pd.notna(t.group_id)].groupby("group_id"):
        members = sorted(g.entry_index.unique())
        if len(members) < 2:
            continue
        per = {e: g[g.entry_index == e].sort_values(["d", "candidate"]) for e in members}
        point = {e: np.array([per[e].ex.iloc[0], per[e].ey.iloc[0]]) for e in members}
        edges = {per[e].edge.iloc[0] for e in members}
        for e in members:
            rows = per[e]
            for ix, c, sx, sy in zip(rows.index, rows.candidate, rows.sx, rows.sy):
                same_edge[pos[ix]] = float(len(edges) == 1)
                if np.isnan(sx):
                    continue
                partners = []
                for o in members:
                    if o == e:
                        continue
                    pool = per[o][(per[o].candidate != c) & per[o].d.notna()].head(GROUP_PARTNERS)
                    partners.append((point[o], pool[["sx", "sy"]].to_numpy(float)))
                order[pos[ix]], dist[pos[ix]] = group_values(point[e], np.array([sx, sy]), partners)
    return pd.DataFrame({"grp_order": order, "grp_dist": dist, "grp_same_edge": same_edge}, index=table.index)


def group_block(table: pd.DataFrame) -> pd.DataFrame:
    """Group-consistency inputs (``table`` must carry GROUP_COLS). Higher grp_order is better: rank 1 = highest."""
    entry = table.entry_index.to_numpy()
    o = pd.Series(table.grp_order.to_numpy(float), index=table.index)
    d = pd.Series(table.grp_dist.to_numpy(float), index=table.index)
    out = {"grp_order": o, "rank_grp_order": o.groupby(entry).rank(method="min", ascending=False),
           "grp_dist": d, "rank_grp_dist": d.groupby(entry).rank(method="min"),
           "gap_grp_dist": d - d.groupby(entry).transform("min")}
    return pd.DataFrame(out, index=table.index)[GROUP_INPUTS]


def group_rule(row: dict, both: pd.DataFrame, entries: pd.DataFrame, fs: str, new: str, base: str) -> None:
    """9b-8 only (fixed before the results): the test is on group entries (2 + 3+ together)."""
    grp = both[both.group_size >= 2]
    row["group_entries"] = {**compare(grp), "n": len(grp)}
    row["group_seeds"] = {}
    for seed in SEEDS:
        p = paired(entries, fs, new, base, seed)
        p = p[p.group_size >= 2]
        row["group_seeds"][seed] = 100 * (p.new.mean() - p.base.mean())


BLOCK_FUNCS = {"reach": reach_block, "dirrec": dirrec_block, "speed": speed_block, "shape": shape_block,
               "zone": zone_block, "recent": recent_block, "blend": blend_block,
               "group": group_block}
PRECOMPUTE = {"speed": (speed_profile, PROFILE_COLS, "prof_n"), "shape": (shape_profile, SHAPE_COLS, "shape_n"),
              "zone": (zone_profile, ZONE_COLS, "zshape_n"), "recent": (recent_profile, RECENT_COLS, "rshape_n"),
              "blend": (blend_profile, BLEND_COLS, "motion_kind"),
              "group": (group_profile, GROUP_COLS, None)}
NEEDS_PROFILE = set(PRECOMPUTE)


def with_profile(cache, table: pd.DataFrame, blocks=("speed",)) -> pd.DataFrame:
    """``table`` with the cached per-pair precomputed columns of ``blocks`` attached by (entry, candidate)."""
    index = pd.MultiIndex.from_arrays([table.entry_index, table.candidate])
    for b in blocks:
        func, cols, always = PRECOMPUTE[b]
        extra = cache.extras[b].reindex(index)
        if always is None:
            if len(extra.dropna(how="all")) < (table.group_size >= 2).sum():
                raise ValueError(f"match {cache.match_id}: {b} precompute missing for some pairs")
        elif extra[always].isna().any():
            raise ValueError(f"match {cache.match_id}: {b} precompute missing for some pairs")
        table = table.assign(**{k: extra[k].to_numpy() for k in cols})
    return table


def attach_profiles(caches: dict, rebuild, blocks, log=print) -> None:
    """Compute each needed per-match precompute (speed profile, team shape) once, stored on the cache."""
    need = [b for b in PRECOMPUTE if b in set(blocks)]
    if not need:
        return
    for m, cache in caches.items():
        extras = getattr(cache, "extras", None) or {}
        missing = [b for b in need if b not in extras]
        if missing:
            built = rebuild(m)
            table = cache.tables[KalmanParams()]
            for b in missing:
                extra = PRECOMPUTE[b][0](built, table)
                extra.index = pd.MultiIndex.from_arrays([table.entry_index, table.candidate])
                extras[b] = extra
            del built
        cache.extras = extras
    log(f"  precomputed {need} ({len(caches)} matches)")


def zone_counts(caches: dict, key=KalmanParams()) -> tuple[pd.DataFrame, dict]:
    """Per match: fallback shares; plus how close d_zshape is to 9b-3's d_shape (overlap)."""
    rows, both = [], []
    for m, cache in caches.items():
        t = with_profile(cache, cache.tables[key], ["shape", "zone"])
        entries = cache.entries
        re_index = entries.index[entries.predicted & (entries.kind == "re_entry")]
        true = (t.label == 1) & t.entry_index.isin(re_index)
        fallback = t.zone_n == 0
        rows.append({"match_id": m, "pairs": len(t), "pairs with fallback": int(fallback.sum()),
                     "true players": int(true.sum()), "true players with fallback": int((true & fallback).sum()),
                     "median zone_n (zone roles)": float(t.zone_n[~fallback].median()),
                     "median zone_move (m)": float(t.zone_move.median())})
        both.append(t[["d_shape", "d_zshape", "zone_n"]].dropna())
    out = pd.DataFrame(rows)
    out["fallback %"] = 100 * out["pairs with fallback"] / out["pairs"]
    b = pd.concat(both, ignore_index=True)
    real = b[b.zone_n > 0]
    diff = (b.d_zshape - b.d_shape).abs()
    overlap = {"pairs": len(b), "pearson": float(b.d_shape.corr(b.d_zshape)),
               "spearman": float(b.d_shape.corr(b.d_zshape, method="spearman")),
               "pearson (real zone roles)": float(real.d_shape.corr(real.d_zshape)),
               "median abs diff (m)": float(diff.median()), "share within 1 m %": float(100 * (diff < 1).mean()),
               "median abs diff, real zone roles (m)": float((real.d_zshape - real.d_shape).abs().median())}
    return out, overlap


def recent_counts(caches: dict, key=KalmanParams()) -> tuple[pd.DataFrame, dict]:
    """Per match: fallback shares and after-substitution entries; overlap of d_rshape with d_shape and d_last."""
    rows, both = [], []
    for m, cache in caches.items():
        t = with_profile(cache, cache.tables[key], ["shape", "recent"])
        entries = cache.entries
        re_index = entries.index[entries.predicted & (entries.kind == "re_entry")]
        true = (t.label == 1) & t.entry_index.isin(re_index)
        fallback = t.recent_n == 0
        rows.append({"match_id": m, "pairs": len(t), "pairs with fallback": int(fallback.sum()),
                     "true players": int(true.sum()), "true players with fallback": int((true & fallback).sum()),
                     "re-entries after a sub": int((true & (t.after_sub == 1)).sum()),
                     "median recent_n (recent roles)": float(t.recent_n[~fallback].median()),
                     "median recent_move (m)": float(t.recent_move.median())})
        both.append(t[["d_shape", "d_rshape", "d_last", "recent_n"]])
    out = pd.DataFrame(rows)
    out["fallback %"] = 100 * out["pairs with fallback"] / out["pairs"]
    b = pd.concat(both, ignore_index=True)
    s = b.dropna(subset=["d_shape", "d_rshape"])
    l = b.dropna(subset=["d_last", "d_rshape"])
    overlap = {"pairs": len(s), "pearson d_shape": float(s.d_shape.corr(s.d_rshape)),
               "spearman d_shape": float(s.d_shape.corr(s.d_rshape, method="spearman")),
               "pearson d_last": float(l.d_last.corr(l.d_rshape)), "pairs d_last": len(l),
               "median abs diff d_shape (m)": float((s.d_rshape - s.d_shape).abs().median())}
    return out, overlap


CROSSOVER_BINS = np.arange(0, 61, 2.0)      # s, for the 3812 crossover (reported only)


def blend_counts(caches: dict, key=KalmanParams()) -> tuple[pd.DataFrame, dict, dict]:
    """Per match: motion kinds of the true players; overlaps; crossover time on 3812 (true player's median
    distance to the motion point vs to the expected slot, by time out of view). Report only."""
    rows, both = [], []
    crossover = {}
    for m, cache in caches.items():
        t = with_profile(cache, cache.tables[key], ["shape", "recent", "blend"])
        t = t.assign(**blend_block(t))
        entries = cache.entries
        re_index = entries.index[entries.predicted & (entries.kind == "re_entry")]
        true = t[(t.label == 1) & t.entry_index.isin(re_index)]
        row = {"match_id": m, "pairs": len(t), "true players": len(true)}
        for code, name in enumerate(MOTION_KINDS):
            row[f"true: {name}"] = int((true.motion_kind == code).sum())
        rows.append(row)
        both.append(t[["d_blend", "d_kblend", "d_rshape", "d_last", "d_kalman"]])
        if m == 3812:
            ex, ey = true.entry_x.to_numpy(), true.entry_y.to_numpy()
            d = pd.DataFrame({"time_out_s": true.time_out_s.to_numpy(),
                              "motion (AI only)": np.hypot(ex - true.mx_ai, ey - true.my_ai),
                              "Kalman": np.hypot(ex - true.kx, ey - true.ky),
                              "expected slot": np.hypot(ex - true.slot_x, ey - true.slot_y)}).dropna()
            d["bin"] = pd.cut(d.time_out_s, CROSSOVER_BINS, right=False)
            med = d.groupby("bin", observed=True)[["motion (AI only)", "Kalman", "expected slot"]].median()
            med["n"] = d.groupby("bin", observed=True).size()
            for name in ("motion (AI only)", "Kalman"):
                worse = med.index[med[name] >= med["expected slot"]]
                crossover[name] = float(worse[0].left) if len(worse) else np.nan
            crossover["table"] = med
    out = pd.DataFrame(rows)
    b = pd.concat(both, ignore_index=True)

    def r(a, c):
        x = b[[a, c]].dropna()
        return float(x[a].corr(x[c]))

    overlap = {"ai d_rshape": r("d_blend", "d_rshape"), "ai d_last": r("d_blend", "d_last"),
               "k d_rshape": r("d_kblend", "d_rshape"), "k d_last": r("d_kblend", "d_last"),
               "k d_kalman": r("d_kblend", "d_kalman"), "pairs": len(b)}
    return out, overlap, crossover


def group_counts(caches: dict, key=KalmanParams()) -> tuple[pd.DataFrame, dict, dict]:
    """Per match: group re-entries and inputs present; overlap with d_rshape; on 3812 how often the TRUE
    candidates' slot order matches the entry order (reported only)."""
    rows, both = [], []
    order3812 = {}
    for m, cache in caches.items():
        t = with_profile(cache, cache.tables[key], ["recent", "group"])
        entries = cache.entries
        re_index = entries.index[entries.predicted & (entries.kind == "re_entry")]
        true = t[(t.label == 1) & t.entry_index.isin(re_index)]
        g = true[true.group_size >= 2]
        rows.append({"match_id": m, "re-entries": len(true), "group re-entries": len(g),
                     "group %": 100 * len(g) / max(len(true), 1), "true: inputs present": int(g.grp_order.notna().sum()),
                     "true: same edge": int((g.grp_same_edge == 1).sum()),
                     "true: mean grp_order": float(g.grp_order.mean()),
                     "true: median grp_dist (m)": float(g.grp_dist.median())})
        both.append(t[["grp_dist", "d_rshape"]])
        if m == 3812:
            tt = t[t.label == 1]
            agree, total = 0, 0
            prof = cache.extras["recent"].reindex(pd.MultiIndex.from_arrays([tt.entry_index, tt.candidate]))
            tt = tt.assign(sx=prof.slot_x.to_numpy(), sy=prof.slot_y.to_numpy())
            tt = tt[tt.entry_index.isin(re_index) & (tt.group_size >= 2)]
            for _, gg in tt.groupby("group_id"):
                a = gg[["entry_x", "entry_y", "sx", "sy"]].to_numpy(float)
                for i in range(len(a)):
                    for j in range(i + 1, len(a)):
                        if np.isnan(a[i, 2]) or np.isnan(a[j, 2]):
                            continue
                        total += 1
                        agree += int(np.dot(a[i, 2:] - a[j, 2:], a[i, :2] - a[j, :2]) > 0)
            order3812 = {"pairs": total, "agree": agree, "agree %": 100 * agree / max(total, 1)}
    out = pd.DataFrame(rows)
    b = pd.concat(both, ignore_index=True).dropna()
    overlap = {"pearson d_rshape": float(b.grp_dist.corr(b.d_rshape)), "pairs": len(b)}
    return out, overlap, order3812


def shape_counts(caches: dict, key=KalmanParams()) -> pd.DataFrame:
    """Per match: pairs without a shift / expected slot, slots in view, visible teammates behind the shift."""
    rows = []
    for m, cache in caches.items():
        t = with_profile(cache, cache.tables[key], ["shape"])
        entries = cache.entries
        re_index = entries.index[entries.predicted & (entries.kind == "re_entry")]
        true = (t.label == 1) & t.entry_index.isin(re_index)
        rows.append({"match_id": m, "pairs": len(t), "pairs without a slot": int(t.d_shape.isna().sum()),
                     "pairs with slot in view": int((t.slot_in_view == 1).sum()),
                     "true players": int(true.sum()), "true players without a slot": int((true & t.d_shape.isna()).sum()),
                     "true players with slot in view": int((true & (t.slot_in_view == 1)).sum()),
                     "median shape_n": float(t.shape_n.median())})
    out = pd.DataFrame(rows)
    out["missing %"] = 100 * out["pairs without a slot"] / out["pairs"]
    return out


def missing_profile_counts(caches: dict, key=KalmanParams()) -> pd.DataFrame:
    """Per match: candidate pairs (and true players of re-entries) without a profile (fewer than MIN_VALUES)."""
    rows = []
    for m, cache in caches.items():
        t = with_profile(cache, cache.tables[key], ["speed"])
        entries = cache.entries
        re_index = entries.index[entries.predicted & (entries.kind == "re_entry")]
        true = (t.label == 1) & t.entry_index.isin(re_index)
        missing = t.prof_mean.isna()
        rows.append({"match_id": m, "pairs": len(t), "pairs without a profile": int(missing.sum()),
                     "true players": int(true.sum()), "true players without a profile": int((true & missing).sum()),
                     "median n_frames": float(t.prof_n.median()), "median mean speed": float(t.prof_mean.median()),
                     "median p95": float(t.prof_p95.median()),
                     "pairs without entering speed": int(t.entry_speed.isna().sum())})
    out = pd.DataFrame(rows)
    out["missing %"] = 100 * out["pairs without a profile"] / out["pairs"]
    return out


def low_speed_counts(caches: dict, key=KalmanParams()) -> pd.DataFrame:
    """Per match: candidate pairs whose direction becomes missing because the last speed is below LOW_SPEED."""
    rows = []
    for m, cache in caches.items():
        t = cache.tables[key]
        has_dir = t.cos_last_velocity_to_entry.notna()
        slow = has_dir & (t.last_speed < LOW_SPEED)
        entries = cache.entries
        re_index = entries.index[entries.predicted & (entries.kind == "re_entry")]
        true = (t.label == 1) & t.entry_index.isin(re_index)
        rows.append({"match_id": m, "pairs": len(t), "pairs with a direction": int(has_dir.sum()),
                     "set missing (slow)": int(slow.sum()), "true players with a direction": int((true & has_dir).sum()),
                     "true players set missing": int((true & slow).sum())})
    out = pd.DataFrame(rows)
    out["slow %"] = 100 * out["set missing (slow)"] / out["pairs with a direction"]
    return out


def not_reachable_share(caches: dict, key=KalmanParams()) -> pd.DataFrame:
    """Per match: re-entries whose true player is marked not reachable (and their time out)."""
    rows = []
    for m, cache in caches.items():
        table = cache.tables[key]
        block = reach_block(table)
        entries = cache.entries
        re_index = entries.index[entries.predicted & (entries.kind == "re_entry")]
        true = table[(table.label == 1) & table.entry_index.isin(re_index)]
        flags = block.loc[true.index, "reachable"]
        rows.append({"match_id": m, "re-entries": len(true), "not reachable": int((flags == 0).sum()),
                     "missing": int(flags.isna().sum()),
                     "median time out of those (s)": float(true.time_out_s[flags == 0].median())
                     if (flags == 0).any() else np.nan,
                     "median required speed of those (m/s)": float(block.loc[true.index].req_speed[flags == 0].median())
                     if (flags == 0).any() else np.nan})
    out = pd.DataFrame(rows)
    out["not reachable %"] = 100 * out["not reachable"] / out["re-entries"]
    return out


def leak_tests(match_ids, n_frames: int = 8, export_dir=None, data_dir=None, log=print,
               block: str = BLOCK) -> list[dict]:
    """(1) off-camera x/y blanked -> new inputs identical; (2) every row after the entry window removed ->
    the new inputs of the entries at that frame identical."""
    from app.reid.data import MatchData, load_match
    from app.reid.entries import ENTRY_WINDOW, blank_off_camera_positions, build_entries
    from app.reid.features import build_features

    results = []
    rng = np.random.default_rng(SEED)
    key_cols = ["frame_index", "app_player_id", "candidate"]

    def keyed(built, table):
        meta = built.entries.loc[table.entry_index, ["frame_index", "app_player_id"]].reset_index(drop=True)
        if block in PRECOMPUTE:
            table = table.assign(**PRECOMPUTE[block][0](built, table))
        values = BLOCK_FUNCS[block](table).reset_index(drop=True)
        if block in PRECOMPUTE:
            extra = [c for c in PRECOMPUTE[block][1] if c not in values.columns]
            values = pd.concat([values, table[extra].reset_index(drop=True)], axis=1)
        return pd.concat([meta, table[["candidate"]].reset_index(drop=True), values], axis=1).set_index(key_cols)

    def truncated(match, cut):
        short = MatchData(match.match_id, match.players[match.players.frame_index <= cut],
                          match.frames[match.frames.frame_index <= cut], match.slots, match.substitutions,
                          match.pitch, match.warnings)
        short_built = build_entries(short)
        return keyed(short_built, build_features(short_built, KalmanParams()))

    for m in match_ids:
        match = load_match(m, export_dir, data_dir)
        built = build_entries(match)
        full = keyed(built, build_features(built, KalmanParams()))
        blanked_built = build_entries(blank_off_camera_positions(match))
        blanked = keyed(blanked_built, build_features(blanked_built, KalmanParams()))
        blank_ok = bool(full.equals(blanked))
        frames = np.sort(match.frames.frame_index.unique())
        predicted = built.entries[built.entries.predicted & (built.entries.kind == "re_entry")]
        picks = rng.choice(predicted.frame_index.unique(), size=n_frames, replace=False)
        trunc_ok, compared = True, 0
        early_ok, early_compared = True, 0
        for f in picks:
            pos = np.searchsorted(frames, f)
            cut = frames[min(pos + ENTRY_WINDOW, len(frames) - 1)]
            part = truncated(match, cut)
            part = part[part.index.get_level_values("frame_index") == f]
            ref = full[full.index.get_level_values("frame_index") == f].reindex(part.index)
            compared += len(part)
            trunc_ok &= bool(np.allclose(part.to_numpy(float), ref.to_numpy(float), equal_nan=True)) and len(part) > 0
            if block in EARLY_COLS:                    # inputs that may not use the entry window: cut AT the entry
                cols = EARLY_COLS[block]
                part = truncated(match, f)
                part = part[part.index.get_level_values("frame_index") == f][cols]
                ref = full[full.index.get_level_values("frame_index") == f][cols].reindex(part.index)
                early_compared += len(part)
                early_ok &= bool(np.allclose(part.to_numpy(float), ref.to_numpy(float), equal_nan=True)) \
                    and len(part) > 0
        results.append({"match": m, "pairs": len(full), "blanked identical": blank_ok,
                        "truncation frames": n_frames, "truncation pairs compared": compared,
                        "truncation identical": trunc_ok})
        if block in EARLY_COLS:
            results[-1].update({"entry-frame cut pairs compared": early_compared, "entry-frame cut identical": early_ok})
        log(f"  leak test {m}: {results[-1]}")
        del match, built, blanked_built
    return results


# --------------------------------------------------------------------------- #
# Winner settings and fitting.
# --------------------------------------------------------------------------- #


def winner_setting(fs: str, outer: int) -> dict:
    from app.reid import ranking_ext

    return ranking_ext.winner_setting(fs, outer)


def fit_winner(X, y, qid, s: dict, seed: int):
    """Exactly the winner's fitting code (9a's fit_model or 9a-ext's fit_ext)."""
    if s["source"] == "9a":
        return fit_model(X, y, qid, s["objective"], s["depth"], s["trees"], s["pairs"], seed)
    from app.reid.ranking_ext import fit_ext

    return fit_ext(X, y, qid, s["objective"], s["depth"], s["min_child_weight"], s["trees"], seed)


def base_blocks(fs: str, block: str) -> list[str]:
    """Blocks evaluated before ``block`` and kept for ``fs`` (read from their stored decisions)."""
    kept = []
    for earlier in ORDER[:ORDER.index(block)]:
        with open(block_path(block=earlier), "rb") as handle:
            if pickle.load(handle)["decision"][fs]["keep"] == LABELS[earlier][1]:
                kept.append(earlier)
    return kept


def stored_base_entries(fs: str, block: str) -> pd.DataFrame:
    """Stored per-entry answers of the model this block is added to, labelled with the block's base label."""
    kept = base_blocks(fs, block)
    if not kept:
        e = stored_winner_entries(fs)
    else:
        last = kept[-1]
        from app.reid import retune_reach as rr

        if rr.retune_path(block=last).is_file():
            with open(rr.retune_path(block=last), "rb") as handle:
                decision = pickle.load(handle)["decision"]
            decision = decision if last != "reach" else {"ai_only": decision}
            if fs in decision and decision[fs]["keep"] != LABELS[last][1]:
                raise NotImplementedError(f"the re-tuned {last} settings were kept for {fs}; carry those over instead")
        with open(block_path(block=last), "rb") as handle:
            e = pickle.load(handle)["entries"]
        e = e[(e.feature_set == fs) & (e.variant == LABELS[last][1])]
    return e.assign(variant=LABELS[block][0])


def stored_winner_entries(fs: str) -> pd.DataFrame:
    from app.reid import ranking_ext

    with open(ranking_ext.ext_path(), "rb") as handle:
        ext = pickle.load(handle)
    if ext["decision"][fs]["keep"] == ranking_ext.EXT:
        e = ext["entries"]
        e = e[(e.feature_set == fs) & (e.variant == ranking_ext.EXT)]
    else:
        with open(stage9a_path(), "rb") as handle:
            base = pickle.load(handle)
        e = base["entries"]
        e = e[(e.feature_set == fs) & (e.variant == ranking_ext.WINNERS[fs])]
    return e.assign(variant=WINNER)


class BlockArrays(Arrays):
    """Arrays with the earlier kept blocks in ``X_base`` and the new block appended in ``X`` (per feature set)."""

    def __init__(self, cache, key: KalmanParams, block: str = BLOCK, base: dict | None = None):
        super().__init__(cache, key)
        table = cache.tables[key]
        base = base or {fs: [] for fs in self.X}
        used = {block, *(b for bs in base.values() for b in bs)}
        if used & NEEDS_PROFILE:
            table = with_profile(cache, table, sorted(used & NEEDS_PROFILE))
        frames = {b: BLOCK_FUNCS[b](table) for b in used}

        def cols(b, fs):
            return frames[b][BLOCK_INPUTS[b][fs]].to_numpy(np.float32)

        self.X_base = {fs: np.hstack([x] + [cols(b, fs) for b in base[fs]]) for fs, x in self.X.items()}
        self.X = {fs: np.hstack([self.X_base[fs], cols(block, fs)]) for fs in self.X}
        self.table = table


def error_types(model, s: dict, test: list[BlockArrays], fs: str, caches: dict, use_block: bool) -> pd.Series:
    """Stage 8 error types (re-entries) for one fitted model; softmax shares play the role of probabilities."""
    counts = pd.Series(0, index=list(ERROR_TYPES))
    from app.reid.assign import assign

    for a in test:
        X = a.X[fs] if use_block else a.X_base[fs]
        scores = predict_scores(model, X, s["trees"])
        cost = pair_costs(scores, a.entry_index, True, s["temperature"])
        pairs = a.table[["entry_index", "group_id", "candidate", "label", *FEATURES]].copy()
        pairs["probability"] = np.exp(-cost)
        pairs["match_id"] = a.match_id
        pred = assign(pairs[["entry_index", "group_id", "candidate"]], cost, a.match_id, hungarian=True)
        table = entry_table(a.match_id, caches[a.match_id].entries, pairs, pred)
        table = table[table.kind == "re_entry"]
        wrong = table[~table.correct]
        counts = counts.add(classify_errors(wrong, pairs).value_counts(), fill_value=0)
    return counts.astype(int)


def importance_share(model, n_base: int, names: list[str]) -> dict:
    """Share of total gain importance taken by each new input."""
    gain = model.get_booster().get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    return {name: 100 * gain.get(f"f{n_base + j}", 0.0) / total for j, name in enumerate(names)}


SPLIT_FEATURES = {"shape": ("slot_in_view", ("slot_open", "rank_slot_open", "hole_score"))}


def contribution_split(model, s: dict, test: list, fs: str, n_base: int, names: list[str], split: str,
                       features) -> dict:
    """Sum and count of |SHAP contribution| per new input, split by the value of ``split`` (1 / 0 / missing);
    'all inputs' = sum over every input (bias excluded), for scale."""
    import xgboost as xgb

    booster = model.get_booster()
    j_split = n_base + names.index(split)
    out: dict = {}
    for a in test:
        X = a.X[fs]
        c = booster.predict(xgb.DMatrix(X), pred_contribs=True, iteration_range=(0, int(s["trees"])))
        flag = X[:, j_split]
        masks = (("in view", flag == 1), ("out of view", flag == 0), ("no slot", np.isnan(flag)))
        for name in (*features, "all inputs"):
            values = np.abs(c[:, :-1]).sum(axis=1) if name == "all inputs" else np.abs(c[:, n_base + names.index(name)])
            for label, mask in masks:
                acc = out.setdefault((name, label), [0.0, 0])
                acc[0] += float(values[mask].sum())
                acc[1] += int(mask.sum())
    return out


def run_outer(k: int, caches: dict, rebuild, log=print, block: str = BLOCK) -> dict:
    started = time.perf_counter()
    with open(stage9a_path(k), "rb") as handle:
        base = pickle.load(handle)
    train_ids, test_ids = splits.train_and_test(k)
    outer_params = KalmanParams(**base["kalman_outer"])
    for m in train_ids + test_ids:
        if outer_params not in caches[m].tables:
            add_tables(caches[m], rebuild(m), [outer_params])
    if block == "blend" and outer_params != hybrid_kalman():
        raise ValueError("Hybrid Kalman settings differ from the ones behind the blend precompute")
    base_label, with_label = LABELS[block]
    base = {fs: base_blocks(fs, block) for fs in FEATURE_SETS}
    attach_profiles(caches, rebuild, {block, *(b for bs in base.values() for b in bs)}, log)
    stored = {fs: stored_base_entries(fs, block) for fs in FEATURE_SETS}
    out = {"outer": k, "block": block, "base_blocks": base, "train": train_ids, "test": test_ids, "settings": {}, "entries": [], "reproduced": {},
           "error_types": {}, "importance": {}}
    for fs in FEATURE_SETS:
        s = winner_setting(fs, k)
        out["settings"][fs] = s
        key = outer_params if fs == "hybrid" else KalmanParams()
        train = [BlockArrays(caches[m], key, block, base) for m in train_ids]
        test = [BlockArrays(caches[m], key, block, base) for m in test_ids]
        X, y, qid = stacked(train, fs)
        X_base = np.concatenate([a.X_base[fs] for a in train])
        # 1) the winner without the block, refit: must equal the stored answers (same code, same seed).
        model = fit_winner(X_base, y, qid, s, SEED)
        for a in test:
            a.X, a.X_full = a.X_base, a.X
        again = score_entries(model, True, s["trees"], s["temperature"], test, fs, caches,
                              {"feature_set": fs, "variant": base_label, "seed": SEED})
        for a in test:
            a.X = a.X_full
        ref = stored[fs]
        ref = ref[(ref.seed == SEED) & ref.match_id.isin(test_ids)].reset_index(drop=True)
        out["reproduced"][fs] = bool(again.correct.reset_index(drop=True).equals(ref.correct)
                                     and again.entry_index.reset_index(drop=True).equals(ref.entry_index))
        before = error_types(model, s, test, fs, caches, use_block=False)
        if block in ("zone", "recent", "blend"):      # was the TRUE player's role a fallback? (report split)
            col = {"zone": "zone_n", "recent": "recent_n", "blend": "motion_kind"}[block]
            for a in test:
                t = a.table[a.table.label == 1]
                flag = (t[col] != 0) if block == "blend" else (t[col] == 0)
                out.setdefault("true_fallback", {}).update(
                    {(fs, a.match_id, int(i)): bool(z) for i, z in zip(t.entry_index, flag)})
                if block == "recent":
                    out.setdefault("after_sub", {}).update(
                        {(fs, a.match_id, int(i)): bool(z == 1) for i, z in zip(t.entry_index, t.after_sub)})
        if block == "group":
            for a in test:
                t = a.table[(a.table.label == 1) & (a.table.group_size >= 2)]
                out.setdefault("same_edge", {}).update(
                    {(fs, a.match_id, int(i)): bool(z == 1) for i, z in zip(t.entry_index, t.grp_same_edge)})
        # 2) the winner with the block, 3 seeds.
        for seed in SEEDS:
            model = fit_winner(X, y, qid, s, seed)
            out["entries"].append(score_entries(model, True, s["trees"], s["temperature"], test, fs, caches,
                                                {"feature_set": fs, "variant": with_label, "seed": seed}))
            if seed == SEED:
                after = error_types(model, s, test, fs, caches, use_block=True)
                out["importance"][fs] = importance_share(model, X_base.shape[1], BLOCK_INPUTS[block][fs])
                if block in SPLIT_FEATURES:
                    split, feats = SPLIT_FEATURES[block]
                    out.setdefault("contrib_split", {})[fs] = contribution_split(
                        model, s, test, fs, X_base.shape[1], BLOCK_INPUTS[block][fs], split, feats)
        out["error_types"][fs] = {"before": before, "after": after}
        log(f"outer {k}: {fs} reproduced={out['reproduced'][fs]}, {time.perf_counter() - started:.0f} s")
    out["entries"] = pd.concat(out["entries"], ignore_index=True)
    out["runtime_s"] = time.perf_counter() - started
    return out


def combine(outers: list[dict], check: dict, block: str = BLOCK) -> dict:
    from app.reid.report import holm

    WINNER, WITH = LABELS[block]
    winners = pd.concat([stored_base_entries(fs, block) for fs in FEATURE_SETS], ignore_index=True)
    entries = pd.concat([winners] + [o["entries"] for o in outers], ignore_index=True)
    re = entries[(entries.kind == "re_entry") & (entries.seed == SEED)]
    by = re.assign(bucket=fine_bucket(re.time_out_s), group=group_label(re.group_size))
    results = {
        "block": block, "labels": LABELS[block], "base_blocks": outers[0].get("base_blocks"),
        "check": check,
        "settings": {(o["outer"], fs): s for o in outers for fs, s in o["settings"].items()},
        "reproduced": {(o["outer"], fs): v for o in outers for fs, v in o["reproduced"].items()},
        "runtime_s": sum(o["runtime_s"] for o in outers),
        "accuracy": re.groupby(["feature_set", "variant"]).agg(n=("correct", "size"), top1=("correct", "mean"),
                                                               top3=("top3", "mean")).mul([1, 100, 100]),
        "by_bucket": by.pivot_table(index=["feature_set", "bucket"], columns="variant", values="correct",
                                    aggfunc="mean") * 100,
        "by_group": by.pivot_table(index=["feature_set", "group"], columns="variant", values="correct",
                                   aggfunc="mean") * 100,
        "bucket_n": by[by.variant == WITH].groupby(["feature_set", "bucket"]).size(),
        "group_n": by[by.variant == WITH].groupby(["feature_set", "group"]).size(),
        "error_types": {fs: {when: sum(o["error_types"][fs][when] for o in outers) for when in ("before", "after")}
                        for fs in FEATURE_SETS},
        "importance": {fs: pd.DataFrame([o["importance"][fs] for o in outers]).mean() for fs in FEATURE_SETS},
    }
    if all("contrib_split" in o for o in outers):
        results["contrib_split"] = {fs: {key: [sum(o["contrib_split"][fs][key][i] for o in outers) for i in (0, 1)]
                                         for key in outers[0]["contrib_split"][fs]} for fs in FEATURE_SETS}
    comparisons = []
    for fs in FEATURE_SETS:
        both = paired(entries, fs, WITH, WINNER)
        row = {"feature_set": fs, "new": WITH, "base": WINNER, **compare(both), "subgroups": subgroups(both)}
        rank2 = both[(both.base == 0) & (both.base_rank == 2)]
        row.update(rank2_errors=len(rank2), rank2_fixed=int(rank2.new.sum()))
        row["seeds"] = {seed: 100 * (lambda p: p.new.mean() - p.base.mean())(paired(entries, fs, WITH, WINNER, seed))
                        for seed in SEEDS}
        long = both[both.time_out_s >= 30]
        row["focus"] = {"30 s+": {**compare(long), "n": len(long)}}
        if all("true_fallback" in o for o in outers):
            flags = {k: v for o in outers for k, v in o["true_fallback"].items()}
            fb = np.array([flags.get((fs, m, int(i)), False) for m, i in zip(both.match_id, both.entry_index)])
            real = {"zone": "zone role", "recent": "recent role", "blend": "last velocity"}[block]
            other = "no velocity / other half / never seen" if block == "blend" else "fallback"
            row["by_fallback"] = {f"true player: {real}": {**compare(both[~fb]), "n": int((~fb).sum())},
                                  f"true player: {other}": {**compare(both[fb]), "n": int(fb.sum())}}
        if block == "group":
            group_rule(row, both, entries, fs, WITH, WINNER)
            if all("same_edge" in o for o in outers):
                flags = {k: v for o in outers for k, v in o["same_edge"].items()}
                grp = both[both.group_size >= 2]
                se = np.array([flags.get((fs, m, int(i)), False) for m, i in zip(grp.match_id, grp.entry_index)])
                row["by_edge"] = {"same edge": {**compare(grp[se]), "n": int(se.sum())},
                                  "different edges": {**compare(grp[~se]), "n": int((~se).sum())}}
        if block == "blend":
            mid = both[(both.time_out_s >= 5) & (both.time_out_s < 30)]
            row["focus"]["5-30 s"] = {**compare(mid), "n": len(mid)}
        if all("after_sub" in o for o in outers):
            flags = {k: v for o in outers for k, v in o["after_sub"].items()}
            sub = np.array([flags.get((fs, m, int(i)), False) for m, i in zip(both.match_id, both.entry_index)])
            row["by_after_sub"] = {"within 10 min after a sub": {**compare(both[sub]), "n": int(sub.sum())},
                                   "otherwise": {**compare(both[~sub]), "n": int((~sub).sum())}}
        comparisons.append(row)
    for row, adjusted in zip(comparisons, holm([r["p"] for r in comparisons])):
        row["p_holm"] = adjusted
        row["clear_gain"] = row["ci"][0] > 0 and adjusted < CLEAR_P
        row["clear_losses"] = [s["subgroup"] for s in row["subgroups"] if s["ci"][1] < 0 and s["p"] < CLEAR_P]
        row["all_seeds_up"] = all(v > 0 for v in row["seeds"].values())
        row["qualifies"] = row["clear_gain"] and not row["clear_losses"] and row["all_seeds_up"]
    if block == "group":                               # 9b-8 rule (fixed before the results): group entries
        for row, adjusted in zip(comparisons, holm([r["group_entries"]["p"] for r in comparisons])):
            g = row["group_entries"]
            g["p_holm"] = adjusted
            row["clear_gain"] = g["ci"][0] > 0 and adjusted < CLEAR_P
            row["all_seeds_up"] = all(v > 0 for v in row["group_seeds"].values())
            row["qualifies"] = row["clear_gain"] and not row["clear_losses"] and row["all_seeds_up"]
    results["comparisons"] = comparisons
    results["decision"] = {}
    for row in comparisons:
        if row["qualifies"]:
            if block == "group":
                g = row["group_entries"]
                results["decision"][row["feature_set"]] = {
                    "keep": WITH, "why": f"clear gain on group entries ({g['diff']:+.2f} points), no clear loss alone, "
                                         "in any time bucket or group size, gain on group entries in all 3 seeds"}
                continue
            results["decision"][row["feature_set"]] = {
                "keep": WITH, "why": f"clear gain ({row['diff']:+.2f} points), no clear loss in any time bucket or "
                                     "group, gain in all 3 seeds"}
        else:
            why = []
            if not row["clear_gain"] and block == "group":
                g = row["group_entries"]
                what = "a clear LOSS" if g["ci"][1] < 0 and g["p_holm"] < CLEAR_P else "not clear"
                why.append(f"change on group entries {g['diff']:+.2f} points, {what} (95% CI {g['ci'][0]:+.2f} to "
                           f"{g['ci'][1]:+.2f}, Holm p {g['p_holm']:.3g})")
            elif not row["clear_gain"]:
                why.append(f"gain {row['diff']:+.2f} points not clear (95% CI {row['ci'][0]:+.2f} to "
                           f"{row['ci'][1]:+.2f}, Holm p {row['p_holm']:.3g})")
            if row["clear_losses"]:
                why.append("clear loss in " + ", ".join(row["clear_losses"]))
            if not row["all_seeds_up"]:
                why.append("not better on group entries in all 3 seeds" if block == "group"
                           else "not better in all 3 seeds")
            results["decision"][row["feature_set"]] = {"keep": WINNER, "why": "; ".join(why)}
    results["entries"] = entries
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid compare-features", description="Stage 9b comparison blocks.")
    parser.add_argument("--block", choices=ORDER, default=BLOCK)
    parser.add_argument("--check", action="store_true", help="the block's check and leak tests (run first)")
    parser.add_argument("--outer", type=int, choices=range(splits.N_FOLDS))
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    args = parser.parse_args(argv)
    block = args.block
    splits.check_allowed(splits.DEV_MATCHES)
    if args.check:
        caches, _ = build_caches(splits.DEV_MATCHES, args.export_dir, args.data_dir)
        if block == "reach":
            share = not_reachable_share(caches)
            total = 100 * share["not reachable"].sum() / share["re-entries"].sum()
            print(share.to_string(index=False))
            print(f"TRUE player marked not reachable: {total:.3f}% of {int(share['re-entries'].sum()):,} re-entries")
            check = {"share": share, "total_pct": total}
            ok = total <= MAX_NOT_REACHABLE_PCT
        elif block == "dirrec":
            counts = low_speed_counts(caches)
            print(counts.to_string(index=False))
            check = {"low_speed": counts}
            ok = True
        elif block == "speed":
            attach_profiles(caches, _, {block})
            counts = missing_profile_counts(caches)
            print(counts.to_string(index=False))
            check = {"missing_profile": counts}
            ok = True
        elif block == "shape":
            attach_profiles(caches, _, {block})
            counts = shape_counts(caches)
            print(counts.to_string(index=False))
            check = {"shape": counts}
            ok = True
        elif block == "zone":
            attach_profiles(caches, _, {"shape", block})
            counts, overlap = zone_counts(caches)
            print(counts.to_string(index=False))
            print("overlap with 9b-3 d_shape:", overlap)
            check = {"zone": counts, "overlap": overlap}
            ok = True
        elif block == "group":
            attach_profiles(caches, _, {"recent", block})
            counts, overlap, order3812 = group_counts(caches)
            print(counts.to_string(index=False))
            print("overlap:", overlap)
            print("3812 true slot order vs entry order (reported only):", order3812)
            check = {"group": counts, "overlap": overlap, "order3812": order3812}
            ok = True
        elif block == "blend":
            attach_profiles(caches, _, {"shape", "recent", block})
            counts, overlap, crossover = blend_counts(caches)
            print(counts.to_string(index=False))
            print("overlap:", overlap)
            print("crossover on 3812 (reported only; constants not changed):",
                  {k: v for k, v in crossover.items() if k != "table"})
            print(crossover["table"].round(2).to_string())
            check = {"blend": counts, "overlap": overlap, "crossover": crossover, "kalman": hybrid_kalman()}
            ok = True
        else:
            attach_profiles(caches, _, {"shape", block})
            counts, overlap = recent_counts(caches)
            print(counts.to_string(index=False))
            print("overlap:", overlap)
            check = {"recent": counts, "overlap": overlap}
            ok = True
        del caches
        leaks = leak_tests((3812, 3813, 3814), export_dir=args.export_dir, data_dir=args.data_dir, block=block)
        check["leak_tests"] = leaks
        with open(check_path(block), "wb") as handle:
            pickle.dump(check, handle)
        ok = ok and all(r["blanked identical"] and r["truncation identical"] and r.get("entry-frame cut identical", True)
                        for r in leaks)
        print("CHECK PASSED" if ok else "CHECK FAILED - stop before evaluating")
        return 0 if ok else 2
    if args.outer is not None:
        with open(check_path(block), "rb") as handle:
            check = pickle.load(handle)
        if block == "reach" and check["total_pct"] > MAX_NOT_REACHABLE_PCT:
            raise SystemExit(f"not-reachable share {check['total_pct']:.2f}% > {MAX_NOT_REACHABLE_PCT}%: stopped")
        if not all(r["blanked identical"] and r["truncation identical"] and r.get("entry-frame cut identical", True)
                   for r in check["leak_tests"]):
            raise SystemExit("leak test failed: stopped")
        caches, rebuild = build_caches(splits.DEV_MATCHES, args.export_dir, args.data_dir)
        result = run_outer(args.outer, caches, rebuild, block=block)
        with open(block_path(args.outer, block), "wb") as handle:
            pickle.dump(result, handle)
        print(f"saved {block_path(args.outer, block)} ({result['runtime_s']:.0f} s)")
    if args.combine:
        with open(check_path(block), "rb") as handle:
            check = pickle.load(handle)
        parts = []
        for k in range(splits.N_FOLDS):
            with open(block_path(k, block), "rb") as handle:
                parts.append(pickle.load(handle))
        results = combine(parts, check, block)
        with open(block_path(block=block), "wb") as handle:
            pickle.dump(results, handle)
        results["entries"].to_csv(PHASE2_DIR / f"stage9b_{block}_entries.csv", index=False)
        for fs, d in results["decision"].items():
            print(f"{fs}: keep {d['keep']} - {d['why']}")
        from app.reid.phase2_report import write_report

        print(f"wrote {write_report()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
