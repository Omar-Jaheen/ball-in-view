"""Stage 5: features for the pair classifier, one row per (entry, candidate).

Every number comes from what the camera saw (``InCameraHistory``), the
entering player's first in-camera frames (entry window, W = 5 frames), and the
ball / camera triangle in ``frames.parquet``. The true real ID is used only
for the ``label`` column, never as a feature. Identity columns (slot, jersey,
name, real ID numbers, app IDs, starter/substitute flags) are never features.

Groups of features (all positions in metres; earlier-period positions mirrored):

* where: distance from the candidate's last-seen position to the entry, and
  from his Kalman prediction (+ Mahalanobis distance and the Kalman cost);
* when: time since the candidate was last seen;
* motion: candidate's last speed and direction, entering player's speed and
  direction, and how well they agree;
* role: distance from the entry to the candidate's average in-camera position;
* camera: which edge of the view the candidate left by and the entry came in by;
* ball: ball position at the entry and how far the ball moved since last seen;
* context: number of candidates and of team-mates entering together, plus
  each candidate's rank / gap to the best candidate of the same entry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.reid.entries import ENTRY_WINDOW, MatchEntries, align_to_period, blank_off_camera_positions, build_entries
from app.reid.kalman import KalmanParams, build_batch, nll_cost, run_filter

VELOCITY_SPAN_S = 0.5    # last-seen velocity: from in-camera observations at most 0.5 s before the last one
EDGES = ("left_side", "right_side", "far_side")

FEATURES = [
    # where
    "d_last", "d_kalman", "mahalanobis", "kalman_cost", "kalman_sd",
    # when
    "time_out_s", "seen_before",
    # motion
    "last_speed", "entry_speed", "entry_window_frames",
    "cos_last_velocity_to_entry", "cos_entry_vs_last_velocity",
    # role
    "d_role", "role_obs",
    # camera
    "entry_edge", "exit_edge", "same_edge", "entry_edge_dist", "exit_edge_dist",
    "entry_x", "entry_y",
    # ball
    "ball_x", "ball_y", "d_entry_ball", "ball_moved",
    # context
    "n_candidates", "group_size",
    "rank_d_last", "rank_kalman_cost", "rank_d_role",
    "gap_d_last", "gap_kalman_cost", "gap_d_role",
]

# Features that come from the Kalman filter (approach A). The "AI only" model
# uses none of them; the "hybrid" model uses all FEATURES.
KALMAN_FEATURES = ["d_kalman", "mahalanobis", "kalman_cost", "kalman_sd", "rank_kalman_cost", "gap_kalman_cost"]
RAW_FEATURES = [name for name in FEATURES if name not in KALMAN_FEATURES]
FEATURE_SETS = {"ai_only": RAW_FEATURES, "hybrid": FEATURES}


def _segment_distance(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / np.where(length2 > 0, length2, 1.0), 0.0, 1.0)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy))


def edge_distances(px, py, frames: pd.DataFrame, frame_index) -> np.ndarray:
    """Distance of each point to the 3 sides of that frame's camera triangle, shape [n, 3]."""
    f = frames.set_index("frame_index").reindex(np.asarray(frame_index))
    tip = (f.cam_tip_x.to_numpy(), f.cam_tip_y.to_numpy())
    left = (f.cam_left_x.to_numpy(), f.cam_left_y.to_numpy())
    right = (f.cam_right_x.to_numpy(), f.cam_right_y.to_numpy())
    return np.stack(
        [
            _segment_distance(px, py, *tip, *left),
            _segment_distance(px, py, *tip, *right),
            _segment_distance(px, py, *left, *right),
        ],
        axis=1,
    )


def _cos(ax, ay, bx, by):
    na, nb = np.hypot(ax, ay), np.hypot(bx, by)
    ok = (na > 1e-6) & (nb > 1e-6)
    return np.where(ok, (ax * bx + ay * by) / np.where(ok, na * nb, 1.0), np.nan)


def _role_means(built: MatchEntries):
    """Per real ID: cumulative in-camera positions, mirrored to odd periods, for O(1) running means."""
    out = {}
    for real_id, arrays in built.history.by_real_id.items():
        sign = np.where(arrays["period"] % 2 == 1, 1.0, -1.0)
        out[real_id] = (arrays["frame_index"], np.cumsum(arrays["x"] * sign), np.cumsum(arrays["y"] * sign))
    return out


def build_features(built: MatchEntries, params: KalmanParams) -> pd.DataFrame:
    """Feature table: ``entry_index``, ``group_id``, ``candidate``, ``label`` and FEATURES."""
    if built.frames is None or built.pitch is None:
        raise ValueError("build_features needs MatchEntries with frames and pitch (use build_entries).")
    entries, frames = built.entries, built.frames
    batch = build_batch(built, built.pitch)
    pairs = batch.pairs
    rows = entries.loc[pairs.entry_index.to_numpy()]
    n = len(pairs)
    ex, ey = batch.entry_xy
    entry_frame = rows.frame_index.to_numpy()
    entry_period = rows.period.to_numpy()
    t_entry = batch.target["t"]

    # Kalman prediction (same filter as approach A, parameters tuned on the training matches).
    pred = run_filter(batch.obs, batch.target, params, batch.pitch)
    kalman_cost = nll_cost(pred, ex, ey, params)
    d_kalman = np.hypot(ex - pred["x"], ey - pred["y"])
    variance = pred["var"] + params.r ** 2

    # Last seen (NaN when the camera never saw the candidate).
    t_last, p_last = batch.obs["t"][:, -1], batch.obs["period"][:, -1]
    seen = ~np.isnan(t_last)
    lx, ly = align_to_period(batch.obs["x"][:, -1], batch.obs["y"][:, -1], np.nan_to_num(p_last), entry_period)
    d_last = np.hypot(ex - lx, ey - ly)
    time_out = np.where(seen, t_entry - t_last, np.nan)

    # Last-seen velocity: oldest observation within VELOCITY_SPAN_S of the last one, same period.
    vx = np.full(n, np.nan)
    vy = np.full(n, np.nan)
    k = batch.obs["t"].shape[1]
    for col in range(k - 1):                       # earliest qualifying column wins (loop runs old -> new)
        t_col = batch.obs["t"][:, col]
        ok = seen & np.isnan(vx) & ~np.isnan(t_col) & (batch.obs["period"][:, col] == p_last) \
            & (t_last - t_col <= VELOCITY_SPAN_S) & (t_last - t_col > 0)
        dt = np.where(ok, t_last - t_col, 1.0)
        vx = np.where(ok, (batch.obs["x"][:, -1] - batch.obs["x"][:, col]) / dt, vx)
        vy = np.where(ok, (batch.obs["y"][:, -1] - batch.obs["y"][:, col]) / dt, vy)
    other_period = seen & (p_last != entry_period)
    vx = np.where(other_period, 0.0, vx)            # velocity set to 0 across a period change
    vy = np.where(other_period, 0.0, vy)

    # Entering player's motion in the entry window (only this display ID, in camera).
    entry_motion = {}
    for index, slot, frame in zip(entries.index, entries.player_slot, entries.frame_index):
        if not entries.at[index, "predicted"]:
            continue
        window = built.history.entry_window(int(slot), int(frame), ENTRY_WINDOW)
        m = window["frame_index"].size
        if m >= 2 and window["play_time_s"][-1] > window["play_time_s"][0]:
            dt = window["play_time_s"][-1] - window["play_time_s"][0]
            entry_motion[index] = ((window["x"][-1] - window["x"][0]) / dt, (window["y"][-1] - window["y"][0]) / dt, m)
        else:
            entry_motion[index] = (np.nan, np.nan, m)
    motion = np.array([entry_motion[i] for i in pairs.entry_index], dtype=float).reshape(n, 3)
    evx, evy, window_frames = motion[:, 0], motion[:, 1], motion[:, 2]

    # Role: average in-camera position before the entry, mirrored to the entry's half.
    roles = _role_means(built)
    role_x, role_y, role_n = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n)
    for i, (candidate, frame) in enumerate(zip(pairs.candidate, entry_frame)):
        found = roles.get(int(candidate))
        if found is None:
            continue
        count = int(np.searchsorted(found[0], frame, side="left"))
        if count:
            role_x[i], role_y[i], role_n[i] = found[1][count - 1] / count, found[2][count - 1] / count, count
    sign = np.where(entry_period % 2 == 1, 1.0, -1.0)
    role_x, role_y = role_x * sign, role_y * sign
    d_role = np.hypot(ex - role_x, ey - role_y)

    # Camera edges: where the entry came in, where the candidate went out.
    entry_edges = edge_distances(ex, ey, frames, entry_frame)
    # Each candidate's own last in-camera frame (raw coordinates, that frame's triangle).
    last_frame_by_pair = np.full(n, -1, dtype=np.int64)
    for i, (candidate, frame) in enumerate(zip(pairs.candidate, entry_frame)):
        last = built.history.last_seen(int(candidate), int(frame))
        if last is not None:
            last_frame_by_pair[i] = int(last["frame_index"])
    exit_edges = edge_distances(np.nan_to_num(batch.obs["x"][:, -1]), np.nan_to_num(batch.obs["y"][:, -1]),
                                frames, np.maximum(last_frame_by_pair, 0))
    entry_edge = np.argmin(entry_edges, axis=1).astype(float)
    exit_edge = np.where(seen, np.argmin(exit_edges, axis=1), np.nan)
    exit_edge_dist = np.where(seen, exit_edges.min(axis=1), np.nan)

    # Ball (the camera aims at it; held ball during gaps).
    by_frame = frames.set_index("frame_index")
    ball_x = by_frame.camera_ball_x.reindex(entry_frame).to_numpy(dtype=float)
    ball_y = by_frame.camera_ball_y.reindex(entry_frame).to_numpy(dtype=float)
    lbx = by_frame.camera_ball_x.reindex(np.maximum(last_frame_by_pair, 0)).to_numpy(dtype=float)
    lby = by_frame.camera_ball_y.reindex(np.maximum(last_frame_by_pair, 0)).to_numpy(dtype=float)
    lbx, lby = align_to_period(lbx, lby, np.nan_to_num(p_last), entry_period)
    ball_moved = np.where(seen, np.hypot(ball_x - lbx, ball_y - lby), np.nan)

    table = pd.DataFrame(
        {
            "entry_index": pairs.entry_index.to_numpy(),
            "group_id": pairs.group_id.to_numpy(),
            "candidate": pairs.candidate.to_numpy(),
            "label": (pairs.candidate.to_numpy() == rows.true_real_id.astype(int).to_numpy()).astype(np.int8),
            "d_last": d_last,
            "d_kalman": d_kalman,
            "mahalanobis": np.sqrt((d_kalman ** 2) / variance),
            "kalman_cost": kalman_cost,
            "kalman_sd": np.sqrt(variance),
            "time_out_s": time_out,
            "seen_before": seen.astype(float),
            "last_speed": np.hypot(vx, vy),
            "entry_speed": np.hypot(evx, evy),
            "entry_window_frames": window_frames,
            "cos_last_velocity_to_entry": _cos(vx, vy, ex - lx, ey - ly),
            "cos_entry_vs_last_velocity": _cos(evx, evy, vx, vy),
            "d_role": d_role,
            "role_obs": role_n,
            "entry_edge": entry_edge,
            "exit_edge": exit_edge,
            "same_edge": np.where(seen, (entry_edge == exit_edge).astype(float), np.nan),
            "entry_edge_dist": entry_edges.min(axis=1),
            "exit_edge_dist": exit_edge_dist,
            "entry_x": ex,
            "entry_y": ey,
            "ball_x": ball_x,
            "ball_y": ball_y,
            "d_entry_ball": np.hypot(ex - ball_x, ey - ball_y),
            "ball_moved": ball_moved,
            "n_candidates": rows.n_candidates.to_numpy(dtype=float),
            "group_size": rows.group_size.to_numpy(dtype=float),
        }
    )
    by_entry = table.groupby("entry_index")
    for column, name in (("d_last", "d_last"), ("kalman_cost", "kalman_cost"), ("d_role", "d_role")):
        table[f"rank_{name}"] = by_entry[column].rank(method="min")
        table[f"gap_{name}"] = table[column] - by_entry[column].transform("min")
    return table[["entry_index", "group_id", "candidate", "label", *FEATURES]]


def feature_leak_check(match, params: KalmanParams) -> dict:
    """Features built with every off-camera x/y blanked must be identical."""
    original = build_features(build_entries(match), params)
    blanked = build_features(build_entries(blank_off_camera_positions(match)), params)
    return {
        "match": match.match_id,
        "pairs": len(original),
        "features": len(FEATURES),
        "features_identical": bool(original.equals(blanked)),
    }
