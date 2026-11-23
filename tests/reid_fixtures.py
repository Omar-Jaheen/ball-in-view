"""Shared tiny synthetic matches for the re-ID tests (not a test module itself)."""

import numpy as np
import pandas as pd

from app.reid import make_rng
from app.reid.data import MatchData

STEP_MS = 1000 / 30


def make_match(states, periods=None, starters=None, subs=None, real_ids=None, teams=None,
               positions=None, match_id=1):
    """A tiny synthetic match.

    ``states[slot]`` is a list with one value per frame: 1 in view, 0 out,
    -1 unknown, None not on the pitch. App IDs follow the app's rule
    (app.data_source.FrameStream._assign_player_ids): a new ID on every
    entry after the first one. ``positions[slot]`` optionally gives (x, y) per
    frame; the default is x = 10 * slot + 0.1 * frame, y = frame.
    """
    n_frames = len(next(iter(states.values())))
    periods = periods or [1] * n_frames
    time_ms, t = [], 0.0
    for i, period in enumerate(periods):
        if i and period != periods[i - 1]:
            t += 600_000  # half-time break: 10 minutes of video time with no frames
        time_ms.append(t)
        t += STEP_MS
    frames = pd.DataFrame({"frame_index": range(n_frames), "period": periods, "time_ms": time_ms})
    # A fixed camera: tip below the middle of the bottom touchline, aimed straight up the pitch.
    frames = frames.assign(
        ball_x=0.0, ball_y=0.0, camera_ball_x=0.0, camera_ball_y=0.0,
        cam_tip_x=0.0, cam_tip_y=-34.25, cam_left_x=-71.3, cam_left_y=89.3, cam_right_x=71.3, cam_right_y=89.3,
    )

    slots = sorted(states)
    starters = set(slots) if starters is None else set(starters)
    teams = teams or {slot: "home" for slot in slots}
    real_ids = real_ids or {slot: slot + 1 for slot in slots}
    positions = positions or {}
    next_id = len(slots) + 1
    rows = []
    for slot in slots:
        app_id, entered, inside = None, False, False
        for frame, cam in enumerate(states[slot]):
            if cam is None:
                continue
            if app_id is None:
                app_id = slot + 1 if slot in starters else next_id
                next_id += app_id == next_id
            if cam == 1 and not inside:
                if entered:
                    app_id, next_id = next_id, next_id + 1
                entered = True
            if cam != -1:
                inside = cam == 1
            x, y = positions[slot][frame] if slot in positions else (10.0 * slot + 0.1 * frame, float(frame))
            rows.append(
                {
                    "frame_index": frame, "period": periods[frame], "time_ms": time_ms[frame],
                    "player_slot": slot, "team": teams[slot], "x": x, "y": y,
                    "in_synthetic_cam": cam, "app_player_id": app_id,
                    "initial_app_player_id": slot + 1, "real_id": real_ids[slot],
                }
            )
    players = pd.DataFrame(rows)
    players["in_synthetic_cam"] = players.in_synthetic_cam.astype(np.int8)
    players["team"] = players.team.astype("category")
    players["real_id"] = players.real_id.astype("Int16")
    players = players.sort_values(["player_slot", "frame_index"]).reset_index(drop=True)
    slot_table = pd.DataFrame({"slot": slots, "starter": [s in starters for s in slots]}, index=slots)
    subs = pd.DataFrame(subs or [], columns=["off_slot", "on_slot", "sub_frame", "real_id"])
    return MatchData(match_id, players, frames, slot_table, subs, {"length": 105.0, "width": 68.0})


def make_wandering_match(match_id, n_frames=900, n_players=4):
    """Home players wander around their own area; the camera sees the left half (x < 0).

    Each player crosses x = 0 now and then, which gives many re-entries.
    """
    rng = make_rng(100 + match_id)
    states, positions = {}, {}
    for slot in range(n_players):
        centre = np.array([0.0, -20.0 + 13.0 * slot])
        x = centre + rng.normal(0, 3, 2)
        v = np.zeros(2)
        path = []
        for _ in range(n_frames):
            v = 0.95 * v + rng.normal(0, 0.15, 2) - 0.002 * (x - centre)
            x = x + v / 30 * 8
            path.append((float(x[0]), float(x[1])))
        positions[slot] = path
        states[slot] = [1 if px < 0 else 0 for px, _ in path]
    return make_match(states, positions=positions, match_id=match_id)
