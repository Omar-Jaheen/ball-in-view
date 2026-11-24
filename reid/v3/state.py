"""What the system knows at each frame: who is on screen, where everyone left, and the team picture.

One walker, ``walk``, is used for BOTH training the relative heatmaps and for the test
replay, so the team-picture rule is exactly the same in both. Per frame it does, in order:

1. close tracks that ended (store exit time, exit point and exit velocity under the name);
2. move the tracks that continue to their position on this frame;
3. build the team picture and the team centres  <- only steps 1-2 have touched the state,
   so the picture uses this frame's on-screen teammates and older exit points: the past only;
4. hand the frame to the caller (training counts positions, the test names the newcomers);
5. reveal the newcomers' names (independent mode: the truth, like V1/V2).

Team picture of a team = current positions of its named players in the camera + the last exit
point of each of its players out of the camera (never-seen players are skipped). The goalkeeper
is left out. Team centre = the average of those points (None if there are none).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..data import AnswerKey, CameraView

WINDOWS = (0.5, 1.0)  # s, exit-velocity windows tried
MIN_SPAN_FRACTION = 0.5  # need positions covering at least half the window, else velocity 0
MAX_SPEED = 10.0  # m/s, cap against noisy positions
HISTORY = 64  # frames kept per track (> 1 s at 30 fps)


def exit_velocity(history, window: float) -> tuple[float, float]:
    """Velocity from the last ``window`` seconds of (t, x, y). Zero if the stay was too short."""
    if len(history) < 2:
        return 0.0, 0.0
    t1, x1, y1 = history[-1]
    old = None
    for t0, x0, y0 in history:  # oldest first: the first one inside the window
        if t1 - t0 <= window + 1e-6:
            old = (t0, x0, y0)
            break
    if old is None:
        return 0.0, 0.0
    t0, x0, y0 = old
    span = t1 - t0
    if span < MIN_SPAN_FRACTION * window or span <= 0:
        return 0.0, 0.0
    vx, vy = (x1 - x0) / span, (y1 - y0) / span
    if not (math.isfinite(vx) and math.isfinite(vy)):
        return 0.0, 0.0
    speed = math.hypot(vx, vy)
    if speed > MAX_SPEED:
        vx, vy = vx * MAX_SPEED / speed, vy * MAX_SPEED / speed
    return vx, vy


class CameraState:
    def __init__(self, slot_teams: list[str], gk_slots: set[int], windows=WINDOWS):
        self.slot_teams = list(slot_teams)
        self.n_slots = len(slot_teams)
        self.gk = set(gk_slots)
        self.windows = tuple(windows)
        self.active: dict[int, int | None] = {}  # track -> name the system believes
        self.hist: dict[int, deque] = {}  # track -> recent (t, x, y)
        self.seen: set[int] = set()
        self.exit_t: list[float | None] = [None] * self.n_slots
        self.exit_xy: list[tuple[float, float] | None] = [None] * self.n_slots
        self.exit_v: list[tuple] = [()] * self.n_slots
        self.teams = sorted(set(slot_teams))

    def close_exits(self, now: dict[int, int], prev_t: float | None) -> None:
        for tr in [tr for tr in self.active if tr not in now]:
            name = self.active.pop(tr)
            h = self.hist.pop(tr)
            if name is not None:
                self.exit_t[name] = prev_t
                self.exit_xy[name] = (h[-1][1], h[-1][2])
                self.exit_v[name] = tuple((w, *exit_velocity(h, w)) for w in self.windows)

    def move(self, now: dict[int, int], xy: np.ndarray, t: float) -> None:
        for tr in self.active:
            i = now[tr]
            self.hist[tr].append((t, float(xy[i, 0]), float(xy[i, 1])))

    def reveal(self, track: int, name: int | None, t: float, xy) -> None:
        self.seen.add(track)
        self.active[track] = name
        self.hist[track] = deque([(t, float(xy[0]), float(xy[1]))], maxlen=HISTORY)

    def picture(self) -> dict[str, list[tuple[float, float]]]:
        """team -> the points of its team picture (goalkeeper left out)."""
        on_screen: dict[int, tuple[float, float]] = {}
        for tr, name in self.active.items():
            if name is not None:
                _, x, y = self.hist[tr][-1]
                on_screen[name] = (x, y)
        pts: dict[str, list[tuple[float, float]]] = {team: [] for team in self.teams}
        for s in range(self.n_slots):
            if s in self.gk:
                continue
            p = on_screen[s] if s in on_screen else self.exit_xy[s]
            if p is not None and math.isfinite(p[0]) and math.isfinite(p[1]):
                pts[self.slot_teams[s]].append(p)
        return pts

    def centres(self) -> dict[str, tuple[float, float] | None]:
        out = {}
        for team, pts in self.picture().items():
            out[team] = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)) if pts else None
        return out


@dataclass
class Frame:
    f: int
    t: float
    tracks: np.ndarray
    xy: np.ndarray
    teams: np.ndarray | None
    now: dict[int, int]  # track -> row in xy
    new: list[int]  # tracks starting on this frame
    centres: dict
    state: CameraState


def walk(view: CameraView, key: AnswerKey, slot_teams: list[str], gk_slots: set[int], end: int | None = None, windows=WINDOWS):
    """Yield one Frame per frame in [0, end). After each yield the newcomers are revealed (truth)."""
    end = view.n_frames if end is None else end
    state = CameraState(slot_teams, gk_slots, windows)
    prev_t = None
    for f in range(end):
        tracks, xy, teams = view.frame(f)
        t = float(view.time_s[f])
        now = {int(tr): i for i, tr in enumerate(tracks)}
        state.close_exits(now, prev_t)
        state.move(now, xy, t)
        centres = state.centres()
        new = [tr for tr in now if tr not in state.seen]
        yield Frame(f, t, tracks, xy, teams, now, new, centres, state)
        for tr in new:
            state.reveal(tr, key.slot_of(tr), t, xy[now[tr]])
        prev_t = t


def training_points(view: CameraView, key: AnswerKey, slot_teams: list[str], gk_slots: set[int], end: int) -> dict[str, np.ndarray]:
    """Every in-camera position in frames [0, end) with the player's team centre at that frame.

    Same walker and same moment (step 3) as the test replay, so relative positions are computed
    by exactly the same rule.
    """
    slots, xs, ys, cxs, cys, frames = [], [], [], [], [], []
    for fr in walk(view, key, slot_teams, gk_slots, end):
        for tr, i in fr.now.items():
            s = key.slot_of(tr)
            c = fr.centres.get(slot_teams[s])
            slots.append(s)
            xs.append(float(fr.xy[i, 0]))
            ys.append(float(fr.xy[i, 1]))
            cxs.append(np.nan if c is None else c[0])
            cys.append(np.nan if c is None else c[1])
            frames.append(fr.f)
    return {
        "slot": np.array(slots, dtype=np.int64),
        "x": np.array(xs),
        "y": np.array(ys),
        "cx": np.array(cxs),
        "cy": np.array(cys),
        "frame": np.array(frames, dtype=np.int64),
    }
