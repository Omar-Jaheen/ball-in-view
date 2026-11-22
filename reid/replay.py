"""Walk the match frame by frame and fire a prediction on every re-entry.

The loop reads the test view one frame at a time (never ahead). It keeps, per
player, whether he is in the camera and where/when he last left it. The v1
simplification: once a track's entry has been predicted, the loop is told the
true identity (from the answer key), so it knows who is in the camera and who
left where. Each re-entry is therefore scored on its own; a wrong guess does not
carry over to later events.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .data import AnswerKey, CameraView
from .model import Candidate


@dataclass
class Event:
    """One re-entry, as the predictor sees it (no identity of the entering player)."""

    track: int
    frame: int  # array index into the export frames
    frame_index: int  # source frame_index
    t: float  # seconds
    entry_xy: tuple[float, float]
    team: str | None  # entering player's team; None in setting (b)
    candidates: list[Candidate]
    camera_held: bool
    same_frame_entries: int  # how many tracks start on this frame (1 = only this one)


@dataclass
class Result:
    event: Event
    truth: int
    predictions: dict = field(default_factory=dict)


def replay(
    view: CameraView,
    key: AnswerKey,
    slot_teams: list[str],
    test_start: int,
    predict: Callable[[Event], dict],
    *,
    end: int | None = None,
) -> list[Result]:
    """Walk frames 0..end-1. Re-entries on frames >= ``test_start`` call ``predict``.

    ``slot_teams`` is the known roster (team of each slot): candidates are the
    roster players who are not in the camera right now.
    """
    end = view.n_frames if end is None else end
    team_known = view.team_known
    n_slots = len(slot_teams)

    active: dict[int, int] = {}  # track -> slot (revealed)
    last_xy: dict[int, tuple[float, float]] = {}  # track -> latest position
    exit_t: list[float | None] = [None] * n_slots
    exit_xy: list[tuple[float, float] | None] = [None] * n_slots
    seen_tracks: set[int] = set()
    results: list[Result] = []
    prev_t: float | None = None

    for f in range(end):
        tracks, xy, teams = view.frame(f)
        t = float(view.time_s[f])
        now = {int(tr): i for i, tr in enumerate(tracks)}

        # 1) Tracks that ended on the previous frame: the player is out, remember where he left.
        for tr in [tr for tr in active if tr not in now]:
            slot = active.pop(tr)
            exit_t[slot] = prev_t
            exit_xy[slot] = last_xy.pop(tr)

        # 2) New tracks on this frame. Candidates are fixed before anyone is revealed.
        new = [tr for tr in now if tr not in seen_tracks]
        if new:
            in_cam_slots = set(active.values())
            pool = [
                Candidate(slot=s, team=slot_teams[s], exit_t=exit_t[s], exit_xy=exit_xy[s])
                for s in range(n_slots)
                if s not in in_cam_slots
            ]
            for tr in new:
                i = now[tr]
                if f >= test_start and f > 0:
                    team = str(teams[i]) if team_known else None
                    candidates = [c for c in pool if team is None or c.team == team]
                    event = Event(
                        track=tr,
                        frame=f,
                        frame_index=int(view.frame_index[f]),
                        t=t,
                        entry_xy=(float(xy[i, 0]), float(xy[i, 1])),
                        team=team,
                        candidates=candidates,
                        camera_held=bool(view.camera_held[f]),
                        same_frame_entries=len(new),
                    )
                    predictions = predict(event)
                    results.append(Result(event=event, truth=key.slot_of(tr), predictions=predictions))
            # 3) v1 oracle: reveal who the new tracks are (after predicting).
            for tr in new:
                seen_tracks.add(tr)
                active[tr] = key.slot_of(tr)

        for tr, i in now.items():
            last_xy[tr] = (float(xy[i, 0]), float(xy[i, 1]))
        prev_t = t
    return results


def empty_predict(event: Event) -> dict:
    return {}


def as_array(results: list[Result], fn) -> np.ndarray:
    return np.array([fn(r) for r in results])
