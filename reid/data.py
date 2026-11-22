"""Load the camera export and turn it into what a real system would see.

Two objects come out of here:

* ``CameraView`` -- the "test view". Per frame it only holds the players that are
  inside the synthetic camera, as anonymous detections: a track number, x, y and
  (optionally) the team colour. No slot, jersey, name, app ID or PFF fields.
  Off-camera players are simply not in it.
* ``AnswerKey`` -- track number -> true slot. Only the scorer and the v1
  "we know who is who" oracle may read it.

A *track* is one continuous run of frames in which one player stays inside the
camera. Every time a player leaves and comes back he gets a new track number.
Track numbers are given in order of first frame (ties broken by x position), so
they say nothing about who the player is.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_EXPORT_DIR = Path("exports") / "3812"
TRAIN_FRACTION = 0.70

# Columns of players.parquet that identify a player, or leak it. None of these go
# into the test view. (Listed so the report and the tests can refer to them.)
IDENTITY_COLUMNS = (
    "player_slot",
    "jersey",
    "player_name",
    "team_name",
    "starter",
    "app_player_id",
    "initial_app_player_id",
    "pff_real_cam_visibility",
    "pos_source",
    "dup_rank",
)
# Kept in the test view: frame_index, time, x, y, camera_held, and the team side
# only in setting (a). "team" is the side (home/away), i.e. the shirt colour.
VIEW_COLUMNS_TEAM_KNOWN = ("frame_index", "time_s", "camera_held", "track", "x", "y", "team")
VIEW_COLUMNS_TEAM_UNKNOWN = ("frame_index", "time_s", "camera_held", "track", "x", "y")


@dataclass
class Slot:
    slot: int
    team: str
    jersey: int
    name: str
    position: str  # roster position, e.g. GK, RCB, LW


@dataclass
class MatchExport:
    """The raw export arrays (full truth). Only data loading, the answer key and plots use this."""

    match_id: str
    pitch_length: float
    pitch_width: float
    slots: list[Slot]
    frame_index: np.ndarray  # [F]
    time_s: np.ndarray  # [F] video time in seconds
    camera_held: np.ndarray  # [F] bool
    positions: np.ndarray  # [S, F, 2] float32, NaN when missing
    in_cam: np.ndarray  # [S, F] int8: 1 in, 0 out, -1 unknown
    camera_triangle: np.ndarray | None = None  # [F, 3, 2], plots only

    @property
    def n_frames(self) -> int:
        return int(self.time_s.shape[0])

    @property
    def n_slots(self) -> int:
        return len(self.slots)


def load_export(export_dir: Path | str = DEFAULT_EXPORT_DIR, *, with_triangle: bool = True) -> MatchExport:
    export_dir = Path(export_dir)
    npz_path = export_dir / "arrays.npz"
    json_path = export_dir / "export.json"
    if not npz_path.exists() or not json_path.exists():
        raise FileNotFoundError(
            f"No export in {export_dir}. Create it first: python -m app.export_camera --match 3812 --period 1"
        )
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    rng = meta.get("range") or {}
    if rng.get("period") != 1:
        raise ValueError(f"reid v1 expects a period-1 export, {json_path} has period {rng.get('period')!r}")
    arrays = np.load(npz_path)
    slots = [
        Slot(
            slot=int(s["slot"]),
            team=str(s["team"]),
            jersey=int(s["jersey"]),
            name=str(s["player_name"]),
            position=str(s.get("roster_position") or ""),
        )
        for s in meta["slots"]
    ]
    return MatchExport(
        match_id=str((meta.get("match") or {}).get("match_id", "")),
        pitch_length=float(meta["pitch"]["length_m"]),
        pitch_width=float(meta["pitch"]["width_m"]),
        slots=slots,
        frame_index=arrays["frame_index"].astype(np.int64),
        time_s=arrays["time_ms"].astype(np.float64) / 1000.0,
        camera_held=arrays["camera_held"].astype(bool),
        positions=arrays["positions"],
        in_cam=arrays["in_synthetic_cam"],
        camera_triangle=arrays["camera_triangle"] if with_triangle else None,
    )


def split_frame(n_frames: int, train_fraction: float = TRAIN_FRACTION) -> int:
    """Index of the first TEST frame. Frames [0, split) train, [split, end) test."""
    return int(np.floor(n_frames * train_fraction))


# --------------------------------------------------------------------------- test view


@dataclass
class CameraView:
    """What the camera shows, frame by frame, with identity removed.

    Detections are stored flat and sorted by frame. ``frame_slice[f]`` gives the
    range of detections for frame ``f``. Read it frame by frame with ``frame(f)``.
    """

    time_s: np.ndarray  # [F]
    frame_index: np.ndarray  # [F]
    camera_held: np.ndarray  # [F]
    det_frame: np.ndarray  # [N] int
    det_track: np.ndarray  # [N] int, anonymous
    det_x: np.ndarray  # [N] float
    det_y: np.ndarray  # [N] float
    det_team: np.ndarray | None  # [N] "home"/"away", None when team is unknown (setting b)
    _starts: np.ndarray = field(repr=False, default=None)  # [F+1]

    def __post_init__(self) -> None:
        if self._starts is None:
            self._starts = np.searchsorted(self.det_frame, np.arange(len(self.time_s) + 1))

    @property
    def n_frames(self) -> int:
        return int(len(self.time_s))

    @property
    def team_known(self) -> bool:
        return self.det_team is not None

    def columns(self) -> tuple[str, ...]:
        return VIEW_COLUMNS_TEAM_KNOWN if self.team_known else VIEW_COLUMNS_TEAM_UNKNOWN

    def frame(self, f: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Detections on frame ``f``: (track ids, xy [n, 2], teams or None)."""
        a, b = self._starts[f], self._starts[f + 1]
        xy = np.stack([self.det_x[a:b], self.det_y[a:b]], axis=1)
        teams = None if self.det_team is None else self.det_team[a:b]
        return self.det_track[a:b], xy, teams

    def without_team(self) -> "CameraView":
        return CameraView(
            time_s=self.time_s,
            frame_index=self.frame_index,
            camera_held=self.camera_held,
            det_frame=self.det_frame,
            det_track=self.det_track,
            det_x=self.det_x,
            det_y=self.det_y,
            det_team=None,
            _starts=self._starts,
        )

    def to_table(self) -> dict[str, np.ndarray]:
        """The view as a column table (what you'd save or hand to a model)."""
        table = {
            "frame_index": self.frame_index[self.det_frame],
            "time_s": self.time_s[self.det_frame],
            "camera_held": self.camera_held[self.det_frame],
            "track": self.det_track,
            "x": self.det_x,
            "y": self.det_y,
        }
        if self.det_team is not None:
            table["team"] = self.det_team
        return table


@dataclass
class AnswerKey:
    """Track number -> true slot. For scoring and for the v1 oracle only."""

    track_slot: dict[int, int]

    def slot_of(self, track: int) -> int:
        return self.track_slot[int(track)]


def find_tracks(in_cam: np.ndarray) -> list[tuple[int, int, int]]:
    """All continuous in-camera runs as (slot, first_frame, last_frame). ``in_cam`` is [S, F]."""
    runs = []
    inside = in_cam == 1
    for slot in range(inside.shape[0]):
        row = inside[slot].astype(np.int8)
        edges = np.diff(np.concatenate([[0], row, [0]]))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1) - 1
        runs.extend((slot, int(a), int(b)) for a, b in zip(starts, ends))
    return runs


def build_view(match: MatchExport) -> tuple[CameraView, AnswerKey]:
    """Make the identity-free test view (team known) and its answer key."""
    runs = find_tracks(match.in_cam)
    # Anonymous numbering: by first frame, then by entry x. Never by slot.
    def entry_x(run: tuple[int, int, int]) -> float:
        x = match.positions[run[0], run[1], 0]
        return float(x) if np.isfinite(x) else 0.0

    runs.sort(key=lambda r: (r[1], entry_x(r), r[2]))
    track_slot: dict[int, int] = {}
    frames, tracks, xs, ys, teams = [], [], [], [], []
    for track, (slot, a, b) in enumerate(runs, start=1):
        track_slot[track] = slot
        idx = np.arange(a, b + 1)
        frames.append(idx)
        tracks.append(np.full(idx.shape, track, dtype=np.int64))
        xs.append(match.positions[slot, a : b + 1, 0].astype(np.float64))
        ys.append(match.positions[slot, a : b + 1, 1].astype(np.float64))
        teams.append(np.full(idx.shape, match.slots[slot].team, dtype="<U4"))
    if frames:
        det_frame = np.concatenate(frames)
        order = np.argsort(det_frame, kind="stable")
        det_frame = det_frame[order]
        det_track = np.concatenate(tracks)[order]
        det_x = np.concatenate(xs)[order]
        det_y = np.concatenate(ys)[order]
        det_team = np.concatenate(teams)[order]
    else:
        det_frame = det_track = np.zeros(0, dtype=np.int64)
        det_x = det_y = np.zeros(0)
        det_team = np.zeros(0, dtype="<U4")
    view = CameraView(
        time_s=match.time_s,
        frame_index=match.frame_index,
        camera_held=match.camera_held,
        det_frame=det_frame,
        det_track=det_track,
        det_x=det_x,
        det_y=det_y,
        det_team=det_team,
    )
    return view, AnswerKey(track_slot)
