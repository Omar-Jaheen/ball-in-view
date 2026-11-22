"""Export, for every tracking frame and player, the synthetic-camera flag and position.

"In camera" here always means the app's SYNTHETIC camera triangle (a fixed tip
just outside the bottom touchline, a 60-degree field of view aimed at the ball).
It is unrelated to PFF's own ``visibility`` flag about the real broadcast,
which is exported separately as ``pff_real_cam_visibility``.

The export drives the app's own ``FrameStream`` row by row, so it uses the
same normalisation (PFF-smoothed positions with the app's fallbacks), the same
held ball during ball-data gaps, the same ``_camera_triangle`` /
``_point_in_triangle`` geometry, and the same changing player IDs. Nothing is
interpolated, smoothed, or filled in.

Usage::

    python -m app.export_camera --match 3812 --period 1
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from app.data_source import (
    CAMERA_HALF_ANGLE,
    CAMERA_TIP_OFFSET,
    ROOT,
    END_OF_STREAM,
    DataError,
    Dataset,
    FrameStream,
    _camera_triangle,
    _point,
    _point_in_triangle,
)

TOOL_NAME = "app.export_camera"
TOOL_VERSION = "1.0.0"
DEFAULT_EXPORT_ROOT = ROOT / "exports"
PLAYERS_PARQUET = "players.parquet"
FRAMES_PARQUET = "frames.parquet"
ARRAYS_NPZ = "arrays.npz"
META_JSON = "export.json"
INITIAL_CSV = "initial_players.csv"
PLAYERS_CSV = "players.csv"
FRAMES_CSV = "frames.csv"

# Position-source codes (also stored in the npz as int8).
POS_SOURCE_LABELS = ("none", "smoothed", "raw")
POS_NONE, POS_SMOOTHED, POS_RAW = 0, 1, 2
SIDES = ("home", "away")
CHUNK_FRAMES = 4000


def _require_numeric_libs() -> tuple[Any, Any, Any]:
    try:
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise SystemExit(
            f"The export needs numpy and pyarrow ({exc}). Install them with: "
            "python -m pip install -r requirements-export.txt"
        ) from exc
    return np, pa, pq


# --------------------------------------------------------------------------- #
# Source labelling (mirrors which field app.data_source._player_rows used).
# --------------------------------------------------------------------------- #


def position_sources(smoothed: Any, raw: Any) -> list[int]:
    """Return, in the app's player order, which source field gave each position."""
    smooth_rows = smoothed if isinstance(smoothed, list) else []
    raw_rows = raw if isinstance(raw, list) else []
    raw_by_jersey = {
        str(row.get("jerseyNum")): row
        for row in raw_rows
        if isinstance(row, dict) and row.get("jerseyNum") is not None
    }
    sources: list[int] = []
    for row in smooth_rows or raw_rows:
        if not isinstance(row, dict):
            continue
        if _point(row) is not None:
            sources.append(POS_SMOOTHED if smooth_rows else POS_RAW)
        elif _point(raw_by_jersey.get(str(row.get("jerseyNum", "")))) is not None:
            sources.append(POS_RAW)
        else:
            sources.append(POS_NONE)
    return sources


def ball_source(row: dict[str, Any]) -> str:
    """Which field normalize_frame took the ball from: smoothed, raw, or none."""
    if _point(row.get("ballsSmoothed")) is not None:
        return "smoothed"
    if _point(row.get("balls")) is not None:
        return "raw"
    return "none"


def _raw_ball_list_has_point(row: dict[str, Any]) -> bool:
    balls = row.get("balls")
    return isinstance(balls, list) and any(_point(ball) is not None for ball in balls)


# --------------------------------------------------------------------------- #
# Slots: a stable key (side, jersey) -> fixed index.
# --------------------------------------------------------------------------- #


def _jersey_sort_key(jersey: str) -> tuple[int, Any]:
    return (0, int(jersey)) if jersey.isdigit() else (1, jersey)


class SlotTable:
    """Starters from the roster first (home, then away, by jersey); others on first appearance."""

    def __init__(self, detail: dict[str, Any]):
        self.slots: list[dict[str, Any]] = []
        self.by_key: dict[tuple[str, str], int] = {}
        self.teams = {team["side"]: team for team in detail["teams"]}
        self.roster: dict[tuple[str, str], dict[str, Any]] = {}
        self.warnings: list[str] = []
        for side in SIDES:
            team = self.teams.get(side, {"players": []})
            for player in team.get("players", []):
                if player.get("jersey"):
                    self.roster[(side, str(player["jersey"]))] = player
        for side in SIDES:
            starters = sorted(
                (jersey for (team_side, jersey), player in self.roster.items() if team_side == side and player.get("started")),
                key=_jersey_sort_key,
            )
            if len(starters) != 11:
                self.warnings.append(f"{side} roster lists {len(starters)} starters (expected 11); slots are assigned sequentially.")
            for jersey in starters:
                self._add(side, jersey, first_frame_index=None)

    def _add(self, side: str, jersey: str, first_frame_index: int | None) -> int:
        roster_entry = self.roster.get((side, jersey))
        team = self.teams.get(side, {})
        slot = len(self.slots)
        try:
            jersey_number = int(jersey)
        except ValueError:
            jersey_number = -1
            self.warnings.append(f"Non-numeric jersey {jersey!r} on {side}; stored as -1 in numeric columns.")
        self.slots.append(
            {
                "slot": slot,
                "team": side,
                "team_name": team.get("name", side.title()),
                "jersey": jersey_number,
                "jersey_str": jersey,
                "player_name": (roster_entry or {}).get("name") or f"#{jersey}",
                "starter": bool((roster_entry or {}).get("started")),
                "in_roster": roster_entry is not None,
                "roster_position": (roster_entry or {}).get("position"),
                "first_frame_index": first_frame_index,
                "last_frame_index": None,
            }
        )
        self.by_key[(side, jersey)] = slot
        if roster_entry is None:
            self.warnings.append(f"Tracking jersey {side} #{jersey} is not in the roster; given slot {slot}.")
        return slot

    def slot_for(self, side: str, jersey: str, frame_index: int) -> int:
        slot = self.by_key.get((side, jersey))
        if slot is None:
            slot = self._add(side, jersey, first_frame_index=frame_index)
        info = self.slots[slot]
        if info["first_frame_index"] is None:
            info["first_frame_index"] = frame_index
        info["last_frame_index"] = frame_index
        return slot


# --------------------------------------------------------------------------- #
# Growable [frames, slots] grid for the npz.
# --------------------------------------------------------------------------- #


class SlotGrid:
    def __init__(self, np: Any, capacity: int = 32):
        self.np = np
        self.capacity = capacity
        self.chunks: list[dict[str, Any]] = []
        self.current: dict[str, Any] | None = None
        self.used = 0

    def _new_chunk(self) -> dict[str, Any]:
        np = self.np
        return {
            "n": 0,
            "x": np.full((CHUNK_FRAMES, self.capacity), np.nan, dtype=np.float32),
            "y": np.full((CHUNK_FRAMES, self.capacity), np.nan, dtype=np.float32),
            "cam": np.full((CHUNK_FRAMES, self.capacity), -1, dtype=np.int8),
            "src": np.full((CHUNK_FRAMES, self.capacity), -1, dtype=np.int8),
            "pid": np.full((CHUNK_FRAMES, self.capacity), -1, dtype=np.int32),
        }

    def _grow(self, needed: int) -> None:
        np = self.np
        new_capacity = max(needed, self.capacity * 2)
        fills = {"x": np.nan, "y": np.nan, "cam": -1, "src": -1, "pid": -1}
        for chunk in self.chunks + ([self.current] if self.current else []):
            for key, fill in fills.items():
                old = chunk[key]
                grown = np.full((old.shape[0], new_capacity), fill, dtype=old.dtype)
                grown[:, : old.shape[1]] = old
                chunk[key] = grown
        self.capacity = new_capacity

    def next_frame(self) -> int:
        if self.current is None or self.current["n"] == CHUNK_FRAMES:
            if self.current is not None:
                self.chunks.append(self.current)
            self.current = self._new_chunk()
        row = self.current["n"]
        self.current["n"] += 1
        return row

    def set(self, row: int, slot: int, x: float, y: float, cam: int, src: int, pid: int) -> None:
        if slot >= self.capacity:
            self._grow(slot + 1)
        chunk = self.current
        chunk["x"][row, slot] = x
        chunk["y"][row, slot] = y
        chunk["cam"][row, slot] = cam
        chunk["src"][row, slot] = src
        chunk["pid"][row, slot] = pid
        self.used = max(self.used, slot + 1)

    def finish(self, n_slots: int) -> dict[str, Any]:
        np = self.np
        chunks = self.chunks + ([self.current] if self.current else [])
        n_slots = max(n_slots, 0)

        def join(key: str) -> Any:
            if not chunks:
                return np.zeros((0, n_slots), dtype=np.float32)
            return np.concatenate([chunk[key][: chunk["n"], :n_slots] for chunk in chunks], axis=0)

        x, y = join("x"), join("y")
        positions = np.ascontiguousarray(np.stack([x.T, y.T], axis=-1))
        del x, y
        result = {
            "positions": positions,
            "in_synthetic_cam": np.ascontiguousarray(join("cam").T),
            "pos_source": np.ascontiguousarray(join("src").T),
            "app_player_id": np.ascontiguousarray(join("pid").T),
        }
        self.chunks, self.current = [], None
        return result


# --------------------------------------------------------------------------- #
# Export.
# --------------------------------------------------------------------------- #


def _git_version() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"), "dirty": bool(status) if status is not None else None}


def _fmt_bytes(size: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{size} B"
        size /= 1024
    return f"{size:.1f} GB"


def _finite_or_nan(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else math.nan


def _in_range(frame: dict[str, Any], period: int | None, start_ms: float | None, end_ms: float | None) -> bool:
    if period is not None and frame["period"] != period:
        return False
    if start_ms is not None and frame["timeMs"] < start_ms:
        return False
    if end_ms is not None and frame["timeMs"] > end_ms:
        return False
    return True


def _past_range(frame: dict[str, Any], period: int | None, end_ms: float | None, seen_in_range: bool) -> bool:
    """Stop streaming once the requested range is behind us (stream order is chronological)."""
    if not seen_in_range:
        return False
    if period is not None and isinstance(frame["period"], int) and frame["period"] > period:
        return True
    if end_ms is not None and frame["timeMs"] > end_ms:
        return True
    return False


def export_match(
    match_id: str,
    *,
    data_dir: str | Path | None = None,
    period: int | None = None,
    start_ms: float | None = None,
    end_ms: float | None = None,
    write_csv: bool = False,
    out_root: str | Path | None = None,
    progress_every: int = 10000,
    log: Any = print,
) -> dict[str, Any]:
    np, pa, pq = _require_numeric_libs()
    started = time.perf_counter()
    dataset = Dataset(data_dir)
    stream = FrameStream(dataset)
    out_dir = Path(out_root) if out_root is not None else DEFAULT_EXPORT_ROOT
    out_dir = out_dir / str(match_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_suffix = ".partial"

    try:
        detail = dataset.match_detail(str(match_id))
        stream._reset(str(match_id))
        pitch = stream.pitch
        slots = SlotTable(detail)
        grid = SlotGrid(np)
        match_int = int(match_id)

        # Players table schema.
        dict_str = pa.dictionary(pa.int32(), pa.string())
        player_schema = pa.schema(
            [
                ("match_id", pa.int32()),
                ("frame_index", pa.int32()),
                ("frame_num", pa.int32()),
                ("period", pa.int8()),
                ("time_ms", pa.float64()),
                ("period_elapsed_s", pa.float64()),
                ("game_clock_s", pa.float64()),
                ("player_slot", pa.int16()),
                ("dup_rank", pa.int8()),
                ("team", dict_str),
                ("team_name", dict_str),
                ("jersey", pa.int16()),
                ("player_name", dict_str),
                ("starter", pa.bool_()),
                ("x", pa.float32()),
                ("y", pa.float32()),
                ("pos_source", dict_str),
                ("pff_real_cam_visibility", dict_str),
                ("in_synthetic_cam", pa.int8()),
                ("camera_held", pa.bool_()),
                ("app_player_id", pa.int32()),
                ("initial_app_player_id", pa.int32()),
            ]
        )
        frame_schema = pa.schema(
            [
                ("match_id", pa.int32()),
                ("frame_index", pa.int32()),
                ("frame_num", pa.int32()),
                ("period", pa.int8()),
                ("time_ms", pa.float64()),
                ("period_elapsed_s", pa.float64()),
                ("game_clock_s", pa.float64()),
                ("ball_x", pa.float32()),
                ("ball_y", pa.float32()),
                ("ball_tracked", pa.bool_()),
                ("ball_source", dict_str),
                ("camera_available", pa.bool_()),
                ("camera_held", pa.bool_()),
                ("camera_ball_x", pa.float32()),
                ("camera_ball_y", pa.float32()),
                ("cam_tip_x", pa.float64()),
                ("cam_tip_y", pa.float64()),
                ("cam_left_x", pa.float64()),
                ("cam_left_y", pa.float64()),
                ("cam_right_x", pa.float64()),
                ("cam_right_y", pa.float64()),
                ("n_players_home", pa.int8()),
                ("n_players_away", pa.int8()),
                ("n_in_view_home", pa.int8()),
                ("n_in_view_away", pa.int8()),
                ("n_unknown_home", pa.int8()),
                ("n_unknown_away", pa.int8()),
            ]
        )

        players_path = out_dir / (PLAYERS_PARQUET + tmp_suffix)
        frames_path = out_dir / (FRAMES_PARQUET + tmp_suffix)
        player_writer = pq.ParquetWriter(players_path, player_schema, compression="zstd")
        frame_writer = pq.ParquetWriter(frames_path, frame_schema, compression="zstd")
        csv_paths = (out_dir / (PLAYERS_CSV + tmp_suffix), out_dir / (FRAMES_CSV + tmp_suffix))
        csv_started = [False, False]

        visibility_codes: dict[str, int] = {}
        visibility_labels: list[str] = []

        # Per-chunk row buffers (numpy, preallocated).
        row_cap = CHUNK_FRAMES * 30

        def new_row_buffers() -> dict[str, Any]:
            return {
                "n": 0,
                "fpos": np.empty(row_cap, dtype=np.int32),
                "slot": np.empty(row_cap, dtype=np.int16),
                "x": np.empty(row_cap, dtype=np.float32),
                "y": np.empty(row_cap, dtype=np.float32),
                "src": np.empty(row_cap, dtype=np.int8),
                "vis": np.empty(row_cap, dtype=np.int32),
                "cam": np.empty(row_cap, dtype=np.int8),
                "pid": np.empty(row_cap, dtype=np.int32),
                "dup": np.empty(row_cap, dtype=np.int8),
            }

        frame_cols = {
            "frame_index": [], "frame_num": [], "period": [], "time_ms": [], "period_elapsed_s": [],
            "game_clock_s": [], "ball_x": [], "ball_y": [], "ball_tracked": [], "ball_source": [],
            "camera_available": [], "camera_held": [], "camera_ball_x": [], "camera_ball_y": [],
            "cam_tip_x": [], "cam_tip_y": [], "cam_left_x": [], "cam_left_y": [], "cam_right_x": [], "cam_right_y": [],
            "n_players_home": [], "n_players_away": [], "n_in_view_home": [], "n_in_view_away": [],
            "n_unknown_home": [], "n_unknown_away": [],
        }
        rows = new_row_buffers()

        # Whole-export per-frame arrays for the npz (python lists of scalars; small).
        npz_frame: dict[str, list[Any]] = {
            "frame_index": [], "frame_num": [], "time_ms": [], "period": [], "period_elapsed_s": [],
            "game_clock_s": [], "camera_held": [], "camera_available": [], "ball": [], "camera_triangle": [],
        }

        stats = {
            "frames_streamed": 0,
            "frames_exported": 0,
            "player_rows": 0,
            "rows_in_view": {"home": 0, "away": 0},
            "rows_out_of_view": {"home": 0, "away": 0},
            "rows_unknown": {"home": 0, "away": 0},
            "rows_unknown_no_camera": 0,
            "rows_unknown_no_position": 0,
            "rows_by_team": {"home": 0, "away": 0},
            "rows_by_visibility": {},
            "rows_by_pos_source": {label: 0 for label in POS_SOURCE_LABELS},
            "frames_by_ball_source": {"smoothed": 0, "raw": 0, "none": 0},
            "frames_camera_held": 0,
            "frames_no_camera": 0,
            "frames_raw_ball_list_ignored": 0,
            "duplicate_player_rows": 0,
            "repeated_timestamp_frames": 0,
            "time_decreases": 0,
        }
        # Re-entry bookkeeping over the WHOLE streamed prefix (as the app does), counted in range.
        # First appearance of every (side, jersey) in the WHOLE stream (match start), not the export range.
        initial: dict[tuple[str, str], dict[str, Any]] = {}
        inside_state: dict[tuple[str, str], bool] = {}
        has_entered: dict[tuple[str, str], bool] = {}
        entries_in_range: dict[int, int] = {}
        reentries_in_range: dict[int, int] = {}
        last_app_id: dict[tuple[str, str], int] = {}
        id_changes_in_range: dict[int, int] = {}
        rows_per_slot: dict[int, int] = {}
        positioned_rows_per_slot: dict[int, int] = {}
        in_view_rows_per_slot: dict[int, int] = {}

        def flush() -> None:
            nonlocal rows
            n_frames_chunk = len(frame_cols["frame_index"])
            if n_frames_chunk == 0:
                return
            n = rows["n"]
            fpos = rows["fpos"][:n]
            slot_arr = rows["slot"][:n]
            slot_team = np.array([0 if info["team"] == "home" else 1 for info in slots.slots], dtype=np.int32)
            slot_team_name = [info["team_name"] for info in slots.slots]
            team_name_labels = sorted(set(slot_team_name))
            slot_team_name_code = np.array([team_name_labels.index(name) for name in slot_team_name], dtype=np.int32)
            slot_jersey = np.array([info["jersey"] for info in slots.slots], dtype=np.int16)
            slot_name_code = np.arange(len(slots.slots), dtype=np.int32)
            slot_names = [info["player_name"] for info in slots.slots]
            slot_starter = np.array([info["starter"] for info in slots.slots], dtype=bool)
            slot_initial_id = np.array(
                [initial.get((info["team"], info["jersey_str"]), {}).get("app_player_id", -1) for info in slots.slots],
                dtype=np.int32,
            )

            def frame_col(name: str, dtype: Any, nullable_int: bool = False) -> Any:
                values = frame_cols[name]
                if nullable_int:
                    mask = np.array([value is None for value in values], dtype=bool)
                    data = np.array([0 if value is None else value for value in values], dtype=dtype)
                    return data, mask
                return np.array(values, dtype=dtype)

            frame_num, frame_num_mask = frame_col("frame_num", np.int32, True)
            period_arr, period_mask = frame_col("period", np.int8, True)
            frame_index = frame_col("frame_index", np.int32)
            time_ms = frame_col("time_ms", np.float64)
            elapsed = frame_col("period_elapsed_s", np.float64)
            clock = frame_col("game_clock_s", np.float64)
            held = frame_col("camera_held", bool)

            vis = rows["vis"][:n]
            cam = rows["cam"][:n]
            player_table = pa.table(
                {
                    "match_id": pa.array(np.full(n, match_int, dtype=np.int32)),
                    "frame_index": pa.array(frame_index[fpos]),
                    "frame_num": pa.array(frame_num[fpos], mask=frame_num_mask[fpos]),
                    "period": pa.array(period_arr[fpos], mask=period_mask[fpos]),
                    "time_ms": pa.array(time_ms[fpos]),
                    "period_elapsed_s": pa.array(elapsed[fpos]),
                    "game_clock_s": pa.array(clock[fpos]),
                    "player_slot": pa.array(slot_arr),
                    "dup_rank": pa.array(rows["dup"][:n]),
                    "team": pa.DictionaryArray.from_arrays(pa.array(slot_team[slot_arr]), pa.array(["home", "away"])),
                    "team_name": pa.DictionaryArray.from_arrays(pa.array(slot_team_name_code[slot_arr]), pa.array(team_name_labels)),
                    "jersey": pa.array(slot_jersey[slot_arr]),
                    "player_name": pa.DictionaryArray.from_arrays(pa.array(slot_name_code[slot_arr]), pa.array(slot_names)),
                    "starter": pa.array(slot_starter[slot_arr]),
                    "x": pa.array(rows["x"][:n]),
                    "y": pa.array(rows["y"][:n]),
                    "pos_source": pa.DictionaryArray.from_arrays(pa.array(rows["src"][:n].astype(np.int32)), pa.array(list(POS_SOURCE_LABELS))),
                    "pff_real_cam_visibility": pa.DictionaryArray.from_arrays(
                        pa.array(np.where(vis < 0, 0, vis), mask=vis < 0), pa.array(visibility_labels or [""], type=pa.string())
                    ),
                    "in_synthetic_cam": pa.array(cam, mask=cam < 0),
                    "camera_held": pa.array(held[fpos]),
                    "app_player_id": pa.array(rows["pid"][:n]),
                    "initial_app_player_id": pa.array(slot_initial_id[slot_arr], mask=slot_initial_id[slot_arr] < 0),
                },
                schema=player_schema,
            )
            player_writer.write_table(player_table)

            ball_src_labels = ["smoothed", "raw", "none"]
            frame_table = pa.table(
                {
                    "match_id": pa.array(np.full(n_frames_chunk, match_int, dtype=np.int32)),
                    "frame_index": pa.array(frame_index),
                    "frame_num": pa.array(frame_num, mask=frame_num_mask),
                    "period": pa.array(period_arr, mask=period_mask),
                    "time_ms": pa.array(time_ms),
                    "period_elapsed_s": pa.array(elapsed),
                    "game_clock_s": pa.array(clock),
                    "ball_x": pa.array(frame_col("ball_x", np.float32)),
                    "ball_y": pa.array(frame_col("ball_y", np.float32)),
                    "ball_tracked": pa.array(frame_col("ball_tracked", bool)),
                    "ball_source": pa.DictionaryArray.from_arrays(
                        pa.array(np.array([ball_src_labels.index(v) for v in frame_cols["ball_source"]], dtype=np.int32)),
                        pa.array(ball_src_labels),
                    ),
                    "camera_available": pa.array(frame_col("camera_available", bool)),
                    "camera_held": pa.array(held),
                    "camera_ball_x": pa.array(frame_col("camera_ball_x", np.float32)),
                    "camera_ball_y": pa.array(frame_col("camera_ball_y", np.float32)),
                    **{key: pa.array(frame_col(key, np.float64)) for key in ("cam_tip_x", "cam_tip_y", "cam_left_x", "cam_left_y", "cam_right_x", "cam_right_y")},
                    **{key: pa.array(frame_col(key, np.int8)) for key in ("n_players_home", "n_players_away", "n_in_view_home", "n_in_view_away", "n_unknown_home", "n_unknown_away")},
                },
                schema=frame_schema,
            )
            frame_writer.write_table(frame_table)

            if write_csv:
                for index, table in enumerate((player_table, frame_table)):
                    frame = table.to_pandas()
                    frame.to_csv(csv_paths[index], mode="a" if csv_started[index] else "w", header=not csv_started[index], index=False, lineterminator="\n")
                    csv_started[index] = True

            for values in frame_cols.values():
                values.clear()
            rows = new_row_buffers()

        seen_in_range = False
        previous_time: float | None = None
        last_progress = time.perf_counter()
        log(f"Exporting match {match_id} ({detail['teams'][0]['name']} vs {detail['teams'][1]['name']}), "
            f"range: period={period if period is not None else 'all'}, start_ms={start_ms}, end_ms={end_ms}")

        while True:
            row = stream._read_next_row()
            if row is END_OF_STREAM:
                break
            frame = stream._ingest_row(row)
            stats["frames_streamed"] += 1
            frame_index = frame["frameIndex"]

            # The exact triangle the app's _assign_player_ids used for this frame.
            camera_ball = stream.latest_ball
            triangle = _camera_triangle(camera_ball, pitch) if camera_ball is not None else None
            held = frame["ball"] is None and camera_ball is not None

            in_range = _in_range(frame, period, start_ms, end_ms)
            if not in_range and _past_range(frame, period, end_ms, seen_in_range):
                break

            side_sources = {side: position_sources(row.get(f"{side}PlayersSmoothed"), row.get(f"{side}Players")) for side in SIDES}
            frame_counts = {"players": {"home": 0, "away": 0}, "in": {"home": 0, "away": 0}, "unknown": {"home": 0, "away": 0}}
            if in_range:
                seen_in_range = True
                grid_row = grid.next_frame()
                fpos = len(frame_cols["frame_index"])
            seen_slots: dict[int, int] = {}

            for side in SIDES:
                players = frame[f"{side}Players"]
                sources = side_sources[side]
                if len(sources) != len(players):  # pragma: no cover - would mean the mirror is wrong
                    raise DataError(f"Frame {frame_index}: position-source labelling disagrees with the app's player list.")
                for player, source in zip(players, sources):
                    slot = slots.slot_for(side, player["jersey"], frame_index) if in_range else slots.by_key.get((side, player["jersey"]))
                    position = player["position"]
                    if position is not None and triangle is not None:
                        inside = _point_in_triangle(position, triangle)
                        cam = 1 if inside else 0
                    else:
                        inside = None
                        cam = -1
                    # Re-entry bookkeeping mirrors _assign_player_ids (state persists over the whole stream).
                    key = (side, player["jersey"])
                    if key not in initial:
                        initial[key] = {
                            "app_player_id": player["playerId"],
                            "frame_index": frame_index,
                            "time_ms": frame["timeMs"],
                            "period": frame["period"],
                            "x": position["x"] if position is not None else None,
                            "y": position["y"] if position is not None else None,
                            "pos_source": POS_SOURCE_LABELS[source],
                            "in_synthetic_cam": cam if cam >= 0 else None,
                            "pff_real_cam_visibility": player.get("visibility"),
                        }
                    if inside is True and not inside_state.get(key, False):
                        if in_range:
                            entries_in_range[slot] = entries_in_range.get(slot, 0) + 1
                            if has_entered.get(key, False):
                                reentries_in_range[slot] = reentries_in_range.get(slot, 0) + 1
                        has_entered[key] = True
                    if inside is not None:
                        inside_state[key] = inside
                    previous_id = last_app_id.get(key)
                    if previous_id is not None and previous_id != player["playerId"] and in_range:
                        id_changes_in_range[slot] = id_changes_in_range.get(slot, 0) + 1
                    last_app_id[key] = player["playerId"]
                    if not in_range:
                        continue

                    dup_rank = seen_slots.get(slot, 0)
                    duplicate = dup_rank > 0
                    if duplicate:
                        stats["duplicate_player_rows"] += 1
                    seen_slots[slot] = dup_rank + 1
                    visibility = player.get("visibility")
                    if isinstance(visibility, str):
                        vis_code = visibility_codes.get(visibility)
                        if vis_code is None:
                            vis_code = visibility_codes[visibility] = len(visibility_labels)
                            visibility_labels.append(visibility)
                    else:
                        vis_code = -1
                    x = position["x"] if position is not None else math.nan
                    y = position["y"] if position is not None else math.nan
                    n = rows["n"]
                    if n == row_cap:  # pragma: no cover - >30 players per frame on average
                        raise DataError("Too many player rows in one chunk.")
                    rows["fpos"][n] = fpos
                    rows["slot"][n] = slot
                    rows["x"][n] = x
                    rows["y"][n] = y
                    rows["src"][n] = source
                    rows["vis"][n] = vis_code
                    rows["cam"][n] = cam
                    rows["pid"][n] = player["playerId"]
                    rows["dup"][n] = min(dup_rank, 127)
                    rows["n"] = n + 1
                    if not duplicate:  # the npz grid keeps the first row for a slot
                        grid.set(grid_row, slot, x, y, cam, source, player["playerId"])

                    stats["player_rows"] += 1
                    stats["rows_by_team"][side] += 1
                    stats["rows_by_pos_source"][POS_SOURCE_LABELS[source]] += 1
                    vis_label = visibility if isinstance(visibility, str) else "(missing)"
                    stats["rows_by_visibility"][vis_label] = stats["rows_by_visibility"].get(vis_label, 0) + 1
                    rows_per_slot[slot] = rows_per_slot.get(slot, 0) + 1
                    frame_counts["players"][side] += 1
                    if position is not None:
                        positioned_rows_per_slot[slot] = positioned_rows_per_slot.get(slot, 0) + 1
                    if cam == 1:
                        stats["rows_in_view"][side] += 1
                        frame_counts["in"][side] += 1
                        in_view_rows_per_slot[slot] = in_view_rows_per_slot.get(slot, 0) + 1
                    elif cam == 0:
                        stats["rows_out_of_view"][side] += 1
                    else:
                        stats["rows_unknown"][side] += 1
                        frame_counts["unknown"][side] += 1
                        if triangle is None:
                            stats["rows_unknown_no_camera"] += 1
                        else:
                            stats["rows_unknown_no_position"] += 1

            if in_range:
                stats["frames_exported"] += 1
                b_source = ball_source(row)
                stats["frames_by_ball_source"][b_source] += 1
                if b_source == "none" and _raw_ball_list_has_point(row):
                    stats["frames_raw_ball_list_ignored"] += 1
                if held:
                    stats["frames_camera_held"] += 1
                if triangle is None:
                    stats["frames_no_camera"] += 1
                if previous_time is not None:
                    if frame["timeMs"] == previous_time:
                        stats["repeated_timestamp_frames"] += 1
                    elif frame["timeMs"] < previous_time:
                        stats["time_decreases"] += 1
                previous_time = frame["timeMs"]

                ball = frame["ball"]
                period_value = frame["period"] if isinstance(frame["period"], int) and not isinstance(frame["period"], bool) else None
                frame_num_value = frame["frameNum"] if isinstance(frame["frameNum"], int) and not isinstance(frame["frameNum"], bool) else None
                tri = triangle if triangle is not None else ({"x": math.nan, "y": math.nan},) * 3
                values = {
                    "frame_index": frame_index,
                    "frame_num": frame_num_value,
                    "period": period_value,
                    "time_ms": frame["timeMs"],
                    "period_elapsed_s": _finite_or_nan(frame["periodElapsedTime"]),
                    "game_clock_s": _finite_or_nan(frame["periodGameClockTime"]),
                    "ball_x": ball["x"] if ball else math.nan,
                    "ball_y": ball["y"] if ball else math.nan,
                    "ball_tracked": ball is not None,
                    "ball_source": b_source,
                    "camera_available": triangle is not None,
                    "camera_held": held,
                    "camera_ball_x": camera_ball["x"] if camera_ball else math.nan,
                    "camera_ball_y": camera_ball["y"] if camera_ball else math.nan,
                    "cam_tip_x": tri[0]["x"], "cam_tip_y": tri[0]["y"],
                    "cam_left_x": tri[1]["x"], "cam_left_y": tri[1]["y"],
                    "cam_right_x": tri[2]["x"], "cam_right_y": tri[2]["y"],
                    "n_players_home": frame_counts["players"]["home"],
                    "n_players_away": frame_counts["players"]["away"],
                    "n_in_view_home": frame_counts["in"]["home"],
                    "n_in_view_away": frame_counts["in"]["away"],
                    "n_unknown_home": frame_counts["unknown"]["home"],
                    "n_unknown_away": frame_counts["unknown"]["away"],
                }
                for key, value in values.items():
                    frame_cols[key].append(value)
                npz_frame["frame_index"].append(frame_index)
                npz_frame["frame_num"].append(-1 if frame_num_value is None else frame_num_value)
                npz_frame["time_ms"].append(frame["timeMs"])
                npz_frame["period"].append(-1 if period_value is None else period_value)
                npz_frame["period_elapsed_s"].append(values["period_elapsed_s"])
                npz_frame["game_clock_s"].append(values["game_clock_s"])
                npz_frame["camera_held"].append(held)
                npz_frame["camera_available"].append(triangle is not None)
                npz_frame["ball"].append((values["ball_x"], values["ball_y"]))
                npz_frame["camera_triangle"].append(tuple((corner["x"], corner["y"]) for corner in tri))
                if len(frame_cols["frame_index"]) >= CHUNK_FRAMES:
                    flush()

            if progress_every and stats["frames_streamed"] % progress_every == 0:
                now = time.perf_counter()
                elapsed = now - started
                log(f"  streamed {stats['frames_streamed']:>7} frames, exported {stats['frames_exported']:>7} "
                    f"(period {frame['period']}, video {frame['timeMs'] / 1000:8.1f} s) "
                    f"{elapsed:6.1f} s elapsed, {progress_every / max(now - last_progress, 1e-9):6.0f} frames/s")
                last_progress = now

        flush()
        player_writer.close()
        frame_writer.close()

        if stats["frames_exported"] == 0:
            raise DataError("No tracking frames fall inside the requested range; nothing was exported.", code="empty_range")

        n_slots = len(slots.slots)
        arrays = grid.finish(n_slots)
        slot_info = slots.slots
        for info in slot_info:
            slot = info["slot"]
            info["rows"] = rows_per_slot.get(slot, 0)
            info["rows_with_position"] = positioned_rows_per_slot.get(slot, 0)
            info["rows_in_synthetic_cam"] = in_view_rows_per_slot.get(slot, 0)
            info["camera_entries"] = entries_in_range.get(slot, 0)
            info["camera_reentries"] = reentries_in_range.get(slot, 0)
            first = initial.get((info["team"], info["jersey_str"]))
            info["initial"] = first  # None if never tracked
            info["app_id_changes"] = id_changes_in_range.get(slot, 0)
        npz_path = out_dir / (ARRAYS_NPZ + tmp_suffix)
        with npz_path.open("wb") as handle:
            np.savez_compressed(
                handle,
                positions=arrays["positions"],
                in_synthetic_cam=arrays["in_synthetic_cam"],
                pos_source=arrays["pos_source"],
                app_player_id=arrays["app_player_id"],
                frame_index=np.array(npz_frame["frame_index"], dtype=np.int32),
                frame_num=np.array(npz_frame["frame_num"], dtype=np.int32),
                time_ms=np.array(npz_frame["time_ms"], dtype=np.float64),
                period=np.array(npz_frame["period"], dtype=np.int8),
                period_elapsed_s=np.array(npz_frame["period_elapsed_s"], dtype=np.float64),
                game_clock_s=np.array(npz_frame["game_clock_s"], dtype=np.float64),
                camera_held=np.array(npz_frame["camera_held"], dtype=bool),
                camera_available=np.array(npz_frame["camera_available"], dtype=bool),
                ball=np.array(npz_frame["ball"], dtype=np.float32).reshape(-1, 2),
                camera_triangle=np.array(npz_frame["camera_triangle"], dtype=np.float64).reshape(-1, 3, 2),
                slot_team=np.array([info["team"] for info in slot_info], dtype="<U4"),
                slot_team_name=np.array([info["team_name"] for info in slot_info], dtype=str),
                slot_jersey=np.array([info["jersey"] for info in slot_info], dtype=np.int16),
                slot_player_name=np.array([info["player_name"] for info in slot_info], dtype=str),
                slot_starter=np.array([info["starter"] for info in slot_info], dtype=bool),
                slot_initial_app_player_id=np.array(
                    [info["initial"]["app_player_id"] if info["initial"] else -1 for info in slot_info], dtype=np.int32
                ),
                slot_initial_frame_index=np.array(
                    [info["initial"]["frame_index"] if info["initial"] else -1 for info in slot_info], dtype=np.int32
                ),
                slot_initial_position=np.array(
                    [
                        (
                            info["initial"]["x"] if info["initial"] and info["initial"]["x"] is not None else np.nan,
                            info["initial"]["y"] if info["initial"] and info["initial"]["y"] is not None else np.nan,
                        )
                        for info in slot_info
                    ],
                    dtype=np.float32,
                ).reshape(-1, 2),
                pos_source_labels=np.array(POS_SOURCE_LABELS),
            )
        del arrays, npz_frame

        # Atomically publish the finished files.
        final_paths = {}
        for partial, final_name in (
            (players_path, PLAYERS_PARQUET),
            (frames_path, FRAMES_PARQUET),
            (npz_path, ARRAYS_NPZ),
        ):
            target = out_dir / final_name
            partial.replace(target)
            final_paths[final_name] = target
        for index, final_name in enumerate((PLAYERS_CSV, FRAMES_CSV)):
            target = out_dir / final_name
            if write_csv and csv_started[index]:
                csv_paths[index].replace(target)
                final_paths[final_name] = target
            elif target.exists():
                target.unlink()  # never leave a CSV from an older range next to new files

        initial_path = out_dir / INITIAL_CSV
        _write_initial_csv(initial_path, slot_info, match_int)
        final_paths[INITIAL_CSV] = initial_path

        runtime = time.perf_counter() - started
        first_index, last_index = slot_frame_bounds(final_paths, np)
        summary = _summary(stats, slot_info, detail)
        meta = {
            "tool": {"name": TOOL_NAME, "version": TOOL_VERSION, **_git_version(), "python": sys.version.split()[0]},
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runtime_s": round(runtime, 2),
            "match": {
                "match_id": match_int,
                "date": detail.get("date"),
                "stadium": detail.get("stadium"),
                "home": detail["teams"][0]["name"],
                "away": detail["teams"][1]["name"],
                "home_team_start_left": detail.get("homeTeamStartLeft"),
                "metadata_fps": _metadata_fps(dataset, str(match_id)),
            },
            "range": {"period": period, "start_ms": start_ms, "end_ms": end_ms,
                      "first_frame_index": first_index, "last_frame_index": last_index},
            "data_dir": str(dataset.data_dir),
            "pitch": {"length_m": pitch["length"], "width_m": pitch["width"]},
            "coordinates": {
                "units": "metres",
                "origin": "pitch centre",
                "x": "along the touchlines (pitch length), left to right; -length/2 .. +length/2",
                "y": "along the end lines (pitch width), bottom to top; -width/2 .. +width/2",
                "positions_used": "PFF homePlayersSmoothed/awayPlayersSmoothed (raw homePlayers/awayPlayers only where the app falls back); see pos_source",
                "out_of_bounds": "not clamped",
            },
            "synthetic_camera": {
                "meaning": "The app's simulated camera triangle; NOT PFF's real broadcast camera.",
                "tip": {"x": 0.0, "y": -pitch["width"] / 2 - CAMERA_TIP_OFFSET},
                "field_of_view_deg": math.degrees(2 * CAMERA_HALF_ANGLE),
                "aimed_at": "the frame's ball (ballsSmoothed); during a ball gap the last tracked ball is held (camera_held)",
                "boundary": "points on an edge (within 1e-8) count as inside, as in the app",
                "in_synthetic_cam": {"1": "inside", "0": "outside", "missing / -1": "unknown: no ball seen yet, or no player position"},
            },
            "pff_real_cam_visibility": "PFF's own per-player flag about the REAL broadcast video (VISIBLE / ESTIMATED / ...). Unrelated to the synthetic camera.",
            "slots": slot_info,
            "summary": summary,
            "warnings": slots.warnings,
            "files": {},
        }
        meta_path = out_dir / META_JSON
        for name, path in final_paths.items():
            meta["files"][name] = path.stat().st_size
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        meta["files"][META_JSON] = meta_path.stat().st_size

        log(f"Done in {runtime:.1f} s: {stats['frames_exported']} frames, {n_slots} slots, {stats['player_rows']} player rows.")
        for name, size in meta["files"].items():
            log(f"  {out_dir / name}  {_fmt_bytes(size)}")
        for warning in slots.warnings:
            log(f"  warning: {warning}")
        meta["out_dir"] = str(out_dir)
        return meta
    finally:
        stream.close()
        dataset.close()
        for leftover in out_dir.glob(f"*{tmp_suffix}"):
            try:
                leftover.unlink()
            except OSError:
                pass


INITIAL_COLUMNS = [
    "match_id", "player_slot", "team", "team_name", "jersey", "player_name", "starter",
    "initial_app_player_id", "initial_frame_index", "initial_time_ms", "initial_period",
    "initial_x", "initial_y", "initial_pos_source", "initial_in_synthetic_cam", "initial_pff_real_cam_visibility",
]


def _write_initial_csv(path: Path, slot_info: list[dict[str, Any]], match_id: int) -> None:
    """One row per slot: the app's ID and position at the player's first appearance in the match."""
    import csv

    def cell(value: Any) -> Any:
        return "" if value is None else value

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(INITIAL_COLUMNS)
        for info in slot_info:
            first = info.get("initial") or {}
            writer.writerow(
                [
                    match_id, info["slot"], info["team"], info["team_name"], info["jersey"], info["player_name"],
                    info["starter"], cell(first.get("app_player_id")), cell(first.get("frame_index")),
                    cell(first.get("time_ms")), cell(first.get("period")), cell(first.get("x")), cell(first.get("y")),
                    cell(first.get("pos_source")), cell(first.get("in_synthetic_cam")),
                    cell(first.get("pff_real_cam_visibility")),
                ]
            )


def slot_frame_bounds(final_paths: dict[str, Path], np: Any) -> tuple[int, int]:
    with np.load(final_paths[ARRAYS_NPZ]) as data:
        frame_index = data["frame_index"]
        return int(frame_index[0]), int(frame_index[-1])


def _metadata_fps(dataset: Dataset, match_id: str) -> float | None:
    try:
        metadata = Dataset._metadata_object(dataset._read_json(f"Metadata/{match_id}.json"), match_id)
    except DataError:
        return None
    fps = metadata.get("fps")
    return float(fps) if isinstance(fps, (int, float)) else None


def _pct(part: int, whole: int) -> float | None:
    return round(100.0 * part / whole, 2) if whole else None


def _summary(stats: dict[str, Any], slot_info: list[dict[str, Any]], detail: dict[str, Any]) -> dict[str, Any]:
    teams = {"home": detail["teams"][0]["name"], "away": detail["teams"][1]["name"]}
    per_team = {}
    for side in SIDES:
        total = stats["rows_by_team"][side]
        per_team[side] = {
            "team_name": teams[side],
            "player_rows": total,
            "pct_in_view": _pct(stats["rows_in_view"][side], total),
            "pct_out_of_view": _pct(stats["rows_out_of_view"][side], total),
            "pct_unknown": _pct(stats["rows_unknown"][side], total),
        }
    total_rows = stats["player_rows"]
    return {
        **stats,
        "per_team": per_team,
        "pct_unknown": _pct(stats["rows_unknown"]["home"] + stats["rows_unknown"]["away"], total_rows),
        "pct_estimated": _pct(stats["rows_by_visibility"].get("ESTIMATED", 0), total_rows),
        "pct_frames_camera_held": _pct(stats["frames_camera_held"], stats["frames_exported"]),
        "n_slots": len(slot_info),
        "n_starter_slots": sum(1 for info in slot_info if info["starter"]),
        "camera_reentries_total": sum(info["camera_reentries"] for info in slot_info),
        "app_id_changes_total": sum(info["app_id_changes"] for info in slot_info),
        "reentries_match_app_id_changes": all(info["camera_reentries"] == info["app_id_changes"] for info in slot_info),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the synthetic-camera flag and position for every frame and player of one match.")
    parser.add_argument("--match", required=True, help="Numeric match ID, e.g. 3812.")
    parser.add_argument("--data-dir", help="Dataset folder or its parent (default: SOCCER_DATA_DIR or the bundled folder).")
    parser.add_argument("--period", default="all", help="1, 2 (or 3/4 for extra time), or 'all' (default).")
    parser.add_argument("--start-ms", type=float, help="Only frames with videoTimeMs >= this.")
    parser.add_argument("--end-ms", type=float, help="Only frames with videoTimeMs <= this.")
    parser.add_argument("--csv", action="store_true", help="Also write players.csv / frames.csv (use for small ranges).")
    parser.add_argument("--out-dir", help="Export root (default: exports/ in the project). Files go to <out-dir>/<match>/.")
    args = parser.parse_args(argv)

    if args.period == "all":
        period = None
    else:
        try:
            period = int(args.period)
        except ValueError:
            parser.error("--period must be an integer or 'all'.")
    try:
        export_match(
            args.match,
            data_dir=args.data_dir,
            period=period,
            start_ms=args.start_ms,
            end_ms=args.end_ms,
            write_csv=args.csv,
            out_root=args.out_dir,
        )
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
