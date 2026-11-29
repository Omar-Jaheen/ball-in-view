"""Read match metadata and stream only the selected BZip2 tracking file."""

from __future__ import annotations

import bz2
import json
import math
import os
import re
import zipfile
from collections import deque
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "World Cup 2022 Data"
MATCH_ID_RE = re.compile(r"^\d{1,12}$")
MAX_FRAME_LIMIT = 1200
FRAME_CACHE_SIZE = 6000
CAMERA_HALF_ANGLE = math.pi / 6
CAMERA_TIP_OFFSET = 0.25
PLAYER_ENTRY_GLOW_MS = 3000
END_OF_STREAM = object()  # returned by FrameStream._read_next_row at EOF (a JSON line may be null)


class DataError(Exception):
    """Expected data-path, availability, or format error."""

    def __init__(self, message: str, *, status: int = 422, code: str = "data_error"):
        super().__init__(message)
        self.status = status
        self.code = code


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _point(source: Any) -> dict[str, float] | None:
    if not isinstance(source, dict) or not _finite_number(source.get("x")) or not _finite_number(source.get("y")):
        return None
    return {"x": float(source["x"]), "y": float(source["y"])}


def _raw_ball(source: Any) -> dict[str, float] | None:
    """PFF's raw ``balls`` field is a list of candidate points; use the first valid one.

    A single point object is still accepted. ``None`` when no candidate has finite x and y.
    """
    if isinstance(source, list):
        for candidate in source:
            point = _point(candidate)
            if point is not None:
                return point
        return None
    return _point(source)


class Dataset:
    """Resolve the extracted dataset first, then the supplied split ZIP files."""

    def __init__(self, data_path: str | Path | None = None):
        configured = data_path if data_path is not None else os.environ.get("SOCCER_DATA_DIR")
        candidate = Path(configured).expanduser() if configured else DEFAULT_DATA_PATH
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        candidate = candidate.resolve()

        if candidate.name == "FIFA World Cup 2022":
            self.data_dir = candidate
            self.archive_dirs = [candidate.parent]
        elif (candidate / "FIFA World Cup 2022").is_dir():
            self.data_dir = candidate / "FIFA World Cup 2022"
            self.archive_dirs = [candidate]
        elif (candidate / "Metadata").is_dir() or (candidate / "Tracking Data").is_dir():
            self.data_dir = candidate
            self.archive_dirs = [candidate.parent, candidate]
        else:
            # Archive-only configurations use a parent folder containing the
            # three supplied ZIPs; the expected extracted path may not exist.
            self.data_dir = candidate / "FIFA World Cup 2022"
            self.archive_dirs = [candidate]

        self._zip_handles: list[zipfile.ZipFile] = []
        self._archive_entries: dict[str, tuple[zipfile.ZipFile, str]] | None = None

    def close(self) -> None:
        for handle in self._zip_handles:
            handle.close()
        self._zip_handles.clear()
        self._archive_entries = None

    def _index_archives(self) -> dict[str, tuple[zipfile.ZipFile, str]]:
        if self._archive_entries is not None:
            return self._archive_entries

        entries: dict[str, tuple[zipfile.ZipFile, str]] = {}
        seen_archives: set[Path] = set()
        for folder in self.archive_dirs:
            if not folder.is_dir():
                continue
            for archive_path in sorted(folder.glob("*.zip")):
                resolved = archive_path.resolve()
                if resolved in seen_archives:
                    continue
                seen_archives.add(resolved)
                try:
                    archive = zipfile.ZipFile(archive_path)
                except (OSError, zipfile.BadZipFile):
                    continue
                self._zip_handles.append(archive)
                for member in archive.namelist():
                    normalized = member.replace("\\", "/").lstrip("/")
                    parts = PurePosixPath(normalized).parts
                    if "FIFA World Cup 2022" in parts:
                        normalized = "/".join(parts[parts.index("FIFA World Cup 2022") + 1 :])
                    if normalized and normalized not in entries:
                        entries[normalized] = (archive, member)
        self._archive_entries = entries
        return entries

    def _extracted_path(self, relative_path: str) -> Path:
        return self.data_dir.joinpath(*PurePosixPath(relative_path).parts)

    def has_file(self, relative_path: str) -> bool:
        if self._extracted_path(relative_path).is_file():
            return True
        return relative_path in self._index_archives()

    def _open_binary(self, relative_path: str) -> BinaryIO:
        extracted = self._extracted_path(relative_path)
        if extracted.is_file():
            return extracted.open("rb")
        found = self._index_archives().get(relative_path)
        if found is not None:
            archive, member = found
            try:
                return archive.open(member, "r")
            except (OSError, KeyError, zipfile.BadZipFile) as exc:
                raise DataError(
                    f"Could not read {relative_path} from a supplied ZIP archive: {exc}",
                    status=422,
                    code="archive_read_error",
                ) from exc
        raise DataError(
            f"Missing data file: {relative_path}. Check SOCCER_DATA_DIR and confirm the dataset is extracted or the ZIP archives are present.",
            status=404,
            code="missing_data",
        )

    def _read_json(self, relative_path: str) -> Any:
        try:
            with self._open_binary(relative_path) as source:
                return json.load(source)
        except DataError:
            raise
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DataError(f"Could not parse {relative_path}: {exc}", code="invalid_json") from exc

    @staticmethod
    def _metadata_object(value: Any, relative_path: str) -> dict[str, Any]:
        if isinstance(value, list) and value:
            value = value[0]
        if not isinstance(value, dict):
            raise DataError(f"Metadata in {relative_path} must be a JSON object or a one-item array.", code="invalid_metadata")
        return value

    def _match_ids(self) -> list[str]:
        ids: set[str] = set()
        metadata_dir = self.data_dir / "Metadata"
        if metadata_dir.is_dir():
            ids.update(
                path.stem
                for path in metadata_dir.glob("*.json")
                if MATCH_ID_RE.fullmatch(path.stem)
            )
        for relative in self._index_archives():
            parts = PurePosixPath(relative).parts
            if len(parts) == 2 and parts[0] == "Metadata" and parts[1].endswith(".json"):
                match_id = parts[1][:-5]
                if MATCH_ID_RE.fullmatch(match_id):
                    ids.add(match_id)
        return sorted(ids, key=lambda value: int(value))

    @staticmethod
    def _pitch(metadata: dict[str, Any]) -> dict[str, float] | None:
        pitches = metadata.get("stadium", {}).get("pitches") if isinstance(metadata.get("stadium"), dict) else None
        if not isinstance(pitches, list):
            return None
        for pitch in pitches:
            if isinstance(pitch, dict):
                length, width = pitch.get("length"), pitch.get("width")
                if _finite_number(length) and _finite_number(width) and length > 0 and width > 0:
                    return {"length": float(length), "width": float(width)}
        return None

    @staticmethod
    def _time_bounds(metadata: dict[str, Any]) -> tuple[float | None, float | None]:
        starts = [
            value for key, value in metadata.items()
            if re.fullmatch(r"startPeriod\d+", key) and _finite_number(value)
        ]
        ends = [
            value for key, value in metadata.items()
            if re.fullmatch(r"endPeriod\d+", key) and _finite_number(value)
        ]
        return (float(min(starts)) if starts else None, float(max(ends)) if ends else None)

    def list_matches(self) -> list[dict[str, Any]]:
        matches: list[dict[str, Any]] = []
        for match_id in self._match_ids():
            relative = f"Metadata/{match_id}.json"
            metadata = self._metadata_object(self._read_json(relative), relative)
            home = metadata.get("homeTeam") or {}
            away = metadata.get("awayTeam") or {}
            start_ms, end_ms = self._time_bounds(metadata)
            matches.append(
                {
                    "id": match_id,
                    "date": metadata.get("date"),
                    "homeTeam": home.get("name", "Home"),
                    "awayTeam": away.get("name", "Away"),
                    "homeShortName": home.get("shortName", ""),
                    "awayShortName": away.get("shortName", ""),
                    "trackingAvailable": self.has_file(f"Tracking Data/{match_id}.jsonl.bz2"),
                    "pitchAvailable": self._pitch(metadata) is not None,
                    "timelineStartMs": start_ms * 1000 if start_ms is not None else None,
                    "timelineEndMs": end_ms * 1000 if end_ms is not None else None,
                }
            )
        return matches

    def match_detail(self, match_id: str) -> dict[str, Any]:
        self._validate_match_id(match_id)
        relative = f"Metadata/{match_id}.json"
        metadata = self._metadata_object(self._read_json(relative), relative)
        home, away = metadata.get("homeTeam") or {}, metadata.get("awayTeam") or {}
        pitch = self._pitch(metadata)
        if pitch is None:
            raise DataError(
                f"Match {match_id} has no valid pitch length and width in its metadata; the field scale cannot be verified.",
                code="missing_pitch",
            )
        start, end = self._time_bounds(metadata)
        roster_path = f"Rosters/{match_id}.json"
        roster = self._read_json(roster_path) if self.has_file(roster_path) else []
        if not isinstance(roster, list):
            raise DataError(f"Roster in {roster_path} must be a JSON array.", code="invalid_roster")

        teams: list[dict[str, Any]] = []
        for side, team, kit in (
            ("home", home, metadata.get("homeTeamKit") or {}),
            ("away", away, metadata.get("awayTeamKit") or {}),
        ):
            color = kit.get("primaryColor")
            text_color = kit.get("primaryTextColor")
            if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
                color = None
            if not isinstance(text_color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", text_color):
                text_color = None
            teams.append(
                {
                    "side": side,
                    "id": str(team.get("id", "")),
                    "name": team.get("name", side.title()),
                    "shortName": team.get("shortName", ""),
                    "kitColor": color,
                    "kitTextColor": text_color,
                }
            )

        players_by_team: dict[str, list[dict[str, Any]]] = {team["id"]: [] for team in teams}
        for entry in roster:
            if not isinstance(entry, dict):
                continue
            player, team = entry.get("player") or {}, entry.get("team") or {}
            team_id = str(team.get("id", ""))
            if team_id not in players_by_team:
                continue
            jersey = str(entry.get("shirtNumber", ""))
            players_by_team[team_id].append(
                {
                    "jersey": jersey,
                    "name": player.get("nickname") or player.get("name") or f"#{jersey}",
                    "position": entry.get("positionGroupType"),
                    "started": bool(entry.get("started")),
                }
            )
        for team in teams:
            team["players"] = players_by_team.get(team["id"], [])

        tracking_path = f"Tracking Data/{match_id}.jsonl.bz2"
        event_path = f"Event Data/{match_id}.json"
        return {
            "id": match_id,
            "date": metadata.get("date"),
            "stadium": (metadata.get("stadium") or {}).get("name"),
            "teams": teams,
            "pitch": pitch,
            "homeTeamStartLeft": metadata.get("homeTeamStartLeft"),
            "timelineStartMs": start * 1000 if start is not None else None,
            "timelineEndMs": end * 1000 if end is not None else None,
            "trackingAvailable": self.has_file(tracking_path),
            "eventsAvailable": self.has_file(event_path),
        }

    @staticmethod
    def _validate_match_id(match_id: str) -> None:
        if not MATCH_ID_RE.fullmatch(match_id):
            raise DataError("Match ID must be numeric.", status=400, code="invalid_match_id")

    def open_tracking(self, match_id: str) -> "OwnedBZip2Reader":
        self._validate_match_id(match_id)
        relative = f"Tracking Data/{match_id}.jsonl.bz2"
        compressed = self._open_binary(relative)
        try:
            return OwnedBZip2Reader(compressed)
        except (OSError, EOFError, ValueError) as exc:
            compressed.close()
            raise DataError(f"Tracking data for match {match_id} is not valid BZip2: {exc}", code="invalid_bzip2") from exc

    def event_markers(self, match_id: str) -> list[dict[str, Any]]:
        self._validate_match_id(match_id)
        relative = f"Event Data/{match_id}.json"
        source = self._read_json(relative)
        if not isinstance(source, list):
            raise DataError(f"Events in {relative} must be a JSON array.", code="invalid_events")
        markers: list[dict[str, Any]] = []
        important = {"OUT", "SUB", "END", "FIRSTKICKOFF", "SECONDKICKOFF", "GOAL", "PENALTY"}
        for event in source:
            if not isinstance(event, dict):
                continue
            game = event.get("gameEvents") or {}
            possession = event.get("possessionEvents") or {}
            kind = game.get("gameEventType")
            # startTime is the event field verified against videoTimeMs in the
            # supplied tracking stream. Avoid eventTime, which can differ.
            time_seconds = event.get("startTime")
            if not _finite_number(time_seconds):
                continue
            shot_outcome = possession.get("shotOutcomeType")
            if kind not in important and not shot_outcome:
                continue
            label = str(kind or "SHOT")
            if shot_outcome:
                label = f"SHOT · {shot_outcome}"
            markers.append(
                {
                    "timeMs": float(time_seconds) * 1000,
                    "period": game.get("period"),
                    "label": label,
                    "team": game.get("teamName"),
                    "player": game.get("playerName"),
                }
            )
        markers.sort(key=lambda marker: marker["timeMs"])
        return markers


class OwnedBZip2Reader:
    """Keep ownership of the underlying file/ZIP member as well as the decoder."""

    def __init__(self, source: BinaryIO):
        self.source = source
        self.decoder = bz2.BZ2File(source, "rb")

    def readline(self) -> bytes:
        return self.decoder.readline()

    def close(self) -> None:
        try:
            self.decoder.close()
        finally:
            self.source.close()


def _player_rows(
    smoothed: Any,
    raw: Any,
    roster_by_jersey: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    smooth_rows = smoothed if isinstance(smoothed, list) else []
    raw_rows = raw if isinstance(raw, list) else []
    raw_by_jersey = {
        str(row.get("jerseyNum")): row
        for row in raw_rows
        if isinstance(row, dict) and row.get("jerseyNum") is not None
    }
    players: list[dict[str, Any]] = []
    for row in smooth_rows or raw_rows:
        if not isinstance(row, dict):
            continue
        jersey = str(row.get("jerseyNum", ""))
        position = _point(row)
        if position is None:
            position = _point(raw_by_jersey.get(jersey))
        roster_entry = roster_by_jersey.get(jersey, {})
        players.append(
            {
                "jersey": jersey,
                "name": roster_entry.get("name") or (f"#{jersey}" if jersey else "Unknown player"),
                "position": position,
                "visibility": row.get("visibility"),
            }
        )
    return players


def normalize_frame(row: Any, roster_by_side: dict[str, dict[str, dict[str, Any]]], line_number: int) -> dict[str, Any]:
    if not isinstance(row, dict) or not _finite_number(row.get("videoTimeMs")):
        raise DataError(
            f"Tracking line {line_number} is not a JSON object with a numeric videoTimeMs; playback stopped rather than guessing.",
            code="invalid_tracking_row",
        )
    home_players = _player_rows(
        row.get("homePlayersSmoothed"),
        row.get("homePlayers"),
        roster_by_side.get("home", {}),
    )
    away_players = _player_rows(
        row.get("awayPlayersSmoothed"),
        row.get("awayPlayers"),
        roster_by_side.get("away", {}),
    )
    ball = _point(row.get("ballsSmoothed")) or _raw_ball(row.get("balls"))
    return {
        "timeMs": float(row["videoTimeMs"]),
        "frameNum": row.get("frameNum"),
        "period": row.get("period"),
        "periodElapsedTime": row.get("periodElapsedTime"),
        "periodGameClockTime": row.get("periodGameClockTime"),
        "homePlayers": home_players,
        "awayPlayers": away_players,
        "ball": ball,
    }


def _camera_triangle(ball: dict[str, float], pitch: dict[str, float]) -> tuple[dict[str, float], ...]:
    tip = {"x": 0.0, "y": -pitch["width"] / 2 - CAMERA_TIP_OFFSET}
    dx = ball["x"] - tip["x"]
    dy = ball["y"] - tip["y"]
    distance = math.hypot(dx, dy)
    if distance <= 1e-8:
        forward = {"x": 0.0, "y": 1.0}
    else:
        forward = {"x": dx / distance, "y": dy / distance}
    perpendicular = {"x": -forward["y"], "y": forward["x"]}
    reach = math.hypot(pitch["length"], pitch["width"]) + CAMERA_TIP_OFFSET
    half_base = reach * math.tan(CAMERA_HALF_ANGLE)
    base_center = {
        "x": tip["x"] + forward["x"] * reach,
        "y": tip["y"] + forward["y"] * reach,
    }
    return (
        tip,
        {
            "x": base_center["x"] + perpendicular["x"] * half_base,
            "y": base_center["y"] + perpendicular["y"] * half_base,
        },
        {
            "x": base_center["x"] - perpendicular["x"] * half_base,
            "y": base_center["y"] - perpendicular["y"] * half_base,
        },
    )


def _point_in_triangle(point: dict[str, float], triangle: tuple[dict[str, float], ...]) -> bool:
    a, b, c = triangle

    def cross(p1: dict[str, float], p2: dict[str, float], p3: dict[str, float]) -> float:
        return (p1["x"] - p3["x"]) * (p2["y"] - p3["y"]) - (p2["x"] - p3["x"]) * (p1["y"] - p3["y"])

    values = (cross(point, a, b), cross(point, b, c), cross(point, c, a))
    return not (any(value < -1e-8 for value in values) and any(value > 1e-8 for value in values))


class FrameStream:
    """A bounded rolling window over one selected match's decompressed frames."""

    def __init__(self, dataset: Dataset, *, cache_size: int = FRAME_CACHE_SIZE):
        self.dataset = dataset
        self.cache_size = max(cache_size, MAX_FRAME_LIMIT + 1)
        self.match_id: str | None = None
        self.reader: OwnedBZip2Reader | None = None
        self.cache: deque[dict[str, Any]] = deque(maxlen=self.cache_size)
        self.eof = False
        self.line_number = 0
        self.frame_count = 0
        self.roster_by_side: dict[str, dict[str, dict[str, Any]]] = {}
        self.previous_ball: dict[str, float] | None = None
        self.latest_direction: dict[str, float] | None = None
        self.latest_ball: dict[str, float] | None = None
        self.pitch: dict[str, float] | None = None
        self.player_identities: dict[tuple[str, str], dict[str, Any]] = {}
        self.next_player_id = 1

    def close(self) -> None:
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        self.cache.clear()

    def _reset(self, match_id: str) -> None:
        self.close()
        self.dataset._validate_match_id(match_id)
        detail = self.dataset.match_detail(match_id)
        if not detail["trackingAvailable"]:
            raise DataError(
                f"Tracking data for match {match_id} is missing. Restore {match_id}.jsonl.bz2 in the Tracking Data folder or the supplied ZIP archives.",
                status=404,
                code="tracking_unavailable",
            )
        self.roster_by_side = {}
        self.pitch = detail["pitch"]
        for team in detail["teams"]:
            self.roster_by_side[team["side"]] = {
                player["jersey"]: player for player in team["players"] if player.get("jersey")
            }
        self.reader = self.dataset.open_tracking(match_id)
        self.match_id = match_id
        self.cache = deque(maxlen=self.cache_size)
        self.eof = False
        self.line_number = 0
        self.frame_count = 0
        self.previous_ball = None
        self.latest_direction = None
        self.latest_ball = None
        self.player_identities = {}
        self.next_player_id = 1

    def _assign_player_ids(self, frame: dict[str, Any]) -> None:
        if self.pitch is None:
            return
        if frame["ball"] is not None:
            self.latest_ball = frame["ball"]
        triangle = _camera_triangle(self.latest_ball, self.pitch) if self.latest_ball is not None else None

        for side in ("home", "away"):
            for player in frame[f"{side}Players"]:
                jersey = player["jersey"]
                identity_key = (side, jersey)
                identity = self.player_identities.get(identity_key)
                if identity is None:
                    identity = {
                        "playerId": self.next_player_id,
                        "hasEnteredCamera": False,
                        "insideCamera": False,
                        "cameraEntryTimeMs": None,
                    }
                    self.player_identities[identity_key] = identity
                    self.next_player_id += 1

                position = player["position"]
                inside = bool(position is not None and triangle is not None and _point_in_triangle(position, triangle))
                if inside and not identity["insideCamera"]:
                    if identity["hasEnteredCamera"]:
                        identity["playerId"] = self.next_player_id
                        self.next_player_id += 1
                    identity["hasEnteredCamera"] = True
                    identity["cameraEntryTimeMs"] = frame["timeMs"]
                if position is not None and triangle is not None:
                    identity["insideCamera"] = inside

                player["playerId"] = identity["playerId"]
                player["cameraEntryTimeMs"] = identity["cameraEntryTimeMs"]

    def _read_next_row(self) -> Any:
        """Decode the next non-blank JSONL row, or return END_OF_STREAM."""
        if self.reader is None or self.eof:
            return END_OF_STREAM
        line = self.reader.readline()
        while line and not line.strip():
            self.line_number += 1
            line = self.reader.readline()
        if not line:
            self.eof = True
            return END_OF_STREAM
        self.line_number += 1
        try:
            return json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise DataError(
                f"Tracking line {self.line_number} is malformed JSON: {exc}. Playback stopped without substituting data.",
                code="invalid_tracking_json",
            ) from exc

    def _append_next(self) -> bool:
        row = self._read_next_row()
        if row is END_OF_STREAM:
            return False
        self.cache.append(self._ingest_row(row))
        return True

    def _ingest_row(self, row: Any) -> dict[str, Any]:
        """Normalise one source row and advance ball, camera, and player-ID state.

        Shared by playback and the camera export so both see identical frames.
        """
        frame = normalize_frame(row, self.roster_by_side, self.line_number)
        ball = frame["ball"]
        if ball is not None:
            self.latest_ball = ball
            if self.previous_ball is not None:
                dx = ball["x"] - self.previous_ball["x"]
                dy = ball["y"] - self.previous_ball["y"]
                distance = math.hypot(dx, dy)
                if distance > 0.08:
                    self.latest_direction = {"x": dx / distance, "y": dy / distance}
            self.previous_ball = ball
        frame["ballDirection"] = self.latest_direction
        frame["frameIndex"] = self.frame_count
        self._assign_player_ids(frame)
        self.frame_count += 1
        return frame

    def read_at(
        self,
        match_id: str,
        at_ms: float,
        limit: int,
        start_index: int | None = None,
    ) -> dict[str, Any]:
        Dataset._validate_match_id(match_id)
        if not _finite_number(at_ms):
            raise DataError("The requested playback time must be a finite number of milliseconds.", status=400, code="invalid_time")
        if start_index is not None and (not isinstance(start_index, int) or isinstance(start_index, bool) or start_index < 0):
            raise DataError("The requested frame index must be a non-negative integer.", status=400, code="invalid_frame_index")
        limit = max(1, min(int(limit), MAX_FRAME_LIMIT))
        if self.match_id != match_id or not self.cache:
            self._reset(match_id)
        elif start_index is not None and start_index < self.cache[0]["frameIndex"]:
            self._reset(match_id)
        elif start_index is None and at_ms < self.cache[0]["timeMs"]:
            # BZip2 streams cannot jump to arbitrary uncompressed offsets;
            # restart the selected stream to preserve correct seek behavior.
            self._reset(match_id)

        def find_start(cached_frames: list[dict[str, Any]]) -> int:
            if start_index is not None:
                return next(
                    (index for index, frame in enumerate(cached_frames) if frame["frameIndex"] >= start_index),
                    len(cached_frames),
                )
            return next(
                (index for index, frame in enumerate(cached_frames) if frame["timeMs"] >= at_ms),
                len(cached_frames),
            )

        while not self.eof and (
            not self.cache
            or (
                self.cache[-1]["frameIndex"] < start_index
                if start_index is not None
                else self.cache[-1]["timeMs"] < at_ms
            )
        ):
            self._append_next()

        cached = list(self.cache)
        start = find_start(cached)
        while not self.eof and len(cached) - start < limit:
            self._append_next()
            cached = list(self.cache)
            start = find_start(cached)

        frames = cached[start : start + limit]
        return {
            "matchId": match_id,
            "frames": frames,
            "nextTimeMs": frames[-1]["timeMs"] + 0.001 if frames else None,
            "nextIndex": frames[-1]["frameIndex"] + 1 if frames else None,
            "eof": self.eof and (not frames or frames[-1]["frameIndex"] == self.frame_count - 1),
        }
