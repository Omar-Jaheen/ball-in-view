"""Read-only access to camera exports for the web app's "Export check" panel.

Values are served exactly as stored in ``exports/<match_id>/arrays.npz`` and
``export.json``; nothing is recomputed. numpy is imported lazily so the rest of
the app keeps working without it.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

from app.data_source import MATCH_ID_RE, DataError
from app.export_camera import ARRAYS_NPZ, DEFAULT_EXPORT_ROOT, META_JSON, POS_SOURCE_LABELS

MAX_EXPORT_FRAMES = 3000
REID_OVERLAY_JSON = "reid_overlay.json"   # written by `python -m app.reid overlay` (app/reid/overlay.py)
IN_CAM_LABELS = {1: "IN", 0: "OUT", -1: "UNKNOWN"}


def export_command(match_id: str) -> str:
    return f"python -m app.export_camera --match {match_id}"


def reid_overlay_command(match_id: str) -> str:
    return f"python -m app.reid overlay --match {match_id}"


class ExportStore:
    def __init__(self, export_root: str | Path | None = None):
        self.export_root = Path(export_root) if export_root is not None else DEFAULT_EXPORT_ROOT
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[int, dict[str, Any], dict[str, Any]]] = {}

    def _missing(self, match_id: str) -> DataError:
        error = DataError(
            f"No camera export found for match {match_id} in {self.export_root / match_id}. "
            f"Create it with: {export_command(match_id)}",
            status=404,
            code="export_missing",
        )
        error.command = export_command(match_id)  # type: ignore[attr-defined]
        return error

    def _load(self, match_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if not MATCH_ID_RE.fullmatch(match_id):
            raise DataError("Match ID must be numeric.", status=400, code="invalid_match_id")
        folder = self.export_root / match_id
        npz_path, meta_path = folder / ARRAYS_NPZ, folder / META_JSON
        if not npz_path.is_file() or not meta_path.is_file():
            raise self._missing(match_id)
        try:
            import numpy as np
        except ImportError as exc:
            raise DataError(
                "numpy is needed to read camera exports: python -m pip install -r requirements-export.txt",
                status=503,
                code="export_deps_missing",
            ) from exc
        stamp = npz_path.stat().st_mtime_ns ^ meta_path.stat().st_mtime_ns
        with self._lock:
            cached = self._cache.get(match_id)
            if cached is not None and cached[0] == stamp:
                return cached[1], cached[2]
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                with np.load(npz_path) as data:
                    arrays = {
                        key: data[key]
                        for key in ("frame_index", "time_ms", "positions", "in_synthetic_cam", "pos_source", "app_player_id")
                    }
            except (OSError, ValueError, KeyError) as exc:
                raise DataError(f"Could not read the camera export for match {match_id}: {exc}", code="export_unreadable") from exc
            self._cache = {match_id: (stamp, meta, arrays)}  # keep only one match in memory
            return meta, arrays

    def summary(self, match_id: str) -> dict[str, Any]:
        meta, arrays = self._load(match_id)
        frames = arrays["frame_index"]
        return {
            "matchId": match_id,
            "available": True,
            "range": meta.get("range"),
            "firstFrameIndex": int(frames[0]) if len(frames) else None,
            "lastFrameIndex": int(frames[-1]) if len(frames) else None,
            "frameCount": int(len(frames)),
            "createdUtc": meta.get("created_utc"),
            "tool": meta.get("tool"),
            "slots": [
                {
                    "slot": info["slot"],
                    "team": info["team"],
                    "teamName": info["team_name"],
                    "jersey": info["jersey_str"],
                    "name": info["player_name"],
                    "starter": info["starter"],
                    "rows": info.get("rows"),
                    "cameraReentries": info.get("camera_reentries"),
                    "initialAppPlayerId": (info.get("initial") or {}).get("app_player_id"),
                    "initialFrameIndex": (info.get("initial") or {}).get("frame_index"),
                    "initialX": (info.get("initial") or {}).get("x"),
                    "initialY": (info.get("initial") or {}).get("y"),
                }
                for info in meta["slots"]
            ],
        }

    def frames(self, match_id: str, slot: int, from_index: int, count: int) -> dict[str, Any]:
        import numpy as np

        meta, arrays = self._load(match_id)
        n_slots = arrays["positions"].shape[0]
        if not 0 <= slot < n_slots:
            raise DataError(f"Slot {slot} does not exist in this export (0..{n_slots - 1}).", status=400, code="invalid_slot")
        if from_index < 0 or count < 1:
            raise DataError("fromIndex must be >= 0 and count >= 1.", status=400, code="invalid_query")
        count = min(count, MAX_EXPORT_FRAMES)
        frame_index = arrays["frame_index"]
        lo = int(np.searchsorted(frame_index, from_index, side="left"))
        hi = int(np.searchsorted(frame_index, from_index + count, side="left"))
        positions = arrays["positions"][slot, lo:hi]
        in_cam = arrays["in_synthetic_cam"][slot, lo:hi]
        source = arrays["pos_source"][slot, lo:hi]
        player_id = arrays["app_player_id"][slot, lo:hi]

        def num(value: float) -> float | None:
            return None if math.isnan(value) else float(value)

        rows = []
        for offset in range(hi - lo):
            cam = int(in_cam[offset])
            src = int(source[offset])
            rows.append(
                {
                    "frameIndex": int(frame_index[lo + offset]),
                    "timeMs": float(arrays["time_ms"][lo + offset]),
                    "onPitch": src >= 0,
                    "x": num(float(positions[offset, 0])),
                    "y": num(float(positions[offset, 1])),
                    "inSyntheticCam": cam if cam >= 0 else None,
                    "inSyntheticCamLabel": IN_CAM_LABELS[cam],
                    "posSource": POS_SOURCE_LABELS[src] if src >= 0 else None,
                    "appPlayerId": int(player_id[offset]) if player_id[offset] >= 0 else None,
                }
            )
        info = meta["slots"][slot]
        return {
            "matchId": match_id,
            "slot": slot,
            "team": info["team"],
            "jersey": info["jersey_str"],
            "name": info["player_name"],
            "fromIndex": from_index,
            "count": count,
            "rows": rows,
        }

    def reid_overlay(self, match_id: str) -> dict[str, Any]:
        """The precomputed re-ID overlay (``exports/<match>/reid_overlay.json``), served as stored. Read-only."""
        if not MATCH_ID_RE.fullmatch(match_id):
            raise DataError("Match ID must be numeric.", status=400, code="invalid_match_id")
        path = self.export_root / match_id / REID_OVERLAY_JSON
        if not path.is_file():
            error = DataError(
                f"No re-ID overlay for match {match_id} in {path.parent}. "
                f"Create it with: {reid_overlay_command(match_id)}",
                status=404,
                code="reid_overlay_missing",
            )
            error.command = reid_overlay_command(match_id)  # type: ignore[attr-defined]
            raise error
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DataError(f"Could not read the re-ID overlay for match {match_id}: {exc}",
                            code="reid_overlay_unreadable") from exc
