import bz2
import json
import math
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import pyarrow  # noqa: F401
except ImportError:  # pragma: no cover - optional export dependencies
    np = None

from app.data_source import Dataset, FrameStream

if np is not None:
    from app.export_camera import export_match
    from app.server import SimulatorServer


def _metadata() -> list[dict]:
    return [
        {
            "id": "123",
            "date": "2022-12-01T18:00:00",
            "homeTeam": {"id": "1", "name": "Home", "shortName": "HOM"},
            "awayTeam": {"id": "2", "name": "Away", "shortName": "AWY"},
            "startPeriod1": 10.0,
            "endPeriod2": 14.0,
            "fps": 29.97,
            "stadium": {"name": "Test Ground", "pitches": [{"length": 105.0, "width": 68.0}]},
        }
    ]


def _roster() -> list[dict]:
    def entry(team: str, jersey: str, name: str, started: bool) -> dict:
        return {
            "player": {"id": f"{team}{jersey}", "nickname": name},
            "team": {"id": team, "name": "Home" if team == "1" else "Away"},
            "shirtNumber": jersey,
            "positionGroupType": "X",
            "started": started,
        }

    return [
        entry("1", "9", "Home Nine", True),
        entry("1", "7", "Home Seven", True),
        entry("1", "12", "Home Sub", False),
        entry("2", "4", "Away Four", True),
        entry("2", "20", "Away Unused", False),
    ]


def _player(jersey: str, x, y, visibility: str = "VISIBLE") -> dict:
    return {"jerseyNum": jersey, "x": x, "y": y, "visibility": visibility}


INSIDE = (-2.0, 3.0)  # inside the camera triangle aimed at a ball at (0, 0)
OUTSIDE = (50.0, 0.0)


def _rows() -> list[dict]:
    """Frames designed to hit every export state.

    f0: no ball seen yet           -> camera unknown for everyone
    f1: ball (0,0); #9 inside, #7 outside; away #4 has no position at all
    f2: ball gap (held camera), same timestamp as f1; #7 enters; sub #12 appears outside
    f3: ball (0,0); #9 leaves; away #4 smoothed missing -> raw fallback
    f4: ball (0,0); #9 re-enters (app ID changes)
    f5: period 2 (excluded by --period 1)
    """
    base = 10000.0
    frames = [
        (base, 1, None, {"9": INSIDE, "7": OUTSIDE}, {"4": (4.0, -3.0)}),
        (base + 33.4, 1, (0.0, 0.0), {"9": INSIDE, "7": OUTSIDE}, {"4": (None, None)}),
        (base + 33.4, 1, None, {"9": INSIDE, "7": (0.0, 10.0), "12": (-50.0, 0.0)}, {"4": (4.0, -3.0)}),
        (base + 66.8, 1, (0.0, 0.0), {"9": OUTSIDE, "7": (0.0, 10.0), "12": (-50.0, 0.0)}, {"4": "raw"}),
        (base + 100.1, 1, (0.0, 0.0), {"9": INSIDE, "7": (0.0, 10.0), "12": (-50.0, 0.0)}, {"4": (4.0, -3.0)}),
        (base + 200.0, 2, (0.0, 0.0), {"9": INSIDE, "7": (0.0, 10.0), "12": (-50.0, 0.0)}, {"4": (4.0, -3.0)}),
    ]
    rows = []
    for index, (time_ms, period, ball, home, away) in enumerate(frames):
        away_smoothed, away_raw = [], []
        for jersey, value in away.items():
            if value == "raw":
                away_smoothed.append(_player(jersey, None, None, "ESTIMATED"))
                away_raw.append(_player(jersey, 4.0, -3.0, "ESTIMATED"))
            else:
                away_smoothed.append(_player(jersey, value[0], value[1]))
        rows.append(
            {
                "videoTimeMs": time_ms,
                "frameNum": 100 + index,
                "period": period,
                "periodElapsedTime": index / 30,
                "periodGameClockTime": index / 30,
                "homePlayersSmoothed": [_player(j, x, y) for j, (x, y) in home.items()],
                "homePlayers": [],
                "awayPlayersSmoothed": away_smoothed,
                "awayPlayers": away_raw,
                "ballsSmoothed": {"x": ball[0], "y": ball[1], "z": 0} if ball else None,
                "balls": None,
            }
        )
    return rows


def _write_dataset(root: Path) -> None:
    data = root / "FIFA World Cup 2022"
    for folder in ("Metadata", "Rosters", "Tracking Data"):
        (data / folder).mkdir(parents=True, exist_ok=True)
    (data / "Metadata" / "123.json").write_text(json.dumps(_metadata()), encoding="utf-8")
    (data / "Rosters" / "123.json").write_text(json.dumps(_roster()), encoding="utf-8")
    raw = b"".join(json.dumps(row).encode("utf-8") + b"\n" for row in _rows())
    (data / "Tracking Data" / "123.jsonl.bz2").write_bytes(bz2.compress(raw))


@unittest.skipIf(np is None, "numpy/pandas/pyarrow not installed (requirements-export.txt)")
class ExportCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        _write_dataset(cls.root)
        cls.out = cls.root / "exports"
        cls.meta = export_match("123", data_dir=cls.root, period=1, write_csv=True, out_root=cls.out, log=lambda *_: None)
        cls.dir = cls.out / "123"
        cls.players = pd.read_parquet(cls.dir / "players.parquet", dtype_backend="numpy_nullable")
        cls.frames = pd.read_parquet(cls.dir / "frames.parquet")
        with np.load(cls.dir / "arrays.npz") as data:
            cls.npz = {key: data[key] for key in data.files}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def row(self, frame_index: int, jersey: int, team: str = "home"):
        selected = self.players[(self.players.frame_index == frame_index) & (self.players.jersey == jersey) & (self.players.team == team)]
        self.assertEqual(len(selected), 1)
        return selected.iloc[0]

    def test_slot_assignment_starters_then_substitute(self) -> None:
        slots = [(s["slot"], s["team"], s["jersey"], s["player_name"], s["starter"]) for s in self.meta["slots"]]
        self.assertEqual(
            slots,
            [
                (0, "home", 7, "Home Seven", True),  # starters ordered by jersey
                (1, "home", 9, "Home Nine", True),
                (2, "away", 4, "Away Four", True),
                (3, "home", 12, "Home Sub", False),  # substitute after the starters, on first appearance
            ],
        )
        sub = self.meta["slots"][3]
        self.assertEqual((sub["first_frame_index"], sub["rows"]), (2, 3))
        self.assertNotIn(20, [s["jersey"] for s in self.meta["slots"]])  # unused sub gets no slot
        # npz: the sub has no position and unknown flag before appearing.
        self.assertTrue(np.isnan(self.npz["positions"][3, :2]).all())
        self.assertEqual(self.npz["in_synthetic_cam"][3, :2].tolist(), [-1, -1])
        self.assertEqual(self.npz["positions"][3, 2].tolist(), [-50.0, 0.0])

    def test_three_in_camera_states(self) -> None:
        self.assertTrue(pd.isna(self.row(0, 9).in_synthetic_cam))  # no ball seen yet
        self.assertEqual(self.row(1, 9).in_synthetic_cam, 1)
        self.assertEqual(self.row(1, 7).in_synthetic_cam, 0)
        self.assertTrue(pd.isna(self.row(1, 4, "away").in_synthetic_cam))  # no position
        # npz arrays are [slot, frame]: slot 1 = #9, slot 0 = #7, slot 2 = away #4.
        self.assertEqual(self.npz["in_synthetic_cam"][1, 1], 1)
        self.assertEqual(self.npz["in_synthetic_cam"][0, 1], 0)
        self.assertEqual(self.npz["in_synthetic_cam"][2, 1], -1)
        self.assertEqual(self.npz["in_synthetic_cam"][1, 0], -1)
        self.assertFalse(self.frames.camera_available.iloc[0])
        self.assertEqual(self.meta["summary"]["rows_unknown_no_camera"], 3)
        self.assertEqual(self.meta["summary"]["rows_unknown_no_position"], 1)

    def test_missing_position_stays_missing(self) -> None:
        missing = self.row(1, 4, "away")
        self.assertTrue(pd.isna(missing.x) and pd.isna(missing.y))
        self.assertEqual(missing.pos_source, "none")
        self.assertTrue(np.isnan(self.npz["positions"][2, 1]).all())
        # A smoothed gap with a raw value uses the app's raw fallback and says so.
        fallback = self.row(3, 4, "away")
        self.assertEqual((fallback.x, fallback.y, fallback.pos_source), (4.0, -3.0, "raw"))
        self.assertEqual(fallback.pff_real_cam_visibility, "ESTIMATED")

    def test_held_camera_during_ball_gap(self) -> None:
        frame = self.frames.set_index("frame_index").loc[2]
        self.assertTrue(frame.camera_held)
        self.assertFalse(frame.ball_tracked)
        self.assertTrue(math.isnan(frame.ball_x))
        self.assertEqual((frame.camera_ball_x, frame.camera_ball_y), (0.0, 0.0))
        self.assertEqual(self.row(2, 7).in_synthetic_cam, 1)  # classified with the held camera
        self.assertTrue(self.row(2, 7).camera_held)
        self.assertFalse(self.frames.set_index("frame_index").loc[0].camera_held)  # no ball yet is not "held"

    def test_repeated_timestamps_keep_every_frame(self) -> None:
        self.assertEqual(self.frames.frame_index.tolist(), [0, 1, 2, 3, 4])  # period 2 frame excluded
        self.assertEqual(self.frames.time_ms.iloc[1], self.frames.time_ms.iloc[2])
        self.assertEqual(self.meta["summary"]["repeated_timestamp_frames"], 1)
        self.assertEqual(self.npz["positions"].shape, (4, 5, 2))
        self.assertEqual(self.npz["positions"].dtype, np.float32)
        self.assertEqual(self.npz["in_synthetic_cam"].dtype, np.int8)

    def test_reentries_match_app_player_ids(self) -> None:
        nine = self.players[(self.players.jersey == 9) & (self.players.team == "home")].app_player_id.tolist()
        self.assertEqual(nine[:4], [nine[0]] * 4)
        self.assertNotEqual(nine[4], nine[0])  # re-entry at f4 gives a new app ID
        info = self.meta["slots"][1]
        self.assertEqual((info["camera_entries"], info["camera_reentries"], info["app_id_changes"]), (2, 1, 1))
        self.assertTrue(self.meta["summary"]["reentries_match_app_id_changes"])

    def test_export_agrees_with_frame_stream(self) -> None:
        dataset = Dataset(self.root)
        stream = FrameStream(dataset)
        try:
            frames = stream.read_at("123", 0, 5, 0)["frames"]
        finally:
            stream.close()
            dataset.close()
        for frame in frames:
            for side in ("home", "away"):
                for player in frame[f"{side}Players"]:
                    exported = self.row(frame["frameIndex"], int(player["jersey"]), side)
                    self.assertEqual(exported.app_player_id, player["playerId"])
                    if player["position"] is None:
                        self.assertTrue(pd.isna(exported.x))
                    else:
                        self.assertAlmostEqual(float(exported.x), player["position"]["x"], places=5)

    def test_initial_ids_and_positions(self) -> None:
        initial = pd.read_csv(self.dir / "initial_players.csv")
        self.assertEqual(initial.player_slot.tolist(), [0, 1, 2, 3])
        first = initial.set_index("jersey")
        # App IDs are assigned in first-frame order: home #9, home #7, away #4, then the sub #12.
        self.assertEqual(first.loc[9].initial_app_player_id, 1)
        self.assertEqual(first.loc[7].initial_app_player_id, 2)
        self.assertEqual(first.loc[4].initial_app_player_id, 3)
        self.assertEqual((first.loc[12].initial_app_player_id, first.loc[12].initial_frame_index), (4, 2))
        self.assertEqual((first.loc[9].initial_x, first.loc[9].initial_y), INSIDE)
        self.assertTrue(pd.isna(first.loc[9].initial_in_synthetic_cam))  # no ball at frame 0
        # The big table carries the same fixed initial ID on every row, even after re-entry changes app_player_id.
        nine = self.players[(self.players.jersey == 9) & (self.players.team == "home")]
        self.assertEqual(set(nine.initial_app_player_id.tolist()), {1})
        self.assertNotEqual(nine.app_player_id.iloc[-1], 1)
        self.assertEqual(self.npz["slot_initial_app_player_id"].tolist(), [2, 1, 3, 4])
        self.assertEqual(self.npz["slot_initial_position"][1].tolist(), list(INSIDE))
        self.assertEqual(self.npz["slot_initial_frame_index"].tolist(), [0, 0, 0, 2])

    def test_initial_ids_come_from_match_start_for_a_later_range(self) -> None:
        out = self.root / "exports-late"
        export_match("123", data_dir=self.root, start_ms=10066.0, out_root=out, log=lambda *_: None)
        initial = pd.read_csv(out / "123" / "initial_players.csv").set_index("jersey")
        self.assertEqual(initial.loc[9].initial_frame_index, 0)
        self.assertEqual(initial.loc[9].initial_app_player_id, 1)

    def test_csv_and_metadata(self) -> None:
        csv = pd.read_csv(self.dir / "players.csv")
        self.assertEqual(len(csv), len(self.players))
        self.assertIn("in_synthetic_cam", csv.columns)
        self.assertIn("pff_real_cam_visibility", csv.columns)
        self.assertEqual(self.meta["pitch"], {"length_m": 105.0, "width_m": 68.0})
        self.assertEqual(self.meta["range"]["period"], 1)
        self.assertEqual(self.meta["match"]["metadata_fps"], 29.97)
        self.assertEqual(json.loads((self.dir / "export.json").read_text(encoding="utf-8"))["summary"]["n_slots"], 4)


@unittest.skipIf(np is None, "numpy/pandas/pyarrow not installed (requirements-export.txt)")
class ExportApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        _write_dataset(cls.root)
        cls.out = cls.root / "exports"
        export_match("123", data_dir=cls.root, period=1, out_root=cls.out, log=lambda *_: None)
        cls.server = SimulatorServer(("127.0.0.1", 0), Dataset(cls.root), cls.out)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def get(self, path: str) -> tuple[int, dict]:
        try:
            with urllib.request.urlopen(self.base + path, timeout=30) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            with error:
                return error.code, json.load(error)

    def test_summary_found(self) -> None:
        status, body = self.get("/api/matches/123/export")
        self.assertEqual(status, 200)
        self.assertEqual(body["frameCount"], 5)
        self.assertEqual([slot["initialAppPlayerId"] for slot in body["slots"]], [2, 1, 3, 4])
        self.assertEqual([slot["jersey"] for slot in body["slots"]], ["7", "9", "4", "12"])

    def test_rows_are_served_from_the_file(self) -> None:
        status, body = self.get("/api/matches/123/export/frames?slot=1&fromIndex=0&count=10")
        self.assertEqual(status, 200)
        self.assertEqual([row["frameIndex"] for row in body["rows"]], [0, 1, 2, 3, 4])
        self.assertEqual([row["inSyntheticCamLabel"] for row in body["rows"]], ["UNKNOWN", "IN", "IN", "OUT", "IN"])
        self.assertEqual(body["rows"][1]["x"], -2.0)
        status, single = self.get("/api/matches/123/export/frames?slot=3&frameIndex=1")
        self.assertEqual(status, 200)
        self.assertEqual(single["rows"][0]["onPitch"], False)  # substitute not yet on

    def test_missing_export(self) -> None:
        empty = self.root / "no-exports"
        server = SimulatorServer(("127.0.0.1", 0), Dataset(self.root), empty)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/api/matches/123/export"
            with self.assertRaises(urllib.error.HTTPError) as raised:
                urllib.request.urlopen(url, timeout=30)
            self.assertEqual(raised.exception.code, 404)
            with raised.exception:
                body = json.load(raised.exception)
            self.assertEqual(body["error"]["code"], "export_missing")
            self.assertEqual(body["error"]["command"], "python -m app.export_camera --match 123")
        finally:
            server.shutdown()
            server.server_close()

    def test_reid_overlay_is_served_as_stored(self) -> None:
        overlay = {"version": 1, "matchId": "123", "stays": [{"playerId": 2, "start": 0, "end": 4, "truth": 2,
                                                              "given": True, "steps": [[0, 2]]}]}
        path = self.out / "123" / "reid_overlay.json"
        path.write_text(json.dumps(overlay), encoding="utf-8")
        try:
            status, body = self.get("/api/matches/123/reid")
            self.assertEqual((status, body), (200, overlay))
        finally:
            path.unlink()
        status, body = self.get("/api/matches/123/reid")
        self.assertEqual((status, body["error"]["code"]), (404, "reid_overlay_missing"))
        self.assertEqual(body["error"]["command"], "python -m app.reid overlay --match 123")
        status, body = self.get("/api/matches/abc/reid")
        self.assertEqual((status, body["error"]["code"]), (400, "invalid_match_id"))

    def test_bad_slot_and_query(self) -> None:
        status, body = self.get("/api/matches/123/export/frames?slot=99&fromIndex=0")
        self.assertEqual((status, body["error"]["code"]), (400, "invalid_slot"))
        status, body = self.get("/api/matches/123/export/frames?slot=abc&fromIndex=0")
        self.assertEqual((status, body["error"]["code"]), (400, "invalid_query"))
        status, body = self.get("/api/matches/123/export/frames?fromIndex=0")
        self.assertEqual((status, body["error"]["code"]), (400, "invalid_query"))

    def test_existing_routes_unchanged(self) -> None:
        status, body = self.get("/api/health")
        self.assertEqual((status, body), (200, {"ok": True}))
        status, body = self.get("/api/matches/123/frames?atIndex=0&limit=2")
        self.assertEqual(status, 200)
        self.assertEqual(len(body["frames"]), 2)
        self.assertNotIn("inSyntheticCam", body["frames"][0]["homePlayers"][0])


if __name__ == "__main__":
    unittest.main()
