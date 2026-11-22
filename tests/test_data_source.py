import bz2
import copy
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from app.data_source import DataError, Dataset, FrameStream


def _metadata(match_id: str = "123") -> list[dict]:
    return [
        {
            "id": match_id,
            "date": "2022-12-01T18:00:00",
            "homeTeam": {"id": "1", "name": "Home", "shortName": "HOM"},
            "awayTeam": {"id": "2", "name": "Away", "shortName": "AWY"},
            "homeTeamKit": {"primaryColor": "#cc3300", "primaryTextColor": "#ffffff"},
            "awayTeamKit": {"primaryColor": "#ffffff", "primaryTextColor": "#002244"},
            "homeTeamStartLeft": True,
            "startPeriod1": 10.0,
            "endPeriod2": 14.0,
            "stadium": {
                "name": "Test Ground",
                "pitches": [{"length": 105.0, "width": 68.0}],
            },
        }
    ]


def _tracking_rows() -> list[dict]:
    rows = []
    for index in range(3):
        rows.append(
            {
                "videoTimeMs": 10000.0 + index * 33.333,
                "frameNum": 50 + index,
                "period": 1,
                "periodElapsedTime": index / 30,
                "periodGameClockTime": index / 30,
                "homePlayersSmoothed": [{"jerseyNum": "9", "x": -2 + index, "y": 3, "visibility": "VISIBLE"}],
                "homePlayers": [],
                "awayPlayersSmoothed": [{"jerseyNum": "4", "x": 4, "y": -3, "visibility": "VISIBLE"}],
                "awayPlayers": [],
                "ballsSmoothed": {"x": -1 + index, "y": 2, "z": 0},
                "balls": None,
            }
        )
    return rows


class DatasetTests(unittest.TestCase):
    def _write_extracted(self, root: Path) -> Path:
        data = root / "FIFA World Cup 2022"
        for folder in ("Metadata", "Rosters", "Tracking Data"):
            (data / folder).mkdir(parents=True, exist_ok=True)
        (data / "Metadata" / "123.json").write_text(json.dumps(_metadata()), encoding="utf-8")
        roster = [
            {
                "player": {"id": "9", "nickname": "Home Striker"},
                "team": {"id": "1", "name": "Home"},
                "shirtNumber": "9",
                "positionGroupType": "FW",
                "started": True,
            }
        ]
        (data / "Rosters" / "123.json").write_text(json.dumps(roster), encoding="utf-8")
        raw = b"".join(json.dumps(row).encode("utf-8") + b"\n" for row in _tracking_rows())
        (data / "Tracking Data" / "123.jsonl.bz2").write_bytes(bz2.compress(raw))
        return data

    def test_match_lookup_and_roster_join(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_extracted(root)
            dataset = Dataset(root)
            matches = dataset.list_matches()
            self.assertEqual([match["id"] for match in matches], ["123"])
            self.assertTrue(matches[0]["trackingAvailable"])
            detail = dataset.match_detail("123")
            self.assertEqual(detail["pitch"], {"length": 105.0, "width": 68.0})
            self.assertEqual(detail["teams"][0]["players"][0]["name"], "Home Striker")

    def test_streamed_jsonl_frames_are_bounded_and_timed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_extracted(root)
            rows = _tracking_rows()
            rows[2]["videoTimeMs"] = rows[1]["videoTimeMs"]
            (root / "FIFA World Cup 2022" / "Tracking Data" / "123.jsonl.bz2").write_bytes(
                bz2.compress(b"".join(json.dumps(row).encode("utf-8") + b"\n" for row in rows))
            )
            dataset = Dataset(root)
            stream = FrameStream(dataset, cache_size=2)
            try:
                first = stream.read_at("123", 10000, 2)
                self.assertEqual(len(first["frames"]), 2)
                self.assertEqual(first["frames"][0]["ball"], {"x": -1.0, "y": 2.0})
                self.assertEqual(first["frames"][0]["homePlayers"][0]["name"], "Home Striker")
                self.assertEqual(first["frames"][1]["ballDirection"], {"x": 1.0, "y": 0.0})
                self.assertEqual(first["nextIndex"], 2)
                next_batch = stream.read_at("123", first["nextTimeMs"], 2, first["nextIndex"])
                self.assertEqual(len(next_batch["frames"]), 1)
                self.assertEqual(next_batch["frames"][0]["timeMs"], first["frames"][1]["timeMs"])
                self.assertTrue(next_batch["eof"])
            finally:
                stream.close()
                dataset.close()

    def test_player_ids_change_on_reentry_and_are_reconstructed_when_seeking(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = self._write_extracted(root)
            rows = _tracking_rows()
            rows.append(copy.deepcopy(rows[-1]))
            rows[0]["ballsSmoothed"] = {"x": 0, "y": 0}
            rows[1]["ballsSmoothed"] = {"x": 0, "y": 0}
            rows[2]["ballsSmoothed"] = {"x": 0, "y": 0}
            rows[3]["videoTimeMs"] = 10099.999
            rows[3]["ballsSmoothed"] = {"x": 0, "y": 0}
            rows[0]["homePlayersSmoothed"][0].update({"x": 50, "y": 0})
            rows[1]["homePlayersSmoothed"][0].update({"x": -2, "y": 3})
            rows[2]["homePlayersSmoothed"][0].update({"x": 50, "y": 0})
            rows[3]["homePlayersSmoothed"][0].update({"x": -2, "y": 3})
            rows[0]["awayPlayersSmoothed"][0].update({"x": 50, "y": 0})
            rows[1]["awayPlayersSmoothed"][0].update({"x": 50, "y": 0})
            rows[2]["awayPlayersSmoothed"][0].update({"x": 50, "y": 0})
            (data / "Tracking Data" / "123.jsonl.bz2").write_bytes(
                bz2.compress(b"".join(json.dumps(row).encode("utf-8") + b"\n" for row in rows))
            )
            dataset = Dataset(root)
            stream = FrameStream(dataset)
            try:
                frames = stream.read_at("123", 10000, 4)["frames"]
                self.assertEqual(frames[0]["homePlayers"][0]["playerId"], 1)
                self.assertEqual(frames[0]["awayPlayers"][0]["playerId"], 2)
                self.assertEqual(frames[0]["homePlayers"][0]["cameraEntryTimeMs"], None)
                self.assertEqual(frames[1]["homePlayers"][0]["playerId"], 1)
                self.assertEqual(frames[1]["homePlayers"][0]["cameraEntryTimeMs"], 10033.333)
                self.assertEqual(frames[2]["homePlayers"][0]["playerId"], 1)
                self.assertEqual(frames[3]["homePlayers"][0]["playerId"], 3)
                self.assertEqual(frames[3]["homePlayers"][0]["cameraEntryTimeMs"], 10099.999)

                seek_stream = FrameStream(dataset)
                sought = seek_stream.read_at("123", 10099.999, 1)["frames"][0]
                self.assertEqual(sought["homePlayers"][0]["playerId"], 3)
                self.assertEqual(sought["homePlayers"][0]["cameraEntryTimeMs"], 10099.999)
                seek_stream.close()
            finally:
                stream.close()
                dataset.close()

    def test_missing_ball_position_remains_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = self._write_extracted(root)
            row = _tracking_rows()[0]
            row["ballsSmoothed"] = None
            row["balls"] = None
            (data / "Tracking Data" / "123.jsonl.bz2").write_bytes(
                bz2.compress(json.dumps(row).encode("utf-8") + b"\n")
            )
            dataset = Dataset(root)
            stream = FrameStream(dataset)
            try:
                frame = stream.read_at("123", 10000, 1)["frames"][0]
                self.assertIsNone(frame["ball"])
                self.assertIsNone(frame["ballDirection"])
            finally:
                stream.close()
                dataset.close()

    def test_archive_only_dataset_can_list_and_stream_match(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "match-data.zip"
            members = {
                "FIFA World Cup 2022/Metadata/123.json": json.dumps(_metadata()).encode(),
                "FIFA World Cup 2022/Rosters/123.json": b"[]",
                "FIFA World Cup 2022/Tracking Data/123.jsonl.bz2": bz2.compress(
                    b"".join(json.dumps(row).encode() + b"\n" for row in _tracking_rows())
                ),
            }
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, content in members.items():
                    archive.writestr(name, content)
            dataset = Dataset(root)
            stream = FrameStream(dataset)
            try:
                self.assertEqual(dataset.list_matches()[0]["id"], "123")
                response = stream.read_at("123", 10000, 1)
                self.assertEqual(response["frames"][0]["frameNum"], 50)
            finally:
                stream.close()
                dataset.close()

    def test_null_tracking_line_is_rejected_not_treated_as_end(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = self._write_extracted(root)
            (data / "Tracking Data" / "123.jsonl.bz2").write_bytes(bz2.compress(b"null\n"))
            dataset = Dataset(root)
            stream = FrameStream(dataset)
            try:
                with self.assertRaises(DataError) as raised:
                    stream.read_at("123", 10000, 1)
                self.assertEqual(raised.exception.code, "invalid_tracking_row")
            finally:
                stream.close()
                dataset.close()

    def test_missing_tracking_is_reported_instead_of_fabricated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = self._write_extracted(root)
            (data / "Tracking Data" / "123.jsonl.bz2").unlink()
            with self.assertRaises(DataError) as raised:
                FrameStream(Dataset(root)).read_at("123", 10000, 1)
            self.assertEqual(raised.exception.code, "tracking_unavailable")


if __name__ == "__main__":
    unittest.main()
