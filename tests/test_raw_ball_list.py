import unittest

from app.data_source import normalize_frame


def _row(smoothed, raw):
    return {
        "videoTimeMs": 1000,
        "frameNum": 1,
        "period": 1,
        "homePlayers": [],
        "awayPlayers": [],
        "ballsSmoothed": smoothed,
        "balls": raw,
    }


class RawBallListTests(unittest.TestCase):
    """PFF's raw ``balls`` field is a list; the camera must use it when the smoothed ball is missing."""

    def test_smoothed_ball_is_preferred(self):
        frame = normalize_frame(_row({"x": 1, "y": 2}, [{"x": 9, "y": 9}]), {}, 1)
        self.assertEqual(frame["ball"], {"x": 1.0, "y": 2.0})

    def test_raw_list_used_when_smoothed_missing(self):
        frame = normalize_frame(_row({"x": None, "y": None, "z": 5.1}, [{"visibility": "ESTIMATED", "x": -57.09, "y": 2.75, "z": 5.1}]), {}, 1)
        self.assertEqual(frame["ball"], {"x": -57.09, "y": 2.75})

    def test_first_valid_entry_of_the_list(self):
        frame = normalize_frame(_row(None, [{"x": None, "y": 1}, {"x": 3, "y": 4}, {"x": 5, "y": 6}]), {}, 1)
        self.assertEqual(frame["ball"], {"x": 3.0, "y": 4.0})

    def test_no_ball_at_all_stays_none(self):
        for raw in ([], [{"x": None, "y": None}], None):
            frame = normalize_frame(_row({"x": None, "y": None}, raw), {}, 1)
            self.assertIsNone(frame["ball"])

    def test_single_raw_point_still_accepted(self):
        frame = normalize_frame(_row(None, {"x": 7, "y": -3}), {}, 1)
        self.assertEqual(frame["ball"], {"x": 7.0, "y": -3.0})


if __name__ == "__main__":
    unittest.main()
