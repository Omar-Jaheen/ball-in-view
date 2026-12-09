"""Phase 3, Stage 14b: rules (regulation time, fixed settings, no new match in training) and the Stage 14
leak tests repeated on a new match (3824, first 12 minutes)."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from app.reid import splits, stage14b
from app.reid.data import MatchData

EXPORT = Path(__file__).resolve().parents[1] / "exports"
PHASE3 = stage14b.PHASE3_DIR
HAVE_RESULTS = all((PHASE3 / f"stage14_fold{k}.pkl").exists() for k in range(splits.N_FOLDS))


class RuleTests(unittest.TestCase):
    def test_regulation_drops_extra_time(self) -> None:
        players = pd.DataFrame({"frame_index": [1, 2, 3, 4], "period": np.array([1, 2, 3, 4], np.int8)})
        frames = pd.DataFrame({"frame_index": [1, 2, 3, 4], "period": [1, 2, 3, 4]})
        subs = pd.DataFrame({"period": [2, 3, np.nan], "sub_frame": [2, 3, 2]})
        m = stage14b.regulation(MatchData(1, players, frames, pd.DataFrame(), subs, {}))
        self.assertEqual(m.players.period.tolist(), [1, 2])
        self.assertEqual(m.frames.period.tolist(), [1, 2])
        self.assertEqual(len(m.substitutions), 2)          # the period-3 substitution is dropped

    def test_most_often_and_ties(self) -> None:
        self.assertEqual(stage14b.most_often([50, 25, 100, 100, 100], {}, lambda v: v), 100)
        self.assertEqual(stage14b.most_often([50, 100], {50: 10, 100: 9}, lambda v: v), 50)   # pooled top-1
        self.assertEqual(stage14b.most_often([50, 100], {50: 9, 100: 9}, lambda v: v), 100)   # cautious

    def test_new_matches_never_in_training(self) -> None:
        new = stage14b.new_matches()
        self.assertEqual(len(new), 12)
        self.assertFalse(set(new) & set(splits.DEV_MATCHES))
        self.assertFalse(set(new) & set(splits.PHASE3_LOCKED_MATCHES))
        stage14b.check_not_new(splits.DEV_MATCHES)
        for m in new:
            with self.assertRaises(ValueError):
                stage14b.check_not_new(list(splits.DEV_MATCHES) + [m])

    @unittest.skipUnless(HAVE_RESULTS, "Stage 13/14 results not available")
    def test_fixed_settings_from_committed_results(self) -> None:
        s = stage14b.check_fixed()
        self.assertEqual((s["margin"], s["tau"]), (100.0, 0.5))

    @unittest.skipUnless((EXPORT / "3812").is_dir(), "exports not available")
    def test_development_matches_are_regulation_only(self) -> None:
        for m in splits.DEV_MATCHES:
            p = pd.read_parquet(EXPORT / str(m) / "players.parquet", columns=["period"]).period.dropna().unique()
            self.assertTrue(set(int(x) for x in p) <= {1, 2}, m)

    @unittest.skipUnless((EXPORT / "10508").is_dir(), "exports not available")
    def test_extra_time_match_cut_to_regulation(self) -> None:
        from app.reid.data import load_match

        full = load_match(10508)
        cut = stage14b.regulation(full)
        self.assertGreater(int(full.players.period.max()), 2)
        self.assertEqual(int(cut.players.period.max()), 2)
        self.assertEqual(len(cut.players), int((full.players.period <= 2).sum()))
        self.assertLessEqual(int(cut.players.frame_index.max()),
                             int(full.frames[full.frames.period == 2].frame_index.max()))


def _new_match_replay_tests():
    """The Stage 14 leak tests, on the first 12 minutes of new match 3824 (regulation-cut)."""
    from tests import test_reid_checker as T

    if not (EXPORT / "3824").is_dir() or not T.HAVE_DATA:
        return None

    class NewMatchReplayTests(T.ReplayTests):
        @classmethod
        def setUpClass(cls) -> None:
            super().setUpClass()
            _, cls.built = stage14b.build(3824)
            cls.last = int(cls.built.players.frame_index.min()) + 30 * 60 * 12

    return NewMatchReplayTests


NewMatchReplayTests = _new_match_replay_tests()
if NewMatchReplayTests is None:
    del NewMatchReplayTests


if __name__ == "__main__":
    unittest.main()
