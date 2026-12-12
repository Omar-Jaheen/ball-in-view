"""Phase 3, Stage 15b: rules (fixed settings from committed Stage 15 results, no new match in training or
zones) and the Stage 15 leak tests repeated on the first picked new match (first 12 minutes)."""

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from app.reid import lineup as L
from app.reid import new15b, splits
from app.reid import stage15 as S
from app.reid import stage15b as B

EXPORT = Path(__file__).resolve().parents[1] / "exports"
FIRST_NEW = new15b.picked()[0]
HAVE_RESULTS = all(S.path(f"outer{k}").exists() for k in range(S.N))
HAVE_NEW = (EXPORT / str(FIRST_NEW)).is_dir() and all((EXPORT / str(m)).is_dir() for m in (3813, 3814))


def _lineup_tests():
    spec = importlib.util.spec_from_file_location("lineup_tests", Path(__file__).with_name("test_reid_lineup.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RuleTests(unittest.TestCase):
    def test_new_matches_never_in_training(self) -> None:
        new = B.new_matches()
        self.assertEqual(len(new), 12)
        self.assertFalse(set(new) & set(S.DEV24))
        self.assertFalse(set(new) & set(splits.PHASE3_LOCKED_MATCHES))
        B.check_not_new(S.DEV24)
        for m in new:
            with self.assertRaises(ValueError):
                B.check_not_new(list(S.DEV24) + [m])
            with self.assertRaises(ValueError):            # Stage 15 training / zones refuse a new match
                S.check_ids([m])

    def test_plain_data_refuses_new_match(self) -> None:
        with self.assertRaises(ValueError):
            S.Data().rebuild(FIRST_NEW)

    @unittest.skipUnless(HAVE_RESULTS, "Stage 15 results not available")
    def test_fixed_settings_from_committed_results(self) -> None:
        s = B.check_fixed()
        self.assertEqual((s["margin"], s["w_b"], s["w_c"]), (100.0, 1.0, 1.0))
        self.assertEqual(s["margins"], [100.0] * 5)


@unittest.skipUnless(HAVE_NEW, "exports not available")
class NewMatchDataTests(unittest.TestCase):
    def test_kickoff_numbering_and_roster_fields(self) -> None:
        from app.reid.data import load_match
        from app.reid.errors import roster_positions

        D = B.NewData()
        built = D.rebuild(FIRST_NEW)
        lu = D.lineup(FIRST_NEW, built)
        self.assertEqual(lu.groups, roster_positions(load_match(FIRST_NEW)))
        ip = pd.read_csv(EXPORT / str(FIRST_NEW) / "initial_players.csv")
        self.assertEqual(sorted(lu.groups), sorted(ip[ip.starter].initial_app_player_id.astype(int)))
        for r in L.read_roster(FIRST_NEW):
            self.assertEqual(set(r), {"side", "shirt", "started", "group"})

    def test_regulation_only(self) -> None:
        built = B.NewData().rebuild(FIRST_NEW)
        self.assertLessEqual(int(built.players.period.max()), 2)


if HAVE_NEW:
    _T = _lineup_tests()

    class NewMatchReplayTests(_T.ReplayTests):
        """Stage 15 replay leak tests (identity / person-link / key shuffles, off-camera removed, nothing after
        the cut, group shuffle, no Event Data) for a, b, c on the first picked Stage 15b match."""

        match = FIRST_NEW

        @classmethod
        def setUpClass(cls) -> None:
            with mock.patch.object(S, "Data", B.NewData):
                super().setUpClass()


if __name__ == "__main__":
    unittest.main()
