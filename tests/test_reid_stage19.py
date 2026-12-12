"""Phase 3, Stage 19: rules of the final locked test (manifest, no locked match in training or zones, fixed
settings) and the leak tests on one locked match (3818, first 12 minutes; rankers trained on 3813, zones from 3813
+ 3814) for the 3 arms: identity / person-link / key shuffles, off-camera removed, nothing after the cut, no Event
Data read, kick-off numbering, regulation only. The locked-match tests run only with REID_PHASE3_FINAL=1 and show
only pass/fail (equality checks), never an accuracy or a score."""

import os
import unittest
from dataclasses import replace as dc_replace
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from app.reid import lineup as L
from app.reid import splits
from app.reid import stage16 as G
from app.reid import stage19 as B

EXPORT = Path(__file__).resolve().parents[1] / "exports"
LEAK_MATCH = 3818
FINAL = os.environ.get(splits.PHASE3_ALLOW_ENV) == "1"
HAVE_LOCKED = FINAL and B.exported(LEAK_MATCH) and all((EXPORT / str(m)).is_dir() for m in (3813, 3814))


class RuleTests(unittest.TestCase):
    def test_manifest_and_picks(self) -> None:
        man = B.manifest()
        self.assertEqual(tuple(man["picked"]), (3818, 3837, 3841, 10507))
        self.assertEqual(tuple(man["replacements"]), (3846, 3840, 10511, 3838))

    def test_no_locked_match_in_training_or_zones(self) -> None:
        man = B.manifest()
        locked = set(man["picked"]) | set(man["replacements"])
        self.assertFalse(locked & set(B.DEV36))
        self.assertEqual(len(B.DEV36), 36)
        B.check_not_locked(B.DEV36)
        for m in locked:
            with self.assertRaises(ValueError):
                B.check_not_locked(list(B.DEV36) + [m])
            with self.assertRaises((ValueError, splits.FinalTestLocked)):     # training / zones refuse it
                G.check_ids([m])

    def test_locked_refused_without_the_flag(self) -> None:
        with mock.patch.dict(os.environ, {splits.PHASE3_ALLOW_ENV: "0"}):
            with self.assertRaises(splits.FinalTestLocked):
                B.FinalData().rebuild(LEAK_MATCH)
            with self.assertRaises(splits.FinalTestLocked):
                B.export()

    def test_fixed_settings_are_the_committed_decisions(self) -> None:
        self.assertEqual((B.MARGIN, B.W), (G.MARGIN, G.W))
        self.assertEqual((B.MARGIN, B.W), (100.0, 1.0))
        self.assertEqual(B.ARMS, ("b", "anchored", "plain"))


@unittest.skipUnless(HAVE_LOCKED, "locked-match leak tests need REID_PHASE3_FINAL=1 and the 3818 export")
class LockedDataTests(unittest.TestCase):
    def test_kickoff_numbering_and_roster_fields(self) -> None:
        from app.reid.data import load_match
        from app.reid.errors import roster_positions

        D = B.FinalData()
        built = D.rebuild(LEAK_MATCH)
        lu = D.lineup(LEAK_MATCH, built)
        self.assertEqual(lu.groups, roster_positions(load_match(LEAK_MATCH)))
        ip = pd.read_csv(EXPORT / str(LEAK_MATCH) / "initial_players.csv")
        self.assertEqual(sorted(lu.groups), sorted(ip[ip.starter].initial_app_player_id.astype(int)))
        for r in L.read_roster(LEAK_MATCH):
            self.assertEqual(set(r), {"side", "shirt", "started", "group"})

    def test_regulation_only(self) -> None:
        built = B.FinalData().rebuild(LEAK_MATCH)
        self.assertLessEqual(int(built.players.period.max()), 2)


@unittest.skipUnless(HAVE_LOCKED, "locked-match leak tests need REID_PHASE3_FINAL=1 and the 3818 export")
class LockedReplayTests(unittest.TestCase):
    match = LEAK_MATCH

    @classmethod
    def setUpClass(cls) -> None:
        from app.reid import chained_final as F
        from app.reid.stage13 import truncate

        cls.F, cls.truncate = F, staticmethod(truncate)
        D = B.FinalData()
        cls.tr = G.train(D, [3813], (42,))
        cls.tr["anchor_zones"] = D.zones([3813, 3814])
        cls.blocks = F.final_blocks()
        cls.built = D.rebuild(cls.match)
        cls.lineup = D.lineup(cls.match, cls.built)
        cls.last = int(cls.built.players.frame_index.min()) + 30 * 60 * 12
        cls.base = {arm: cls.outcome(cls.built, arm) for arm in B.ARMS}

    @classmethod
    def outcome(cls, built, arm, key_seed=None, last=None, lineup=None):
        F = cls.F
        obs = cls.truncate(F.observe(built, key_seed=key_seed), last or cls.last)
        record = []
        chain, result = B.replay(obs, lineup or cls.lineup, cls.tr, 42, cls.blocks, arm, record)
        e = obs.built.entries
        pred = result.predictions
        dec = pd.DataFrame({"frame": e.frame_index.reindex(pred.entry_index).to_numpy(),
                            "app": e.app_player_id.reindex(pred.entry_index).to_numpy(),
                            "answer": pred.predicted_real_id.to_numpy()}).sort_values(["frame", "app"]).reset_index(drop=True)
        X = np.vstack([np.vstack(t._X.to_numpy()) for t in record])
        Xs = np.nan_to_num(X, nan=-12345.0)
        Xs = Xs[np.lexsort(Xs.T[::-1])]
        app_of = obs.built.players.groupby("player_slot").app_player_id.first()
        ev = sorted((int(f), int(app_of[int(chain.s_slot[i])]), int(lab))
                    for i, steps in enumerate(chain.timelines) for f, lab in steps)
        return {"dec": dec, "X": Xs, "events": ev, "chain": chain, "obs": obs, "result": result}

    def assertSame(self, a, b, upto=None):
        if upto is None:
            self.assertTrue(np.array_equal(a["X"], b["X"]), "inputs differ")
            self.assertTrue(a["dec"].equals(b["dec"]), "decisions differ")
            self.assertEqual(a["events"], b["events"], "name changes differ")
            return
        da, db = (x["dec"][x["dec"].frame <= upto].reset_index(drop=True) for x in (a, b))
        self.assertTrue(da.equals(db), "decisions up to the cut differ")
        self.assertEqual([x for x in a["events"] if x[0] <= upto], [x for x in b["events"] if x[0] <= upto])

    def test_arms_are_the_committed_methods(self) -> None:
        from app.reid import stage15 as S

        for arm, margin, w in (("b", 100.0, 1.0), ("anchored", 100.0, None), ("plain", float("inf"), None)):
            with self.subTest(arm=arm):
                obs = self.truncate(self.F.observe(self.built), self.last)
                _, ref = S.replay(obs, self.lineup, dict(self.tr, zones=None), 42, self.blocks, margin, w)
                got = self.base[arm]["result"].predictions.predicted_real_id.to_numpy()
                self.assertTrue(np.array_equal(ref.predictions.predicted_real_id.to_numpy(), got))
        self.assertNotEqual(self.base["b"]["events"], self.base["anchored"]["events"])
        self.assertNotEqual(self.base["anchored"]["events"], self.base["plain"]["events"])

    def test_shuffles_change_nothing(self) -> None:
        from app.reid.stage13 import shuffle_identities, shuffle_person_links

        for name, other, ks in (("identities", shuffle_identities(self.built), None),
                                ("person links", shuffle_person_links(self.built), None), ("keys", self.built, 5)):
            for arm in B.ARMS:
                with self.subTest(shuffle=name, arm=arm):
                    self.assertSame(self.base[arm], self.outcome(other, arm, key_seed=ks))

    def test_off_camera_positions_unused(self) -> None:
        p = self.built.players.copy()
        off = p.in_synthetic_cam != 1
        p.loc[off, "x"] = np.float32(-999.0)
        p.loc[off, "y"] = np.float32(999.0)
        other = dc_replace(self.built, players=p)
        for arm in B.ARMS:
            with self.subTest(arm=arm):
                self.assertSame(self.base[arm], self.outcome(other, arm))

    def test_nothing_after_the_cut(self) -> None:
        short = self.last - 30 * 60 * 4
        for arm in B.ARMS:
            with self.subTest(arm=arm):
                self.assertSame(self.outcome(self.built, arm, last=short), self.base[arm], upto=short - 5)

    def test_no_event_data_read(self) -> None:
        from app.data_source import Dataset

        real = Dataset._open_binary

        def guard(self_, rel):
            if str(rel).startswith("Event Data"):
                raise AssertionError(f"Event Data read: {rel}")
            return real(self_, rel)

        with mock.patch.object(Dataset, "_open_binary", guard):
            lu = L.lineup_for(self.match, self.built, L.read_roster(self.match))
            for arm in B.ARMS:
                self.outcome(self.built, arm, lineup=lu)


if __name__ == "__main__":
    unittest.main()
