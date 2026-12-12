"""Phase 3, Stage 15: line-up roles. Kick-off numbering, allowed roster fields, attack direction, zones from
training matches only, no Event Data, group-shuffle sensitivity, and the Stage 13/14 replay leak tests for the
three new arms (a, b, c) on an old (3812) and a new (3824) match."""

import unittest
from dataclasses import replace as dc_replace
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from app.reid import lineup as L

EXPORT = Path(__file__).resolve().parents[1] / "exports"
HAVE_DATA = all((EXPORT / str(m)).is_dir() for m in (3812, 3813, 3814, 3824))


def fake_numbering():
    rows = [(i + 1, "home" if i < 11 else "away", str(i + 1)) for i in range(22)]
    return pd.DataFrame(rows, columns=["label", "side", "shirt"])


def fake_roster(groups=None):
    groups = groups or (["GK", "LB", "LCB", "RCB", "RB", "CM", "CM", "AM", "LW", "RW", "CF"] * 2)
    r = [{"side": "home" if i < 11 else "away", "shirt": str(i + 1), "started": True, "group": groups[i]}
         for i in range(22)]
    r += [{"side": "home", "shirt": "30", "started": False, "group": "CF"},
          {"side": "away", "shirt": "31", "started": False, "group": "GK"}]
    return r


class PureTests(unittest.TestCase):
    def test_label_groups_kickoff_starters_only(self) -> None:
        g = L.label_groups(fake_numbering(), fake_roster())
        self.assertEqual(sorted(g), list(range(1, 23)))
        self.assertEqual(g[1], "GK")
        bench = fake_roster()
        for r in bench:
            if not r["started"]:
                r["group"] = "DM"                          # bench tags never reach a label
        self.assertEqual(L.label_groups(fake_numbering(), bench), g)

    def test_label_groups_refuses_non_lineup(self) -> None:
        n = fake_numbering()
        n.loc[0, "shirt"] = "30"                          # a substitute is not a kick-off starter
        with self.assertRaises(ValueError):
            L.label_groups(n, fake_roster())

    def test_parent_groups(self) -> None:
        z = L.Zones({"CM": (0, 0), "CB": (-10, 0), "MCB": (-12, 0), "LW": (5, 5)},
                    {"CM": (5, 5), "CB": (5, 5), "MCB": (5, 5), "LW": (5, 5)},
                    {"CM": 40, "CB": 40, "MCB": 3, "DM": 1, "LW": 30})
        self.assertEqual(z.of("MCB"), "CB")
        self.assertEqual(z.of("DM"), "CM")
        self.assertEqual(z.of("LM"), "LW")
        self.assertEqual(z.of("CM"), "CM")

    def test_loo_median(self) -> None:
        key = np.array([0, 0, 0, 1, 1])
        vx = np.array([1.0, 2.0, 10.0, 5.0, 6.0])
        mx, _ = L._loo_median(key, vx, vx, 2)
        self.assertEqual(mx[0], 6.0)                      # median of 2 and 10
        self.assertTrue(np.isnan(mx[3]))                  # only one other team-mate


@unittest.skipUnless(HAVE_DATA, "exports not available")
class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from app.reid import stage15 as S

        cls.S = S
        cls.D = S.Data()
        cls.built = cls.D.rebuild(3812)

    def test_roster_fields_only(self) -> None:
        for r in L.read_roster(3812):
            self.assertEqual(set(r), {"side", "shirt", "started", "group"})

    def test_kickoff_numbering_matches_lineup(self) -> None:
        """Label -> group from the kick-off numbering equals the starters' roster positions (Stage 14 check)."""
        from app.reid.data import load_match
        from app.reid.errors import roster_positions

        lu = self.D.lineup(3812, self.built)
        self.assertEqual(lu.groups, roster_positions(load_match(3812)))
        ip = pd.read_csv(EXPORT / "3812" / "initial_players.csv")
        self.assertEqual(sorted(lu.groups), sorted(ip[ip.starter].initial_app_player_id.astype(int)))

    def test_lineup_ignores_who_is_where(self) -> None:
        """Groups never depend on positions or identities: shuffled identities and positions, same groups."""
        from app.reid.stage13 import shuffle_identities

        b = shuffle_identities(self.built)
        p = b.players.copy()
        rng = np.random.default_rng(1)
        p["x"] = rng.permutation(p.x.to_numpy())
        b2 = dc_replace(b, players=p)
        self.assertEqual(L.lineup_for(3812, b2, self.D.roster(3812)).groups, self.D.lineup(3812).groups)

    def test_attack_direction_in_view_only(self) -> None:
        p = self.built.players.copy()
        off = p.in_synthetic_cam != 1
        p.loc[off, "x"] = np.float32(999.0)
        a1 = L.attack_directions(self.built.players, self.built.clock)
        a2 = L.attack_directions(p, self.built.clock)
        self.assertEqual(a1, a2)

    def test_zones_from_training_matches_only(self) -> None:
        z1 = self.D.zones([3813, 3814])
        self.assertEqual(z1.matches, (3813, 3814))
        with mock.patch.object(L, "read_roster", side_effect=AssertionError("roster read")):
            z2 = self.D.zones([3813, 3814])               # cached samples: no other match's roster is read
        self.assertEqual(z1.mean, z2.mean)

    def test_no_event_data_read(self) -> None:
        """Roster, numbering, attack direction and zones with every Event Data read made to fail."""
        from app.data_source import Dataset

        real = Dataset._open_binary

        def guard(self_, rel):
            if str(rel).startswith("Event Data"):
                raise AssertionError(f"Event Data read: {rel}")
            return real(self_, rel)

        with mock.patch.object(Dataset, "_open_binary", guard):
            D = self.S.Data()
            D._lineup = {}
            lu = L.lineup_for(3812, self.built, L.read_roster(3812))
            samples = L.zone_samples(3812, self.built, lu, L.own_tags(3812, L.read_roster(3812)))
            L.fit_zones(samples)
        self.assertEqual(len(lu.groups), 22)


@unittest.skipUnless(HAVE_DATA, "exports not available")
class ReplayTests(unittest.TestCase):
    """First 12 minutes of 3812 (old) and 3824 (new); rankers trained on 3813, zones from 3813 + 3814."""

    match = 3812

    @classmethod
    def setUpClass(cls) -> None:
        from app.reid import chained_final as F
        from app.reid import stage15 as S
        from app.reid.stage13 import truncate

        cls.F, cls.S, cls.truncate = F, S, staticmethod(truncate)
        D = S.Data()
        cls.D = D
        cls.zones = D.zones([3813, 3814])
        cls.base = S.train(D, [3813], (42,), None)
        cls.base["anchor_zones"] = cls.zones
        cls.a = S.train(D, [3813], (42,), cls.zones)
        cls.blocks = F.final_blocks()
        cls.built = D.rebuild(cls.match)
        cls.roster = D.roster(cls.match)
        cls.last = int(cls.built.players.frame_index.min()) + 30 * 60 * 12

    def arms(self):
        return (("a", self.a, None), ("b", self.base, 0.5), ("c", self.a, 1.0))

    def outcome(self, built, tr, w, key_seed=None, last=None, lineup=None):
        F = self.F
        obs = self.truncate(F.observe(built, key_seed=key_seed), last or self.last)
        lu = lineup or L.lineup_for(self.match, built, self.roster)
        record = []
        chain, result = self.S.replay(obs, lu, tr, 42, self.blocks, 50.0, w, record)
        e = obs.built.entries
        pred = result.predictions
        dec = pd.DataFrame({"frame": e.frame_index.reindex(pred.entry_index).to_numpy(),
                            "app": e.app_player_id.reindex(pred.entry_index).to_numpy(),
                            "answer": pred.predicted_real_id.to_numpy()}).sort_values(["frame", "app"])
        tab = pd.concat(record, ignore_index=True)
        tab["frame"] = e.frame_index.reindex(tab.entry_index).to_numpy()
        tab["app"] = e.app_player_id.reindex(tab.entry_index).to_numpy()
        order = np.lexsort((tab.candidate.to_numpy(), tab.app.to_numpy(), tab.frame.to_numpy()))
        X = np.vstack(tab._X.to_numpy())[order]
        key = tab[["frame", "app", "candidate"]].to_numpy()[order]
        app_of = obs.built.players.groupby("player_slot").app_player_id.first()
        ev = sorted((int(f), int(app_of[int(chain.s_slot[i])]), int(lab))
                    for i, steps in enumerate(chain.timelines) for f, lab in steps)
        return {"dec": dec.reset_index(drop=True), "X": X, "key": key, "events": ev}

    def assertSame(self, a, b, upto=None):
        if upto is not None:
            ka, kb = a["key"][:, 0] <= upto, b["key"][:, 0] <= upto
            a = {"dec": a["dec"][a["dec"].frame <= upto].reset_index(drop=True), "X": a["X"][ka], "key": a["key"][ka],
                 "events": [x for x in a["events"] if x[0] <= upto]}
            b = {"dec": b["dec"][b["dec"].frame <= upto].reset_index(drop=True), "X": b["X"][kb], "key": b["key"][kb],
                 "events": [x for x in b["events"] if x[0] <= upto]}
        self.assertTrue(np.array_equal(a["key"], b["key"]), "rows differ")
        self.assertTrue(np.array_equal(a["X"], b["X"], equal_nan=True), "inputs differ")
        self.assertTrue(a["dec"].equals(b["dec"]), "decisions differ")
        self.assertEqual(a["events"], b["events"], "name changes differ")

    def test_lineup_inputs_present(self) -> None:
        o = self.outcome(self.built, self.a, None)
        d = o["X"][:, -4]
        self.assertGreater(np.isfinite(d).mean(), 0.5)
        self.assertEqual(set(np.unique(o["X"][:, -1])), {0.0, 1.0})

    def test_shuffles_change_nothing(self) -> None:
        from app.reid.stage13 import shuffle_identities, shuffle_person_links

        for name, tr, w in self.arms():
            base = self.outcome(self.built, tr, w)
            self.assertGreater(len(base["X"]), 1000)
            for other, ks in ((shuffle_identities(self.built), None), (shuffle_person_links(self.built), None),
                              (self.built, 5)):
                with self.subTest(arm=name):
                    self.assertSame(base, self.outcome(other, tr, w, key_seed=ks))

    def test_off_camera_positions_unused(self) -> None:
        p = self.built.players.copy()
        off = p.in_synthetic_cam != 1
        p.loc[off, "x"] = np.float32(-999.0)
        p.loc[off, "y"] = np.float32(999.0)
        b2 = dc_replace(self.built, players=p)
        for name, tr, w in self.arms():
            with self.subTest(arm=name):
                self.assertSame(self.outcome(self.built, tr, w), self.outcome(b2, tr, w))

    def test_nothing_after_the_cut(self) -> None:
        short = self.last - 30 * 60 * 4
        for name, tr, w in self.arms():
            with self.subTest(arm=name):
                self.assertSame(self.outcome(self.built, tr, w, last=short), self.outcome(self.built, tr, w),
                                upto=short - 5)

    def test_group_shuffle_changes_inputs(self) -> None:
        """Shuffling position groups within a team must change the line-up inputs and the re-anchoring."""
        lu = L.lineup_for(self.match, self.built, self.roster)
        rng = np.random.default_rng(3)
        g2 = dict(lu.groups)
        for side in ("home", "away"):
            labs = [l for l, s in lu.side.items() if s == side]
            for l, v in zip(labs, rng.permutation([lu.groups[x] for x in labs])):
                g2[l] = v
        lu2 = dc_replace(lu, groups=g2)
        a1 = self.outcome(self.built, self.a, None, lineup=lu)
        a2 = self.outcome(self.built, self.a, None, lineup=lu2)
        self.assertFalse(np.array_equal(a1["X"][:, -4:], a2["X"][:, -4:], equal_nan=True))
        b1 = self.outcome(self.built, self.base, 1.0, lineup=lu)
        b2 = self.outcome(self.built, self.base, 1.0, lineup=lu2)
        self.assertNotEqual(b1["events"], b2["events"])

    def test_no_event_data_read_during_replay(self) -> None:
        from app.data_source import Dataset

        real = Dataset._open_binary

        def guard(self_, rel):
            if str(rel).startswith("Event Data"):
                raise AssertionError(f"Event Data read: {rel}")
            return real(self_, rel)

        with mock.patch.object(Dataset, "_open_binary", guard):
            for name, tr, w in self.arms():
                self.outcome(self.built, tr, w, lineup=L.lineup_for(self.match, self.built, L.read_roster(self.match)))


class NewMatchReplayTests(ReplayTests):
    match = 3824


if __name__ == "__main__":
    unittest.main()
