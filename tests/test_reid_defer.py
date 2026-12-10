"""Phase 3, Stage 16: deferred decisions. Pure rules (window at a re-check, guarded choice, grid order) and
replay leak tests on an old (3812) and a new (3823, Stage 15b) match, first 12 minutes; ranker trained on 3813,
zones from 3813 + 3814: off = (b) exactly; identity / person-link / key shuffles; off-camera removed; nothing
after the cut; a decision delayed to t uses nothing after t; a crossed-off name was seen elsewhere before t;
no Event Data read."""

import unittest
from dataclasses import replace as dc_replace
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from app.reid import defer as DF
from app.reid import stage16 as G

EXPORT = Path(__file__).resolve().parents[1] / "exports"
HAVE_DATA = all((EXPORT / str(m)).is_dir() for m in (3812, 3813, 3814, 3823))
DEFER = (3, 0.4, 10.0)


class PureTests(unittest.TestCase):
    def test_window_ends_at_the_check(self) -> None:
        self.assertEqual(DF.pseudo_frame(100, 130), 126)      # window 126..130: nothing after t = 130
        self.assertEqual(DF.pseudo_frame(100, 102), 100)      # never before the entry (ordinary entry window)

    def test_grid_order_less_waiting_first(self) -> None:
        s = G.settings(G.FULL_GRID)
        self.assertEqual(s[0], G.OFF)
        self.assertEqual(len(s), 9)
        self.assertEqual(s[1], (2, 0.2, 3.0))
        self.assertEqual(s[-1], (3, 0.4, 10.0))

    def test_guarded_choice(self) -> None:
        order = [G.OFF, (2, 0.2, 3.0), (3, 0.2, 3.0)]
        rows = pd.DataFrame([
            {"setting": G.OFF, "hits": 100, "n": 200, "right_rows": 500, "rows": 1000},
            {"setting": (2, 0.2, 3.0), "hits": 120, "n": 200, "right_rows": 499, "rows": 1000},   # lower frame acc.
            {"setting": (3, 0.2, 3.0), "hits": 110, "n": 200, "right_rows": 500, "rows": 1000}])
        c = G.choose(rows, order)
        self.assertEqual(c["chosen"], (3, 0.2, 3.0))
        self.assertEqual(c["excluded"], [(2, 0.2, 3.0)])
        rows.loc[2, "hits"] = 100                                # tie with off -> off (less waiting)
        self.assertEqual(G.choose(rows, order)["chosen"], G.OFF)
        rows.loc[0, "right_rows"] = 900                          # everything excluded -> off is always allowed
        c = G.choose(rows, order)
        self.assertEqual(c["chosen"], G.OFF)
        self.assertEqual(len(c["excluded"]), 2)


@unittest.skipUnless(HAVE_DATA, "exports not available")
class ReplayTests(unittest.TestCase):
    match = 3812

    @classmethod
    def setUpClass(cls) -> None:
        from app.reid import chained_final as F
        from app.reid.stage13 import truncate

        cls.F, cls.truncate = F, staticmethod(truncate)
        D = G.Data()
        cls.D = D
        cls.tr = G.train(D, [3813], (42,))
        cls.tr["anchor_zones"] = D.zones([3813, 3814])
        cls.blocks = F.final_blocks()
        cls.built = D.rebuild(cls.match)
        cls.lineup = D.lineup(cls.match, cls.built)
        cls.last = int(cls.built.players.frame_index.min()) + 30 * 60 * 12
        cls.base = cls.outcome(cls.built, DEFER)

    @classmethod
    def outcome(cls, built, setting, key_seed=None, last=None, updated=True, lineup=None):
        F = cls.F
        obs = cls.truncate(F.observe(built, key_seed=key_seed), last or cls.last)
        record = []
        chain, result = G.replay(obs, lineup or cls.lineup, cls.tr, 42, cls.blocks, setting, updated, record)
        e = obs.built.entries
        pred = result.predictions
        dec = pd.DataFrame({"frame": e.frame_index.reindex(pred.entry_index).to_numpy(),
                            "app": e.app_player_id.reindex(pred.entry_index).to_numpy(),
                            "answer": pred.predicted_real_id.to_numpy(),
                            "decided": pred.decided_frame.to_numpy(),
                            "waited": pred.abstained.to_numpy()}).sort_values(["frame", "app"]).reset_index(drop=True)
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
        da, db = (x["dec"][x["dec"].decided <= upto].reset_index(drop=True) for x in (a, b))
        self.assertTrue(da.equals(db), "decisions up to the cut differ")
        self.assertEqual([x for x in a["events"] if x[0] <= upto], [x for x in b["events"] if x[0] <= upto])

    def test_off_is_b_exactly(self) -> None:
        from app.reid import lineup as L

        F = self.F
        obs = self.truncate(F.observe(self.built), self.last)
        chain = L.ZoneAnchorChain(obs, self.lineup, self.tr["anchor_zones"], G.W)
        cost = F.label_cost_fn(self.tr["models"][42], self.tr["setting"], chain, self.blocks)
        from app.reid.stage13 import opts_for

        ref = chain.run_plus(cost, opts_for(G.MARGIN))
        off = self.outcome(self.built, G.OFF)
        self.assertTrue(np.array_equal(ref.predictions.predicted_real_id.to_numpy(),
                                       off["result"].predictions.predicted_real_id.to_numpy()))
        self.assertEqual(chain.timelines, off["chain"].timelines)

    def test_defers_and_ends(self) -> None:
        r = self.base["result"].predictions
        self.assertGreater(int(r.abstained.sum()), 20)
        self.assertTrue(set(r.ended) <= set(DF.ENDED))
        self.assertTrue(len(self.base["chain"].checks) > 0)
        self.assertGreater(self.base["chain"].counters["anchor_checks"], 0)     # (b) still runs underneath

    def test_window_ends_at_each_check(self) -> None:
        ch = self.base["chain"]
        for i, now, p in ch.checks:
            f0 = ch.first_frame[i]
            self.assertTrue(p + 4 <= now or p == f0)
            self.assertGreaterEqual(p, f0)

    def test_crossed_off_seen_elsewhere_before_t(self) -> None:
        ch = self.base["chain"]
        self.assertGreater(len(ch.crossed), 0)
        st = ch.stays
        for c in ch.crossed:
            f0, own = ch.first_frame[c["entry_index"]], ch.entry_stay[c["entry_index"]]
            self.assertTrue(c["evidence"])
            for s in c["evidence"]:
                self.assertNotEqual(s, own)
                self.assertLessEqual(int(st.start_frame.iat[s]), c["now"] - 1)
                self.assertGreaterEqual(int(st.end_frame.iat[s]), f0)

    def test_name_seen_elsewhere_never_given(self) -> None:
        g = self.base["chain"].given
        self.assertGreater(len(g), 0)
        for x in g:
            self.assertNotIn(x["label"], x["seen"])

    def test_one_name_per_player_in_a_joint_decision(self) -> None:
        ch = self.base["chain"]
        g = pd.DataFrame(ch.given)
        g["team"] = [str(ch.entries.at[i, "team"]) for i in g.entry_index]
        named = g[g.label >= 0]
        self.assertFalse(named.duplicated(["now", "team", "label"]).any())

    def test_shuffles_change_nothing(self) -> None:
        from app.reid.stage13 import shuffle_identities, shuffle_person_links

        for name, other, ks in (("identities", shuffle_identities(self.built), None),
                                ("person links", shuffle_person_links(self.built), None), ("keys", self.built, 5)):
            with self.subTest(shuffle=name):
                self.assertSame(self.base, self.outcome(other, DEFER, key_seed=ks))

    def test_off_camera_positions_unused(self) -> None:
        p = self.built.players.copy()
        off = p.in_synthetic_cam != 1
        p.loc[off, "x"] = np.float32(-999.0)
        p.loc[off, "y"] = np.float32(999.0)
        self.assertSame(self.base, self.outcome(dc_replace(self.built, players=p), DEFER))

    def test_nothing_after_the_cut(self) -> None:
        short = self.last - 30 * 60 * 4
        self.assertSame(self.outcome(self.built, DEFER, last=short), self.base, upto=short - 5)

    def test_delayed_decision_uses_nothing_after_t(self) -> None:
        """Cut the match at each picked deferred decision's time t: same answer, same time."""
        r = self.base["result"].predictions
        e = self.base["obs"].built.entries
        first = e.frame_index.reindex(r.entry_index).to_numpy()
        late = r[(r.abstained.to_numpy()) & (r.decided_frame.to_numpy() >= first + 4)]
        self.assertGreater(len(late), 3)
        picks = late.iloc[np.linspace(0, len(late) - 1, 3).astype(int)]
        for _, row in picks.iterrows():
            t = int(row.decided_frame)
            cut = self.outcome(self.built, DEFER, last=t)["result"].predictions.set_index("entry_index")
            with self.subTest(entry=int(row.entry_index), t=t):
                self.assertEqual(int(cut.at[row.entry_index, "predicted_real_id"]), int(row.predicted_real_id))
                self.assertEqual(int(cut.at[row.entry_index, "decided_frame"]), t)

    def test_entry_inputs_variant_differs(self) -> None:
        o = self.outcome(self.built, DEFER, updated=False)
        self.assertEqual(len(o["chain"].checks), 0)
        self.assertFalse(self.base["dec"].equals(o["dec"]))

    def test_no_event_data_read(self) -> None:
        from app.data_source import Dataset

        real = Dataset._open_binary

        def guard(self_, rel):
            if str(rel).startswith("Event Data"):
                raise AssertionError(f"Event Data read: {rel}")
            return real(self_, rel)

        from app.reid import lineup as L

        with mock.patch.object(Dataset, "_open_binary", guard):
            lu = L.lineup_for(self.match, self.built, L.read_roster(self.match))
            self.outcome(self.built, DEFER, lineup=lu)


class NewMatchReplayTests(ReplayTests):
    match = 3823


if __name__ == "__main__":
    unittest.main()
