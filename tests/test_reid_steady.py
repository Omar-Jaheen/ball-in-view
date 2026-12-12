"""Phase 3, Stage 17: steadier re-anchoring. Pure rules (grid order, guarded choice, relabel counting) and replay
leak tests on an old (3812) and a new (3823, Stage 15b) match, first 12 minutes; ranker trained on 3813, zones from
3813 + 3814: (3 s, 1, off) = (b) exactly; identity / person-link / key shuffles; off-camera removed; nothing after
the cut; the W-second window uses only in-view frames up to the check; patience uses only earlier checks; the entry
lead is the one recorded at the decision; protection ends with the time on screen; no Event Data read."""

import unittest
from dataclasses import replace as dc_replace
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from app.reid import errors16 as E
from app.reid import stage17 as G
from app.reid import steady as SD

EXPORT = Path(__file__).resolve().parents[1] / "exports"
HAVE_DATA = all((EXPORT / str(m)).is_dir() for m in (3812, 3813, 3814, 3823))
STEADY = (15.0, 3, 0.5)


class PureTests(unittest.TestCase):
    def test_grid_order_closest_to_b_first(self) -> None:
        s = G.settings(G.FULL_GRID)
        self.assertEqual(len(s), 8)
        self.assertEqual(s[0], G.BASE)
        self.assertEqual(s[1:4], [(3.0, 1, 0.5), (3.0, 3, None), (15.0, 1, None)])     # one knob: L, P, W
        self.assertEqual(s[4:7], [(3.0, 3, 0.5), (15.0, 1, 0.5), (15.0, 3, None)])
        self.assertEqual(s[7], (15.0, 3, 0.5))
        self.assertEqual(G.name_of(G.BASE), "(b)")
        self.assertEqual(G.name_of(STEADY), "W=15 s, P=3, L=0.5")

    def test_guarded_choice(self) -> None:
        order = [G.BASE, (3.0, 1, 0.5), (3.0, 3, None)]
        rows = pd.DataFrame([
            {"setting": G.BASE, "hits": 100, "n": 200, "right_rows": 500, "rows": 1000},
            {"setting": (3.0, 1, 0.5), "hits": 120, "n": 200, "right_rows": 499, "rows": 1000},   # lower frame acc.
            {"setting": (3.0, 3, None), "hits": 110, "n": 200, "right_rows": 500, "rows": 1000}])
        c = G.choose(rows, order)
        self.assertEqual(c["chosen"], (3.0, 3, None))
        self.assertEqual(c["excluded"], [(3.0, 1, 0.5)])
        rows.loc[2, "hits"] = 100                                # tie with (b) -> (b)
        self.assertEqual(G.choose(rows, order)["chosen"], G.BASE)
        rows.loc[0, "right_rows"] = 900                          # everything excluded -> (b) is always allowed
        c = G.choose(rows, order)
        self.assertEqual(c["chosen"], G.BASE)
        self.assertEqual(len(c["excluded"]), 2)

    def test_relabel_counting(self) -> None:
        # one person (truth 5), one stay; re-anchoring moves at frames 30 (fix), 60 (break), 90 (wrong -> wrong)
        t = np.arange(0, 400, dtype=float)
        lab = np.where(t < 30, 2, np.where(t < 60, 5, np.where(t < 90, 3, 4)))
        rows = pd.DataFrame({"frame": np.arange(400), "stay": 0, "team": "A", "truth": 5, "label": lab, "t": t,
                             "period": 1})
        r = E.relabels(rows, [(0, 30), (0, 60), (0, 90)])
        self.assertEqual((r["fix"], r["break"], r["swap"]), (1, 1, 1))
        self.assertEqual((r["fix_checked"], r["fix_held"]), (1, 0))      # wrong again 30 s after the fix


@unittest.skipUnless(HAVE_DATA, "exports not available")
class ReplayTests(unittest.TestCase):
    match = 3812

    @classmethod
    def setUpClass(cls) -> None:
        from app.reid import chained_final as F
        from app.reid.stage13 import truncate

        cls.F, cls.truncate = F, staticmethod(truncate)
        D = G.G.Data()
        cls.tr = G.G.train(D, [3813], (42,))
        cls.tr["anchor_zones"] = D.zones([3813, 3814])
        cls.blocks = F.final_blocks()
        cls.built = D.rebuild(cls.match)
        cls.lineup = D.lineup(cls.match, cls.built)
        cls.last = int(cls.built.players.frame_index.min()) + 30 * 60 * 12
        cls.base = cls.outcome(cls.built, STEADY)

    @classmethod
    def outcome(cls, built, setting, key_seed=None, last=None, lineup=None):
        F = cls.F
        obs = cls.truncate(F.observe(built, key_seed=key_seed), last or cls.last)
        record = []
        chain, result = G.replay(obs, lineup or cls.lineup, cls.tr, 42, cls.blocks, setting, record)
        e = obs.built.entries
        pred = result.predictions
        dec = pd.DataFrame({"frame": e.frame_index.reindex(pred.entry_index).to_numpy(),
                            "app": e.app_player_id.reindex(pred.entry_index).to_numpy(),
                            "answer": pred.predicted_real_id.to_numpy()}).sort_values(["frame", "app"]).reset_index(drop=True)
        X = np.vstack([np.vstack(t._X.to_numpy()) for t in record])
        Xs = np.nan_to_num(X, nan=-12345.0)
        Xs = Xs[np.lexsort(Xs.T[::-1])]
        app_of = obs.built.players.groupby("player_slot").app_player_id.first()
        app = lambda s: int(app_of[int(chain.s_slot[s])])                  # noqa: E731
        ev = sorted((int(f), app(i), int(lab)) for i, steps in enumerate(chain.timelines) for f, lab in steps)
        prot = sorted((int(chain.s_start[s]), app(s)) for s in chain.protected)
        return {"dec": dec, "X": Xs, "events": ev, "protected": prot, "chain": chain, "obs": obs, "result": result}

    def assertSame(self, a, b, upto=None):
        if upto is None:
            self.assertTrue(np.array_equal(a["X"], b["X"]), "inputs differ")
            self.assertTrue(a["dec"].equals(b["dec"]), "decisions differ")
            self.assertEqual(a["events"], b["events"], "name changes differ")
            self.assertEqual(a["protected"], b["protected"], "protected players differ")
            return
        da, db = (x["dec"][x["dec"].frame <= upto].reset_index(drop=True) for x in (a, b))
        self.assertTrue(da.equals(db), "decisions up to the cut differ")
        self.assertEqual([x for x in a["events"] if x[0] <= upto], [x for x in b["events"] if x[0] <= upto])

    def test_base_is_b_exactly(self) -> None:
        from app.reid import lineup as L
        from app.reid.stage13 import opts_for

        F = self.F
        obs = self.truncate(F.observe(self.built), self.last)
        chain = L.ZoneAnchorChain(obs, self.lineup, self.tr["anchor_zones"], G.W)
        cost = F.label_cost_fn(self.tr["models"][42], self.tr["setting"], chain, self.blocks)
        ref = chain.run_plus(cost, opts_for(G.MARGIN))
        b = self.outcome(self.built, G.BASE)
        self.assertTrue(np.array_equal(ref.predictions.predicted_real_id.to_numpy(),
                                       b["result"].predictions.predicted_real_id.to_numpy()))
        self.assertEqual(chain.timelines, b["chain"].timelines)
        self.assertEqual(chain.counters, b["chain"].counters)
        self.assertGreater(b["chain"].counters["anchor_relabels"], 0)

    def test_steady_changes_something(self) -> None:
        ch = self.base["chain"]
        self.assertGreater(len(ch.protected), 0)
        self.assertTrue(any(not p["applied"] for p in ch.proposals))
        self.assertNotEqual(self.base["events"], self.outcome(self.built, G.BASE)["events"])

    def test_window_uses_frames_up_to_the_check(self) -> None:
        ch = self.base["chain"]
        self.assertGreater(len(ch.windows), 100)
        for stay, frame, lo, hi in ch.windows:
            self.assertLessEqual(hi, frame)
            self.assertGreaterEqual(lo, frame - ch.window_frames)
            self.assertGreaterEqual(lo, int(ch.s_start[stay]))          # current time on screen only
        long = [w for w in ch.windows if w[3] - w[2] > 90]
        self.assertGreater(len(long), 0)                               # the 15 s window is really longer

    def test_patience_uses_earlier_checks(self) -> None:
        ch = self.base["chain"]
        log = {(p["team"], p["frame"]): p for p in ch.proposals}
        applied = [p for p in ch.proposals if p["applied"]]
        self.assertGreater(len(applied), 0)
        for p in applied:
            self.assertGreaterEqual(p["count"], ch.patience)
            for back in range(1, ch.patience):
                prev = log.get((p["team"], p["frame"] - 30 * back))
                self.assertIsNotNone(prev)
                self.assertEqual(prev["proposal"], p["proposal"])
                self.assertFalse(prev["applied"])
        # cut right at an applied move: it is still made at the same frame (nothing later was needed)
        f = applied[len(applied) // 2]["frame"]
        cut = self.outcome(self.built, STEADY, last=f)
        self.assertEqual([x for x in cut["events"] if x[0] <= f], [x for x in self.base["events"] if x[0] <= f])

    def test_lead_recorded_at_the_decision(self) -> None:
        ch, pred = self.base["chain"], self.base["result"].predictions
        for e, mg, dec in zip(pred.entry_index.astype(int), pred.margin, pred.decided_frame):
            lead, first, frame = ch.lead_at[int(ch.entry_stay[int(e)])]
            self.assertEqual(lead, float(mg))
            self.assertEqual(frame, int(dec))

    def test_protection_only_for_that_time_on_screen(self) -> None:
        ch = self.base["chain"]
        for s in ch.protected:
            if s in ch.lead_at:
                lead, first, _ = ch.lead_at[s]
                self.assertTrue(first and lead >= 0.5)
            else:                                                       # a continuation of a protected stay
                self.assertIn(s, ch.continues)
                self.assertIn(ch.continues[s], ch.protected)
        moved = {(s, f) for s, f in ch.anchor_log}
        for s, f in moved:
            self.assertNotIn(s, ch.protected)                           # a protected player is never moved
        # a person protected once and back later with a weak lead is not protected again
        unprot = [s for s, (lead, first, _) in ch.lead_at.items() if not (first and lead >= 0.5)]
        self.assertGreater(len(unprot), 0)
        self.assertFalse(set(unprot) & ch.protected)

    def test_shuffles_change_nothing(self) -> None:
        from app.reid.stage13 import shuffle_identities, shuffle_person_links

        for name, other, ks in (("identities", shuffle_identities(self.built), None),
                                ("person links", shuffle_person_links(self.built), None), ("keys", self.built, 5)):
            with self.subTest(shuffle=name):
                self.assertSame(self.base, self.outcome(other, STEADY, key_seed=ks))

    def test_off_camera_positions_unused(self) -> None:
        p = self.built.players.copy()
        off = p.in_synthetic_cam != 1
        p.loc[off, "x"] = np.float32(-999.0)
        p.loc[off, "y"] = np.float32(999.0)
        self.assertSame(self.base, self.outcome(dc_replace(self.built, players=p), STEADY))

    def test_nothing_after_the_cut(self) -> None:
        short = self.last - 30 * 60 * 4
        self.assertSame(self.outcome(self.built, STEADY, last=short), self.base, upto=short - 5)

    def test_no_event_data_read(self) -> None:
        from app.data_source import Dataset
        from app.reid import lineup as L

        real = Dataset._open_binary

        def guard(self_, rel):
            if str(rel).startswith("Event Data"):
                raise AssertionError(f"Event Data read: {rel}")
            return real(self_, rel)

        with mock.patch.object(Dataset, "_open_binary", guard):
            lu = L.lineup_for(self.match, self.built, L.read_roster(self.match))
            self.outcome(self.built, STEADY, lineup=lu)


class NewMatchReplayTests(ReplayTests):
    match = 3823


if __name__ == "__main__":
    unittest.main()
