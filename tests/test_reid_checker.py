"""Phase 3, Stage 14: the wrong-name checker (unit tests and leak tests)."""

import math
import unittest
from dataclasses import replace as dc_replace
from pathlib import Path

import numpy as np
import pandas as pd

from app.reid import checker as K

EXPORT = Path(__file__).resolve().parents[1] / "exports"
HAVE_DATA = (EXPORT / "3812").is_dir() and (EXPORT / "3813").is_dir()


class PureTests(unittest.TestCase):
    def test_rank_and_gap(self) -> None:
        d_cur = np.array([1.0, 2.0, 3.0, np.nan])
        rank, gap = K.fit_rank_gap(d_cur, np.array([0, 2, 1]), np.array([1.0, 3.0, 10.0]))
        self.assertAlmostEqual(rank[0], 0.0)                     # nobody else fits worse... smaller than 1: none
        self.assertAlmostEqual(gap[0], 1.0 - 2.5)                # others 2, 3 -> median 2.5
        self.assertAlmostEqual(rank[1], 1.0)                     # 1 and 2 are both below 3
        self.assertAlmostEqual(rank[2], 1.0)                     # a hypothetical name: compared with the others
        self.assertAlmostEqual(gap[2], 10.0 - 2.0)

    def test_swap_and_offscreen_gains(self) -> None:
        # players 0, 1 hold names 0, 1; name 2 is off screen. Player 0 fits name 1, player 1 fits name 0.
        C = np.array([[9.0, 1.0, 4.0], [1.0, 9.0, 8.0]])
        sw, off = K.swap_gains(C, np.array([0, 1]), np.array([2]), np.array([0, 1]), np.array([0, 1]))
        self.assertAlmostEqual(sw[0], 9 + 9 - 1 - 1)
        self.assertAlmostEqual(off[0], 9 - 4)
        self.assertAlmostEqual(off[1], 9 - 8)

    def test_rematch_off_screen_and_min_gain(self) -> None:
        cost = np.array([[5.0, 0.5]])                            # one doubted player; column 1 = an off-screen name
        self.assertEqual(K.rematch(cost, np.array([0]), 1.0), {0: 1})
        self.assertEqual(K.rematch(cost, np.array([0]), 5.0), {})            # gain 4.5 < 5
        self.assertEqual(K.rematch(np.array([[0.1, 3.0]]), np.array([0]), 0.0), {})   # keeping is best

    def test_patience(self) -> None:
        self.assertFalse(K.patience_ok(None, {1: 2}))
        self.assertFalse(K.patience_ok({1: 3}, {1: 2}))
        self.assertTrue(K.patience_ok({1: 2}, {1: 2}))
        self.assertFalse(K.patience_ok({}, {}))

    def test_weights(self) -> None:
        wr, wi = K.weights(np.array([1, 1, 1, 0]), np.array([1, 0, 0, 0, 0]))
        self.assertAlmostEqual(wr.sum(), 2.0)
        self.assertAlmostEqual(wi.sum(), 1.0)
        self.assertAlmostEqual(wr[:3].sum(), wr[3])              # right and wrong weigh the same within a source
        self.assertAlmostEqual(wi[0], wi[1:].sum())

    def test_fold_guards(self) -> None:
        from app.reid import splits

        k = splits.fold_of(3812)
        with self.assertRaises(ValueError):
            K.check_training_matches(k, [3812])
        K.check_training_matches(k, [m for m in splits.DEV_MATCHES if splits.fold_of(m) != k])
        with self.assertRaises(ValueError):
            K.check_cross_fitted(3812, [3812, 3813])
        K.check_cross_fitted(3812, [3813])

    def test_recent_window_with_overlapping_holders(self) -> None:
        """Two players hold one name at overlapping times: A from 0 s to 1000 s, B from 100 s to 200 s. Stays
        are filed by start, so going back B (ended before the 5-minute window) comes before A (inside it).
        B must be skipped, not used as a stop point (the Stage 14 code stopped there: LEGACY_RECENT)."""
        from types import SimpleNamespace

        t = np.arange(0, 1001, dtype=float)
        hist = SimpleNamespace(base=SimpleNamespace(by_slot={0: {"play_time_s": t}, 1: {"play_time_s": t}}),
                               _stays_before=lambda label, before: [(0, 0), (100, 1)])
        fake = SimpleNamespace(history=hist, s_slot=np.array([0, 1]), s_hi=np.array([1001, 201]),
                               s_end=np.array([1000, 200]),
                               _partial=lambda s, before, lo_t: np.ones(6) if s == 0 else np.zeros(6))
        old = K.LEGACY_RECENT
        try:
            K.LEGACY_RECENT = False
            self.assertEqual(K.CheckedChain._recent(fake, 7, 1001, 1000.0).tolist(), [1.0] * 6)   # A counted
            K.LEGACY_RECENT = True
            self.assertEqual(K.CheckedChain._recent(fake, 7, 1001, 1000.0).tolist(), [0.0] * 6)   # old early stop
        finally:
            K.LEGACY_RECENT = old


@unittest.skipUnless(HAVE_DATA, "exports not available")
class ReplayTests(unittest.TestCase):
    """First 12 minutes of 3812; ranker and a small checker trained on 3813 only."""

    @classmethod
    def setUpClass(cls) -> None:
        from app.reid import chained_final as F
        from app.reid.data import load_match
        from app.reid.entries import build_entries
        from app.reid.errors import build_caches
        from app.reid.stage13 import truncate

        caches, rebuild = build_caches([3813], log=lambda *_: None)
        cls.F = F
        cls.trained = F.train_models([3813], (42,), caches, rebuild, log=lambda *_: None)
        cls.ranker, cls.setting = cls.trained["models"][42], cls.trained["setting"]
        cls.blocks = F.final_blocks()
        b13 = rebuild(3813)
        o13 = truncate(F.observe(b13), int(b13.players.frame_index.min()) + 30 * 60 * 15)
        chain, _ = K.run(o13, cls.ranker, cls.setting, cls.blocks, K.Spec("anchored", 50.0), record=True)
        rows = K.real_rows(o13, chain)
        cls.model = K.fit_checker(rows["X"], rows["y"], rows["X"][:0], rows["y"][:0], 42, {"n_estimators": 20})
        cls.built = build_entries(load_match(3812))
        cls.last = int(cls.built.players.frame_index.min()) + 30 * 60 * 12
        cls.truncate = staticmethod(truncate)

    def obs(self, built=None, key_seed=None, last=None):
        return self.truncate(self.F.observe(built or self.built, key_seed=key_seed), last or self.last)

    def outcome(self, obs, spec, checker=None):
        """Rows keyed without internal keys: (frame, display ID) -> inputs and label; decisions; label view."""
        chain, result = K.run(obs, self.ranker, self.setting, self.blocks, spec, checker=checker, record=True)
        X, stay, frame = chain.recorded()
        p = obs.built.players.set_index(["player_slot", "frame_index"]).app_player_id
        app = p.reindex(list(zip(chain.s_slot[stay], frame))).to_numpy()
        label = np.array([K._label_at(chain, int(s), int(f)) for s, f in zip(stay, frame)])
        order = np.lexsort((app, frame))
        e = obs.built.entries
        pred = result.predictions
        dec = pd.DataFrame({"frame": e.frame_index.reindex(pred.entry_index).to_numpy(),
                            "app": e.app_player_id.reindex(pred.entry_index).to_numpy(),
                            "answer": pred.predicted_real_id.to_numpy()}).sort_values(["frame", "app"])
        return {"X": X[order], "key": np.c_[frame[order], app[order]], "label": label[order],
                "dec": dec.reset_index(drop=True), "chain": chain, "result": result}

    def assertSame(self, a, b, upto=None) -> None:
        if upto is not None:
            ka, kb = a["key"][:, 0] <= upto, b["key"][:, 0] <= upto
            a = {"X": a["X"][ka], "key": a["key"][ka], "label": a["label"][ka],
                 "dec": a["dec"][a["dec"].frame <= upto].reset_index(drop=True)}
            b = {"X": b["X"][kb], "key": b["key"][kb], "label": b["label"][kb],
                 "dec": b["dec"][b["dec"].frame <= upto].reset_index(drop=True)}
        self.assertTrue(np.array_equal(a["key"], b["key"]), "checked rows differ")
        self.assertTrue(np.array_equal(a["X"], b["X"], equal_nan=True), "checker inputs differ")
        self.assertTrue(np.array_equal(a["label"], b["label"]), "labels at the checks differ")
        self.assertTrue(a["dec"].equals(b["dec"]), "decisions differ")

    def specs(self):
        return (K.Spec("anchored", 50.0), K.Spec("C1", 50.0, tau=0.5), K.Spec("C2", tau=0.5, gain=0.5),
                K.Spec("C2", tau=0.5, gain=0.5, patience=True))

    def test_baseline_equals_stage13_replay(self) -> None:
        o = self.obs()
        chain = self.F.LabelChain(o)
        chain.run_plus(self.F.label_cost_fn(self.ranker, self.setting, chain, self.blocks),
                       self.F.ChainOptions(anchor_margin=50.0))
        c2, _ = K.run(o, self.ranker, self.setting, self.blocks, K.Spec("anchored", 50.0), record=True)
        self.assertEqual(chain.timelines, c2.timelines)

    def test_shuffles_change_nothing(self) -> None:
        from app.reid.stage13 import shuffle_identities, shuffle_person_links

        for spec in self.specs():
            ck = None if spec.mode == "anchored" else self.model
            base = self.outcome(self.obs(), spec, ck)
            self.assertGreater(len(base["X"]), 1000)
            for other in (self.obs(shuffle_identities(self.built)), self.obs(shuffle_person_links(self.built)),
                          self.obs(key_seed=5)):
                self.assertSame(base, self.outcome(other, spec, ck))

    def test_off_camera_positions_unused(self) -> None:
        p = self.built.players.copy()
        off = p.in_synthetic_cam != 1
        p.loc[off, "x"] = np.float32(-999.0)
        p.loc[off, "y"] = np.float32(999.0)
        spec = K.Spec("C2", tau=0.5, gain=0.5)
        self.assertSame(self.outcome(self.obs(), spec, self.model),
                        self.outcome(self.obs(dc_replace(self.built, players=p)), spec, self.model))

    def test_nothing_after_the_cut(self) -> None:
        short = self.last - 30 * 60 * 4
        for spec in (K.Spec("C1", 50.0, tau=0.5), K.Spec("C2", tau=0.5, gain=0.5)):
            a = self.outcome(self.obs(last=short), spec, self.model)
            b = self.outcome(self.obs(), spec, self.model)
            self.assertSame(a, b, upto=short - 5)

    def test_team_order_changes_nothing(self) -> None:
        o2 = self.obs()
        o2.team_ids = {t: tuple(reversed(ids)) for t, ids in reversed(list(o2.team_ids.items()))}
        spec = K.Spec("C2", tau=0.5, gain=0.5)
        self.assertSame(self.outcome(self.obs(), spec, self.model), self.outcome(o2, spec, self.model))

    def test_true_identity_canary_changes(self) -> None:
        """A role fit computed from TRUE identities must change under the identity shuffle."""
        from app.reid.stage13 import shuffle_identities

        from app.reid.entries import InCameraHistory

        def canary(built):
            o = self.outcome(self.obs(built), K.Spec("anchored", 50.0))
            h = InCameraHistory(built.players[built.players.in_synthetic_cam == 1], built.clock)
            return np.array([h.role_mean(int(lab), int(f))[0] if lab >= 0 else np.nan
                             for (f, _), lab in zip(o["key"][:2000], o["label"][:2000])])
        a, b = canary(self.built), canary(shuffle_identities(self.built))
        self.assertFalse(np.array_equal(a, b, equal_nan=True))

    def test_once_per_second_and_provenance(self) -> None:
        o = self.obs()
        out = self.outcome(o, K.Spec("anchored", 50.0))
        chain = out["chain"]
        self.assertTrue(np.all(np.diff(chain.check_frames) == K.CHECK_FRAMES))
        kinds = {v[0] for v in chain.prov.values()}
        self.assertTrue({"free", "ranker"} <= kinds)
        for s, v in chain.prov.items():
            if v[0] == "free":
                self.assertEqual(int(chain.s_start[s]), int(o.built.players.frame_index.min()))
            if v[0] == "ranker":
                self.assertTrue(0.0 <= v[2] <= 1.0 and 0.0 <= v[3] <= 1.0)
        if chain.counters["anchor_relabels"]:
            self.assertIn("anchor", kinds)
        X = out["X"]
        given = X[:, [K.COL[f"given_{p}"] for p in K.PROVENANCE]]
        self.assertTrue(np.all(given.sum(axis=1) == 1))

    def test_empty_list_counter(self) -> None:
        o = self.obs()
        held = set(o.free.values())
        o.team_ids = {t: tuple(i for i in ids if i in held) for t, ids in o.team_ids.items()}
        out = self.outcome(o, K.Spec("anchored", 50.0))
        chain = out["chain"]
        self.assertGreater(len(chain.empty_log), 0)
        first = min(r["frame"] for r in chain.empty_log)
        later = out["key"][:, 0] > first
        self.assertGreater(np.nanmax(out["X"][later, K.COL["empty_since"]]), 0)
        self.assertTrue(np.all(out["X"][out["key"][:, 0] < first, K.COL["empty_since"]] == 0))

    def test_c1_gate(self) -> None:
        class Const:
            def __init__(self, p):
                self.p = p

            def get_booster(self):
                return self

            def inplace_predict(self, X, predict_type="value"):
                return np.full(len(X), self.p)
        o = self.obs()
        none = self.outcome(o, K.Spec("C1", 50.0, tau=0.5), Const(0.0))
        self.assertEqual(none["result"].counters["anchor_relabels"], 0)       # nobody doubted: nobody moves
        allp = self.outcome(o, K.Spec("C1", 50.0, tau=0.5), Const(1.0))
        base = self.outcome(o, K.Spec("anchored", 50.0))
        self.assertEqual(allp["chain"].timelines, base["chain"].timelines)    # everybody doubted = re-anchoring


if __name__ == "__main__":
    unittest.main()
