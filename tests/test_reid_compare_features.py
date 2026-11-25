import unittest

import numpy as np
import pandas as pd

from app.reid import compare_features as cf


def table():
    # entry 0: three candidates; entry 1: two candidates, one never seen (sub's first entry style).
    return pd.DataFrame({
        "entry_index": [0, 0, 0, 1, 1],
        "candidate": [1, 2, 3, 4, 5],
        "d_last": [10.0, 30.0, 4.0, 12.0, np.nan],
        "time_out_s": [5.0, 2.0, 0.0, 1.0, np.nan],
    })


class ReachBlockTests(unittest.TestCase):
    def test_values(self) -> None:
        b = cf.reach_block(table())
        np.testing.assert_allclose(b.req_speed[:4], [2.0, 15.0, 4.0 / cf.MIN_TIME_S, 12.0])
        self.assertTrue(np.isnan(b.req_speed[4]))
        self.assertEqual(b.rank_req_speed[:3].tolist(), [1.0, 2.0, 3.0])
        np.testing.assert_allclose(b.gap_req_speed[:2], [0.0, 13.0])
        self.assertEqual(b.reachable[:4].tolist(), [1.0, 0.0, 0.0, 0.0])
        self.assertTrue(np.isnan(b.reachable[4]))
        self.assertEqual(b.n_reachable.tolist(), [1.0, 1.0, 1.0, 0.0, 0.0])

    def test_candidate_order_does_not_matter(self) -> None:
        t = table()
        shuffled = t.sample(frac=1.0, random_state=3)
        a = cf.reach_block(t)
        b = cf.reach_block(shuffled).loc[t.index]
        pd.testing.assert_frame_equal(a, b)

    def test_uses_only_distance_and_time(self) -> None:
        t = table()
        noisy = t.assign(candidate=[9, 8, 7, 6, 5], label=[1, 0, 0, 0, 1], entry_x=99.0)
        pd.testing.assert_frame_equal(cf.reach_block(t), cf.reach_block(noisy))

    def test_fixed_constants(self) -> None:
        self.assertEqual(cf.SPRINT_LIMIT, 9.0)
        self.assertEqual(cf.MAX_NOT_REACHABLE_PCT, 1.0)


class RetuneReachTests(unittest.TestCase):
    """Confirming retune: same 9a grid and model; the decision rule keeps the carried-over settings unless the
    retuned ones clearly win."""

    def test_same_grid_and_model_as_9a(self) -> None:
        from app.reid import ranking, retune_reach as rr

        self.assertEqual(rr.VARIANT, "R2")
        self.assertEqual(ranking.OBJECTIVE[rr.VARIANT], "ndcg")
        self.assertEqual(rr.FS, "ai_only")

    def _entries(self, better: bool) -> pd.DataFrame:
        from app.reid import ranking, retune_reach as rr

        rng = np.random.default_rng(0)
        times = [0.5, 3.0, 7.0, 20.0, 45.0, 90.0]
        rows = []
        for seed in ranking.SEEDS:
            i = 0
            for m in (1, 2):
                for t in times:
                    for g in (1, 2, 3):
                        for _ in range(400):
                            base = int(rng.random() < 0.8)
                            new = 1 if (better and t > 1) else base
                            for variant, ok in ((cf.WITH, base), (rr.RETUNED, new)):
                                rows.append({"feature_set": "ai_only", "variant": variant, "seed": seed,
                                             "match_id": m, "entry_index": i, "kind": "re_entry",
                                             "time_out_s": t, "group_size": g, "minute": (i % 900) / 10,
                                             "correct": ok, "top3": 1, "rank_truth": 1 if ok else 2})
                            i += 1
        return pd.DataFrame(rows)

    def _decide(self, better: bool) -> str:
        import pickle
        import tempfile
        from pathlib import Path
        from unittest import mock

        from app.reid import retune_reach as rr

        e = self._entries(better)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "reach.pkl"
            with open(path, "wb") as handle:
                pickle.dump({"entries": e[e.variant == cf.WITH], "settings": {}}, handle)
            outer = {"outer": 0, "test": [1, 2], "chosen": {}, "runtime_s": 0.0,
                     "entries": e[e.variant == rr.RETUNED]}
            with mock.patch.object(rr, "block_path", return_value=path):
                return rr.combine([outer])["decision"]["keep"]

    def test_identical_answers_keep_carried_over(self) -> None:
        self.assertEqual(self._decide(better=False), cf.WITH)

    def test_dirrec_retune_labels_and_models(self) -> None:
        from app.reid import retune_reach as rr

        self.assertEqual(rr.labels("reach"), (cf.WITH, rr.RETUNED))               # 9b-1 labels unchanged
        self.assertEqual(rr.labels("dirrec"), ("W9b1+dirrec", "W9b1+dirrec retuned"))
        self.assertEqual(rr.RETUNE_FS["dirrec"], ("ai_only", "hybrid"))
        self.assertEqual(rr.WINNER_VARIANT, {"ai_only": "R2", "hybrid": "R1"})
        self.assertEqual(rr.retune_path().name, "stage9b_reach_retune.pkl")

    def test_clear_win_keeps_retuned(self) -> None:
        from app.reid import retune_reach as rr

        self.assertEqual(self._decide(better=True), rr.RETUNED)


def dir_table():
    # entry 0: three candidates (one slow: no direction); entry 1: two candidates (one never seen).
    return pd.DataFrame({
        "entry_index": [0, 0, 0, 1, 1],
        "candidate": [1, 2, 3, 4, 5],
        "cos_last_velocity_to_entry": [0.9, -0.2, 1.0, 0.5, np.nan],
        "last_speed": [3.0, 2.0, 0.5, 1.0, np.nan],
        "time_out_s": [5.0, 2.0, 8.0, 1.0, np.nan],
        "mahalanobis": [1.0, 3.0, 2.0, 0.5, np.nan],
    })


class DirrecBlockTests(unittest.TestCase):
    def test_values_and_slow_rule(self) -> None:
        b = cf.dirrec_block(dir_table())
        # candidate 3 is slow (0.5 m/s < 1): no direction, although its cos is the best
        self.assertTrue(np.isnan(b.rank_cos_dir[2]) and np.isnan(b.gap_cos_dir[2]))
        self.assertEqual(b.rank_cos_dir[:2].tolist(), [1.0, 2.0])         # higher cos = rank 1
        np.testing.assert_allclose(b.gap_cos_dir[:2], [0.0, 1.1])
        self.assertEqual(b.rank_cos_dir[3], 1.0)                          # exactly 1 m/s keeps its direction
        self.assertEqual(b.rank_time_out[:3].tolist(), [2.0, 1.0, 3.0])   # shortest time out = rank 1
        np.testing.assert_allclose(b.gap_time_out[:3], [3.0, 0.0, 6.0])
        self.assertEqual(b.rank_mahalanobis[:3].tolist(), [1.0, 3.0, 2.0])
        self.assertTrue(b.iloc[4].isna().all())                           # never seen: all missing

    def test_candidate_order_does_not_matter(self) -> None:
        t = dir_table()
        shuffled = t.sample(frac=1.0, random_state=5)
        pd.testing.assert_frame_equal(cf.dirrec_block(t), cf.dirrec_block(shuffled).loc[t.index])

    def test_uses_only_its_four_inputs(self) -> None:
        t = dir_table()
        noisy = t.assign(candidate=[9, 8, 7, 6, 5], label=[1, 0, 0, 0, 1], d_last=99.0, entry_x=3.0)
        pd.testing.assert_frame_equal(cf.dirrec_block(t), cf.dirrec_block(noisy))

    def test_fixed_constants_and_inputs(self) -> None:
        self.assertEqual(cf.LOW_SPEED, 1.0)
        self.assertEqual(cf.ORDER, ("reach", "dirrec"))
        self.assertNotIn("rank_mahalanobis", cf.BLOCK_INPUTS["dirrec"]["ai_only"])   # AI only has no Kalman
        self.assertEqual(len(cf.BLOCK_INPUTS["dirrec"]["hybrid"]), 6)


class StackedBlockTests(unittest.TestCase):
    def test_base_blocks_go_in_x_base(self) -> None:
        from types import SimpleNamespace

        from app.reid.features import FEATURES
        from app.reid.kalman import KalmanParams

        rng = np.random.default_rng(1)
        n = 6
        table = pd.DataFrame({c: rng.random(n) for c in FEATURES})
        table = table.assign(entry_index=[0, 0, 0, 1, 1, 1], group_id=[0, 0, 0, 1, 1, 1], candidate=[1, 2, 3, 1, 2, 3],
                             label=[1, 0, 0, 0, 1, 0], last_speed=[2.0] * n)
        entries = pd.DataFrame({"predicted": [True, True], "kind": ["re_entry"] * 2, "true_real_id": [1, 2]})
        cache = SimpleNamespace(match_id=1, tables={KalmanParams(): table}, entries=entries)
        a = cf.BlockArrays(cache, KalmanParams(), "dirrec", {"ai_only": ["reach"], "hybrid": []})
        raw_ai, raw_hy = len(cf.FEATURE_SETS["ai_only"]), len(cf.FEATURE_SETS["hybrid"])
        self.assertEqual(a.X_base["ai_only"].shape[1], raw_ai + 5)
        self.assertEqual(a.X["ai_only"].shape[1], raw_ai + 5 + 4)
        self.assertEqual(a.X_base["hybrid"].shape[1], raw_hy)
        self.assertEqual(a.X["hybrid"].shape[1], raw_hy + 6)
        np.testing.assert_allclose(a.X_base["ai_only"][:, raw_ai:],
                                   cf.reach_block(table)[cf.BLOCKS["reach"]].to_numpy(np.float32))
        # the default (9b-1) layout is unchanged: raw inputs in X_base, reachability appended for both sets
        r = cf.BlockArrays(cache, KalmanParams())
        self.assertEqual(r.X_base["hybrid"].shape[1], raw_hy)
        self.assertEqual(r.X["hybrid"].shape[1], raw_hy + 5)


if __name__ == "__main__":
    unittest.main()
