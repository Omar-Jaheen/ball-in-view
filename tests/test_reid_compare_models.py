"""Stage 10 model comparison: learners, neural set model invariances, scaling, Stage 11 setting rule."""

import unittest

import numpy as np

from app.reid import compare_models as cm


def toy(n_entries=60, seed=0):
    """Entries with 3-6 candidates; the true candidate has a smaller first input."""
    rng = np.random.default_rng(seed)
    X, y, qid = [], [], []
    for e in range(n_entries):
        k = int(rng.integers(3, 7))
        x = rng.normal(size=(k, 4)).astype(np.float32)
        t = int(rng.integers(k))
        x[t, 0] -= 2.0
        x[rng.integers(k), 3] = np.nan
        lab = np.zeros(k, int)
        lab[t] = 1
        X.append(x), y.append(lab), qid.append(np.full(k, e))
    return np.vstack(X), np.concatenate(y), np.concatenate(qid)


class LearnerTests(unittest.TestCase):
    def test_group_sizes_and_pack(self) -> None:
        qid = np.array([0, 0, 1, 1, 1, 2])
        np.testing.assert_array_equal(cm.group_sizes(qid), [2, 3, 1])
        Z = np.arange(12, dtype=np.float32).reshape(6, 2)
        x, mask, (ent, slot), target = cm.pack(Z, qid, np.array([0, 1, 0, 0, 1, 0]))
        self.assertEqual(x.shape, (3, 3, 2))
        np.testing.assert_array_equal(x[ent, slot], Z)
        np.testing.assert_array_equal(mask, [[False, False, True], [False, False, False], [False, True, True]])
        np.testing.assert_array_equal(target, [1, 2, -1])

    def test_scaler_uses_training_rows_only(self) -> None:
        train = np.array([[0.0, 1.0], [2.0, np.nan], [4.0, 3.0], [6.0, 5.0]], np.float32)
        sc = cm.Scaler(train)
        np.testing.assert_array_equal(sc.flags, [1])                       # missing indicator only for col 1
        out = sc(np.array([[100.0, np.nan]], np.float32))
        self.assertEqual(out.shape, (1, 3))
        self.assertEqual(out[0, 0], cm.NN_CLIP)                              # clipped
        self.assertEqual((out[0, 1], out[0, 2]), (0.0, 1.0))                 # NaN -> 0 + indicator
        sc2 = cm.Scaler(train)
        sc2(np.array([[1e6, 1e6]], np.float32))                            # applying never refits
        np.testing.assert_array_equal(sc.median, sc2.median)

    def test_neural_cases_in_own_process(self) -> None:
        """torch bundles its own OpenMP runtime; mixing it with LightGBM/XGBoost in one process can deadlock,
        so the neural tests run in a child process (as the Stage 10 neural jobs do)."""
        import subprocess
        import sys

        done = subprocess.run([sys.executable, "-m", "unittest", "tests.neural_cases"], capture_output=True, text=True,
                              timeout=600)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])

    def test_tree_learners_checkpoints(self) -> None:
        X, y, qid = toy(200)
        for kind, s in (("lgbm", {"num_leaves": 7, "min_child_samples": 5}), ("catboost", {"depth": 3, "l2_leaf_reg": 3.0})):
            old = cm.CHECKPOINTS[kind]
            cm.CHECKPOINTS[kind] = (5, 20)
            try:
                m = cm.FIT[kind](X, y, qid, s, 1)
                p5, p20 = cm.predict(kind, m, X, qid, 5), cm.predict(kind, m, X, qid, 20)
            finally:
                cm.CHECKPOINTS[kind] = old
            self.assertEqual(len(p20), len(y))
            self.assertFalse(np.allclose(p5, p20))
            top = [np.argmax(p20[qid == e]) == np.argmax(y[qid == e]) for e in np.unique(qid)]
            self.assertGreater(np.mean(top), 0.6, kind)

    def test_stage11_rule(self) -> None:
        a = {"num_leaves": 63, "min_child_samples": 20, "checkpoint": 800, "temperature": 0.5}
        b = {"num_leaves": 255, "min_child_samples": 20, "checkpoint": 800, "temperature": 0.5}
        chosen = {0: {**a, "inner_top1": 90.0}, 1: {**b, "inner_top1": 91.0}, 2: {**a, "inner_top1": 90.5},
                  3: {**b, "inner_top1": 92.0}, 4: {**a, "inner_top1": 89.0}}
        r = cm.stage11_setting(chosen, {k: v["inner_top1"] for k, v in chosen.items()})
        self.assertEqual(r["setting"]["num_leaves"], 63)                      # 3 of 5
        self.assertEqual(r["folds"], [0, 2, 4])
        chosen[4] = {**b, "num_leaves": 15, "inner_top1": 80.0}                # now 2-2-1: tie -> higher inner top-1
        r = cm.stage11_setting(chosen, {k: v["inner_top1"] for k, v in chosen.items()})
        self.assertEqual(r["setting"]["num_leaves"], 255)

    def test_budgets(self) -> None:
        self.assertEqual({m: len(cm.GRIDS["full"][m]) for m in ("lgbm", "catboost", "neural")},
                         {"lgbm": 6, "catboost": 6, "neural": 6})
        self.assertTrue(all(len(c) == 3 for c in cm.CHECKPOINTS.values()))


if __name__ == "__main__":
    unittest.main()
