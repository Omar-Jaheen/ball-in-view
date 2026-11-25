import unittest

import numpy as np
import pandas as pd

from app.reid import ranking, splits
from app.reid.assign import assign


def synthetic(n_entries=60, n_cands=4, seed=0):
    """Entries whose true candidate has the smallest feature 0 (plus noise features)."""
    rng = np.random.default_rng(seed)
    entry = np.repeat(np.arange(n_entries), n_cands)
    cand = np.tile(np.arange(1, n_cands + 1), n_entries)
    truth = rng.integers(1, n_cands + 1, n_entries)
    y = (cand == truth[entry]).astype(int)
    X = rng.normal(size=(len(entry), 3)).astype(np.float32)
    X[:, 0] += np.where(y == 1, -3.0, 0.0)
    return X, y, entry, cand, truth


class RankingTests(unittest.TestCase):
    def test_query_ids_group_each_entry_and_refuse_unsorted_rows(self) -> None:
        qid = ranking.query_ids(np.array([1, 1, 1, 2, 2]), np.array([5, 5, 7, 5, 5]))
        self.assertEqual(qid.tolist(), [0, 0, 1, 2, 2])
        with self.assertRaises(ValueError):
            ranking.query_ids(np.array([1, 1, 1]), np.array([5, 7, 5]))

    def test_softmax_costs(self) -> None:
        entry = np.array([0, 0, 1])
        cost = ranking.pair_costs(np.array([2.0, 0.0, 5.0]), entry, ranker=True, temperature=1.0)
        p = np.exp(-cost)
        self.assertAlmostEqual(p[0] + p[1], 1.0)
        self.assertAlmostEqual(p[2], 1.0)                      # alone: share 1 whatever the temperature
        self.assertAlmostEqual(p[0], np.exp(2) / (np.exp(2) + 1))
        hot = np.exp(-ranking.pair_costs(np.array([2.0, 0.0, 5.0]), entry, ranker=True, temperature=2.0))
        self.assertLess(hot[0], p[0])                          # higher temperature = softer shares
        np.testing.assert_allclose(ranking.pair_costs(np.array([0.5]), np.array([0]), ranker=False), [np.log(2)])

    def test_fast_answers_equal_assign(self) -> None:
        rng = np.random.default_rng(1)
        rows = []
        for e in range(40):
            group = e // 3 if e < 24 else 100 + e                # 8 groups of three, then singles
            for c in rng.choice(np.arange(1, 12), size=5, replace=False):
                rows.append((e, group, int(c)))
        pairs = pd.DataFrame(rows, columns=["entry_index", "group_id", "candidate"])
        cost = rng.random(len(pairs))
        cost[:3] = 0.25                                         # ties are broken the same way
        expected = assign(pairs, cost, 1).set_index("entry_index").predicted_real_id.to_dict()
        got = ranking.fast_answers(pairs.entry_index, pairs.group_id, pairs.candidate, cost)
        self.assertEqual(got, expected)

    def test_rankers_learn_the_obvious_answer_and_tree_prefix_equals_smaller_fit(self) -> None:
        X, y, entry, cand, truth = synthetic()
        qid = ranking.query_ids(np.zeros(len(entry)), entry)
        for objective in ("pairwise", "ndcg"):
            model = ranking.fit_model(X, y, qid, objective, depth=3, trees=40, pairs=1)
            scores = ranking.predict_scores(model, X, 40)
            best = pd.Series(scores).groupby(entry).idxmax().to_numpy()
            self.assertGreater((cand[best] == truth).mean(), 0.9)
        # The tuning reads 200/400 trees from an 800-tree fit: check that equals fitting fewer trees.
        for objective in (None, "pairwise"):
            big = ranking.fit_model(X, y, qid, objective, depth=3, trees=30, pairs=1)
            small = ranking.fit_model(X, y, qid, objective, depth=3, trees=12, pairs=1)
            np.testing.assert_allclose(ranking.predict_scores(big, X, 12), ranking.predict_scores(small, X, 12),
                                       rtol=1e-6, atol=1e-6)

    def test_b0_is_the_stage5_model(self) -> None:
        from app.reid.model import XGB_PARAMS

        self.assertEqual(ranking.B0_SETTING["depth"], XGB_PARAMS["max_depth"])
        self.assertEqual(ranking.B0_SETTING["trees"], XGB_PARAMS["n_estimators"])
        self.assertIn(XGB_PARAMS["n_estimators"], ranking.TREES)

    def test_decision_rule(self) -> None:
        def row(new, diff, gain, losses=(), seeds=True):
            return {"new": new, "base": "B0", "diff": diff, "clear_gain": gain, "clear_losses": list(losses),
                    "all_seeds_up": seeds, "qualifies": gain and not losses and seeds, "ci": (0.1, 1.0), "p_holm": 0.01}
        self.assertEqual(ranking.decide([row("R1", 0.5, True), row("R2", 0.8, True), row("B1", 0.1, False)])["keep"], "R2")
        self.assertEqual(ranking.decide([row("R1", 0.5, True, ["3+ together"]), row("R2", 0.8, True, seeds=False),
                                         row("B1", 0.3, True)])["keep"], "B1")
        self.assertEqual(ranking.decide([row("R1", 0.5, False), row("R2", 0.8, False), row("B1", 0.1, False)])["keep"], "B0")

    def test_nested_folds_and_no_truth_input(self) -> None:
        from app.reid.features import FEATURE_SETS

        for k in range(splits.N_FOLDS):
            train, test = splits.train_and_test(k)
            for inner_train, valid in splits.inner_folds(k):
                self.assertFalse(set(test) & (set(inner_train) | set(valid)))
        self.assertFalse(set(splits.DEV_MATCHES) & set(splits.FINAL_TEST_MATCHES))
        for columns in FEATURE_SETS.values():
            self.assertNotIn("label", columns)
            self.assertNotIn("true_real_id", columns)


if __name__ == "__main__":
    unittest.main()
