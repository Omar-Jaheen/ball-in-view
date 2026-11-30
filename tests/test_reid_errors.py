import unittest

import numpy as np
import pandas as pd

from app.reid import errors, splits


def tiny_case():
    """Three re-entries of one team.

    Entry 0 (alone): truth 1, model prefers 2 (nearest last-seen) -> nearest-position trap.
    Entries 1 and 2 enter together: truths 3 and 4, model ranks them swapped -> group swap.
    """
    entries = pd.DataFrame({
        "kind": ["re_entry"] * 3, "group_id": [10, 11, 11], "group_size": [1, 2, 2],
        "n_candidates": [3, 2, 2], "time_out_s": [2.0, 45.0, 45.0], "true_real_id": [1, 3, 4],
    })
    pairs = pd.DataFrame({
        "match_id": 1, "entry_index": [0, 0, 0, 1, 1, 2, 2], "candidate": [1, 2, 5, 3, 4, 3, 4],
        "probability": [0.30, 0.65, 0.05, 0.20, 0.90, 0.85, 0.30],
        "rank_d_last": [2, 1, 3, 2, 1, 1, 2], "d_role": [5.0, 8.0, 20.0, 9.0, 3.0, 2.0, 6.0],
        "d_last": [6.0, 4.0, 30.0, 7.0, 5.0, 3.0, 8.0],
    })
    predictions = pd.DataFrame({
        "entry_index": [0, 1, 2], "ranking": [(2, 1, 5), (4, 3), (3, 4)], "predicted_real_id": [2, 4, 3],
    })
    return entries, pairs, predictions


class Stage8Tests(unittest.TestCase):
    def test_entry_table_rank_margin_and_flags(self) -> None:
        entries, pairs, predictions = tiny_case()
        table = errors.entry_table(1, entries, pairs, predictions)
        self.assertEqual(table.rank_truth.tolist(), [2, 2, 2])
        self.assertEqual(table.correct.tolist(), [False, False, False])
        self.assertEqual(table.top3.tolist(), [True, True, True])
        np.testing.assert_allclose(table.margin, [0.35, 0.70, 0.55])
        self.assertEqual(table.teammate_truths.tolist(), [(), (4,), (3,)])
        self.assertEqual(table.fine_bucket.tolist(), ["1-5 s", "30-60 s", "30-60 s"])
        self.assertEqual(table.group.tolist(), ["alone", "2 together", "2 together"])

    def test_error_types_follow_the_order(self) -> None:
        entries, pairs, predictions = tiny_case()
        table = errors.entry_table(1, entries, pairs, predictions)
        kinds = errors.classify_errors(table, pairs)
        self.assertEqual(kinds.tolist(), ["nearest-position trap", "group swap", "group swap"])
        # Model ranked the truth first, the group step changed it -> Hungarian override.
        override = table.iloc[[0]].assign(own_top=1)
        self.assertEqual(errors.classify_errors(override, pairs).tolist(), ["Hungarian override"])

    def test_fine_buckets_edges(self) -> None:
        self.assertEqual(errors.fine_bucket([0.0, 0.99, 1.0, 5.0, 10.0, 30.0, 60.0, 600.0]).tolist(),
                         ["<1 s", "<1 s", "1-5 s", "5-10 s", "10-30 s", "30-60 s", "60 s+", "60 s+"])

    def test_auc(self) -> None:
        self.assertEqual(errors.auc([1, 2, 3, 4], [False, False, True, True]), 1.0)
        self.assertEqual(errors.auc([1, 1, 1, 1], [False, True, False, True]), 0.5)
        self.assertTrue(np.isnan(errors.auc([1, 2], [False, False])))

    def test_confused_pairs_use_positions_only_for_description(self) -> None:
        entries, pairs, predictions = tiny_case()
        table = errors.entry_table(1, entries, pairs, predictions)
        out = errors.confused_pairs(table, {1: {1: "LB", 2: "LCB", 3: "CM", 4: "AM"}})
        self.assertEqual(out.group_pair.tolist(), ["CB <-> FB", "AM <-> CM", "AM <-> CM"])
        self.assertEqual(out.same_line.tolist(), [True, True, True])
        self.assertEqual(out.same_side.tolist(), [True, True, True])

    def test_cv12_plan_uses_the_fixed_folds_and_no_final_test_match(self) -> None:
        matches, folds = errors.plan_folds("cv12")
        self.assertEqual(sorted(matches), sorted(splits.DEV_MATCHES))
        self.assertEqual([sorted(test) for _, test in folds], [sorted(f) for f in splits.FOLDS])
        for train, test in folds:
            self.assertFalse(set(train) & set(test))
            self.assertFalse((set(train) | set(test)) & set(splits.FINAL_TEST_MATCHES))
        matches, folds = errors.plan_folds("lomo3")
        self.assertEqual(folds[0], ([3813, 3814], [3812]))

    def test_no_position_or_truth_column_is_a_model_input(self) -> None:
        from app.reid.features import FEATURE_SETS

        for columns in FEATURE_SETS.values():
            for forbidden in ("label", "true_real_id", "position", "probability"):
                self.assertNotIn(forbidden, columns)


if __name__ == "__main__":
    unittest.main()
