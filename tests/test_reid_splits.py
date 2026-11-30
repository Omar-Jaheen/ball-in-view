import unittest

from app.reid import splits


class SplitTests(unittest.TestCase):
    def test_sizes_and_no_overlap(self) -> None:
        self.assertEqual(len(splits.DEV_MATCHES), 12)
        self.assertEqual(len(splits.FINAL_TEST_MATCHES), 4)
        self.assertFalse(set(splits.DEV_MATCHES) & set(splits.FINAL_TEST_MATCHES))

    def test_no_team_in_both_sets_and_no_team_twice_in_development(self) -> None:
        dev = [team for m in splits.DEV_MATCHES for team in splits.TEAMS[m]]
        test = [team for m in splits.FINAL_TEST_MATCHES for team in splits.TEAMS[m]]
        self.assertEqual(len(dev), len(set(dev)))                  # 24 distinct teams
        self.assertEqual(len(test), len(set(test)))                # 8 distinct teams
        self.assertFalse(set(dev) & set(test))

    def test_folds_follow_the_rule_and_cover_development_once(self) -> None:
        self.assertEqual(splits.FOLDS, splits.folds_by_rule())
        flat = [m for fold in splits.FOLDS for m in fold]
        self.assertEqual(sorted(flat), sorted(splits.DEV_MATCHES))
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual([len(f) for f in splits.FOLDS], [3, 3, 2, 2, 2])

    def test_final_test_is_locked(self) -> None:
        with self.assertRaises(splits.FinalTestLocked):
            splits.check_allowed([3812, 3824])
        with self.assertRaises(splits.FinalTestLocked):
            splits.check_allowed(["3827"])
        self.assertEqual(splits.check_allowed(["3812", 3813]), [3812, 3813])
        self.assertEqual(splits.check_allowed([3824], final_test=True), [3824])

    def test_nested_folds_never_touch_the_outer_test_fold(self) -> None:
        for outer in range(splits.N_FOLDS):
            train, test = splits.train_and_test(outer)
            self.assertEqual(sorted(train + test), sorted(splits.DEV_MATCHES))
            inner = splits.inner_folds(outer)
            self.assertEqual(len(inner), 4)
            for inner_train, validation in inner:
                self.assertFalse(set(test) & (set(inner_train) | set(validation)))
                self.assertEqual(sorted(inner_train + validation), sorted(train))
            self.assertEqual(splits.fold_of(test[0]), outer)


if __name__ == "__main__":
    unittest.main()
