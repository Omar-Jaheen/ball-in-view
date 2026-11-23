import unittest

try:
    import numpy as np
    import pandas as pd
    import scipy  # noqa: F401
    import xgboost  # noqa: F401
except Exception:  # pragma: no cover - optional re-ID dependencies (xgboost needs libomp on macOS)
    pd = None

if pd is not None:
    from app.reid import make_rng
    from app.reid.entries import build_entries
    from app.reid.features import (
        FEATURE_SETS,
        FEATURES,
        KALMAN_FEATURES,
        RAW_FEATURES,
        build_features,
        edge_distances,
        feature_leak_check,
    )
    from app.reid.kalman import KalmanMethod, KalmanParams
    from app.reid.model import ModelMethod

    try:
        from tests.reid_fixtures import make_match
    except ImportError:  # pragma: no cover
        from reid_fixtures import make_match

PITCH = {"length": 105.0, "width": 68.0}


def _wandering_match(match_id, n_frames=900, n_players=4):
    """Home players wander around their own area; the camera sees the left half (x < 0).

    Each player crosses x = 0 now and then, which gives many re-entries.
    """
    rng = make_rng(100 + match_id)
    states, positions = {}, {}
    for slot in range(n_players):
        centre = np.array([0.0, -20.0 + 13.0 * slot])
        x = centre + rng.normal(0, 3, 2)
        v = np.zeros(2)
        path = []
        for _ in range(n_frames):
            v = 0.95 * v + rng.normal(0, 0.15, 2) - 0.002 * (x - centre)
            x = x + v / 30 * 8
            path.append((float(x[0]), float(x[1])))
        positions[slot] = path
        states[slot] = [1 if px < 0 else 0 for px, _ in path]
    return make_match(states, positions=positions, match_id=match_id)


@unittest.skipIf(pd is None, "numpy, pandas, scipy and xgboost are required for the re-ID model")
class FeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.match = _wandering_match(1)
        self.built = build_entries(self.match)
        self.table = build_features(self.built, KalmanParams())

    def test_one_row_per_candidate_with_correct_label(self) -> None:
        predicted = self.built.entries[self.built.entries.predicted]
        self.assertGreater(len(predicted), 10)
        self.assertEqual(len(self.table), int(predicted.n_candidates.sum()))
        self.assertEqual(int(self.table.label.sum()), len(predicted))             # one true candidate each
        for row in predicted.itertuples():
            labelled = self.table[(self.table.entry_index == row.Index) & (self.table.label == 1)]
            self.assertEqual(int(labelled.candidate.iloc[0]), int(row.true_real_id))

    def test_no_identity_columns_are_features(self) -> None:
        forbidden = ("slot", "jersey", "name", "real_id", "app_player", "starter", "kind", "true", "label")
        for name in FEATURES:
            self.assertFalse(any(word in name for word in forbidden), name)
        for column in ("candidate", "entry_index", "group_id"):          # the candidate's ID itself is not a feature
            self.assertNotIn(column, FEATURES)

    def test_feature_sets(self) -> None:
        self.assertEqual(set(RAW_FEATURES) | set(KALMAN_FEATURES), set(FEATURES))
        self.assertFalse(set(RAW_FEATURES) & set(KALMAN_FEATURES))
        self.assertEqual(FEATURE_SETS["ai_only"], RAW_FEATURES)

    def test_raw_features_do_not_depend_on_kalman(self) -> None:
        other = build_features(self.built, KalmanParams(q=32.0, tau=0.5, r=2.0))
        pd.testing.assert_frame_equal(self.table[RAW_FEATURES], other[RAW_FEATURES])
        self.assertFalse(self.table["kalman_cost"].equals(other["kalman_cost"]))

    def test_features_leak_check(self) -> None:
        self.assertTrue(feature_leak_check(self.match, KalmanParams())["features_identical"])

    def test_rank_and_gap_are_relative_to_the_same_entry(self) -> None:
        for _, group in self.table.groupby("entry_index"):
            self.assertEqual(group.rank_d_last.min(), 1.0)
            self.assertAlmostEqual(group.gap_d_last.min(), 0.0)

    def test_edge_distances(self) -> None:
        frames = self.match.frames
        # The camera tip is at (0, -34.25); a point right on the left side of the triangle is 0 m from it.
        on_left = edge_distances(np.array([-71.3 / 2]), np.array([(-34.25 + 89.3) / 2]), frames, [0])
        self.assertAlmostEqual(on_left[0, 0], 0.0, places=6)
        self.assertGreater(on_left[0, 1], 1.0)


@unittest.skipIf(pd is None, "numpy, pandas, scipy and xgboost are required for the re-ID model")
class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.builts = [build_entries(_wandering_match(m)) for m in (1, 2, 3)]
        self.grid = [KalmanParams(), KalmanParams(q=8.0, tau=1.0, r=0.1)]

    def test_ai_only_needs_no_kalman_and_beats_random(self) -> None:
        method = ModelMethod(None, "ai_only")
        result = method(self.builts[0], self.builts[1:])
        entries = self.builts[0].entries.loc[result.entry_index]
        accuracy = float((result.predicted_real_id.to_numpy() == entries.true_real_id.astype(int).to_numpy()).mean())
        random_expected = float((1.0 / entries.n_candidates).mean())
        self.assertGreater(accuracy, random_expected)
        self.assertEqual(set(method.importance[1].index), set(RAW_FEATURES))
        self.assertTrue(all(len(set(r)) == len(r) for r in result.ranking))

    def test_hybrid_uses_the_folds_tuned_kalman_parameters(self) -> None:
        kalman = KalmanMethod({m: PITCH for m in (1, 2, 3)}, grid=self.grid)
        method = ModelMethod(kalman, "hybrid")
        method(self.builts[0], self.builts[1:])
        self.assertEqual(kalman.chosen[1]["train_matches"], [2, 3])              # tuned on training matches only
        self.assertEqual(set(method.importance[1].index), set(FEATURES))
        with self.assertRaises(ValueError):
            ModelMethod(None, "hybrid")

    def test_training_is_reproducible(self) -> None:
        first = ModelMethod(None, "ai_only")(self.builts[0], self.builts[1:])
        second = ModelMethod(None, "ai_only")(self.builts[0], self.builts[1:])
        pd.testing.assert_frame_equal(first, second)


if __name__ == "__main__":
    unittest.main()
