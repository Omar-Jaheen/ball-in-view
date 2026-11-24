import unittest

try:
    import numpy as np
    import pandas as pd
except ImportError:  # pragma: no cover - optional re-ID dependencies
    pd = None

if pd is not None:
    from app.reid.baselines import nearest_last_seen, random_baseline, random_expected
    from app.reid.entries import build_entries
    from app.reid.evaluate import accuracy_table, bucket_table, leave_one_match_out, score

    try:
        from tests.reid_fixtures import make_match
    except ImportError:  # pragma: no cover
        from reid_fixtures import make_match


def _three_player_match(match_id=1, periods=None, mirror=False):
    """Slot 0 re-enters at frame 4 close to where the camera last saw him (x = 0)."""
    states = {0: [1, 0, 0, 0, 1, 1], 1: [1, 0, 0, 0, 0, 0], 2: [1, 0, 0, 0, 0, 0]}
    sign = -1.0 if mirror else 1.0
    positions = {
        0: [(0.0, 0.0)] + [(99.0, 99.0)] * 3 + [(sign * 1.0, 0.0)] * 2,   # off-camera rows are far away on purpose
        1: [(20.0, 0.0)] + [(1.0, 0.0)] * 5,                              # off-camera: right at the entry point
        2: [(-30.0, 0.0)] + [(0.0, 0.0)] * 5,
    }
    return make_match(states, positions=positions, periods=periods, match_id=match_id)


@unittest.skipIf(pd is None, "numpy and pandas are required for the re-ID module")
class BaselineTests(unittest.TestCase):
    def test_random_expected_is_exact(self) -> None:
        entries = pd.DataFrame({"n_candidates": [1, 2, 4, 3], "true_in_candidates": [True, True, True, False]})
        expected = random_expected(entries)
        np.testing.assert_allclose(expected.top1, [1.0, 0.5, 0.25, 0.0])
        np.testing.assert_allclose(expected.top3, [1.0, 1.0, 0.75, 0.0])

    def test_random_is_seeded_and_a_permutation(self) -> None:
        built = build_entries(_three_player_match())
        first, second = random_baseline(built), random_baseline(built)
        self.assertEqual(list(first.ranking), list(second.ranking))
        self.assertEqual(sorted(first.ranking.iloc[0]), [1, 2, 3])

    def test_nearest_uses_last_in_camera_position_only(self) -> None:
        # Off-camera, slot 1 stands exactly on the entry point; in camera he was last seen
        # 19 m away. The baseline must follow the camera, so slot 0 (real ID 1) wins.
        built = build_entries(_three_player_match())
        result = nearest_last_seen(built)
        self.assertEqual(result.ranking.iloc[0], (1, 2, 3))
        self.assertEqual(result.predicted_real_id.iloc[0], 1)

    def test_nearest_mirrors_positions_seen_in_an_earlier_period(self) -> None:
        # Seen at x = 0 / 20 / -30 in period 1; enters at x = -1 in period 2.
        # Mirrored: 0 / -20 / 30, so slot 0 is still nearest and slot 1 is next.
        built = build_entries(_three_player_match(periods=[1, 1, 1, 2, 2, 2], mirror=True))
        self.assertEqual(nearest_last_seen(built).ranking.iloc[0], (1, 2, 3))

    def test_never_seen_candidate_is_ranked_last(self) -> None:
        states = {0: [1, 0, 1], 1: [0, 0, 0], 2: [1, 0, 0]}
        built = build_entries(make_match(states))
        self.assertEqual(nearest_last_seen(built).ranking.iloc[0][-1], 2)


@unittest.skipIf(pd is None, "numpy and pandas are required for the re-ID module")
class EvaluateTests(unittest.TestCase):
    def test_score_top1_top3_and_missing_truth(self) -> None:
        entries = pd.DataFrame(
            {
                "match_id": 1, "kind": "re_entry", "time_bucket": "<1 s", "group_size": 1, "n_candidates": 4,
                "true_real_id": [5, 5, 5],
            },
            index=[10, 11, 12],
        )
        predictions = pd.DataFrame(
            {
                "entry_index": [10, 11, 12],
                "ranking": [(5, 1, 2), (1, 2, 5, 3), (1, 2, 3, 5)],
                "predicted_real_id": [5, 1, 1],
            }
        )
        scored = score(entries, predictions)
        self.assertEqual(list(scored.top1), [1.0, 0.0, 0.0])
        self.assertEqual(list(scored.top3), [1.0, 1.0, 0.0])

    def test_leave_one_match_out_trains_on_the_other_matches_only(self) -> None:
        builts = [build_entries(_three_player_match(match_id=m)) for m in (1, 2, 3)]
        seen = []

        def spy(test, train):
            seen.append((test.match_id, sorted(b.match_id for b in train)))
            return nearest_last_seen(test)

        scores = leave_one_match_out(builts, {"spy": spy})
        self.assertEqual(seen, [(1, [2, 3]), (2, [1, 3]), (3, [1, 2])])
        self.assertEqual(set(scores.method), {"spy", "random (expected)"})
        table = accuracy_table(scores)
        self.assertEqual(table.loc["spy", ("top1", "all")], 100.0)
        self.assertEqual(table.loc["spy", ("n", "all")], 3)
        self.assertAlmostEqual(table.loc["random (expected)", ("top1", "all")], 33.3)
        buckets = bucket_table(scores)
        self.assertEqual(list(buckets.columns), ["<1 s (n=3)"])


if __name__ == "__main__":
    unittest.main()
