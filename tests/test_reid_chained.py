import unittest

try:
    import numpy as np
    import pandas as pd
    import scipy  # noqa: F401
    import xgboost  # noqa: F401
except Exception:  # pragma: no cover - optional re-ID dependencies
    pd = None

if pd is not None:
    from app.reid import make_rng
    from app.reid.baselines import _result, nearest_last_seen, random_baseline
    from app.reid.chained import (
        Chain,
        ChainedHistory,
        build_stays,
        chained_leave_one_match_out,
        comparison_tables,
    )
    from app.reid.entries import blank_off_camera_positions, build_entries
    from app.reid.evaluate import leave_one_match_out
    from app.reid.kalman import KalmanMethod, KalmanParams
    from app.reid.model import ModelMethod

    try:
        from tests.reid_fixtures import make_match, make_wandering_match
    except ImportError:  # pragma: no cover
        from reid_fixtures import make_match, make_wandering_match


def _oracle(view):
    """Always right: the true real ID first."""
    e = view.entries
    return _result(e, [(int(t),) + tuple(c for c in cands if c != t) for t, cands in zip(e.true_real_id, e.candidates)])


@unittest.skipIf(pd is None, "numpy, pandas, scipy and xgboost are required for the re-ID module")
class ChainedHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.built = build_entries(make_wandering_match(1))
        self.stays = build_stays(self.built)

    def test_stays_are_continuous_runs_in_view(self) -> None:
        self.assertEqual(int((self.stays.end_idx - self.stays.start_idx).sum()), self.built.history.n_rows)
        predicted = self.built.entries[self.built.entries.predicted]
        starts = set(zip(self.stays.slot, self.stays.start_frame))
        self.assertTrue(all((s, f) in starts for s, f in zip(predicted.player_slot, predicted.frame_index)))

    def test_true_labels_give_the_same_lookups_as_the_normal_history(self) -> None:
        chained = ChainedHistory(self.built.history, self.stays, self.stays.true_real_id.to_numpy())
        rng = make_rng()
        queries = sorted(zip(rng.integers(1, 5, 200), rng.integers(0, 900, 200)), key=lambda q: q[1])
        for real_id, frame in queries:
            a = self.built.history.recent(int(real_id), int(frame), 10)
            b = chained.recent(int(real_id), int(frame), 10)
            for column in ("frame_index", "x", "y", "period", "play_time_s"):
                np.testing.assert_array_equal(a[column], b[column])
            ra = self.built.history.role_mean(int(real_id), int(frame))
            rb = chained.role_mean(int(real_id), int(frame))
            self.assertEqual(ra[2], rb[2])
            if ra[2]:
                np.testing.assert_allclose(ra[:2], rb[:2])

    def test_a_stay_is_labelled_once(self) -> None:
        labels = self.stays.true_real_id.to_numpy().copy()
        labels[0] = -1
        chained = ChainedHistory(self.built.history, self.stays, labels)
        chained.set_label(0, 3)
        with self.assertRaises(ValueError):
            chained.set_label(0, 2)


@unittest.skipIf(pd is None, "numpy, pandas, scipy and xgboost are required for the re-ID module")
class ChainTests(unittest.TestCase):
    def test_oracle_chain_reproduces_true_history(self) -> None:
        built = build_entries(make_wandering_match(1))
        predictions, chained = Chain(built).run(_oracle)
        truth = built.entries.loc[chained.index]
        self.assertTrue((chained.candidates == truth.candidates).all())
        self.assertTrue(chained.true_in_candidates.all())
        answers = predictions.set_index("entry_index").predicted_real_id
        self.assertTrue((answers.loc[chained.index].to_numpy() == truth.true_real_id.astype(int).to_numpy()).all())

    def test_one_forced_mistake_carries_forward(self) -> None:
        # A (real 1) re-enters at frame 10 and stays in view; B (real 2) re-enters at 20; C (real 3) is out.
        states = {0: [1] * 3 + [0] * 7 + [1] * 21, 1: [1] * 3 + [0] * 17 + [1] * 11, 2: [0] * 31}
        built = build_entries(make_match(states))
        calls = []

        def wrong_first(view):
            calls.append(tuple(view.entries.candidates))
            result = _oracle(view)
            if len(calls) == 1:                                   # the first answer is wrong: A filed as 2
                result["predicted_real_id"] = [2]
            return result

        predictions, chained = Chain(built).run(wrong_first)
        self.assertEqual(calls, [((1, 2, 3),), ((1, 3),)])          # 2 now looks "in view" (it is A)
        second = chained.iloc[1]
        self.assertFalse(second.true_in_candidates)               # B's true ID is gone: the error carried forward
        self.assertEqual(built.entries.loc[second.name, "candidates"], (2, 3))   # true history would have had it
        self.assertEqual(second.previous_label, 2)                # B's own previous stay is still labelled 2

    def test_strict_mode_also_predicts_period_start_stays(self) -> None:
        # Slot 0 is out of view at the end of period 1 and in view on the first frame of period 2
        # (the app gives a new ID there); he re-enters again at frame 6.
        states = {0: [1, 0, 0, 1, 0, 0, 1], 1: [0] * 7}
        built = build_entries(make_match(states, periods=[1, 1, 1, 2, 2, 2, 2]))
        strict = Chain(built, strict=True)
        starts = strict.entries[strict.entries.kind == "period_start"]
        self.assertEqual(list(zip(starts.player_slot, starts.frame_index)), [(0, 3)])
        self.assertEqual(starts.candidates.iloc[0], (1, 2))
        stay = strict.entry_stay[starts.index[0]]
        self.assertEqual(strict.history.labels[stay], -1)          # to be predicted, not given for free
        _, chained = strict.run(_oracle)
        self.assertIn("period_start", set(chained.kind))
        reset = Chain(built, strict=False)
        self.assertNotIn("period_start", set(reset.entries.kind))   # reset version: true ID kept

    def test_off_camera_positions_change_nothing(self) -> None:
        match = make_wandering_match(2)
        a, _ = Chain(build_entries(match)).run(nearest_last_seen)
        b, _ = Chain(build_entries(blank_off_camera_positions(match))).run(nearest_last_seen)
        pd.testing.assert_frame_equal(a, b)

    def test_leave_one_match_out_runs_every_method(self) -> None:
        builts = [build_entries(make_wandering_match(m)) for m in (1, 2, 3)]
        pitches = {m: {"length": 105.0, "width": 68.0} for m in (1, 2, 3)}
        kalman = KalmanMethod(pitches, grid=[KalmanParams()])
        methods = {
            "random": random_baseline,
            "nearest": nearest_last_seen,
            "kalman": kalman,
            "ai": ModelMethod(None, "ai_only"),
            "hybrid": ModelMethod(kalman, "hybrid"),
        }
        true_scores = leave_one_match_out(builts, methods)
        chained = chained_leave_one_match_out(builts, methods)
        n_predicted = sum(int(b.entries.predicted.sum()) for b in builts)
        self.assertEqual(len(chained), 5 * n_predicted)
        self.assertEqual(set(kalman.chosen), {1, 2, 3})
        tables = comparison_tables(true_scores, chained)
        self.assertEqual(list(tables["overall"].index), list(methods))
        self.assertIn(("top-1 all", "chained"), tables["overall"].columns)


if __name__ == "__main__":
    unittest.main()
