import unittest

try:
    import numpy as np
    import pandas as pd
    import scipy  # noqa: F401
except ImportError:  # pragma: no cover - optional re-ID dependencies
    pd = None

if pd is not None:
    from app.reid.assign import assign, pairs_frame
    from app.reid.entries import blank_off_camera_positions, build_entries
    from app.reid.kalman import (
        KalmanMethod,
        KalmanParams,
        build_batch,
        batch_costs,
        nll_cost,
        period_change,
        predict,
        run_filter,
        update,
    )

    try:
        from tests.reid_fixtures import make_match
    except ImportError:  # pragma: no cover
        from reid_fixtures import make_match

PITCH = {"length": 105.0, "width": 68.0}


def _state(x=0.0, vx=0.0, pxx=1.0, pxv=0.0, pvv=1.0):
    return {key: np.array([value], dtype=float) for key, value in
            {"x": x, "y": 0.0, "vx": vx, "vy": 0.0, "pxx": pxx, "pxv": pxv, "pvv": pvv}.items()}


def _obs(rows, k=10):
    """Right-aligned observation arrays for one pair: rows of (t, period, x, y)."""
    obs = {key: np.full((1, k), np.nan) for key in ("t", "period", "x", "y")}
    for i, row in enumerate(rows):
        for key, value in zip(("t", "period", "x", "y"), row):
            obs[key][0, k - len(rows) + i] = value
    return obs


@unittest.skipIf(pd is None, "numpy, pandas and scipy are required for the re-ID module")
class FilterTests(unittest.TestCase):
    def test_predict_moves_with_velocity_that_slows_down(self) -> None:
        fast = _state(vx=5.0)
        predict(fast, np.array([1.0]), KalmanParams(tau=1000.0))
        self.assertAlmostEqual(fast["x"][0], 5.0, places=2)            # long tau: constant velocity
        slow = _state(vx=5.0)
        predict(slow, np.array([30.0]), KalmanParams(tau=2.0))
        self.assertAlmostEqual(slow["x"][0], 10.0, places=3)           # short tau: stops after v * tau
        self.assertLess(slow["vx"][0], 1e-5)

    def test_uncertainty_grows_with_time_and_stays_valid(self) -> None:
        params = KalmanParams(q=2.0, tau=3.0)
        variances = []
        for dt in (0.0, 0.1, 1.0, 5.0, 30.0, 300.0):
            state = _state(pxx=0.01, pvv=0.5)
            predict(state, np.array([dt]), params)
            variances.append(state["pxx"][0])
            self.assertGreaterEqual(state["pxx"][0] * state["pvv"][0] - state["pxv"][0] ** 2, -1e-9)
        self.assertEqual(variances, sorted(variances))

    def test_update_pulls_toward_observation_and_reduces_uncertainty(self) -> None:
        state = _state(x=0.0, pxx=4.0)
        update(state, np.array([2.0]), np.array([0.0]), KalmanParams(r=2.0))
        self.assertAlmostEqual(state["x"][0], 1.0)                      # equal trust: half way
        self.assertAlmostEqual(state["pxx"][0], 2.0)

    def test_period_change_mirrors_and_stops(self) -> None:
        state = _state(x=10.0, vx=3.0, pxx=0.01)
        period_change(state, np.array([True]), KalmanParams(reset_sd=10.0))
        self.assertEqual((state["x"][0], state["vx"][0], state["pxx"][0]), (-10.0, 0.0, 100.0))

    def test_filter_follows_a_moving_player_and_predicts_ahead(self) -> None:
        rows = [(i / 30, 1, 1.0 * i / 30, 0.0) for i in range(10)]   # 1 m/s along x
        params = KalmanParams(q=2.0, tau=1000.0, r=0.01)
        last_t = rows[-1][0]
        pred = run_filter(_obs(rows), {"t": np.array([last_t + 1.0]), "period": np.array([1])}, params, PITCH)
        self.assertAlmostEqual(pred["x"][0], rows[-1][2] + 1.0, delta=0.15)
        self.assertTrue(pred["seen"][0])

    def test_unseen_candidate_is_centre_with_large_uncertainty(self) -> None:
        params = KalmanParams(unseen_sd=30.0)
        pred = run_filter(_obs([]), {"t": np.array([5.0]), "period": np.array([1])}, params, PITCH)
        self.assertEqual((pred["x"][0], pred["y"][0]), (0.0, 0.0))
        self.assertAlmostEqual(pred["var"][0], 900.0)
        self.assertFalse(pred["seen"][0])

    def test_prediction_is_clipped_to_the_pitch(self) -> None:
        rows = [(i / 30, 1, 50.0 + 8.0 * i / 30, 0.0) for i in range(10)]   # sprinting over the end line
        pred = run_filter(_obs(rows), {"t": np.array([10.0]), "period": np.array([1])},
                          KalmanParams(tau=1000.0), PITCH)
        self.assertEqual(pred["x"][0], 52.5 + 2.0)

    def test_period_change_between_last_seen_and_entry(self) -> None:
        rows = [(i / 30, 1, 20.0, 5.0) for i in range(10)]
        pred = run_filter(_obs(rows), {"t": np.array([1.0]), "period": np.array([2])}, KalmanParams(), PITCH)
        self.assertAlmostEqual(pred["x"][0], -20.0, places=6)
        self.assertAlmostEqual(pred["y"][0], -5.0, places=6)
        self.assertGreater(pred["var"][0], 100.0)

    def test_cost_prefers_the_closer_and_more_certain_prediction(self) -> None:
        params = KalmanParams(r=0.1)
        pred = {"x": np.array([0.0, 3.0, 0.0]), "y": np.zeros(3), "var": np.array([1.0, 1.0, 400.0])}
        cost = nll_cost(pred, np.array([0.5] * 3), np.zeros(3), params)
        self.assertLess(cost[0], cost[1])                                # closer wins
        self.assertLess(cost[0], cost[2])                                # "could be anywhere" does not win


@unittest.skipIf(pd is None, "numpy, pandas and scipy are required for the re-ID module")
class AssignTests(unittest.TestCase):
    def _pairs(self):
        return pd.DataFrame({"entry_index": [0, 0, 1, 1], "group_id": [7, 7, 7, 7], "candidate": [1, 2, 1, 2]})

    def test_hungarian_never_gives_two_players_the_same_id(self) -> None:
        # Both prefer real ID 1; the best combination is 0 -> 2 and 1 -> 1 (cost 3.5 < 11).
        cost = np.array([1.0, 2.0, 1.5, 10.0])
        greedy = assign(self._pairs(), cost, match_id=1, hungarian=False)
        self.assertEqual(list(greedy.predicted_real_id), [1, 1])
        joint = assign(self._pairs(), cost, match_id=1, hungarian=True)
        self.assertEqual(list(joint.predicted_real_id), [2, 1])
        self.assertEqual(list(joint.ranking), [(1, 2), (1, 2)])          # top-3 rankings stay per entry

    def test_candidates_outside_an_entry_set_are_not_assigned(self) -> None:
        pairs = pd.DataFrame({"entry_index": [0, 1, 1], "group_id": [3, 3, 3], "candidate": [1, 1, 2]})
        result = assign(pairs, np.array([5.0, 1.0, 9.0]), match_id=1)
        self.assertEqual(list(result.predicted_real_id), [1, 2])

    def test_ties_go_to_the_lower_real_id(self) -> None:
        pairs = pd.DataFrame({"entry_index": [0, 0], "group_id": [0, 0], "candidate": [9, 4]})
        self.assertEqual(assign(pairs, np.array([1.0, 1.0]), match_id=1).ranking.iloc[0], (4, 9))


def _crossing_match(match_id):
    """Two home players leave the view and both come back in frame 40.

    Slot 0 was last seen at x = 0 moving right, slot 1 at x = 10 standing still.
    They re-enter at x = 6 (slot 0, kept running) and x = 10.5 (slot 1).
    """
    n = 45
    states = {0: [1] * 10 + [0] * 30 + [1] * 5, 1: [1] * 10 + [0] * 30 + [1] * 5, 2: [1] * n}
    positions = {
        0: [(0.2 * min(i, 9) - 1.8, 0.0) for i in range(10)] + [(99.0, 99.0)] * 30 + [(6.0, 0.0)] * 5,
        1: [(10.0, 0.0)] * 10 + [(-99.0, -99.0)] * 30 + [(10.5, 0.0)] * 5,
        2: [(30.0, 0.0)] * n,
    }
    return make_match(states, positions=positions, match_id=match_id)


@unittest.skipIf(pd is None, "numpy, pandas and scipy are required for the re-ID module")
class KalmanMethodTests(unittest.TestCase):
    def setUp(self) -> None:
        self.builts = [build_entries(_crossing_match(m)) for m in (1, 2, 3)]
        self.pitches = {m: PITCH for m in (1, 2, 3)}
        self.grid = [KalmanParams(q=2.0, tau=4.0, r=0.1), KalmanParams(q=0.5, tau=0.5, r=2.0)]

    def test_tunes_on_training_matches_and_predicts(self) -> None:
        method = KalmanMethod(self.pitches, grid=self.grid)
        result = method(self.builts[0], self.builts[1:])
        self.assertEqual(method.chosen[1]["train_matches"], [2, 3])
        entries = self.builts[0].entries.loc[result.entry_index]
        self.assertEqual(list(result.predicted_real_id), list(entries.true_real_id.astype(int)))
        twin = method.without_hungarian()
        twin(self.builts[0], self.builts[1:])
        self.assertIs(twin.chosen, method.chosen)                        # same tuned numbers, no re-tuning

    def test_off_camera_positions_change_nothing(self) -> None:
        match = _crossing_match(1)
        params = KalmanParams()
        a = batch_costs(build_batch(build_entries(match), PITCH), params)
        b = batch_costs(build_batch(build_entries(blank_off_camera_positions(match)), PITCH), params)
        np.testing.assert_array_equal(a, b)

    def test_pairs_frame_lists_every_candidate(self) -> None:
        pairs = pairs_frame(self.builts[0].entries)
        self.assertEqual(sorted(pairs.candidate), [1, 1, 2, 2])
        self.assertEqual(pairs.group_id.nunique(), 1)


if __name__ == "__main__":
    unittest.main()
