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


if __name__ == "__main__":
    unittest.main()
