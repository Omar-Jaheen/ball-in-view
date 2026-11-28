"""Stage 10b: noise shapes and levels, frame drops, source groups, ablation columns, Kalman r rule."""

import unittest

import numpy as np
import pandas as pd

from app.reid import noise_check as nc
from app.reid.features import FEATURE_SETS


def frames(n=20000):
    return pd.DataFrame({"frame_index": np.arange(n), "cam_tip_x": 0.0, "cam_tip_y": -34.0,
                         "cam_left_x": -100.0, "cam_left_y": 60.0, "cam_right_x": 100.0, "cam_right_y": 60.0,
                         "ball_x": 1.0, "ball_y": 2.0})


class NoiseTests(unittest.TestCase):
    def test_ar1_level_and_smoothness(self) -> None:
        x = nc.ar1(200000, 1.0, np.random.default_rng(0))
        self.assertAlmostEqual(float(np.std(x)), 1.0, delta=0.1)
        lag = int(nc.FPS * nc.CORNER_TAU_S)
        self.assertAlmostEqual(float(np.corrcoef(x[:-lag], x[lag:])[0, 1]), np.exp(-1), delta=0.1)

    def test_corner_shift_rms(self) -> None:
        f = nc.shift_corners(frames(60000), 2.0, np.random.default_rng(1))
        d = np.hypot(f.cam_left_x + 100.0, f.cam_left_y - 60.0)
        self.assertAlmostEqual(float(np.sqrt(np.mean(d ** 2))), 2.0, delta=0.4)

    def test_fov_rotation(self) -> None:
        def fov(f):
            l = np.arctan2(f.cam_left_y + 34.0, f.cam_left_x)
            r = np.arctan2(f.cam_right_y + 34.0, f.cam_right_x)
            return np.rad2deg(l - r)

        f = frames(3)
        base = fov(f).iloc[0]
        self.assertAlmostEqual(fov(nc.rotate_fov(f, 5.0, +1)).iloc[0] - base, 5.0, places=6)    # wider
        self.assertAlmostEqual(fov(nc.rotate_fov(f, 2.0, -1)).iloc[0] - base, -2.0, places=6)   # narrower
        self.assertTrue(np.allclose(nc.rotate_fov(f, 5.0, 1).cam_tip_x, f.cam_tip_x))

    def test_jitter_rms(self) -> None:
        p = pd.DataFrame({"x": np.zeros(100000), "y": np.zeros(100000)})
        q, g = nc.jitter(p, frames(100000), 1.0, np.random.default_rng(2))
        self.assertAlmostEqual(float(np.sqrt(np.mean(q.x ** 2 + q.y ** 2))), 1.0, delta=0.02)
        self.assertAlmostEqual(float(np.sqrt(np.mean((g.ball_x - 1) ** 2 + (g.ball_y - 2) ** 2))), 1.0, delta=0.02)

    def test_drop_share_and_entry_windows_kept(self) -> None:
        n = 6000
        players = pd.DataFrame({"frame_index": np.tile(np.arange(n), 2), "player_slot": np.repeat([1, 2], n),
                                "in_synthetic_cam": 1})
        entries = pd.DataFrame({"frame_index": [100, 3000], "player_slot": [1, 2]})
        mask = nc.drop_mask(players, entries, 0.2, np.random.default_rng(3))
        self.assertAlmostEqual(mask.mean(), 0.2, delta=0.02)
        for f, s in ((100, 1), (3000, 2)):
            win = (players.player_slot == s) & players.frame_index.between(f, f + 4)
            self.assertFalse(mask[win.to_numpy()].any())
        runs = np.diff(np.flatnonzero(np.diff(np.r_[0, mask[:n].astype(int), 0])))[::2]
        self.assertGreaterEqual(np.median(runs), nc.DROP_BURST - 5)           # bursts, not single frames

    def test_same_noise_in_combined_conditions(self) -> None:
        a = nc.rng_for("corners", 2.0, 3812).normal(size=5)
        b = nc.rng_for("corners", 2.0, 3812).normal(size=5)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, nc.rng_for("corners", 5.0, 3812).normal(size=5)))

    def test_kalman_rule(self) -> None:
        self.assertEqual(nc.kalman_for({"pos": 2.0}, "test").r, 0.01)
        self.assertAlmostEqual(nc.kalman_for({"pos": 2.0}, "train").r, 2.0 / np.sqrt(2))
        self.assertEqual(nc.kalman_for({"corners": 2.0}, "train").r, 0.01)

    def test_conditions_fixed(self) -> None:
        names = [c for c, _ in nc.CONDITIONS]
        self.assertEqual(names[:2], ["moderate", "severe"])
        self.assertEqual(nc.CONDITIONS[0][1], {"corners": 2.0, "fov": 2.0, "pos": 1.0, "drop": 0.10})
        self.assertEqual(nc.CONDITIONS[1][1], {"corners": 5.0, "fov": 5.0, "pos": 2.0, "drop": 0.20})
        self.assertEqual(len(nc.CONDITIONS), 13)


class GroupTests(unittest.TestCase):
    def test_every_input_in_one_group(self) -> None:
        for fs, n in (("ai_only", 55), ("hybrid", 58)):
            names = nc.input_names(fs)
            self.assertEqual(len(names), n)
            self.assertEqual(len(set(names)), n)
            self.assertTrue(all(c in nc.GROUP_OF for c in names), [c for c in names if c not in nc.GROUP_OF])
        self.assertNotIn("Kalman", nc.groups_for("ai_only"))
        self.assertEqual(len(nc.groups_for("hybrid")), 8)

    def test_without_removes_exactly_the_group(self) -> None:
        from types import SimpleNamespace

        names = nc.input_names("ai_only")
        a = SimpleNamespace(X={"ai_only": np.arange(2 * len(names), dtype=float).reshape(2, -1)})
        cols = [j for j, c in enumerate(names) if nc.GROUP_OF[c] == "ball"]
        b = nc.without([a], "ai_only", cols)[0]
        self.assertEqual(b.X["ai_only"].shape[1], len(names) - 4)
        self.assertEqual(a.X["ai_only"].shape[1], len(names))               # original untouched
        kept = [j for j in range(len(names)) if j not in cols]
        np.testing.assert_array_equal(b.X["ai_only"], a.X["ai_only"][:, kept])


if __name__ == "__main__":
    unittest.main()
