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


class RetuneReachTests(unittest.TestCase):
    """Confirming retune: same 9a grid and model; the decision rule keeps the carried-over settings unless the
    retuned ones clearly win."""

    def test_same_grid_and_model_as_9a(self) -> None:
        from app.reid import ranking, retune_reach as rr

        self.assertEqual(rr.VARIANT, "R2")
        self.assertEqual(ranking.OBJECTIVE[rr.VARIANT], "ndcg")
        self.assertEqual(rr.FS, "ai_only")

    def _entries(self, better: bool) -> pd.DataFrame:
        from app.reid import ranking, retune_reach as rr

        rng = np.random.default_rng(0)
        times = [0.5, 3.0, 7.0, 20.0, 45.0, 90.0]
        rows = []
        for seed in ranking.SEEDS:
            i = 0
            for m in (1, 2):
                for t in times:
                    for g in (1, 2, 3):
                        for _ in range(400):
                            base = int(rng.random() < 0.8)
                            new = 1 if (better and t > 1) else base
                            for variant, ok in ((cf.WITH, base), (rr.RETUNED, new)):
                                rows.append({"feature_set": "ai_only", "variant": variant, "seed": seed,
                                             "match_id": m, "entry_index": i, "kind": "re_entry",
                                             "time_out_s": t, "group_size": g, "minute": (i % 900) / 10,
                                             "correct": ok, "top3": 1, "rank_truth": 1 if ok else 2})
                            i += 1
        return pd.DataFrame(rows)

    def _decide(self, better: bool) -> str:
        import pickle
        import tempfile
        from pathlib import Path
        from unittest import mock

        from app.reid import retune_reach as rr

        e = self._entries(better)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "reach.pkl"
            with open(path, "wb") as handle:
                pickle.dump({"entries": e[e.variant == cf.WITH], "settings": {}}, handle)
            outer = {"outer": 0, "test": [1, 2], "chosen": {}, "runtime_s": 0.0,
                     "entries": e[e.variant == rr.RETUNED]}
            with mock.patch.object(rr, "block_path", return_value=path):
                return rr.combine([outer])["decision"]["keep"]

    def test_identical_answers_keep_carried_over(self) -> None:
        self.assertEqual(self._decide(better=False), cf.WITH)

    def test_dirrec_retune_labels_and_models(self) -> None:
        from app.reid import retune_reach as rr

        self.assertEqual(rr.labels("reach"), (cf.WITH, rr.RETUNED))               # 9b-1 labels unchanged
        self.assertEqual(rr.labels("dirrec"), ("W9b1+dirrec", "W9b1+dirrec retuned"))
        self.assertEqual(rr.RETUNE_FS["dirrec"], ("ai_only", "hybrid"))
        self.assertEqual(rr.WINNER_VARIANT, {"ai_only": "R2", "hybrid": "R1"})
        self.assertEqual(rr.retune_path().name, "stage9b_reach_retune.pkl")

    def test_clear_win_keeps_retuned(self) -> None:
        from app.reid import retune_reach as rr

        self.assertEqual(self._decide(better=True), rr.RETUNED)


def dir_table():
    # entry 0: three candidates (one slow: no direction); entry 1: two candidates (one never seen).
    return pd.DataFrame({
        "entry_index": [0, 0, 0, 1, 1],
        "candidate": [1, 2, 3, 4, 5],
        "cos_last_velocity_to_entry": [0.9, -0.2, 1.0, 0.5, np.nan],
        "last_speed": [3.0, 2.0, 0.5, 1.0, np.nan],
        "time_out_s": [5.0, 2.0, 8.0, 1.0, np.nan],
        "mahalanobis": [1.0, 3.0, 2.0, 0.5, np.nan],
    })


class DirrecBlockTests(unittest.TestCase):
    def test_values_and_slow_rule(self) -> None:
        b = cf.dirrec_block(dir_table())
        # candidate 3 is slow (0.5 m/s < 1): no direction, although its cos is the best
        self.assertTrue(np.isnan(b.rank_cos_dir[2]) and np.isnan(b.gap_cos_dir[2]))
        self.assertEqual(b.rank_cos_dir[:2].tolist(), [1.0, 2.0])         # higher cos = rank 1
        np.testing.assert_allclose(b.gap_cos_dir[:2], [0.0, 1.1])
        self.assertEqual(b.rank_cos_dir[3], 1.0)                          # exactly 1 m/s keeps its direction
        self.assertEqual(b.rank_time_out[:3].tolist(), [2.0, 1.0, 3.0])   # shortest time out = rank 1
        np.testing.assert_allclose(b.gap_time_out[:3], [3.0, 0.0, 6.0])
        self.assertEqual(b.rank_mahalanobis[:3].tolist(), [1.0, 3.0, 2.0])
        self.assertTrue(b.iloc[4].isna().all())                           # never seen: all missing

    def test_candidate_order_does_not_matter(self) -> None:
        t = dir_table()
        shuffled = t.sample(frac=1.0, random_state=5)
        pd.testing.assert_frame_equal(cf.dirrec_block(t), cf.dirrec_block(shuffled).loc[t.index])

    def test_uses_only_its_four_inputs(self) -> None:
        t = dir_table()
        noisy = t.assign(candidate=[9, 8, 7, 6, 5], label=[1, 0, 0, 0, 1], d_last=99.0, entry_x=3.0)
        pd.testing.assert_frame_equal(cf.dirrec_block(t), cf.dirrec_block(noisy))

    def test_fixed_constants_and_inputs(self) -> None:
        self.assertEqual(cf.LOW_SPEED, 1.0)
        self.assertEqual(cf.ORDER[:2], ("reach", "dirrec"))
        self.assertNotIn("rank_mahalanobis", cf.BLOCK_INPUTS["dirrec"]["ai_only"])   # AI only has no Kalman
        self.assertEqual(len(cf.BLOCK_INPUTS["dirrec"]["hybrid"]), 6)


class StackedBlockTests(unittest.TestCase):
    def test_base_blocks_go_in_x_base(self) -> None:
        from types import SimpleNamespace

        from app.reid.features import FEATURES
        from app.reid.kalman import KalmanParams

        rng = np.random.default_rng(1)
        n = 6
        table = pd.DataFrame({c: rng.random(n) for c in FEATURES})
        table = table.assign(entry_index=[0, 0, 0, 1, 1, 1], group_id=[0, 0, 0, 1, 1, 1], candidate=[1, 2, 3, 1, 2, 3],
                             label=[1, 0, 0, 0, 1, 0], last_speed=[2.0] * n)
        entries = pd.DataFrame({"predicted": [True, True], "kind": ["re_entry"] * 2, "true_real_id": [1, 2]})
        cache = SimpleNamespace(match_id=1, tables={KalmanParams(): table}, entries=entries)
        a = cf.BlockArrays(cache, KalmanParams(), "dirrec", {"ai_only": ["reach"], "hybrid": []})
        raw_ai, raw_hy = len(cf.FEATURE_SETS["ai_only"]), len(cf.FEATURE_SETS["hybrid"])
        self.assertEqual(a.X_base["ai_only"].shape[1], raw_ai + 5)
        self.assertEqual(a.X["ai_only"].shape[1], raw_ai + 5 + 4)
        self.assertEqual(a.X_base["hybrid"].shape[1], raw_hy)
        self.assertEqual(a.X["hybrid"].shape[1], raw_hy + 6)
        np.testing.assert_allclose(a.X_base["ai_only"][:, raw_ai:],
                                   cf.reach_block(table)[cf.BLOCKS["reach"]].to_numpy(np.float32))
        # the default (9b-1) layout is unchanged: raw inputs in X_base, reachability appended for both sets
        r = cf.BlockArrays(cache, KalmanParams())
        self.assertEqual(r.X_base["hybrid"].shape[1], raw_hy)
        self.assertEqual(r.X["hybrid"].shape[1], raw_hy + 5)


def slot_arrays(frames, xs, period=1, fps=30.0):
    frames = np.asarray(frames, dtype=np.int64)
    return {"frame_index": frames, "play_time_s": frames / fps, "period": np.full(frames.size, period),
            "x": np.asarray(xs, dtype=float), "y": np.zeros(frames.size)}


def fake_built(by_slot, holders, entry_frames):
    """holders: list of (frame_index, real_id, player_slot) rows of the roster."""
    from types import SimpleNamespace

    players = pd.DataFrame(holders, columns=["frame_index", "real_id", "player_slot"])
    return SimpleNamespace(entries=pd.DataFrame({"frame_index": entry_frames}), players=players,
                           history=SimpleNamespace(by_slot=by_slot))


class SpeedProfileTests(unittest.TestCase):
    def test_slot_speeds_rules(self) -> None:
        # 0.1 m per frame at 30 fps = 3 m/s; a 2-frame gap and a 1 m jump (30 m/s) are dropped
        a = slot_arrays([0, 1, 2, 4, 5, 6], [0.0, 0.1, 0.2, 0.4, 1.4, 1.5])
        frames, v = cf._slot_speeds(a)
        self.assertEqual(frames.tolist(), [1, 2, 6])
        np.testing.assert_allclose(v, [3.0, 3.0, 3.0])
        a["period"] = np.array([1, 1, 2, 2, 2, 2])                  # no speed across a period change
        self.assertEqual(cf._slot_speeds(a)[0].tolist(), [1, 6])

    def test_sub_uses_only_his_own_frames(self) -> None:
        n = 100
        starter = slot_arrays(np.arange(n), np.arange(n) * 0.2)    # 6 m/s for 99 values
        sub = slot_arrays(np.arange(200, 200 + 40), np.arange(40) * 0.05)   # 1.5 m/s for 39 values
        built = fake_built({5: starter, 30: sub}, [(300, 3, 30), (50, 3, 5)], [300, 50])
        table = pd.DataFrame({"entry_index": [0, 1], "candidate": [3, 3]})
        prof = cf.speed_profile(built, table)
        self.assertEqual(prof.prof_n.tolist(), [39.0, 49.0])        # entry 0: the sub; entry 1: the starter before 50
        np.testing.assert_allclose(prof.prof_mean, [1.5, 6.0])
        np.testing.assert_allclose(prof.prof_std, [cf.STD_FLOOR, cf.STD_FLOOR])   # constant speed -> floor
        self.assertAlmostEqual(prof.prof_p95[0], 1.525)             # bin [1.50, 1.55) centre
        self.assertAlmostEqual(prof.prof_p95[1], 6.025)

    def test_minimum_values_and_entry_frame_excluded(self) -> None:
        a = slot_arrays(np.arange(40), np.arange(40) * 0.1)
        built = fake_built({7: a}, [(31, 2, 7), (30, 2, 7), (39, 2, 7)], [31, 30, 39])
        table = pd.DataFrame({"entry_index": [0, 1, 2], "candidate": [2, 2, 2]})
        prof = cf.speed_profile(built, table)
        # speeds at frames 1..k-1 strictly before the entry frame k
        self.assertEqual(prof.prof_n.tolist(), [30.0, 29.0, 38.0])
        self.assertFalse(np.isnan(prof.prof_mean[0]))
        self.assertTrue(np.isnan(prof.prof_mean[1]) and np.isnan(prof.prof_p95[1]))   # 29 < 30 values

    def test_unknown_holder_has_no_profile(self) -> None:
        built = fake_built({}, [(10, 1, 4)], [10])
        prof = cf.speed_profile(built, pd.DataFrame({"entry_index": [0], "candidate": [9]}))
        self.assertEqual(prof.prof_n.tolist(), [0.0])
        self.assertTrue(np.isnan(prof.prof_mean[0]))

    def test_pair_inputs(self) -> None:
        t = pd.DataFrame({"entry_index": [0, 0, 0], "candidate": [1, 2, 3], "entry_speed": [4.0] * 3,
                          "prof_mean": [2.0, 5.0, np.nan], "prof_std": [1.0, 0.5, np.nan],
                          "prof_p95": [4.0, 8.0, np.nan], "prof_n": [100.0, 50.0, 3.0],
                          "d_last": [20.0, 20.0, 5.0], "time_out_s": [10.0, 5.0, 1.0]})
        b = cf.speed_block(t)
        np.testing.assert_allclose(b.speed_z[:2], [2.0, -2.0])
        self.assertEqual(b.rank_speed_z[:2].tolist(), [1.0, 1.0])     # ranked on |z|: a tie
        np.testing.assert_allclose(b.req_ratio[:2], [0.5, 0.5])
        self.assertTrue(np.isnan(b.speed_z[2]) and np.isnan(b.req_ratio[2]))
        self.assertEqual(b.n_frames.tolist(), [100.0, 50.0, 3.0])
        shuffled = t.sample(frac=1.0, random_state=2)
        pd.testing.assert_frame_equal(b, cf.speed_block(shuffled).loc[t.index])

    def test_fixed_constants(self) -> None:
        self.assertEqual((cf.MAX_SPEED, cf.MIN_VALUES, cf.STD_FLOOR), (12.0, 30, 0.1))
        self.assertEqual(len(cf.BLOCK_INPUTS["speed"]["ai_only"]), 7)
        self.assertEqual(cf.BLOCK_INPUTS["speed"]["ai_only"], cf.BLOCK_INPUTS["speed"]["hybrid"])
        self.assertFalse(set(cf.SPEED_Z) & set(cf.EARLY_COLS["speed"]))   # speed_z is not held to the entry cut


def shape_built(roles, visible, entering_slots, frame=100, period=1):
    """roles: real_id -> (x, y, n) usual slot (odd-period coordinates); visible: list of (slot, real_id, x, y)
    in view at ``frame``; entering_slots: slots entering at ``frame`` (one entry row each, the first predicted)."""
    from types import SimpleNamespace

    players = pd.DataFrame([{"frame_index": frame, "team": "home", "player_slot": sl, "real_id": r, "x": x, "y": y,
                             "in_synthetic_cam": 1} for sl, r, x, y in visible])
    entries = pd.DataFrame([{"frame_index": frame, "period": period, "team": "home", "player_slot": sl}
                            for sl in entering_slots])
    frames = pd.DataFrame({"frame_index": [frame], "cam_tip_x": [0.0], "cam_tip_y": [0.0], "cam_left_x": [40.0],
                           "cam_left_y": [-20.0], "cam_right_x": [40.0], "cam_right_y": [20.0]})
    history = SimpleNamespace(role_mean=lambda r, f: roles.get(int(r), (np.nan, np.nan, 0)))
    return SimpleNamespace(entries=entries, players=players, frames=frames, history=history)


class ShapeTests(unittest.TestCase):
    def test_in_triangle(self) -> None:
        frames = shape_built({}, [], [1]).frames
        got = cf._in_triangle(np.array([20.0, 50.0, np.nan]), np.array([0.0, 0.0, 1.0]), frames, [100, 100, 100])
        self.assertEqual(got[:2].tolist(), [1.0, 0.0])
        self.assertTrue(np.isnan(got[2]))

    def test_shift_slot_and_holes(self) -> None:
        # teammates 2, 3, 4 visible, each 5 m up from his usual slot -> shift (0, 5); teammate 4 has too few
        # role frames (still an occupant, not in the shift). Slot 9 enters at this frame (excluded everywhere).
        roles = {2: (10.0, 0.0, 100), 3: (20.0, 0.0, 100), 4: (30.0, 0.0, 5), 7: (25.0, -10.0, 100),
                 8: (60.0, 0.0, 100), 9: (0.0, 0.0, 100)}
        visible = [(12, 2, 10.0, 5.0), (13, 3, 20.0, 5.0), (14, 4, 30.0, 99.0), (19, 9, 21.0, 5.0)]
        built = shape_built(roles, visible, [19])
        table = pd.DataFrame({"entry_index": [0, 0], "candidate": [7, 8], "entry_x": [25.0, 25.0],
                              "entry_y": [-5.0, -5.0]})
        prof = cf.shape_profile(built, table)
        self.assertEqual(prof.shape_n.tolist(), [2.0, 2.0])                      # teammate 4 and the entering 9 left out
        np.testing.assert_allclose(prof.d_shape, [0.0, np.hypot(35.0, 10.0)])    # slots (25, -5) and (60, 5)
        np.testing.assert_allclose(prof.slot_open[0], np.hypot(5.0, 10.0))       # nearest occupant: teammate 3 at (20, 5)
        self.assertEqual(prof.slot_in_view.tolist(), [1.0, 0.0])                 # (60, 5) is beyond the base at x = 40
        self.assertLess(prof.slot_to_edge[0], 0)
        self.assertAlmostEqual(prof.slot_to_edge[1], 20.0)

    def test_shift_missing_below_two(self) -> None:
        roles = {2: (10.0, 0.0, 100), 7: (25.0, -10.0, 100)}
        built = shape_built(roles, [(12, 2, 10.0, 5.0)], [19])
        prof = cf.shape_profile(built, pd.DataFrame({"entry_index": [0], "candidate": [7], "entry_x": [25.0],
                                                     "entry_y": [-5.0]}))
        self.assertEqual(prof.shape_n.tolist(), [1.0])
        self.assertTrue(np.isnan(prof.d_shape[0]) and np.isnan(prof.slot_in_view[0]))

    def test_median_not_mean(self) -> None:
        roles = {2: (0.0, 0.0, 100), 3: (0.0, 0.0, 100), 5: (0.0, 0.0, 100), 7: (20.0, 0.0, 100)}
        visible = [(12, 2, 0.0, 1.0), (13, 3, 0.0, 2.0), (15, 5, 0.0, 30.0)]    # one outlier
        built = shape_built(roles, visible, [19])
        prof = cf.shape_profile(built, pd.DataFrame({"entry_index": [0], "candidate": [7], "entry_x": [20.0],
                                                     "entry_y": [0.0]}))
        self.assertAlmostEqual(prof.d_shape[0], 2.0)                           # median shift (0, 2)

    def test_even_period_is_mirrored(self) -> None:
        roles = {2: (-10.0, 0.0, 100), 3: (-20.0, 0.0, 100), 7: (-25.0, 10.0, 100)}
        visible = [(12, 2, 10.0, 5.0), (13, 3, 20.0, 5.0)]                       # raw coordinates, mirrored half
        built = shape_built(roles, visible, [19], period=2)
        prof = cf.shape_profile(built, pd.DataFrame({"entry_index": [0], "candidate": [7], "entry_x": [25.0],
                                                     "entry_y": [-5.0]}))
        self.assertAlmostEqual(prof.d_shape[0], 0.0)

    def test_block_inputs(self) -> None:
        t = pd.DataFrame({"entry_index": [0, 0, 0], "candidate": [1, 2, 3], "d_shape": [2.0, 10.0, np.nan],
                          "slot_open": [8.0, 12.0, np.nan], "slot_in_view": [1.0, 0.0, np.nan],
                          "slot_to_edge": [-3.0, 4.0, np.nan], "shape_n": [5.0, 5.0, 5.0]})
        b = cf.shape_block(t)
        self.assertEqual(b.rank_d_shape[:2].tolist(), [1.0, 2.0])
        self.assertEqual(b.rank_slot_open[:2].tolist(), [2.0, 1.0])            # most open = 1
        np.testing.assert_allclose(b.hole_score[:2], [6.0, 2.0])
        self.assertEqual(b.rank_hole_score[:2].tolist(), [1.0, 2.0])
        np.testing.assert_allclose(b.gap_hole_score[:2], [0.0, 4.0])
        self.assertTrue(b.iloc[2][["d_shape", "hole_score", "rank_hole_score"]].isna().all())
        shuffled = t.sample(frac=1.0, random_state=4)
        pd.testing.assert_frame_equal(b, cf.shape_block(shuffled).loc[t.index])
        self.assertEqual(list(b.columns), cf.SHAPE_INPUTS)

    def test_fixed_constants(self) -> None:
        self.assertEqual((cf.MIN_ROLE_FRAMES, cf.MIN_SHIFT_TEAMMATES), (30, 2))
        self.assertEqual(len(cf.SHAPE_INPUTS), 11)
        self.assertEqual(cf.EARLY_COLS["shape"], cf.SHAPE_INPUTS)               # all held to the entry-frame cut


PITCH = {"length": 105.0, "width": 68.0}


def zone_built(players_hist, balls, visible=(), entering_slots=(19,), frame=1000, period=1):
    """players_hist: real_id -> (frames, x, y, period); balls: frame -> (bx, by) raw; visible at ``frame``."""
    from types import SimpleNamespace

    by_real_id = {}
    for rid, (f, x, y, per) in players_hist.items():
        f = np.asarray(f, dtype=np.int64)
        by_real_id[rid] = {"frame_index": f, "period": np.full(f.size, per), "x": np.asarray(x, float),
                           "y": np.asarray(y, float)}

    def role_mean(rid, before):
        a = by_real_id.get(int(rid))
        if a is None:
            return np.nan, np.nan, 0
        k = int(np.searchsorted(a["frame_index"], before, side="left"))
        if k == 0:
            return np.nan, np.nan, 0
        sg = np.where(a["period"][:k] % 2 == 1, 1.0, -1.0)
        return float(np.mean(a["x"][:k] * sg)), float(np.mean(a["y"][:k] * sg)), k

    frames = pd.DataFrame([{"frame_index": f, "camera_ball_x": bx, "camera_ball_y": by} for f, (bx, by) in balls.items()])
    players = pd.DataFrame([{"frame_index": frame, "team": "home", "player_slot": sl, "real_id": r, "x": x, "y": y,
                             "in_synthetic_cam": 1} for sl, r, x, y in visible],
                           columns=["frame_index", "team", "player_slot", "real_id", "x", "y", "in_synthetic_cam"])
    entries = pd.DataFrame([{"frame_index": frame, "period": period, "team": "home", "player_slot": sl}
                            for sl in entering_slots])
    history = SimpleNamespace(by_real_id=by_real_id, role_mean=role_mean)
    return SimpleNamespace(entries=entries, players=players, frames=frames, history=history, pitch=PITCH)


class ZoneTests(unittest.TestCase):
    def test_zone_edges_and_mirroring(self) -> None:
        z = cf.ball_zone([-52.5, 0.0, 52.5, -17.5 - 1e-9, -17.5], [-34.0, 0.0, 34.0, 0.0, 0.0], PITCH)
        self.assertEqual(z.tolist(), [0, 4, 8, 1, 4])                   # x third * 3 + y third
        self.assertEqual(cf.ball_zone([np.nan], [0.0], PITCH).tolist(), [-1])

    def _hist(self):
        # player 7: 400 frames with the ball in the opponents' third (zone 7) standing at x=30,
        # then 100 frames with the ball in his own third (zone 1) at x=-10; frames 0..499.
        frames = np.arange(500)
        x = np.where(frames < 400, 30.0, -10.0)
        balls = {f: ((40.0 if f < 400 else -40.0), 0.0) for f in range(0, 1001)}
        return {7: (frames, x, np.zeros(500), 1)}, balls

    def test_zone_role_and_fallback(self) -> None:
        hist, balls = self._hist()
        zr = cf.ZoneRoles(zone_built(hist, balls))
        zx, zy, zn, px, py, pn = zr.role(7, 1000, 7)
        self.assertEqual((zx, zn, pn), (30.0, 400, 500))
        self.assertAlmostEqual(px, (400 * 30 - 100 * 10) / 500)
        zx, _, zn, px, _, _ = zr.role(7, 1000, 1)                         # 100 < 300 frames: fallback
        self.assertEqual(zn, 0)
        self.assertEqual(zx, px)

    def test_frames_at_or_after_the_entry_are_not_counted(self) -> None:
        hist, balls = self._hist()
        zr = cf.ZoneRoles(zone_built(hist, balls))
        self.assertEqual(zr.role(7, 300, 7)[2], 300)                       # frames 0..299 only
        self.assertEqual(zr.role(7, 299, 7)[2], 0)                         # 299 < 300: fallback

    def test_even_period_mirrors_ball_and_positions(self) -> None:
        frames = np.arange(400)
        hist = {7: (frames, np.full(400, -30.0), np.zeros(400), 2)}       # raw, mirrored half
        balls = {f: (-40.0, 0.0) for f in range(0, 1001)}                # raw; mirrored -> opponents' third
        zr = cf.ZoneRoles(zone_built(hist, balls, period=2))
        self.assertEqual(zr.entry_zone(1000, 2), 7)
        self.assertEqual(zr.role(7, 1000, 7)[:3], (30.0, 0.0, 400))

    def test_profile_uses_zone_shift(self) -> None:
        frames = np.arange(400)
        balls = {f: (40.0, 0.0) for f in range(0, 1001)}                 # zone 7 throughout
        hist = {2: (frames, np.full(400, 10.0), np.zeros(400), 1), 3: (frames, np.full(400, 20.0), np.zeros(400), 1),
                7: (frames, np.full(400, 25.0), np.full(400, -10.0), 1), 9: (frames, np.zeros(400), np.zeros(400), 1)}
        visible = [(12, 2, 10.0, 5.0), (13, 3, 20.0, 5.0), (19, 9, 0.0, 99.0)]   # slot 19 enters: left out
        built = zone_built(hist, balls, visible)
        table = pd.DataFrame({"entry_index": [0], "candidate": [7], "entry_x": [25.0], "entry_y": [-5.0]})
        prof = cf.zone_profile(built, table)
        self.assertEqual(prof.zshape_n.tolist(), [2.0])
        self.assertAlmostEqual(prof.d_zshape[0], 0.0)                      # (25, -10) + shift (0, 5)
        self.assertAlmostEqual(prof.d_zrole[0], 5.0)
        self.assertEqual(prof.zone_n.tolist(), [400.0])
        self.assertAlmostEqual(prof.zone_move[0], 0.0)

    def test_block_inputs(self) -> None:
        t = pd.DataFrame({"entry_index": [0, 0, 0], "candidate": [1, 2, 3], "d_zrole": [4.0, 2.0, np.nan],
                          "d_zshape": [1.0, 3.0, np.nan], "zone_n": [400.0, 0.0, 0.0],
                          "zone_move": [2.0, 0.0, np.nan], "zshape_n": [3.0, 3.0, 3.0]})
        b = cf.zone_block(t)
        self.assertEqual(list(b.columns), cf.ZONE_INPUTS)
        self.assertEqual(b.rank_d_zrole[:2].tolist(), [2.0, 1.0])
        np.testing.assert_allclose(b.gap_d_zshape[:2], [0.0, 2.0])
        shuffled = t.sample(frac=1.0, random_state=6)
        pd.testing.assert_frame_equal(b, cf.zone_block(shuffled).loc[t.index])

    def test_fixed_constants(self) -> None:
        self.assertEqual((cf.MIN_ZONE_FRAMES, cf.N_THIRDS), (300, 3))
        self.assertEqual(len(cf.ZONE_INPUTS), 8)
        self.assertEqual(cf.EARLY_COLS["zone"], cf.ZONE_INPUTS)


def recent_built(by_slot, roster, visible=(), entering_slots=(19,), frame=20000, now=None, period=1, plain=None):
    """by_slot: slot -> (frames, x, y); 30 fps play clock = frame / 30. roster: (frame, real_id, slot) rows
    (who holds which real ID); visible: (slot, real_id, x, y) in view at ``frame``; plain: real_id -> role_mean."""
    from types import SimpleNamespace

    arrays = {}
    for slot, (f, x, y) in by_slot.items():
        f = np.asarray(f, dtype=np.int64)
        arrays[slot] = {"frame_index": f, "play_time_s": f / 30.0, "period": np.full(f.size, period),
                        "x": np.asarray(x, float), "y": np.asarray(y, float)}
    vis = {(sl, r): (x, y) for sl, r, x, y in visible}
    rows = [{"frame_index": f, "team": "home", "real_id": r, "player_slot": sl,
             "in_synthetic_cam": int((sl, r) in vis and f == frame), "x": vis.get((sl, r), (0.0, 0.0))[0],
             "y": vis.get((sl, r), (0.0, 0.0))[1]} for f, r, sl in roster]
    players = pd.DataFrame(rows)
    entries = pd.DataFrame([{"frame_index": frame, "period": period, "team": "home", "player_slot": sl,
                             "play_time_s": (frame / 30.0 if now is None else now)} for sl in entering_slots])
    plain = plain or {}
    history = SimpleNamespace(by_slot=arrays, role_mean=lambda r, f: plain.get(int(r), (np.nan, np.nan, 0)))
    clock = pd.Series(np.arange(0, frame + 1) / 30.0, index=np.arange(0, frame + 1))
    return SimpleNamespace(entries=entries, players=players, history=history, clock=clock)


class RecentTests(unittest.TestCase):
    def test_window_edges(self) -> None:
        # slot 5 in view at x=0 for frames 0..10999, then x=10 for frames 11000..19999 (300 s = 9000 frames)
        frames = np.arange(20000)
        built = recent_built({5: (frames, np.where(frames < 11000, 0.0, 10.0), np.zeros(20000))},
                             [(20000, 7, 5)])
        rr = cf.RecentRoles(built)
        x, _, n = rr.role(5, 20000, 20000 / 30.0)
        self.assertEqual(n, 9000)                                          # frames 11000..19999
        self.assertAlmostEqual(x, 10.0)
        self.assertEqual(rr.role(5, 11200, 11200 / 30.0)[2], 9000)       # frames 2200..11199
        self.assertEqual(rr.role(5, 250, 250 / 30.0)[2], 0)              # 250 < 300 frames: no recent role

    def test_sub_uses_only_his_own_frames(self) -> None:
        # real ID 7: starter in slot 5 until frame 15000 (at x=-20), sub in slot 30 from frame 15000 (at x=+20).
        starter = np.arange(10000, 15000)
        sub = np.arange(15000, 19000)
        built = recent_built({5: (starter, np.full(starter.size, -20.0), np.zeros(starter.size)),
                              30: (sub, np.full(sub.size, 20.0), np.zeros(sub.size))},
                             [(20000, 7, 30), (14000, 7, 5)], frame=20000, plain={7: (0.0, 0.0, 9000)})
        table = pd.DataFrame({"entry_index": [0], "candidate": [7], "entry_x": [20.0], "entry_y": [0.0]})
        prof = cf.recent_profile(built, table)
        self.assertEqual(prof.recent_n.tolist(), [4000.0])               # only the sub's frames in the window
        self.assertAlmostEqual(prof.d_rrole[0], 0.0)                     # his recent role is +20, not a blend
        self.assertAlmostEqual(prof.recent_move[0], 20.0)

    def test_new_sub_falls_back_to_plain_slot(self) -> None:
        sub = np.arange(19900, 20000)                                    # only 100 frames of his own
        built = recent_built({30: (sub, np.full(sub.size, 20.0), np.zeros(sub.size))}, [(20000, 7, 30)],
                             plain={7: (-5.0, 0.0, 9000)})
        table = pd.DataFrame({"entry_index": [0], "candidate": [7], "entry_x": [0.0], "entry_y": [0.0]})
        prof = cf.recent_profile(built, table)
        self.assertEqual(prof.recent_n.tolist(), [0.0])
        self.assertAlmostEqual(prof.d_rrole[0], 5.0)                     # plain slot (-5, 0)
        self.assertAlmostEqual(prof.recent_move[0], 0.0)

    def test_shift_and_after_sub_flag(self) -> None:
        f = np.arange(10000, 20000)
        flat = lambda v: (f, np.full(f.size, v), np.zeros(f.size))
        built = recent_built({2: flat(10.0), 3: flat(20.0), 5: flat(25.0), 19: flat(0.0)},
                             [(20000, 2, 2), (20000, 3, 3), (20000, 7, 5), (20000, 9, 19), (9000, 9, 40)],
                             visible=[(2, 2, 10.0, 5.0), (3, 3, 20.0, 5.0), (19, 9, 0.0, 99.0)],
                             plain={2: (10.0, 0.0, 500), 3: (20.0, 0.0, 500), 7: (25.0, 0.0, 500), 9: (0.0, 0.0, 500)})
        table = pd.DataFrame({"entry_index": [0], "candidate": [7], "entry_x": [25.0], "entry_y": [5.0]})
        prof = cf.recent_profile(built, table)
        self.assertEqual(prof.rshape_n.tolist(), [2.0])                  # entering slot 19 left out
        self.assertAlmostEqual(prof.d_rshape[0], 0.0)                    # (25, 0) + shift (0, 5)
        # real ID 9 changed holder (slot 40 -> 19) at frame 20000 -> a sub at the entry time: flag set
        self.assertEqual(prof.after_sub.tolist(), [1.0])

    def test_block_inputs(self) -> None:
        t = pd.DataFrame({"entry_index": [0, 0], "candidate": [1, 2], "d_rrole": [3.0, 1.0], "d_rshape": [2.0, 5.0],
                          "recent_n": [400.0, 0.0], "recent_move": [1.0, 0.0], "rshape_n": [3.0, 3.0],
                          "after_sub": [1.0, 1.0]})
        b = cf.recent_block(t)
        self.assertEqual(list(b.columns), cf.RECENT_INPUTS)
        self.assertNotIn("after_sub", b.columns)                         # report subgroup only
        self.assertEqual(b.rank_d_rrole.tolist(), [2.0, 1.0])
        np.testing.assert_allclose(b.gap_d_rshape, [0.0, 3.0])
        pd.testing.assert_frame_equal(b, cf.recent_block(t.iloc[::-1]).loc[t.index])

    def test_fixed_constants(self) -> None:
        self.assertEqual((cf.RECENT_WINDOW_S, cf.MIN_RECENT_FRAMES, cf.SUB_GROUP_S), (300.0, 300, 600.0))
        self.assertEqual(len(cf.RECENT_INPUTS), 8)
        self.assertEqual(cf.EARLY_COLS["recent"], cf.RECENT_INPUTS)


class BlendTests(unittest.TestCase):
    PITCH = {"length": 105.0, "width": 68.0}

    def test_fade_and_weight(self) -> None:
        x, y = cf.faded_motion(np.array([0.0]), np.array([0.0]), np.array([5.0]), np.array([0.0]), np.array([0.0]))
        self.assertAlmostEqual(x[0], 0.0)                                  # dt = 0: last position
        x, _ = cf.faded_motion(np.array([0.0]), np.array([0.0]), np.array([5.0]), np.array([0.0]), np.array([1e6]))
        self.assertAlmostEqual(x[0], 10.0)                                 # capped at v * 2 s
        np.testing.assert_allclose(cf.blend_weight([0.0, 10.0, 30.0]), [1.0, np.exp(-1), np.exp(-3)])
        self.assertEqual((cf.FADE_TAU_S, cf.BLEND_TAU_S), (2.0, 10.0))

    def test_blend_points(self) -> None:
        nan = np.nan
        mx, my = np.array([10.0, nan, 10.0, nan, 200.0]), np.array([0.0, nan, 0.0, nan, 0.0])
        sx, sy = np.array([0.0, 4.0, nan, nan, 0.0]), np.array([0.0, 2.0, nan, nan, 0.0])
        w = np.array([0.25, 0.9, 0.1, 0.5, 1.0])
        px, py = cf.blend_points(mx, my, sx, sy, w, self.PITCH)
        self.assertAlmostEqual(px[0], 2.5)                                 # 0.25 * 10 + 0.75 * 0
        self.assertEqual((px[1], py[1]), (4.0, 2.0))                       # no motion: the slot
        self.assertEqual(px[2], 10.0)                                      # no slot: the motion
        self.assertTrue(np.isnan(px[3]))
        self.assertEqual(px[4], 52.5)                                      # clipped to the pitch

    def test_profile_motion_kinds(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        nan = np.nan
        # 4 pairs of one entry (period 2): velocity / no velocity / other half / never seen
        obs = {"t": np.array([[9.8, 10.0], [nan, 10.0], [9.8, 10.0], [nan, nan]]),
               "period": np.array([[2, 2], [nan, 2], [1, 1], [nan, nan]], float),
               "x": np.array([[0.0, 1.0], [nan, 1.0], [0.0, 1.0], [nan, nan]]),
               "y": np.zeros((4, 2))}
        target = {"t": np.full(4, 20.0), "period": np.full(4, 2.0)}
        pairs = pd.DataFrame({"entry_index": [0, 0, 0, 0], "candidate": [1, 2, 3, 4]})
        batch = SimpleNamespace(pairs=pairs, obs=obs, target=target, pitch=self.PITCH, entry_xy=None)
        table = pd.DataFrame({"entry_index": [0] * 4, "candidate": [4, 3, 2, 1], "entry_x": [0.0] * 4,
                              "entry_y": [0.0] * 4})
        slot = pd.DataFrame({"slot_x": [-5.0, -5.0, -5.0, -5.0], "slot_y": [0.0] * 4}, index=table.index)
        pred = {"x": np.array([7.0, 7.0, 7.0, nan]), "y": np.zeros(4)}
        built = SimpleNamespace(pitch=self.PITCH)
        with mock.patch("app.reid.kalman.build_batch", return_value=batch), \
                mock.patch("app.reid.kalman.run_filter", return_value=pred), \
                mock.patch.object(cf, "recent_profile", return_value=slot):
            prof = cf.blend_profile(built, table, kalman=cf.KalmanParams())
        prof = prof.assign(candidate=table.candidate.to_numpy()).set_index("candidate").sort_index()
        self.assertEqual(prof.motion_kind.tolist(), [0.0, 1.0, 2.0, 3.0])
        w = np.exp(-1.0)                                                   # 10 s out of view
        self.assertAlmostEqual(prof.mx_ai[1], 1.0 + 5.0 * 2.0 * (1 - np.exp(-5.0)))   # v = 5 m/s, faded
        self.assertAlmostEqual(prof.mx_ai[2], 1.0)                         # no velocity: stays put
        self.assertAlmostEqual(prof.mx_ai[3], -1.0)                        # other half: mirrored, no run
        self.assertAlmostEqual(prof.bx_ai[2], w * 1.0 + (1 - w) * -5.0)
        self.assertEqual(prof.bx_ai[4], -5.0)                              # never seen: the slot
        self.assertAlmostEqual(prof.bx_k[1], w * 7.0 + (1 - w) * -5.0)     # Hybrid: the Kalman prediction
        self.assertEqual(prof.bx_k[4], -5.0)

    def test_block_ranks_and_order(self) -> None:
        t = pd.DataFrame({"entry_index": [0, 0, 1], "candidate": [1, 2, 1], "entry_x": [0.0, 0.0, 0.0],
                          "entry_y": [0.0, 0.0, 0.0], "bx_ai": [3.0, 1.0, 2.0], "by_ai": [4.0, 0.0, 0.0],
                          "bx_k": [1.0, 2.0, 0.0], "by_k": [0.0, 0.0, 0.0]})
        b = cf.blend_block(t)
        np.testing.assert_allclose(b.d_blend, [5.0, 1.0, 2.0])
        self.assertEqual(b.rank_d_blend.tolist(), [2.0, 1.0, 1.0])
        np.testing.assert_allclose(b.gap_d_blend, [4.0, 0.0, 0.0])
        np.testing.assert_allclose(b.gap_d_kblend, [0.0, 1.0, 0.0])
        pd.testing.assert_frame_equal(b, cf.blend_block(t.iloc[::-1]).loc[t.index])
        self.assertEqual(cf.BLOCK_INPUTS["blend"]["ai_only"], ["d_blend", "rank_d_blend", "gap_d_blend"])
        self.assertEqual(cf.BLOCK_INPUTS["blend"]["hybrid"], ["d_kblend", "rank_d_kblend", "gap_d_kblend"])


class GroupTests(unittest.TestCase):
    def test_values_two_players(self) -> None:
        # e enters at (0, 0), e' at (10, 0): entry offset (-10, 0). c's slot (20, 5); pool slot (29, 5) gives
        # slot offset (-9, 0), the best fit (vs (11, 5) -> (+9, 0))
        o, d = cf.group_values(np.array([0.0, 0.0]), np.array([20.0, 5.0]),
                               [(np.array([10.0, 0.0]), np.array([[11.0, 5.0], [29.0, 5.0]]))])
        self.assertEqual(o, 1.0)                                       # same order along the joining line
        self.assertAlmostEqual(d, 1.0)                                 # |9 - 10|
        o, _ = cf.group_values(np.array([0.0, 0.0]), np.array([20.0, 5.0]),
                               [(np.array([10.0, 0.0]), np.array([[11.0, 5.0]]))])
        self.assertEqual(o, 0.0)                                       # only partner on the wrong side

    def test_values_three_players_and_alone(self) -> None:
        o, d = cf.group_values(np.array([0.0, 0.0]), np.array([0.0, 0.0]),
                               [(np.array([10.0, 0.0]), np.array([[-10.0, 0.0]])),
                                (np.array([0.0, 10.0]), np.array([[0.0, 6.0]]))])
        self.assertEqual(o, 0.5)
        self.assertAlmostEqual(d, 2.0)                                 # mean of |10 - 10| and |6 - 10|
        self.assertTrue(np.isnan(cf.group_values(np.zeros(2), np.zeros(2), [])[0]))

    def _profile(self, rows, slots):
        from unittest import mock

        table = pd.DataFrame(rows)
        slot = pd.DataFrame(slots, index=table.index)
        with mock.patch.object(cf, "recent_profile", return_value=slot):
            return table, cf.group_profile(None, table)

    def test_profile_partner_limit_and_shuffle(self) -> None:
        # entries 0 and 1 enter together; entry 1 has 4 candidates; only its 3 nearest slots can be partners
        rows, slots = [], []
        for e, (ex, ey) in ((0, (0.0, 0.0)), (1, (10.0, 0.0))):
            for c, (sx, sy, d) in {1: (0.0, 0.0, 1.0), 2: (2.0, 0.0, 2.0), 3: (4.0, 0.0, 3.0),
                                   4: (-10.0, 0.0, 9.0), 5: (10.0, 0.0, 10.0)}.items():
                rows.append({"entry_index": e, "candidate": c, "group_id": 7, "entry_x": ex, "entry_y": ey,
                             "entry_edge": 0.0, "group_size": 2})
                slots.append({"slot_x": sx, "slot_y": sy, "d_rshape": d})
        rows.append({"entry_index": 2, "candidate": 1, "group_id": 8, "entry_x": 0.0, "entry_y": 0.0,
                     "entry_edge": 1.0, "group_size": 1})
        slots.append({"slot_x": 0.0, "slot_y": 0.0, "d_rshape": 1.0})
        table, prof = self._profile(rows, slots)
        # e=0, c=1 at (0, 0): entry offset (-10, 0). Pool of entry 1 without c=1: its 3 nearest, c2 (2, 0),
        # c3 (4, 0), c4 (-10, 0): slot offsets -2, -4, +10 -> best c3. c5 (10, 0) would fit exactly but is 4th.
        j = table.index[(table.entry_index == 0) & (table.candidate == 1)][0]
        self.assertEqual(prof.grp_order[j], 1.0)
        self.assertAlmostEqual(prof.grp_dist[j], 6.0)                  # |4 - 10|; c5 (4th nearest) never used
        self.assertTrue(np.isnan(prof.grp_order[table.index[table.entry_index == 2][0]]))   # alone
        self.assertEqual(prof.grp_same_edge[j], 1.0)
        perm = np.random.default_rng(0).permutation(len(table))
        t2 = table.iloc[perm].reset_index(drop=True)
        s2 = pd.DataFrame(slots).iloc[perm].reset_index(drop=True)
        _, prof2 = self._profile(t2.to_dict("records"), s2.to_dict("records"))
        a = prof.assign(e=table.entry_index, c=table.candidate).set_index(["e", "c"]).sort_index()
        b = prof2.assign(e=t2.entry_index.to_numpy(), c=t2.candidate.to_numpy()).set_index(["e", "c"]).sort_index()
        pd.testing.assert_frame_equal(a, b)                            # candidate / member order does not matter

    def test_block(self) -> None:
        t = pd.DataFrame({"entry_index": [0, 0, 0], "candidate": [1, 2, 3], "grp_order": [1.0, 0.0, 1.0],
                          "grp_dist": [3.0, 1.0, np.nan], "grp_same_edge": [1.0, 1.0, 1.0]})
        b = cf.group_block(t)
        self.assertEqual(list(b.columns), cf.GROUP_INPUTS)
        self.assertEqual(b.rank_grp_order.tolist(), [1.0, 3.0, 1.0])
        np.testing.assert_allclose(b.gap_grp_dist, [2.0, 0.0, np.nan])
        self.assertEqual(cf.GROUP_PARTNERS, 3)


if __name__ == "__main__":
    unittest.main()
