import json
import math
import unittest
from collections import deque
from pathlib import Path

import numpy as np

from reid.data import build_view

# The V1-V3 numbers in the reports come from the frozen-camera export (kept after the camera fix).
FROZEN_EXPORT = Path("exports") / "3812_frozen"
from reid.model import Candidate, Grid, train_heatmaps
from reid.tests.test_reid_v2 import long_match
from reid.v2.model import V2Params, v2_log_score
from reid.v2.replay import METHODS, Context, replay_v2
from reid.v2.tune import validation_frames
from reid.v3.model import V3Candidate, V3Event, V3Params, predicted_point, run_on_time, v3_log_score
from reid.v3.replay import collect_groups, score_groups, train_models
from reid.v3.state import exit_velocity, training_points, walk
from reid.v3.tune import build_validation_v3, tune_v3

HAS_EXPORT = (FROZEN_EXPORT / "arrays.npz").exists()


def running_match():
    """long_match, but every player also runs along x, so exit velocities are not zero."""
    m = long_match()
    F = m.n_frames
    m.positions[:, :, 0] += (np.arange(F) * 0.3)[None, :]  # 3 m/s at 10 fps
    m.positions[:, :, 0] = np.clip(m.positions[:, :, 0], -52, 52)
    m.slots[3].position = "GK"
    return m


class TCapZeroIsV2Tests(unittest.TestCase):
    def test_score_equals_v2_score(self):
        m = running_match()
        view, key = build_view(m)
        model = train_heatmaps(view, key, 4, 60, Grid(5))
        p2 = V2Params(speed=2.0, a=5.0, w_max=0.5, t_half=15.0, cell=5.0, T=2.0)
        p3 = V3Params.from_v2(p2)  # t_cap = 0, absolute heatmap
        c = V3Candidate(1, "home", 3.0, (10.0, 5.0), exit_v=((0.5, 4.0, 1.0), (1.0, 4.0, 1.0)))
        ev = V3Event(9, 70, 70, 7.0, (12.0, 4.0), "home", [c], False, 1, {"home": (0.0, 0.0)})
        self.assertAlmostEqual(v3_log_score(c, ev, {("abs", 5.0): model}, p3), v2_log_score(c, ev.entry_xy, ev.t, model, p2))
        self.assertEqual(predicted_point(c, ev.t, p3), c.exit_xy)
        self.assertEqual(run_on_time(5.0, 0.0), 0.0)

    def test_v3_replay_gives_v2_answers(self):
        m = running_match()
        view, key = build_view(m)
        teams = [s.team for s in m.slots]
        gk = {s.slot for s in m.slots if s.position == "GK"}
        p2 = V2Params(speed=2.0, a=5.0, w_max=0.5, t_half=15.0, cell=5.0, T=2.0)
        model = train_heatmaps(view, key, 4, 60, Grid(5))
        v2 = replay_v2(view, key, teams, 60, METHODS["v2"], Context({5.0: model}, p2)).results
        v3 = score_groups(collect_groups(view, key, teams, gk, 60), {("abs", 5.0): model}, V3Params.from_v2(p2))
        self.assertGreater(len(v2), 0)
        self.assertEqual([r.event.track for r in v2], [r.event.track for r in v3])
        for a, b in zip(v2, v3):
            self.assertEqual([s for s, _ in a.ranking], [s for s, _ in b.ranking])
            for (_, qa), (_, qb) in zip(a.ranking, b.ranking):
                self.assertAlmostEqual(qa, qb)

    def test_shift_moves_the_circle_centre(self):
        p = V3Params(t_cap=3.0, window=1.0)
        c = V3Candidate(0, "home", 0.0, (0.0, 0.0), exit_v=((1.0, 4.0, 0.0),))
        q = predicted_point(c, 10.0, p)  # tau = 3 * (1 - e^-3.33) ~ 2.9 s -> about 11.5 m along x
        self.assertAlmostEqual(q[0], 4.0 * run_on_time(10.0, 3.0))
        self.assertEqual(q[1], 0.0)
        far = V3Candidate(0, "home", 0.0, (50.0, 0.0), exit_v=((1.0, 8.0, 0.0),))
        self.assertEqual(predicted_point(far, 10.0, p)[0], 52.5)  # kept inside the pitch


class VelocityTests(unittest.TestCase):
    def test_steady_run(self):
        h = deque((t / 10, 3.0 * t / 10, 1.0) for t in range(20))  # 3 m/s along x for 2 s
        vx, vy = exit_velocity(h, 1.0)
        self.assertAlmostEqual(vx, 3.0)
        self.assertAlmostEqual(vy, 0.0)

    def test_short_stay_gives_zero_velocity(self):
        h = deque([(0.0, 0.0, 0.0), (0.1, 1.0, 0.0), (0.2, 2.0, 0.0)])  # only 0.2 s seen
        self.assertEqual(exit_velocity(h, 1.0), (0.0, 0.0))  # needs at least 0.5 s
        self.assertEqual(exit_velocity(deque([(0.0, 0.0, 0.0)]), 0.5), (0.0, 0.0))
        self.assertNotEqual(exit_velocity(h, 0.4), (0.0, 0.0))  # 0.2 s is half of a 0.4 s window

    def test_speed_is_capped(self):
        h = deque((t / 10, 50.0 * t / 10, 0.0) for t in range(11))  # 50 m/s: noise
        self.assertAlmostEqual(math.hypot(*exit_velocity(h, 1.0)), 10.0)

    def test_short_stays_get_zero_velocity_in_replay(self):
        m = running_match()
        m.in_cam[1, :] = 0
        m.in_cam[1, 30:32] = 1  # slot 1 seen for 2 frames (0.2 s) only
        view, key = build_view(m)
        for fr in walk(view, key, [s.team for s in m.slots], {3}, end=40):
            pass
        self.assertTrue(all(vx == 0.0 and vy == 0.0 for _, vx, vy in fr.state.exit_v[1]))


class TeamPictureTests(unittest.TestCase):
    def _centres(self, m, end):
        view, key = build_view(m)
        return [fr.centres for fr in walk(view, key, [s.team for s in m.slots], {3}, end=end)]

    def test_uses_only_the_past(self):
        a = running_match()
        b = running_match()
        f = 50
        b.positions[:, f + 1 :, :] = -30.0  # rewrite the future
        b.in_cam[:, f + 1 :] = 1 - b.in_cam[:, f + 1 :]
        self.assertEqual(self._centres(a, f + 1), self._centres(b, f + 1))

    def test_goalkeeper_left_out(self):
        a = running_match()
        b = running_match()
        b.positions[3, :, :] = 40.0  # only the goalkeeper moves
        self.assertEqual(self._centres(a, 80), self._centres(b, 80))

    def test_same_rule_in_training_and_test(self):
        m = running_match()
        view, key = build_view(m)
        teams = [s.team for s in m.slots]
        pts = training_points(view, key, teams, {3}, view.n_frames)
        groups = collect_groups(view, key, teams, {3}, 1)
        n = 0
        for g in groups:
            for ev, truth in zip(g.events, g.truths):
                i = np.flatnonzero((pts["frame"] == ev.frame) & (pts["slot"] == truth))
                self.assertEqual(len(i), 1)
                c = ev.centres[teams[truth]]
                self.assertEqual((pts["x"][i[0]], pts["y"][i[0]]), ev.entry_xy)
                self.assertAlmostEqual(pts["cx"][i[0]], c[0])
                self.assertAlmostEqual(pts["cy"][i[0]], c[1])
                n += 1
        self.assertGreater(n, 0)


class TuningUsesNoTestFramesTests(unittest.TestCase):
    def test_changing_test_frames_does_not_change_tuning(self):
        a = running_match()
        b = running_match()
        _, valid_end = validation_frames(a.n_frames)
        b.positions[:, valid_end:, :] = 33.0
        b.in_cam[:, valid_end:] = 1 - b.in_cam[:, valid_end:]
        teams = [s.team for s in a.slots]
        p2 = V2Params(speed=2.0, a=5.0, w_max=0.5, t_half=15.0, cell=5.0, T=2.0)
        va = build_validation_v3(*build_view(a), teams, {3}, cells=(5.0, 10.0))
        vb = build_validation_v3(*build_view(b), teams, {3}, cells=(5.0, 10.0))
        self.assertGreater(va.n_events, 0)
        import reid.v3.tune as T

        old_b = T.GRID_B
        T.GRID_B = {"variant": ("abs", "rel_xy", "rel_x"), "cell": (5.0, 10.0), "w_max": (0.0, 1.0), "t_half": (15.0,)}
        try:
            ta, tb = tune_v3(va, p2), tune_v3(vb, p2)
        finally:
            T.GRID_B = old_b
        self.assertEqual(ta["rows"], tb["rows"])
        for k in ("A", "B", "V3", "free"):
            self.assertEqual(ta[k], tb[k])


@unittest.skipUnless(HAS_EXPORT, "needs the 3812 export")
class V1V2UnchangedTests(unittest.TestCase):
    def test_v1_and_v2_numbers_unchanged(self):
        from reid.data import load_export, split_frame
        from reid.evaluate import run as run_v1
        from reid.evaluate import summarise as summarise_v1
        from reid.v2.evaluate import acc
        from reid.v2.tune import build_validation, grid_search

        s1 = summarise_v1(run_v1(FROZEN_EXPORT, log=lambda *_: None))
        self.assertEqual(s1["settings"]["a"]["all"]["pipe_heatmap"]["top1"], 56.0)
        self.assertEqual(s1["settings"]["a"]["all"]["last_seen"]["top1"], 76.3)

        m = load_export(FROZEN_EXPORT)
        view, key = build_view(m)
        teams = [s.team for s in m.slots]
        gk = {s.slot for s in m.slots if s.position == "GK"}
        split = split_frame(m.n_frames)
        p2, _ = grid_search(build_validation(view, key, teams))
        saved = json.loads(Path("reid/results/v2_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(p2.as_dict(), saved["tuning"]["chosen"])
        model = train_heatmaps(view, key, m.n_slots, split, Grid(p2.cell))
        v2 = replay_v2(view, key, teams, split, METHODS["v2"], Context({5.0: model, p2.cell: model}, p2)).results
        self.assertEqual(round(100 * acc(v2, 1), 1), saved["settings"]["a"]["all"]["v2"]["top1"])
        models = train_models(view, key, teams, gk, split, {("abs", p2.cell)}, {p2.cell: model})
        v3 = score_groups(collect_groups(view, key, teams, gk, split), models, V3Params.from_v2(p2))
        self.assertEqual([[s for s, _ in r.ranking] for r in v2], [[s for s, _ in r.ranking] for r in v3])


if __name__ == "__main__":
    unittest.main()
