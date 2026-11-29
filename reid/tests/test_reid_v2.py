import json
import unittest
from pathlib import Path

import numpy as np

from reid.data import build_view

# The V1-V3 numbers in the reports come from the frozen-camera export (kept after the camera fix).
FROZEN_EXPORT = Path("exports") / "3812_frozen"
from reid.model import Candidate, Grid, train_heatmaps
from reid.tests.test_reid import make_match
from reid.v2.model import V2Params, assign_group, heat_weight, predict_v2_score, quick_match_v2
from reid.v2.replay import METHODS, Context, Method, replay_v2
from reid.v2.tune import build_validation, grid_search, validation_frames

FPS = 10.0


def long_match(n_frames=100):
    """4 home players moving in and out of the camera, deterministic."""
    S = 4
    in_cam = np.zeros((S, n_frames), dtype=np.int8)
    pos = np.zeros((S, n_frames, 2), dtype=np.float32)
    for s in range(S):
        period = 10 + 3 * s
        on = (np.arange(n_frames) // period) % 2 == 0
        in_cam[s, on] = 1
        pos[s, :, 0] = -40 + 20 * s + np.sin(np.arange(n_frames) / 7.0) * 3
        pos[s, :, 1] = -20 + 10 * s
    return make_match(in_cam, pos)


class TuningUsesNoTestFramesTests(unittest.TestCase):
    def test_validation_stops_at_70_percent(self):
        self.assertEqual(validation_frames(100), (60, 70))

    def test_changing_test_frames_does_not_change_tuning(self):
        a = long_match()
        b = long_match()
        _, valid_end = validation_frames(a.n_frames)
        b.positions[:, valid_end:, :] = 33.0  # rewrite the whole test part
        b.in_cam[:, valid_end:] = 1 - b.in_cam[:, valid_end:]
        teams = [s.team for s in a.slots]
        grid = {"speed": (2.0, 4.0), "a": (3.0,), "w_max": (0.0, 1.0), "t_half": (15.0,), "cell": (5.0,), "T": (2.0,)}
        va = build_validation(*build_view(a), teams, cells=(5.0,))
        vb = build_validation(*build_view(b), teams, cells=(5.0,))
        self.assertGreater(va.n_events, 0)
        best_a, rows_a = grid_search(va, grid)
        best_b, rows_b = grid_search(vb, grid)
        self.assertEqual(best_a, best_b)
        self.assertEqual(rows_a, rows_b)


class QuickMatchClosestFitTests(unittest.TestCase):
    def test_closest_of_several_fits_wins(self):
        cands = [
            Candidate(0, "home", 9.5, (0.0, 0.0)),  # 2 m from the entry
            Candidate(1, "home", 9.5, (2.5, 0.0)),  # 0.5 m from the entry
            Candidate(2, "home", 0.0, (2.0, 0.0)),  # closest but away 10 s > T
        ]
        self.assertEqual(quick_match_v2((2.0, 0.0), 10.0, cands, T=3.0, speed=2.0), 1)

    def test_no_fit_and_realistic_speed(self):
        c = [Candidate(0, "home", 9.0, (0.0, 0.0))]
        # 1 s away at 2 m/s: radius 3 + 2 = 5 m, so 6 m does not fit (V1's 8 m/s would allow 11 m)
        self.assertIsNone(quick_match_v2((6.0, 0.0), 10.0, c, T=3.0, speed=2.0))
        self.assertEqual(quick_match_v2((4.0, 0.0), 10.0, c, T=3.0, speed=2.0), 0)


class V2ScoreTests(unittest.TestCase):
    def test_heat_weight_grows_with_time_away(self):
        p = V2Params(w_max=2.0, t_half=10.0)
        self.assertEqual(heat_weight(0.0, p), 0.0)
        self.assertAlmostEqual(heat_weight(10.0, p), 1.0)
        self.assertLess(heat_weight(100.0, p), 2.0)

    def test_short_absence_is_decided_by_distance(self):
        m = long_match()
        view, key = build_view(m)
        model = train_heatmaps(view, key, 4, 60, Grid(5))
        p = V2Params(w_max=1.0, t_half=15.0)
        # slot 3 lives far away but left 0.5 s ago right here; slot 0 lives here but left 60 s ago far away
        cands = [Candidate(0, "home", 40.0, (40.0, 30.0)), Candidate(3, "home", 99.5, (-40.0, -20.0))]
        self.assertEqual(predict_v2_score((-40.0, -20.0), 100.0, cands, model, p)[0][0], 3)


class GroupAssignmentTests(unittest.TestCase):
    def test_no_name_used_twice(self):
        rows = [{0: 0.9, 1: 0.1, 2: 0.0}, {0: 0.8, 1: 0.15, 2: 0.05}, {0: 0.7, 1: 0.2, 2: 0.1}]
        picks = assign_group(rows)
        self.assertEqual(len(set(picks)), 3)
        self.assertEqual(sorted(picks), [0, 1, 2])

    def test_best_total_and_more_newcomers_than_names(self):
        self.assertEqual(assign_group([{0: 0.9, 1: 0.1}, {0: 0.6, 1: 0.01}]), [1, 0])  # 0.1*0.6 > 0.9*0.01
        picks = assign_group([{0: 0.5}, {0: 0.4}])
        self.assertEqual(sorted(p for p in picks if p is not None), [0])
        self.assertIn(None, picks)

    def test_group_method_never_repeats_a_name_in_replay(self):
        in_cam = np.zeros((3, 8), dtype=np.int8)
        in_cam[:, 0:2] = 1
        in_cam[:, 5:] = 1  # all three re-enter together on frame 5
        pos = np.zeros((3, 8, 2), dtype=np.float32)
        pos[:, :, 0] = [[0.0], [1.0], [2.0]]
        m = make_match(in_cam, pos)
        view, key = build_view(m)
        ctx = Context({5.0: train_heatmaps(view, key, 3, 5, Grid(5))}, V2Params())
        log = replay_v2(view, key, [s.team for s in m.slots], 1, METHODS["v2"], ctx)
        guesses = [r.guess for r in log.results]
        self.assertEqual(len(guesses), 3)
        self.assertEqual(len(set(guesses)), 3)


class ChainedModeTests(unittest.TestCase):
    def make(self):
        """Two players swap places while out of the camera, then re-enter twice.

        slot 0: in 0-1 at x=0, out 2-4, in 5-6 at x=20, out 7-9, in 10-11 at x=20
        slot 1: in 0-1 at x=20, out 2-4, in 5-6 at x=0, out 7-9, in 10-11 at x=0
        """
        in_cam = np.zeros((2, 12), dtype=np.int8)
        for a, b in ((0, 2), (5, 7), (10, 12)):
            in_cam[:, a:b] = 1
        pos = np.zeros((2, 12, 2), dtype=np.float32)
        pos[0, :2, 0], pos[0, 5:, 0] = 0.0, 20.0
        pos[1, :2, 0], pos[1, 5:, 0] = 20.0, 0.0
        return make_match(in_cam, pos)

    def test_a_wrong_name_sticks(self):
        m = self.make()
        view, key = build_view(m)
        ctx = Context({5.0: train_heatmaps(view, key, 2, 1, Grid(5))}, V2Params())
        teams = [s.team for s in m.slots]
        last_seen = METHODS["last_seen"]
        ind = replay_v2(view, key, teams, 1, last_seen, ctx, mode="independent").results
        chn = replay_v2(view, key, teams, 1, last_seen, ctx, mode="chained").results
        # Frame 5: both get the swapped (wrong) names in both modes.
        self.assertEqual([r.correct for r in ind if r.event.frame == 5], [False, False])
        self.assertEqual([r.correct for r in chn if r.event.frame == 5], [False, False])
        # Frame 10: independent was told the truth, so it is right again;
        # chained stored the frame-7 exits under the wrong names, so the error carries on.
        self.assertEqual([r.correct for r in ind if r.event.frame == 10], [True, True])
        self.assertEqual([r.correct for r in chn if r.event.frame == 10], [False, False])

    def test_true_player_can_be_believed_in_camera(self):
        in_cam = np.zeros((2, 10), dtype=np.int8)
        in_cam[0, 0:2] = 1
        in_cam[1, 0:2] = 1
        in_cam[0, 4:10] = 1  # slot 0 re-enters at 4 and stays
        in_cam[1, 6:10] = 1  # slot 1 re-enters at 6
        pos = np.zeros((2, 10, 2), dtype=np.float32)
        pos[0, :2, 0] = 30.0  # slot 0 left at x=30
        pos[0, 4:, 0] = 0.0  # ...but came back at x=0, where slot 1 left
        m = make_match(in_cam, pos)
        view, key = build_view(m)
        ctx = Context({5.0: train_heatmaps(view, key, 2, 1, Grid(5))}, V2Params())
        res = replay_v2(view, key, [s.team for s in m.slots], 1, METHODS["last_seen"], ctx, mode="chained").results
        first, second = res
        self.assertEqual(first.guess, 1)  # wrong: named after slot 1's exit point
        self.assertFalse(second.truth_in_candidates)  # slot 1 is believed to be on screen already
        self.assertFalse(second.correct)


class V1UnchangedTests(unittest.TestCase):
    def test_v2_runner_gives_v1_the_same_answers_as_v1_replay(self):
        from reid.evaluate import make_predictor, ranking_for
        from reid.replay import replay

        m = long_match()
        view, key = build_view(m)
        teams = [s.team for s in m.slots]
        start = 60
        models = {c: train_heatmaps(view, key, 4, start, Grid(c)) for c in (3.0, 5.0, 10.0)}
        v1 = replay(view, key, teams, start, make_predictor(models))
        v2 = replay_v2(view, key, teams, start, METHODS["v1"], Context(models, V2Params()))
        self.assertGreater(len(v1), 0)
        self.assertEqual([r.event.track for r in v1], [r.event.track for r in v2.results])
        for a, b in zip(v1, v2.results):
            self.assertEqual(ranking_for(a, "pipe_heatmap"), b.ranking)

    @unittest.skipUnless((FROZEN_EXPORT / "arrays.npz").exists(), "needs the frozen 3812 export")
    def test_v1_headline_numbers_are_unchanged(self):
        from reid.evaluate import run, summarise

        s = summarise(run(FROZEN_EXPORT, log=lambda *_: None))
        saved = json.loads(Path("reid/results/results.json").read_text(encoding="utf-8"))
        for setting in ("a", "b"):
            self.assertEqual(s["settings"][setting]["events"], saved["settings"][setting]["events"])
            self.assertEqual(s["settings"][setting]["all"], saved["settings"][setting]["all"])
            self.assertEqual(s["settings"][setting]["hard"], saved["settings"][setting]["hard"])
        self.assertEqual(s["settings"]["a"]["all"]["pipe_heatmap"]["top1"], 56.0)
        self.assertEqual(s["settings"]["a"]["all"]["last_seen"]["top1"], 76.3)


if __name__ == "__main__":
    unittest.main()
