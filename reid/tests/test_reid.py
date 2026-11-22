import math
import unittest

import numpy as np

from reid.data import IDENTITY_COLUMNS, MatchExport, Slot, build_view, find_tracks, split_frame
from reid.evaluate import topk_hit
from reid.model import (
    Candidate,
    Grid,
    pipeline,
    predict_reentry,
    qm_radius,
    quick_match,
    train_heatmaps,
)
from reid.replay import replay

FPS = 10.0  # synthetic frames are 0.1 s apart


def make_match(in_cam: np.ndarray, positions: np.ndarray, teams=None) -> MatchExport:
    S, F = in_cam.shape
    teams = teams or ["home"] * S
    return MatchExport(
        match_id="test",
        pitch_length=105.0,
        pitch_width=68.0,
        slots=[Slot(slot=s, team=teams[s], jersey=s + 2, name=f"P{s}", position="CM") for s in range(S)],
        frame_index=np.arange(F),
        time_s=np.arange(F) / FPS,
        camera_held=np.zeros(F, dtype=bool),
        positions=positions.astype(np.float32),
        in_cam=in_cam.astype(np.int8),
    )


def simple_match():
    """3 players, 20 frames.

    slot 0: in 0-4, out 5-9, in 10-19 (re-entry at frame 10)
    slot 1: in 0-19 the whole time
    slot 2: out 0-2, in 3-6, out 7-14, in 15-19 (entries at 3 and 15)
    """
    F = 20
    in_cam = np.zeros((3, F), dtype=np.int8)
    in_cam[0, 0:5] = 1
    in_cam[0, 10:] = 1
    in_cam[1, :] = 1
    in_cam[2, 3:7] = 1
    in_cam[2, 15:] = 1
    pos = np.zeros((3, F, 2), dtype=np.float32)
    pos[0, :, 0] = np.arange(F)  # walks along x
    pos[1, :, :] = (-20.0, 10.0)
    pos[2, :, :] = (30.0, -10.0)
    return make_match(in_cam, pos)


def collect(match, test_start=0, team_known=True):
    view, key = build_view(match)
    if not team_known:
        view = view.without_team()
    seen = []

    def predict(ev):
        seen.append(ev)
        return {}

    results = replay(view, key, [s.team for s in match.slots], test_start, predict)
    return results, seen, view, key


class ReentryDetectionTests(unittest.TestCase):
    def test_events_fire_on_zero_to_one_transitions_only(self):
        results, _, _, _ = collect(simple_match())
        got = [(r.event.frame, r.truth) for r in results]
        self.assertEqual(got, [(3, 2), (10, 0), (15, 2)])  # frame-0 tracks are kick-off, not re-entries

    def test_entry_point_exit_point_and_time_away(self):
        results, _, _, _ = collect(simple_match())
        ev = next(r for r in results if r.event.frame == 10).event
        self.assertEqual(ev.entry_xy, (10.0, 0.0))
        cand = next(c for c in ev.candidates if c.slot == 0)
        self.assertEqual(cand.exit_xy, (4.0, 0.0))  # last in-camera frame was 4
        self.assertAlmostEqual(cand.time_away(ev.t), 0.6)
        # slot 1 is in the camera, so it is never a candidate
        self.assertNotIn(1, [c.slot for c in ev.candidates])

    def test_only_test_part_is_scored(self):
        results, _, _, _ = collect(simple_match(), test_start=11)
        self.assertEqual([r.event.frame for r in results], [15])

    def test_two_entries_on_the_same_frame_share_one_candidate_list(self):
        in_cam = np.zeros((2, 6), dtype=np.int8)
        in_cam[:, 0:2] = 1
        in_cam[:, 4:] = 1
        pos = np.zeros((2, 6, 2))
        pos[1, :, 1] = 5.0
        results, _, _, _ = collect(make_match(in_cam, pos))
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertEqual(r.event.same_frame_entries, 2)
            self.assertEqual(sorted(c.slot for c in r.event.candidates), [0, 1])

    def test_team_setting_filters_candidates(self):
        m = simple_match()
        m.slots[0].team = "away"
        results_a, _, _, _ = collect(m, team_known=True)
        results_b, _, _, _ = collect(m, team_known=False)
        ev_a = next(r for r in results_a if r.event.frame == 10).event
        ev_b = next(r for r in results_b if r.event.frame == 10).event
        self.assertEqual(ev_a.team, "away")
        self.assertEqual([c.slot for c in ev_a.candidates], [0])
        self.assertIsNone(ev_b.team)
        self.assertEqual(sorted(c.slot for c in ev_b.candidates), [0, 2])


class NoFutureTests(unittest.TestCase):
    def test_changing_later_frames_does_not_change_earlier_events(self):
        base = simple_match()
        _, seen_a, _, _ = collect(base)
        changed = simple_match()
        # Rewrite everything after frame 10: positions and who is in the camera.
        changed.positions[:, 11:, :] = 40.0
        changed.in_cam[:, 11:] = 1 - changed.in_cam[:, 11:]
        _, seen_b, _, _ = collect(changed)
        before_a = [e for e in seen_a if e.frame <= 10]
        before_b = [e for e in seen_b if e.frame <= 10]
        self.assertEqual(len(before_a), len(before_b))
        for a, b in zip(before_a, before_b):
            self.assertEqual((a.frame, a.entry_xy, a.candidates), (b.frame, b.entry_xy, b.candidates))

    def test_candidate_exit_times_are_in_the_past(self):
        results, _, _, _ = collect(simple_match())
        for r in results:
            for c in r.event.candidates:
                if c.exit_t is not None:
                    self.assertLess(c.exit_t, r.event.t)

    def test_heatmaps_ignore_test_frames(self):
        m = simple_match()
        view, key = build_view(m)
        g = Grid(5.0)
        before = train_heatmaps(view, key, 3, 10, g).counts
        m2 = simple_match()
        m2.positions[:, 10:, :] = -50.0
        view2, key2 = build_view(m2)
        after = train_heatmaps(view2, key2, 3, 10, g).counts
        np.testing.assert_array_equal(before, after)
        self.assertEqual(before.sum(), 5 + 10 + 4)  # in-camera frames in [0, 10): slot0 5, slot1 10, slot2 4


class NoOffCameraTests(unittest.TestCase):
    def test_view_only_holds_in_camera_detections(self):
        m = simple_match()
        view, key = build_view(m)
        for f in range(m.n_frames):
            tracks, xy, _ = view.frame(f)
            slots = sorted(key.slot_of(t) for t in tracks)
            self.assertEqual(slots, sorted(np.flatnonzero(m.in_cam[:, f] == 1).tolist()))

    def test_off_camera_positions_change_nothing(self):
        a = simple_match()
        b = simple_match()
        out = b.in_cam != 1
        b.positions[out] = np.array([99.0, -99.0], dtype=np.float32)  # garbage where the camera can't see
        _, ev_a, view_a, key_a = collect(a)
        _, ev_b, view_b, key_b = collect(b)
        for k, v in view_a.to_table().items():
            np.testing.assert_array_equal(v, view_b.to_table()[k])
        self.assertEqual([(e.entry_xy, e.candidates) for e in ev_a], [(e.entry_xy, e.candidates) for e in ev_b])
        g = Grid(3.0)
        np.testing.assert_array_equal(train_heatmaps(view_a, key_a, 3, 20, g).counts, train_heatmaps(view_b, key_b, 3, 20, g).counts)


class GridTests(unittest.TestCase):
    def test_cell_counts(self):
        self.assertEqual((Grid(3).nx, Grid(3).ny), (35, 23))
        self.assertEqual((Grid(5).nx, Grid(5).ny), (21, 14))
        self.assertEqual((Grid(10).nx, Grid(10).ny), (11, 7))

    def test_edges_and_outside_points(self):
        g = Grid(10)
        self.assertEqual(g.cell_of(-52.5, -34.0), (0, 0))
        self.assertEqual(g.cell_of(52.5, 34.0), (10, 6))  # right/top edges belong to the last cell
        self.assertEqual(g.cell_of(-60.0, 40.0), (0, 6))  # outside the pitch: nearest edge cell
        self.assertEqual(g.cell_of(70.0, -50.0), (10, 0))
        self.assertEqual(g.cell_of(0.0, 0.0), (5, 3))
        self.assertEqual(g.cell_of(47.6, 30.1), (10, 6))  # the partial last cell
        ix, iy = g.cell_of(np.array([-52.5, 52.5]), np.array([-34.0, 34.0]))
        self.assertEqual((ix.tolist(), iy.tolist()), ([0, 10], [0, 6]))


class QuickMatchTests(unittest.TestCase):
    def cand(self, slot, exit_t, xy):
        return Candidate(slot=slot, team="home", exit_t=exit_t, exit_xy=xy)

    def test_radius(self):
        self.assertEqual(qm_radius(0.0), 3.0)
        self.assertEqual(qm_radius(1.0), 11.0)
        self.assertEqual(qm_radius(10.0), 25.0)  # capped

    def test_one_fit_is_assigned(self):
        cands = [self.cand(0, 9.0, (0.0, 0.0)), self.cand(1, 9.0, (30.0, 0.0))]
        self.assertEqual(quick_match((5.0, 0.0), 10.0, cands, max_away_s=3), 0)  # 1 s away, 5 m <= 11 m

    def test_too_long_away_or_too_far(self):
        self.assertIsNone(quick_match((0.0, 0.0), 10.0, [self.cand(0, 6.0, (0.0, 0.0))], max_away_s=3))  # 4 s > T
        self.assertIsNone(quick_match((12.0, 0.0), 10.0, [self.cand(0, 9.0, (0.0, 0.0))], max_away_s=3))  # 12 m > 11 m
        self.assertIsNone(quick_match((0.0, 0.0), 10.0, [self.cand(0, None, None)], max_away_s=3))  # never seen

    def test_two_fits_go_to_the_model(self):
        cands = [self.cand(0, 9.5, (0.0, 0.0)), self.cand(1, 9.5, (1.0, 0.0))]
        self.assertIsNone(quick_match((0.5, 0.0), 10.0, cands, max_away_s=3))

    def test_pipeline_uses_quick_match_then_model(self):
        m = simple_match()
        view, key = build_view(m)
        model = train_heatmaps(view, key, 3, 20, Grid(5))
        cands = [self.cand(0, 9.9, (30.0, -10.0)), self.cand(2, 0.0, (-40.0, 0.0))]
        ranking, decided = pipeline((30.0, -10.0), 10.0, cands, model, 3)
        self.assertTrue(decided)
        self.assertEqual(ranking[0][0], 0)
        ranking, decided = pipeline((30.0, -10.0), 20.0, cands, model, 3)  # both too long away
        self.assertFalse(decided)
        self.assertEqual(ranking[0][0], 2)  # slot 2 lives at (30, -10)


class HeatmapTests(unittest.TestCase):
    def test_probabilities_are_normalised_and_ranked(self):
        m = simple_match()
        view, key = build_view(m)
        model = train_heatmaps(view, key, 3, 20, Grid(5))
        cands = [Candidate(s, "home", None, None) for s in range(3)]
        ranking = predict_reentry((-20.0, 10.0), 0.0, cands, model)
        self.assertAlmostEqual(sum(p for _, p in ranking), 1.0)
        self.assertEqual(ranking[0][0], 1)
        self.assertGreater(model.prob_at(0, (100.0, 100.0)), 0.0)  # add-a-little: never zero

    def test_topk_shares_ties_fairly(self):
        self.assertEqual(topk_hit([(1, 0.5), (2, 0.5)], 2, 1), 0.5)
        self.assertEqual(topk_hit([(1, 0.25)] * 1 + [(2, 0.25), (3, 0.25), (4, 0.25)], 3, 3), 0.75)
        self.assertEqual(topk_hit([(1, 0.9), (2, 0.1)], 2, 1), 0.0)
        self.assertEqual(topk_hit([], 2, 3), 0.0)


class HiddenIdentityTests(unittest.TestCase):
    def test_view_columns_hide_identity(self):
        view, _ = build_view(simple_match())
        for v in (view, view.without_team()):
            cols = set(v.to_table())
            self.assertEqual(cols, set(v.columns()))
            self.assertFalse(cols & set(IDENTITY_COLUMNS))
            self.assertFalse(cols & {"slot", "player_slot", "jersey", "name", "player_name", "app_player_id"})
        self.assertNotIn("team", view.without_team().to_table())

    def test_track_numbers_do_not_depend_on_who_the_player_is(self):
        """Swap two players' slots: the view (tracks, x, y) is identical, only the answer key changes."""
        a = simple_match()
        b = simple_match()
        b.in_cam = a.in_cam[[2, 1, 0]].copy()
        b.positions = a.positions[[2, 1, 0]].copy()
        view_a, key_a = build_view(a)
        view_b, key_b = build_view(b)
        for k, v in view_a.to_table().items():
            np.testing.assert_array_equal(v, view_b.to_table()[k])
        self.assertNotEqual(key_a.track_slot, key_b.track_slot)

    def test_tracks_split_on_every_re_entry(self):
        m = simple_match()
        self.assertEqual(len(find_tracks(m.in_cam)), 5)  # 2 + 1 + 2 runs
        view, key = build_view(m)
        self.assertEqual(len(set(view.det_track.tolist())), 5)

    def test_split(self):
        self.assertEqual(split_frame(100), 70)
        self.assertEqual(split_frame(86276), 60393)


if __name__ == "__main__":
    unittest.main()
