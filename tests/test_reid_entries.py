import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover - optional re-ID dependencies
    pd = None

if pd is not None:
    from app.reid.data import MatchData, check_real_ids, load_players
    from app.reid.entries import (
        align_to_period,
        apply_substitution_cutoff,
        blank_off_camera_positions,
        build_entries,
        leak_check,
        play_clock,
    )

STEP_MS = 1000 / 30


def _match(states, periods=None, starters=None, subs=None, real_ids=None, teams=None):
    """A tiny synthetic match.

    ``states[slot]`` is a list with one value per frame: 1 in view, 0 out,
    -1 unknown, None not on the pitch. App IDs follow the app's rule
    (app.data_source.FrameStream._assign_player_ids): a new ID on every
    entry after the first one.
    """
    n_frames = len(next(iter(states.values())))
    periods = periods or [1] * n_frames
    time_ms, t = [], 0.0
    for i, period in enumerate(periods):
        if i and period != periods[i - 1]:
            t += 600_000  # half-time break: 10 minutes of video time with no frames
        time_ms.append(t)
        t += STEP_MS
    frames = pd.DataFrame({"frame_index": range(n_frames), "period": periods, "time_ms": time_ms})

    slots = sorted(states)
    starters = set(slots) if starters is None else set(starters)
    teams = teams or {slot: "home" for slot in slots}
    real_ids = real_ids or {slot: slot + 1 for slot in slots}
    next_id = len(slots) + 1
    rows = []
    for slot in slots:
        app_id, entered, inside = None, False, False
        for frame, cam in enumerate(states[slot]):
            if cam is None:
                continue
            if app_id is None:
                app_id = slot + 1 if slot in starters else next_id
                next_id += app_id == next_id
            if cam == 1 and not inside:
                if entered:
                    app_id, next_id = next_id, next_id + 1
                entered = True
            if cam != -1:
                inside = cam == 1
            rows.append(
                {
                    "frame_index": frame, "period": periods[frame], "time_ms": time_ms[frame],
                    "player_slot": slot, "team": teams[slot], "x": 10.0 * slot + 0.1 * frame,
                    "y": float(frame), "in_synthetic_cam": cam, "app_player_id": app_id,
                    "initial_app_player_id": slot + 1, "real_id": real_ids[slot],
                }
            )
    players = pd.DataFrame(rows)
    players["in_synthetic_cam"] = players.in_synthetic_cam.astype(np.int8)
    players["team"] = players.team.astype("category")
    players["real_id"] = players.real_id.astype("Int16")
    players = players.sort_values(["player_slot", "frame_index"]).reset_index(drop=True)
    slot_table = pd.DataFrame({"slot": slots, "starter": [s in starters for s in slots]}, index=slots)
    subs = pd.DataFrame(subs or [], columns=["off_slot", "on_slot", "sub_frame", "real_id"])
    return MatchData(1, players, frames, slot_table, subs, {"length": 105.0, "width": 68.0})


def _kinds(built):
    e = built.entries
    return list(zip(e.player_slot, e.frame_index, e.kind))


@unittest.skipIf(pd is None, "numpy and pandas are required for the re-ID module")
class EntryTests(unittest.TestCase):
    def test_reentry_and_starter_first_entry(self) -> None:
        built = build_entries(_match({0: [1, 0, 0, 1, 1], 1: [0, 0, 1, 1, 1]}))
        self.assertEqual(_kinds(built), [(1, 2, "first_entry"), (0, 3, "re_entry")])
        e = built.entries.set_index("player_slot")
        self.assertTrue(e.at[0, "predicted"])
        self.assertFalse(e.at[1, "predicted"])           # first-ever entry keeps its ID
        self.assertEqual(e.at[0, "last_seen_frame"], 0)
        self.assertAlmostEqual(e.at[0, "time_out_s"], 3 * STEP_MS / 1000)
        self.assertEqual(e.at[0, "time_bucket"], "<1 s")

    def test_unknown_to_in_view_is_not_an_entry(self) -> None:
        built = build_entries(_match({0: [1, 0, -1, 1, 1]}))
        self.assertEqual(_kinds(built), [])

    def test_first_frame_of_a_period_is_not_an_entry(self) -> None:
        # The app gives a new ID at the period start (0 -> 1), but it is skipped.
        built = build_entries(_match({0: [1, 0, 0, 1, 0, 1]}, periods=[1, 1, 1, 2, 2, 2]))
        self.assertEqual(_kinds(built), [(0, 5, "re_entry")])
        self.assertAlmostEqual(built.entries.time_out_s.iloc[0], 2 * STEP_MS / 1000)  # break not counted

    def test_play_clock_skips_break_and_repeated_timestamps(self) -> None:
        frames = pd.DataFrame({"frame_index": range(5), "period": [1, 1, 1, 2, 2],
                               "time_ms": [0.0, 33.3, 33.3, 900_000.0, 900_033.3]})
        clock = play_clock(frames)
        np.testing.assert_allclose(clock.to_numpy(), [0, 0.0333, 0.0333, 0.0666, 0.0999], atol=1e-6)

    def test_candidates_same_team_out_of_view_including_simultaneous_entries(self) -> None:
        states = {
            0: [1, 0, 1],   # enters at frame 2
            1: [1, 0, 1],   # enters at frame 2 too (same team -> same group)
            2: [1, 1, 1],   # in view: not a candidate
            3: [1, 0, 0],   # out of view: candidate
            4: [1, 0, 0],   # other team: never a candidate
        }
        teams = {0: "home", 1: "home", 2: "home", 3: "home", 4: "away"}
        built = build_entries(_match(states, teams=teams))
        e = built.entries[built.entries.predicted]
        self.assertEqual(len(e), 2)
        self.assertEqual(set(e.candidates), {(1, 2, 4)})   # real IDs of slots 0, 1, 3
        self.assertEqual(list(e.group_size), [2, 2])
        self.assertEqual(e.group_id.nunique(), 1)
        self.assertTrue(e.true_in_candidates.all())

    def test_substitution_cutoff_removes_overlap_and_fake_entries(self) -> None:
        # Starter (slot 0, real ID 1) is listed 3 frames past the sub frame and
        # re-enters there; the sub (slot 1) appears already in view at frame 3.
        states = {0: [1, 0, 0, 0, 0, 1], 1: [None, None, None, 1, 1, 1], 2: [0, 0, 0, 0, 0, 0]}
        subs = [{"off_slot": 0, "on_slot": 1, "sub_frame": 3, "real_id": 1}]
        match = _match(states, starters={0, 2}, subs=subs, real_ids={0: 1, 1: 1, 2: 3})
        # Before the cut-off, frames 3-5 have two players holding real ID 1.
        self.assertEqual(check_real_ids(match.players)["frames_team_with_shared_id"], 3)
        built = build_entries(match)
        self.assertEqual(check_real_ids(built.players)["frames_team_with_shared_id"], 0)
        self.assertEqual(_kinds(built), [(1, 3, "sub_first")])          # no fake entry at frame 5
        self.assertEqual(int(built.players[built.players.player_slot == 0].frame_index.max()), 2)
        sub = built.entries.iloc[0]
        self.assertEqual(sub.true_real_id, 1)
        self.assertEqual(sub.candidates, (1, 3))                         # starter was out of view at f-1
        self.assertTrue(sub.true_in_candidates)
        counts = built.players.groupby(["frame_index", "team"], observed=True).real_id.agg(["size", "nunique"])
        self.assertTrue((counts["size"] == counts["nunique"]).all())     # never two players per real ID

    def test_sub_first_adds_player_leaving_within_two_seconds(self) -> None:
        n = 80
        states = {
            0: [1] * 73 + [None] * 7,               # starter, in view, raw tracking ends 2 frames after the sub appears
            1: [None] * 70 + [1] * 10,              # substitute, appears already in view at frame 70
            2: [0] * n,                             # out of view: normal candidate
            3: [1] * 6 + [None] * (n - 6),          # left the pitch long ago (> 2 s): not added
            4: [0] * 40 + [1] * 40,                 # starter of the same team; his entry is unaffected
        }
        subs = [{"off_slot": 0, "on_slot": 1, "sub_frame": 70, "real_id": 1}]
        real_ids = {0: 1, 1: 1, 2: 3, 3: 4, 4: 5}
        built = build_entries(_match(states, starters={0, 2, 3, 4}, subs=subs, real_ids=real_ids))
        e = built.entries.set_index("player_slot")
        self.assertEqual(e.at[1, "kind"], "sub_first")
        self.assertEqual(e.at[1, "candidates"], (1, 3))                  # 1 added: starter walked off in view
        self.assertEqual(e.at[1, "candidates_added_by_departure"], (1,))
        self.assertAlmostEqual(e.at[1, "decision_delay_s"], 2 * STEP_MS / 1000, places=6)
        self.assertTrue(e.at[1, "true_in_candidates"])
        self.assertEqual(e.at[4, "candidates_added_by_departure"], ())    # only sub first appearances change
        self.assertEqual(e.at[4, "decision_delay_s"], 0.0)

    def test_cutoff_without_substitutions_is_a_no_op(self) -> None:
        match = _match({0: [1, 0, 1]})
        self.assertIs(apply_substitution_cutoff(match.players, match.substitutions), match.players)

    def test_sub_first_by_later_zero_to_one(self) -> None:
        states = {0: [0, 0, None, None], 1: [None, None, 0, 1]}
        subs = [{"off_slot": 0, "on_slot": 1, "sub_frame": 2, "real_id": 1}]
        built = build_entries(_match(states, starters={0}, subs=subs, real_ids={0: 1, 1: 1}))
        self.assertEqual(_kinds(built), [(1, 3, "sub_first")])
        self.assertTrue(np.isnan(built.entries.time_out_s.iloc[0]))     # real ID never seen before
        self.assertEqual(built.entries.time_bucket.iloc[0], "never seen")


@unittest.skipIf(pd is None, "numpy and pandas are required for the re-ID module")
class HistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.built = build_entries(_match({0: [1, 1, 0, 0, 1, 1, 1], 1: [0, 0, 0, 0, 0, 0, 0]}))

    def test_history_holds_only_in_camera_rows(self) -> None:
        history = self.built.history
        self.assertEqual(history.n_rows, 5)
        self.assertNotIn(2, history.by_real_id)                          # slot 1 never seen
        self.assertEqual(list(history.by_real_id[1]["frame_index"]), [0, 1, 4, 5, 6])

    def test_recent_is_strictly_before_the_entry(self) -> None:
        rows = self.built.history.recent(1, before_frame=4, n=5)
        self.assertEqual(list(rows["frame_index"]), [0, 1])
        self.assertEqual(self.built.history.last_seen(1, 4)["frame_index"], 1)
        self.assertIsNone(self.built.history.last_seen(1, 0))

    def test_entry_window(self) -> None:
        rows = self.built.history.entry_window(0, 4, window=2)
        self.assertEqual(list(rows["frame_index"]), [4, 5])

    def test_entry_window_stops_when_the_player_leaves_again(self) -> None:
        built = build_entries(_match({0: [0, 1, 1, 0, 1, 1]}))
        self.assertEqual(list(built.history.entry_window(0, 1, window=5)["frame_index"]), [1, 2])

    def test_align_to_period_mirrors_across_half_time(self) -> None:
        x, y = align_to_period([10.0, 10.0, 10.0], [5.0, 5.0, 5.0], [1, 1, 1], [1, 2, 3])
        self.assertEqual(list(x), [10.0, -10.0, 10.0])
        self.assertEqual(list(y), [5.0, -5.0, 5.0])

    def test_leak_check_off_camera_positions_change_nothing(self) -> None:
        match = _match({0: [1, 0, 0, 1, 1], 1: [0, 1, 0, 0, 1], 2: [0, 0, 0, 0, 0]})
        blanked = blank_off_camera_positions(match)
        self.assertTrue(blanked.players.loc[blanked.players.in_synthetic_cam != 1, "x"].isna().all())
        result = leak_check(match)
        self.assertTrue(result["passed"], result)
        self.assertFalse(result["history_has_nan_xy"])


@unittest.skipIf(pd is None, "pyarrow is required for the re-ID module")
class LoadPlayersTests(unittest.TestCase):
    def test_duplicates_dropped_and_unknown_coded(self) -> None:
        table = pa.table(
            {
                "frame_index": pa.array([0, 0, 1, 1, 1], pa.int32()),
                "period": pa.array([1] * 5, pa.int8()),
                "time_ms": pa.array([0.0, 0.0, 33.0, 33.0, 33.0]),
                "player_slot": pa.array([0, 0, 0, 0, 1], pa.int16()),
                "dup_rank": pa.array([0, 1, 0, 1, 0], pa.int8()),
                "team": pa.array(["home"] * 5),
                "x": pa.array([1.0, 9.0, 2.0, 9.0, 5.0], pa.float32()),
                "y": pa.array([0.0] * 5, pa.float32()),
                "in_synthetic_cam": pa.array([1, 0, 0, 1, None], pa.int8()),
                "app_player_id": pa.array([1, 1, 1, 2, 3], pa.int32()),
                "initial_app_player_id": pa.array([1, 1, 1, 1, 3], pa.int32()),
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            pq.write_table(table, Path(tmp) / "players.parquet")
            players = load_players(Path(tmp))
        self.assertEqual(len(players), 3)                                # copies with dup_rank 1 dropped
        self.assertEqual(list(players.x), [1.0, 2.0, 5.0])
        self.assertEqual(list(players.in_synthetic_cam), [1, 0, -1])     # null -> -1 (unknown)


if __name__ == "__main__":
    unittest.main()
