import unittest

try:
    import numpy as np
    import pandas as pd
except ImportError:  # pragma: no cover - optional re-ID dependencies
    pd = None

if pd is not None:
    from app.reid import SEED, make_rng
    from app.reid.data import (
        add_real_id,
        assign_real_ids,
        check_real_ids,
        fallback_substitutions,
        slot_table,
        substitutions_from_events,
    )


def _slot(slot, team, jersey, name, starter, initial_id, first, last):
    return {
        "slot": slot, "team": team, "jersey": int(jersey), "jersey_str": jersey, "player_name": name,
        "starter": starter, "first_frame_index": first, "last_frame_index": last,
        "initial": {"app_player_id": initial_id},
    }


def _export_slots():
    """22 starters (initial IDs 1..22) plus two home subs and one away sub."""
    slots = []
    for i in range(11):
        slots.append(_slot(i, "home", str(i + 1), f"Home {i + 1}", True, i + 1, 0, 1000))
    for i in range(11):
        slots.append(_slot(11 + i, "away", str(i + 1), f"Away {i + 1}", True, 12 + i, 0, 1000))
    slots[3]["last_frame_index"] = 429      # home #4 leaves (overlap with sub, like the real data)
    slots[15]["last_frame_index"] = 599     # away #5 leaves
    slots.append(_slot(22, "home", "14", "Home Sub 14", False, 3000, 400, 700))  # replaced again later
    slots.append(_slot(23, "away", "20", "Away Sub 20", False, 3001, 600, 1000))
    slots.append(_slot(24, "home", "16", "Home Sub 16", False, 3002, 671, 1000))  # replaces the sub
    return slots


def _roster():
    entries = []
    for side, team_id in (("home", "10"), ("away", "20")):
        for jersey in range(1, 12):
            entries.append({"player": {"id": f"{side}{jersey}"}, "team": {"id": team_id}, "shirtNumber": str(jersey)})
    for side, team_id, jersey in (("home", "10", 14), ("away", "20", 20), ("home", "10", 16)):
        entries.append({"player": {"id": f"{side}{jersey}"}, "team": {"id": team_id}, "shirtNumber": str(jersey)})
    return entries


def _sub_event(off_id, on_id, time_s=100.0):
    return {"startTime": time_s, "gameEvents": {"gameEventType": "SUB", "period": 2,
                                                "playerOffId": off_id, "playerOnId": on_id}}


@unittest.skipIf(pd is None, "numpy and pandas are required for the re-ID module")
class RealIdTests(unittest.TestCase):
    def setUp(self) -> None:
        self.slots = slot_table(_export_slots())

    def test_starters_keep_initial_id(self) -> None:
        slots, subs, warnings = assign_real_ids(self.slots, [])
        self.assertEqual(list(slots.loc[0:21, "real_id"]), list(range(1, 23)))
        self.assertTrue(subs.empty)
        # The three subs have no replaced player, so they are reported.
        self.assertEqual(sum("has no real ID" in w for w in warnings), 3)

    def test_substitute_inherits_id_from_event(self) -> None:
        events = [
            _sub_event("home4", "home14"),
            _sub_event("away5", "away20"),
            {"startTime": 50.0, "gameEvents": {"gameEventType": "OUT"}},  # ignored
        ]
        subs, warnings = substitutions_from_events(events, _roster(), "10", self.slots)
        self.assertEqual(warnings, [])
        self.assertEqual([(s["off_slot"], s["on_slot"]) for s in subs], [(3, 22), (15, 23)])
        slots, table, _ = assign_real_ids(self.slots, subs)
        self.assertEqual(slots.at[22, "real_id"], 4)    # home #4 had initial ID 4
        self.assertEqual(slots.at[23, "real_id"], 16)   # away #5 had initial ID 16
        self.assertEqual(slots.at[22, "replaced_slot"], 3)
        self.assertEqual(list(table.sub_frame), [400, 600])
        self.assertEqual(list(table.source), ["event", "event"])

    def test_substitute_of_a_substitute_passes_the_id_on(self) -> None:
        events = [_sub_event("home4", "home14"), _sub_event("home14", "home16", 200.0)]
        subs, _ = substitutions_from_events(events, _roster(), "10", self.slots)
        slots, table, _ = assign_real_ids(self.slots, subs)
        self.assertEqual(slots.at[24, "real_id"], 4)
        self.assertEqual(list(table.real_id), [4, 4])

    def test_unmatched_event_is_reported(self) -> None:
        subs, warnings = substitutions_from_events([_sub_event("nobody", "home14")], _roster(), "10", self.slots)
        self.assertEqual(subs, [])
        self.assertEqual(len(warnings), 1)

    def test_fallback_picks_player_whose_tracking_ends_closest(self) -> None:
        subs, warnings = fallback_substitutions(self.slots, matched_on_slots=set())
        pairs = {(s["off_slot"], s["on_slot"]) for s in subs}
        self.assertIn((3, 22), pairs)    # ends 429, sub starts 400
        self.assertIn((15, 23), pairs)   # ends 599, sub starts 600
        self.assertIn((22, 24), pairs)   # sub 22 ends 700, sub 24 starts 671
        self.assertEqual(warnings, [])
        self.assertTrue(all(s["source"] == "fallback" for s in subs))

    def test_fallback_does_not_reuse_a_player_already_replaced_by_an_event(self) -> None:
        subs, _ = fallback_substitutions(self.slots, matched_on_slots={22}, used_off_slots={3})
        self.assertNotIn(3, {s["off_slot"] for s in subs})

    def test_fallback_tie_is_reported(self) -> None:
        raw = _export_slots()
        raw[4]["last_frame_index"] = 429  # home #5 now ends at the same frame as home #4
        subs, warnings = fallback_substitutions(slot_table(raw), matched_on_slots={23, 24})
        self.assertEqual(len(subs), 1)
        self.assertEqual(subs[0]["off_slot"], 3)  # lowest slot among the tie
        self.assertTrue(any("tie" in w for w in warnings))

    def test_real_id_column_and_checks(self) -> None:
        subs, _ = substitutions_from_events([_sub_event("home4", "home14")], _roster(), "10", self.slots)
        slots, _, _ = assign_real_ids(self.slots, subs)
        rows = []
        for frame in (399, 400, 430):
            for slot in range(22):
                if slot == 3 and frame > 429:
                    continue
                rows.append({"frame_index": frame, "player_slot": slot, "team": slots.at[slot, "team"]})
            if frame >= 400:
                rows.append({"frame_index": frame, "player_slot": 22, "team": "home"})
        players = add_real_id(pd.DataFrame(rows), slots)
        self.assertEqual(players.loc[players.player_slot == 22, "real_id"].unique().tolist(), [4])
        checks = check_real_ids(players)
        self.assertEqual(checks["frames_team_not_11_ids"], 0)
        self.assertEqual(checks["frames_team_with_shared_id"], 1)  # frame 400: starter and sub overlap
        self.assertEqual(checks["missing_real_id_rows"], 0)


@unittest.skipIf(pd is None, "numpy is required for the re-ID module")
class SeedTests(unittest.TestCase):
    def test_rng_is_reproducible(self) -> None:
        self.assertEqual(SEED, 42)
        np.testing.assert_array_equal(make_rng().integers(0, 1000, 5), make_rng().integers(0, 1000, 5))


if __name__ == "__main__":
    unittest.main()
