import json
import unittest

try:
    import numpy as np
    import pandas as pd
    import scipy  # noqa: F401
    import xgboost  # noqa: F401
except Exception:  # pragma: no cover - optional re-ID dependencies
    pd = None

if pd is not None:
    from app.reid.assign import pairs_frame
    from app.reid.chain_plus import ChainOptions, ChainPlus
    from app.reid.entries import build_entries
    from app.reid.overlay import clean_steps, overlay_payload, stay_segments

    try:
        from tests.reid_fixtures import make_match
    except ImportError:  # pragma: no cover
        from reid_fixtures import make_match


def fake_costs(table):
    def cost_fn(view):
        pairs = pairs_frame(view.entries)
        slot_of = view.entries.player_slot
        cost = [table.get(int(slot_of.at[e]), {}).get(int(c), 10.0) for e, c in zip(pairs.entry_index, pairs.candidate)]
        return pairs, np.asarray(cost, dtype=float)

    return cost_fn


@unittest.skipIf(pd is None, "numpy, pandas, scipy and xgboost are required for the re-ID module")
class OverlayTests(unittest.TestCase):
    def setUp(self) -> None:
        # Slot 0 (real 1) re-enters at 10 and is wrongly called 2; slot 1 (real 2) stays out.
        n = 40
        states = {0: [1] * 3 + [0] * 7 + [1] * (n - 10), 1: [1] * 3 + [0] * (n - 3)}
        self.built = build_entries(make_match(states))
        self.chain = ChainPlus(self.built)
        self.result = self.chain.run_plus(fake_costs({0: {2: 0.0, 1: 5.0}}), ChainOptions())

    def payload(self, players=None):
        segments = stay_segments(self.chain, self.built.players if players is None else players)
        return overlay_payload(self.built, self.chain, self.result, train_ids=[2, 3], anchor_margin=100.0,
                               segments=segments)

    def test_clean_steps(self) -> None:
        self.assertEqual(clean_steps([(5, 3), (0, -1), (5, 4), (9, 4), (12, 2)]), [[0, -1], [5, 4], [12, 2]])

    def test_payload_has_display_id_truth_and_prediction_per_stay(self) -> None:
        body = json.loads(json.dumps(self.payload()))                       # must be plain JSON
        self.assertEqual(body["trainMatches"], [2, 3])
        self.assertEqual(body["summary"]["reEntries"], 1)
        self.assertEqual(body["summary"]["top1Pct"], 0.0)                   # the one re-entry is wrong
        seen = self.built.players[self.built.players.in_synthetic_cam == 1]
        for record in body["stays"]:
            rows = seen[(seen.player_slot == record["slot"]) & seen.frame_index.between(record["start"], record["end"])]
            self.assertEqual(set(rows.app_player_id), {record["playerId"]})  # the display ID the app shows
            self.assertEqual(set(rows.real_id), {record["truth"]})
        reentry = next(r for r in body["stays"] if r["slot"] == 0 and r["start"] == 10)
        self.assertFalse(reentry["given"])
        self.assertEqual(reentry["steps"], [[10, 2]])                       # predicted 2, truth 1 -> ✗ in the app
        kickoff = next(r for r in body["stays"] if r["slot"] == 0 and r["start"] == 0)
        self.assertTrue(kickoff["given"])
        self.assertEqual(kickoff["steps"], [[0, 1]])

    def test_a_display_id_change_inside_a_stay_gives_one_record_per_id(self) -> None:
        players = self.built.players.copy()
        change = (players.player_slot == 0) & (players.frame_index >= 20)
        players.loc[change, "app_player_id"] = 99
        body = self.payload(players)
        pieces = [r for r in body["stays"] if r["slot"] == 0 and r["start"] >= 10]
        self.assertEqual([(r["start"], r["end"], r["playerId"]) for r in pieces], [(10, 19, pieces[0]["playerId"]), (20, 39, 99)])
        self.assertEqual(pieces[0]["steps"], pieces[1]["steps"])
        self.assertEqual(body["staysSplitByDisplayId"], 1)


if __name__ == "__main__":
    unittest.main()
