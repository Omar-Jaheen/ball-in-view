import math
import unittest

try:
    import numpy as np
    import pandas as pd
    import scipy  # noqa: F401
    import xgboost  # noqa: F401
except Exception:  # pragma: no cover - optional re-ID dependencies
    pd = None

if pd is not None:
    from app.reid import improve
    from app.reid.assign import pairs_frame
    from app.reid.chain_plus import ChainOptions, ChainPlus, cost_function
    from app.reid.chained import Chain, make_scorer
    from app.reid.entries import build_entries
    from app.reid.id_metrics import id_metrics, row_labels
    from app.reid.kalman import KalmanMethod, KalmanParams
    from app.reid.model import ModelMethod

    try:
        from tests.reid_fixtures import make_match, make_wandering_match
    except ImportError:  # pragma: no cover
        from reid_fixtures import make_match, make_wandering_match

PITCH = {"length": 105.0, "width": 68.0}


def fake_costs(table):
    """A cost function from a table {slot: {candidate: cost}} (missing candidates cost 10)."""
    calls = []

    def cost_fn(view):
        calls.append(view)
        pairs = pairs_frame(view.entries)
        slot_of = view.entries.player_slot
        cost = [table.get(int(slot_of.at[e]), {}).get(int(c), 10.0) for e, c in zip(pairs.entry_index, pairs.candidate)]
        return pairs, np.asarray(cost, dtype=float)

    return cost_fn, calls


@unittest.skipIf(pd is None, "numpy, pandas, scipy and xgboost are required for the re-ID module")
class IdMetricTests(unittest.TestCase):
    def _rows(self, truth, label):
        return pd.DataFrame({"frame": np.arange(len(truth)), "truth": truth, "label": label})

    def test_perfect_labels(self) -> None:
        m = id_metrics(self._rows([1, 1, 2, 2], [1, 1, 2, 2]))
        self.assertEqual((m["idf1_pct"], m["id_switches"], m["frame_accuracy_pct"]), (100.0, 0, 100.0))

    def test_a_permanent_renaming_is_forgiven_by_idf1_but_not_by_frame_accuracy(self) -> None:
        m = id_metrics(self._rows([1, 1, 2, 2], [2, 2, 1, 1]))
        self.assertEqual((m["idf1_pct"], m["id_switches"], m["frame_accuracy_pct"]), (100.0, 0, 0.0))

    def test_switch_and_unknown_rows(self) -> None:
        # Player 1: labelled 1, unknown, then 2 (one switch). Player 2 always 2.
        frames = pd.DataFrame({"frame": [0, 1, 2, 3, 0, 1], "truth": [1, 1, 1, 1, 2, 2], "label": [1, -1, 2, 2, 2, 2]})
        m = id_metrics(frames)
        self.assertEqual(m["id_switches"], 1)
        self.assertAlmostEqual(m["unknown_rows_pct"], 100 / 6)
        # Best matching 1->1 (1 row), 2->2 (2 rows): IDTP 3; IDF1 = 2*3 / (6 + 5).
        self.assertAlmostEqual(m["idf1_pct"], 100 * 6 / 11)

    def test_timeline_label_at_each_frame(self) -> None:
        built = build_entries(make_match({0: [1] * 6}))
        chain = ChainPlus(built)
        rows = row_labels(chain.stays, chain.history.base.by_slot, [[(0, 1), (3, 5), (3, 7)]])
        self.assertEqual(list(rows.label), [1, 1, 1, 7, 7, 7])      # the later change at frame 3 wins


@unittest.skipIf(pd is None, "numpy, pandas, scipy and xgboost are required for the re-ID module")
class ChainPlusTests(unittest.TestCase):
    def test_all_options_off_equals_plain_chained(self) -> None:
        builts = [build_entries(make_wandering_match(m)) for m in (1, 2, 3)]
        pitches = {m: PITCH for m in (1, 2, 3)}
        test, train = builts[0], builts[1:]
        for method in (KalmanMethod(pitches, grid=[KalmanParams()]), ModelMethod(None, "ai_only")):
            plain, _ = Chain(test).run(make_scorer(method, test, train))
            plus = ChainPlus(test).run_plus(cost_function(method, test, train))
            a = plain.set_index("entry_index").sort_index()
            b = plus.predictions.set_index("entry_index").sort_index()
            self.assertTrue((a.predicted_real_id == b.predicted_real_id).all())
            self.assertTrue((a.ranking == b.ranking).all())
            self.assertFalse(b.abstained.any())

    def test_abstain_waits_and_drops_a_candidate_seen_elsewhere(self) -> None:
        # Kick-off: all in view. Slot 0 (real 1) re-enters at 10 and stays; slot 1 (real 2) re-enters at 12.
        n = 80
        states = {0: [1] * 3 + [0] * 7 + [1] * (n - 10), 1: [1] * 3 + [0] * 9 + [1] * (n - 12), 2: [1] * 3 + [0] * (n - 3)}
        built = build_entries(make_match(states))
        cost_fn, calls = fake_costs({0: {1: 0.0, 2: 0.0}, 1: {2: 0.0}})      # slot 0: 1 and 2 equally likely
        chain = ChainPlus(built)
        result = chain.run_plus(cost_fn, ChainOptions(abstain_margin=0.3))
        pred = result.predictions.set_index("entry_index")
        e0 = built.entries.index[(built.entries.player_slot == 0) & built.entries.predicted][0]
        self.assertTrue(pred.at[e0, "abstained"])
        self.assertEqual(pred.at[e0, "decided_frame"], 25)              # first re-check, 15 frames later
        self.assertEqual(pred.at[e0, "predicted_real_id"], 1)           # 2 was seen elsewhere meanwhile
        self.assertEqual(result.entries.at[e0, "candidates"], (1, 3))
        stay = chain.entry_stay[e0]
        self.assertEqual(result.timelines[stay], [(10, -1), (25, 1)])  # unknown while waiting

    def test_abstain_decides_by_the_deadline(self) -> None:
        n = 100
        states = {0: [1] * 3 + [0] * 7 + [1] * (n - 10), 1: [1] * 3 + [0] * (n - 3)}
        built = build_entries(make_match(states))
        cost_fn, _ = fake_costs({0: {1: 0.0, 2: 0.0}})                   # never becomes clearer
        result = ChainPlus(built).run_plus(cost_fn, ChainOptions(abstain_margin=0.3))
        self.assertEqual(int(result.predictions.decided_frame.iloc[0]), 70)   # 10 + 60 frames (2 s)

    def test_swap_repair_fixes_an_earlier_mistake(self) -> None:
        # Slot 0 (real 1) re-enters at 10 and is wrongly called 2; slot 1 (real 2) re-enters at 20.
        n = 40
        states = {0: [1] * 3 + [0] * 7 + [1] * (n - 10), 1: [1] * 3 + [0] * 17 + [1] * (n - 20), 2: [1] * 3 + [0] * (n - 3)}
        built = build_entries(make_match(states))
        cost_fn, calls = fake_costs({0: {2: 0.0, 1: 3.0}, 1: {2: 0.0, 1: 5.0}})
        chain = ChainPlus(built)
        result = chain.run_plus(cost_fn, ChainOptions(swap_penalty=1.0))
        self.assertEqual(result.counters["swaps"], 1)
        self.assertEqual(calls[1].entries.candidates.iloc[0], (1, 2, 3))   # 2 is held by slot 0 but allowed
        held_history = calls[1].history.recent(2, 20, n=100)
        self.assertTrue((held_history["player_slot"] == 1).all())          # the suspect's stay is left out
        final = {int(chain.stays.slot.iat[s]): steps[-1][1] for s, steps in enumerate(result.timelines)
                 if chain.stays.start_frame.iat[s] > 0}
        self.assertEqual(final, {0: 1, 1: 2})                              # both corrected
        without, _ = fake_costs({0: {2: 0.0, 1: 3.0}, 1: {2: 0.0, 1: 5.0}})
        plain = ChainPlus(built).run_plus(without)
        self.assertEqual(plain.counters["swaps"], 0)

    def test_team_reanchoring_permutes_swapped_labels(self) -> None:
        # Six players standing still in a line; slots 0 and 1 leave and come back together, swapped.
        n = 100
        states = {s: [1] * n for s in range(6)}
        states[0] = [1] * 40 + [0] * 10 + [1] * 50
        states[1] = [1] * 40 + [0] * 10 + [1] * 50
        positions = {s: [(10.0 * s - 25.0, 0.0)] * n for s in range(6)}
        built = build_entries(make_match(states, positions=positions))
        cost_fn, _ = fake_costs({0: {2: 0.0, 1: 5.0}, 1: {1: 0.0, 2: 5.0}})
        chain = ChainPlus(built)
        result = chain.run_plus(cost_fn, ChainOptions(anchor_margin=1.0))
        self.assertEqual(result.counters["anchor_relabels"], 2)
        later = {int(chain.stays.slot.iat[s]): steps for s, steps in enumerate(result.timelines)
                 if chain.stays.start_frame.iat[s] == 50}
        self.assertEqual(later[0], [(50, -1), (50, 2), (60, 1)])            # fixed at the first check after entry
        self.assertEqual(later[1], [(50, -1), (50, 1), (60, 2)])
        high = ChainPlus(built).run_plus(cost_fn, ChainOptions(anchor_margin=1e6))
        self.assertEqual(high.counters["anchor_relabels"], 0)              # gain below the margin: no change

    def test_no_label_is_shared_by_two_players_in_view(self) -> None:
        builts = [build_entries(make_wandering_match(m, n_players=6)) for m in (1, 2)]
        method = KalmanMethod({1: PITCH, 2: PITCH}, grid=[KalmanParams()])
        cost = cost_function(method, builts[0], builts[1:])
        options = ChainOptions(abstain_margin=0.5, swap_penalty=0.5, anchor_margin=0.0)
        chain = ChainPlus(builts[0])
        result = chain.run_plus(cost, options)
        rows = row_labels(chain.stays, chain.history.base.by_slot, result.timelines)
        labelled = rows[rows.label >= 0]
        self.assertFalse(labelled.duplicated(["frame", "label"]).any())
        predicted = set(chain.entries.index)
        self.assertEqual(set(result.predictions.entry_index), predicted)     # every entry is decided once
        self.assertEqual(len(result.predictions), len(predicted))


@unittest.skipIf(pd is None, "numpy, pandas, scipy and xgboost are required for the re-ID module")
class ReviewFixTests(unittest.TestCase):
    def test_abstain_keeps_the_set_when_crossing_off_would_empty_it(self) -> None:
        # Finding 1: every candidate "seen elsewhere" during the wait used to leave no pairs -> KeyError.
        n = 100
        states = {0: [1] * 3 + [0] * 7 + [1] * (n - 10), 1: [1] * 3 + [0] * (n - 3)}
        built = build_entries(make_match(states))
        cost_fn, _ = fake_costs({0: {1: 0.0, 2: 0.0}})                   # a tie: the entry waits
        chain = ChainPlus(built)
        chain._seen_between = lambda team, lo, hi, own: {1, 2, 3}       # everyone was seen elsewhere
        result = chain.run_plus(cost_fn, ChainOptions(abstain_margin=0.3))
        self.assertEqual(len(result.predictions), 1)                     # still decided, at the deadline
        self.assertEqual(int(result.predictions.decided_frame.iloc[0]), 70)
        self.assertEqual(tuple(result.entries.candidates.iloc[0]), (1, 2))

    def test_a_continuation_inherits_the_previous_label_not_the_truth(self) -> None:
        # Finding 2: slot 0 (real 1) re-enters at 10 and is wrongly called 2; one unknown frame (20) breaks
        # his stay. The stay from 21 must keep the wrong label 2, not get the true ID 1 for free.
        from app.reid.offline import allowed_links, link_costs, solve

        n = 30
        states = {0: [1] * 3 + [0] * 7 + [1] * 10 + [-1] + [1] * 9, 1: [1] * 3 + [0] * (n - 3)}
        built = build_entries(make_match(states))
        cost_fn, _ = fake_costs({0: {2: 0.0, 1: 5.0}})
        chain = Chain(built)
        later = int(np.flatnonzero((chain.stays.slot == 0) & (chain.stays.start_frame == 21))[0])
        self.assertEqual(chain.continues, {later: chain.entry_stay[chain.entries.index[0]]})
        chain.run(lambda view: improve_assign(view, cost_fn))
        self.assertEqual(int(chain.history.labels[later]), 2)
        plus = ChainPlus(built)
        result = plus.run_plus(cost_fn)
        self.assertEqual(result.timelines[later], [(21, -1), (21, 2)])
        offline = ChainPlus(built)
        labels, predecessor = solve(offline, link_costs(offline, allowed_links(offline), KalmanParams(), "nearest"))
        self.assertEqual(predecessor[later], offline.continues[later])
        self.assertEqual(int(labels[later]), int(labels[offline.continues[later]]))

    def test_slot_label_never_falls_back_to_the_true_id(self) -> None:
        # Finding 7: with the latest stay unknown, use the latest *labelled* stay; with none, -1.
        n = 30
        states = {0: [1] * 3 + [0] * 7 + [1] * (n - 10), 1: [1] * 3 + [0] * (n - 3)}
        chain = ChainPlus(build_entries(make_match(states)))
        kickoff = int(np.flatnonzero((chain.stays.slot == 0) & (chain.stays.start_frame == 0))[0])
        self.assertEqual(chain._slot_label(0, 25), 1)                    # kick-off label (free), re-entry unknown
        chain._unfile(kickoff)
        chain._refile(kickoff, 3)
        self.assertEqual(chain._slot_label(0, 25), 3)                    # the system's label, not the truth (1)
        chain._unfile(kickoff)
        self.assertEqual(chain._slot_label(0, 25), -1)                   # nothing labelled: unknown


def improve_assign(view, cost_fn):
    """A plain-chained scorer from a fake cost function (Hungarian, like the real methods)."""
    from app.reid.assign import assign

    pairs, cost = cost_fn(view)
    return assign(pairs, cost, view.match_id, hungarian=True)


@unittest.skipIf(pd is None, "numpy, pandas, scipy and xgboost are required for the re-ID module")
class Stage7LeakTests(unittest.TestCase):
    """Scrambling every off-camera position must not change any Stage 7 label (online or offline)."""

    def _run(self, scramble: bool):
        from app.reid.offline import run_offline

        matches = {m: make_wandering_match(m, n_frames=1800, n_players=8) for m in (1, 2)}
        if scramble:
            rng = np.random.default_rng(0)
            for match in matches.values():
                off = match.players.in_synthetic_cam != 1
                match.players.loc[off, "x"] = rng.uniform(-50, 50, int(off.sum()))
                match.players.loc[off, "y"] = rng.uniform(-30, 30, int(off.sum()))
        builts = {m: build_entries(match) for m, match in matches.items()}
        method = KalmanMethod({1: PITCH, 2: PITCH}, grid=[KalmanParams()])
        cost = cost_function(method, builts[1], [builts[2]])
        options = ChainOptions(abstain_margin=0.3, swap_penalty=1.0, anchor_margin=1.0)
        online = ChainPlus(builts[1]).run_plus(cost, options)
        offline = run_offline(ChainPlus(builts[1]), KalmanParams(), "kalman")
        return online, offline

    def test_off_camera_positions_never_change_stage7_labels(self) -> None:
        clean_online, clean_offline = self._run(scramble=False)
        for key in ("abstained", "swaps", "anchor_relabels"):          # all three options really ran
            self.assertGreater(clean_online.counters[key], 0, key)
        noisy_online, noisy_offline = self._run(scramble=True)
        self.assertEqual(clean_online.timelines, noisy_online.timelines)
        self.assertEqual(clean_online.counters, noisy_online.counters)
        self.assertEqual(clean_online.predictions.predicted_real_id.tolist(),
                         noisy_online.predictions.predicted_real_id.tolist())
        for column in ("top1", "linked_right"):
            self.assertEqual(clean_offline["scores"][column].tolist(), noisy_offline["scores"][column].tolist())
        self.assertEqual(clean_offline["id"], noisy_offline["id"])


@unittest.skipIf(pd is None, "numpy, pandas, scipy and xgboost are required for the re-ID module")
class NestedTuningTests(unittest.TestCase):
    def test_test_match_is_never_used_for_tuning(self) -> None:
        builts = {m: build_entries(make_wandering_match(m)) for m in (1, 2, 3)}
        calls = []
        original_cost, original_builts, original_grids = improve.cost_function, dict(improve._BUILTS), improve.GRIDS
        original_make = improve.make_method

        def spy(method, test, train):
            calls.append((test.match_id, [b.match_id for b in train]))
            return original_cost(method, test, train)

        try:
            improve.cost_function = spy
            improve._BUILTS.clear()
            improve._BUILTS.update(builts)
            improve.GRIDS = {"abstain": ("abstain_margin", (0.0, 0.5))}
            improve.make_method = lambda name, pitches: KalmanMethod(pitches, grid=[KalmanParams()])
            out = improve._option_job(([1, 2, 3], 1, "Kalman + Hungarian", ["plain", "abstain"], {}, None, None))
        finally:
            improve.cost_function, improve.GRIDS, improve.make_method = original_cost, original_grids, original_make
            improve._BUILTS.clear()
            improve._BUILTS.update(original_builts)
        self.assertEqual(calls[0], (1, [2, 3]))                       # the test fold
        for test_id, train_ids in calls[1:]:                          # inner folds: never match 1
            self.assertNotEqual(test_id, 1)
            self.assertNotIn(1, train_ids)
        self.assertEqual(sorted(calls[1:]), [(2, [3]), (3, [2])])
        self.assertEqual([r["step"] for r in out], ["plain", "abstain"])
        self.assertIn(out[1]["value"], (0.0, 0.5))
        self.assertEqual(set(out[1]["inner_correct"]), {0.0, 0.5})


if __name__ == "__main__":
    unittest.main()
