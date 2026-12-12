"""Phase 3, Stage 13: own-label chained replay (leak tests), metrics and the wrong-name harness."""

import math
import unittest
from dataclasses import replace as dc_replace
from pathlib import Path

import numpy as np
import pandas as pd

from app.reid import chain_metrics as cmx
from app.reid import inject as inj

EXPORT = Path(__file__).resolve().parents[1] / "exports"
HAVE_DATA = (EXPORT / "3812").is_dir() and (EXPORT / "3813").is_dir()


def rows(truth, labels, frames=None, t=None):
    n = len(truth)
    frames = np.arange(n) if frames is None else np.asarray(frames)
    return pd.DataFrame({"frame": frames, "truth": truth, "label": labels,
                         "play_time_s": frames.astype(float) if t is None else t})


class MetricTests(unittest.TestCase):
    def test_idf1_and_switches(self) -> None:
        r = rows([1, 1, 1, 1, 2, 2], [1, 2, 2, 1, 2, -1], frames=[0, 1, 2, 3, 0, 1])
        parts = cmx.idf1_parts(r)
        self.assertEqual((parts["rows"], parts["labelled"], parts["right_rows"]), (6, 5, 3))
        self.assertEqual(parts["idtp"], 3.0)          # truth 1 -> label 1 (2 rows) ... best matching gives 3
        sw = cmx.switches(r)
        self.assertEqual(sw, {"switches": 2, "right_to_wrong": 1, "wrong_to_right": 1, "wrong_to_wrong": 0})

    def test_first_swap_and_episodes(self) -> None:
        r = rows([5, 5, 5, 5, 5], [5, 7, 7, 5, 8], t=np.array([0.0, 60.0, 90.0, 150.0, 200.0]))
        self.assertAlmostEqual(cmx.first_swap_minutes(r), 1.0)
        ep = cmx.episodes(r)
        self.assertEqual(len(ep), 2)
        self.assertAlmostEqual(ep.duration_s.iloc[0], 90.0)       # wrong at 60 s, right again at 150 s
        self.assertTrue(np.isnan(ep.duration_s.iloc[1]))          # never recovered
        self.assertIsNone(cmx.first_swap_minutes(rows([1, 2], [1, 2])))

    def test_relabels(self) -> None:
        timelines = [[(0, 3), (10, 4)], [(0, 4), (10, 3)], [(0, -1), (5, 6), (9, 7)]]
        out = cmx.relabels(timelines, np.array([3, 3, 9]))
        self.assertEqual(out, {"wrong_relabels": 1, "fixing_relabels": 1, "other_relabels": 1})


class HarnessSummaryTests(unittest.TestCase):
    def test_within_and_false_alarms(self) -> None:
        t = pd.DataFrame([
            {"system": "s", "cond": "B_rand", "detected_s": 1.0, "detected_z_s": np.nan, "corrected_s": 4.0,
             "corrected_z_s": 4.0, "left_before_caught": False, "on_screen_s": 20.0},
            {"system": "s", "cond": "B_rand", "detected_s": np.nan, "detected_z_s": np.nan, "corrected_s": 40.0,
             "corrected_z_s": np.nan, "left_before_caught": True, "on_screen_s": 3.0},
            {"system": "s", "cond": None, "false_alarms": 3, "false_alarms_z": 1, "minutes": 1.0},
            {"system": "s", "cond": None, "false_alarms": 1, "false_alarms_z": 0, "minutes": 1.0}])
        s = inj.summarise(t).set_index("cond")
        self.assertEqual(s.loc["B_rand", "det_2"], 50.0)
        self.assertEqual(s.loc["B_rand", "det_z_2"], 0.0)
        self.assertEqual(s.loc["B_rand", "cor_5"], 50.0)
        self.assertEqual(s.loc["B_rand", "cor_30"], 50.0)
        self.assertEqual(s.loc["B_rand", "left_before_caught"], 50.0)
        self.assertEqual(s.loc["control", "false_alarms_per_min"], 2.0)
        self.assertEqual(s.loc["control", "false_alarms_z_per_min"], 0.5)


class RunTests(unittest.TestCase):
    """Display runs: a gap of missing frames continues the run (same display ID); a known out-of-view frame does not."""

    def test_continuation_rule(self) -> None:
        from app.reid.chained_final import _runs

        def frame(rows_):
            return pd.DataFrame(rows_, columns=["frame_index", "period", "player_slot", "in_synthetic_cam",
                                                "app_player_id"])
        gap_missing = frame([(0, 1, 1, 1, 7), (1, 1, 1, 1, 7), (3, 1, 1, 1, 7)])
        gap_out = frame([(0, 1, 1, 1, 7), (1, 1, 1, 0, 7), (2, 1, 1, 1, 7)])
        self.assertEqual(_runs(gap_missing).continues.tolist(), [False, True])
        self.assertEqual(_runs(gap_out).continues.tolist(), [False, False])


class EmptyListUnitTests(unittest.TestCase):
    """11 labelled players of a team on screen + one entering player: no candidate, so no label (no crash)."""

    def make(self):
        from app.reid.chain_plus import OFF
        from app.reid.chained_final import EmptyListRule

        class Base:
            def __init__(self):
                self.calls = []
                self.built = type("B", (), {"match_id": 1})()
                self.entries = pd.DataFrame({"team": ["home", "home"], "frame_index": [100, 100]}, index=[0, 1])
                self.history = type("H", (), {"labels": np.r_[np.arange(1, 12), -1, -1]})()
                self.covering = {0: np.arange(11), 1: np.arange(10)}       # entry 1: one player fewer in view
                self.entry_stay = {0: 11, 1: 12}
                self.timelines = [[] for _ in range(13)]

            def candidates(self, i):
                held = {int(self.history.labels[s]) for s in self.covering[i]}
                return tuple(sorted(set(range(1, 12)) - held))

            def _set(self, stay, label, frame):
                self.history.labels[stay] = label
                self.timelines[stay].append((frame, label))

            def _decide(self, indices, now, cost_fn, opts):
                self.calls.append(list(indices))
                return [], pd.DataFrame({"match_id": 1, "entry_index": indices, "ranking": [(11,)] * len(indices),
                                         "predicted_real_id": 11, "decided_frame": now, "delay_s": 0.0,
                                         "abstained": False, "swapped": False, "margin": 1.0}), \
                    self.entries.loc[indices]

        class Chain(EmptyListRule, Base):
            pass
        return Chain(), OFF

    def test_eleven_on_screen_plus_one_entering(self) -> None:
        chain, off = self.make()
        wait, result, view = chain._decide([0], 100, None, off)
        self.assertEqual(chain.calls, [])                                   # the model is never asked
        self.assertEqual(result.predicted_real_id.tolist(), [-1])
        self.assertEqual(result.ranking.tolist(), [()])
        self.assertEqual(chain.history.labels[11], -1)
        self.assertEqual(chain.timelines[11], [(100, -1)])
        self.assertEqual(view.n_candidates.tolist(), [0])
        self.assertEqual(chain.empty_log[0]["held"], [(s, s + 1) for s in range(11)])

    def test_mixed_group_decides_the_rest(self) -> None:
        chain, off = self.make()
        _, result, view = chain._decide([0, 1], 100, None, off)
        self.assertEqual(chain.calls, [[1]])
        self.assertEqual(dict(zip(result.entry_index, result.predicted_real_id)), {1: 11, 0: -1})
        self.assertEqual(len(view), 2)

    def test_causes(self) -> None:
        from app.reid.chained_final import EMPTY_CAUSES, empty_causes

        chain = type("C", (), {})()
        chain.empty_log = [{"entry_index": 0, "frame": 1, "team": "h", "held": [(0, 5), (1, 6)]},
                           {"entry_index": 1, "frame": 1, "team": "h", "held": [(0, 5), (1, 7)]},
                           {"entry_index": 2, "frame": 1, "team": "h", "held": [(0, 5), (1, 6)]}]
        truth_of_stay = np.array([5, 6])
        out = empty_causes(chain, truth_of_stay, {0: 6, 1: 6, 2: 9})
        self.assertEqual([o["cause"] for o in out], [EMPTY_CAUSES[0], EMPTY_CAUSES[1], EMPTY_CAUSES[2]])

    def test_metrics_with_no_re_entries_and_unknown_rows(self) -> None:
        r = rows([1, 1, 2], [-1, -1, -1])
        self.assertEqual(cmx.idf1_parts(r)["labelled"], 0)
        self.assertEqual(cmx.switches(r)["switches"], 0)
        self.assertIsNone(cmx.first_swap_minutes(r))
        self.assertEqual(len(cmx.episodes(r)), 0)


@unittest.skipUnless(HAVE_DATA, "exports not available")
class OwnLabelTests(unittest.TestCase):
    """Leak tests on the first 12 minutes of 3812 with a model trained on 3813 (a short replay)."""

    @classmethod
    def setUpClass(cls) -> None:
        from app.reid import chained_final as F
        from app.reid.data import load_match
        from app.reid.entries import build_entries
        from app.reid.errors import build_caches

        caches, rebuild = build_caches([3813], log=lambda *_: None)
        cls.trained = F.train_models([3813], (42,), caches, rebuild, log=lambda *_: None)
        cls.built = build_entries(load_match(3812))
        cls.blocks = F.final_blocks()
        cls.last = int(cls.built.players.frame_index.min()) + 30 * 60 * 12
        cls.F = F

    def run_(self, obs, margin=math.inf, last=None):
        from app.reid.stage13 import decisions_and_inputs

        return decisions_and_inputs(obs, self.trained["models"][42], self.trained["setting"], self.blocks, margin,
                                    self.last if last is None else last)

    def assertSame(self, a, b) -> None:
        self.assertTrue(a[0].equals(b[0]), "decisions differ")
        self.assertTrue(a[1].equals(b[1]), "input rows differ")
        self.assertTrue(np.array_equal(a[2], b[2], equal_nan=True), "inputs differ")
        self.assertEqual(a[3], b[3], "label timelines differ")

    def test_empty_lists_never_reach_the_model(self) -> None:
        """Team IDs cut to the kick-off holders: many lists are empty. Replay, scoring, metrics, harness: no crash."""
        from app.reid.chain_metrics import pooled
        from app.reid.errors import roster_positions
        from app.reid.data import load_match
        from app.reid.stage13 import truncate

        obs = truncate(self.F.observe(self.built), self.last)
        held = set(obs.free.values())
        obs.team_ids = {t: tuple(i for i in ids if i in held) for t, ids in obs.team_ids.items()}
        seen, base = [], None

        def cost_fn(view):
            seen.append(min(len(c) for c in view.entries.candidates))
            return base(view)
        for margin in (math.inf, 50.0):
            chain = self.F.LabelChain(obs)
            base = self.F.label_cost_fn(self.trained["models"][42], self.trained["setting"], chain, self.blocks)
            result = chain.run_plus(cost_fn, self.F.ChainOptions(anchor_margin=margin) if math.isfinite(margin)
                                    else self.F.OFF)
            self.assertGreater(len(chain.empty_log), 0)
            summ = self.F.summary_of_run(obs, chain, result)
            self.assertEqual(len(summ["empty"]), len(chain.empty_log))
            unknown = summ["entries"][summ["entries"].predicted == -1]
            self.assertEqual(len(unknown), len(chain.empty_log))
            self.assertEqual(int(unknown.correct.sum()), 0)
            pooled([summ["metrics"]])
        self.assertGreaterEqual(min(seen), 1)                     # softmax / Hungarian never see an empty list
        h = inj.Harness(obs, self.built.players, roster_positions(load_match(3812)), self.trained["models"][42],
                        self.trained["setting"], self.blocks)
        t = h.starts()[0] if len(h.starts()) else None
        if t is not None:
            h.run(t, 0, "B_rand", 1, 50.0)
            h.run(t, 0, None, 1, 50.0)

    def test_free_labels_only_at_kickoff(self) -> None:
        obs = self.F.observe(self.built)
        kick = int(self.built.players.frame_index.min())
        p = self.built.players
        on = p[(p.frame_index == kick) & (p.in_synthetic_cam == 1)]
        self.assertEqual(sorted(obs.free.values()), sorted(on.app_player_id.astype(int)))
        self.assertEqual(sorted(obs.free.values()), sorted(on.real_id.astype(int)))
        chain = self.F.LabelChain(obs)
        self.assertEqual(chain.free_count, len(on))
        first_entries = obs.score[obs.score.kind == "first_entry"]
        self.assertGreater(len(first_entries), 0)
        predicted = set(zip(obs.built.entries.player_slot, obs.built.entries.frame_index))
        for r in first_entries.itertuples():                          # a starter's later first entry is predicted
            self.assertIn((r.key, r.start_frame), predicted)
        self.assertTrue((obs.built.players.real_id == -1).all())      # no identity reaches the replay

    def test_shuffled_identities_change_nothing(self) -> None:
        from app.reid.stage13 import shuffle_identities

        for margin in (math.inf, 50.0):
            self.assertSame(self.run_(self.F.observe(self.built), margin),
                            self.run_(self.F.observe(shuffle_identities(self.built)), margin))

    def test_shuffled_person_links_and_keys_change_nothing(self) -> None:
        from app.reid.stage13 import shuffle_person_links

        base = self.run_(self.F.observe(self.built), 50.0)
        self.assertSame(base, self.run_(self.F.observe(shuffle_person_links(self.built)), 50.0))
        self.assertSame(base, self.run_(self.F.observe(self.built, key_seed=5), 50.0))

    def test_off_camera_positions_unused(self) -> None:
        p = self.built.players.copy()
        off = p.in_synthetic_cam != 1
        p.loc[off, "x"] = np.float32(-999.0)
        p.loc[off, "y"] = np.float32(999.0)
        self.assertSame(self.run_(self.F.observe(self.built)), self.run_(self.F.observe(dc_replace(self.built,
                                                                                                    players=p))))

    def test_nothing_after_the_cut(self) -> None:
        short = self.last - 30 * 60 * 4
        a = self.run_(self.F.observe(self.built), last=short)
        b = self.run_(self.F.observe(self.built))
        keep = b[0].frame <= short - 5
        self.assertTrue(a[0][a[0].frame <= short - 5].reset_index(drop=True).equals(b[0][keep].reset_index(drop=True)))
        ka, kb = a[1].frame <= short - 5, b[1].frame <= short - 5
        self.assertTrue(np.array_equal(a[2][ka.to_numpy()], b[2][kb.to_numpy()], equal_nan=True))

    def test_candidate_order_shuffled(self) -> None:
        obs = self.F.observe(self.built)
        obs2 = self.F.observe(self.built)
        obs2.team_ids = {t: tuple(reversed(ids)) for t, ids in obs2.team_ids.items()}
        self.assertSame(self.run_(obs), self.run_(obs2))

    def test_true_identity_version_fails_the_shuffle(self) -> None:
        from app.reid.stage13 import r2_detects_leak

        last = int(self.built.players.frame_index.min()) + 30 * 60 * 4
        out = r2_detects_leak(self.built, self.trained["models"][42], self.trained["setting"], self.blocks, last)
        self.assertTrue(out["inputs_changed"])

    def test_harness_ignores_true_off_screen_positions(self) -> None:
        from app.reid.errors import roster_positions
        from app.reid.data import load_match

        pos = roster_positions(load_match(3812))
        h = inj.Harness(self.F.observe(self.built), self.built.players, pos, self.trained["models"][42],
                        self.trained["setting"], self.blocks)
        t = h.starts()[3]
        a = h.run(t, 3, "B_rand", 1, 50.0)
        h.true_pos = h.true_pos + 0.5                         # every true position moved; B_rand picks the same pair
        b = h.run(t, 3, "B_rand", 1, 50.0)
        for k in ("detected_s", "detected_z_s", "corrected_s", "corrected_z_s", "affected_ids", "left_before_caught"):
            self.assertEqual(a[k] if a[k] == a[k] else None, b[k] if b[k] == b[k] else None, k)

    def test_harness_injection_and_perfect_checker(self) -> None:
        from app.reid.errors import roster_positions
        from app.reid.data import load_match

        h = inj.Harness(self.F.observe(self.built), self.built.players, roster_positions(load_match(3812)),
                        self.trained["models"][42], self.trained["setting"], self.blocks)
        f = h.frame_at(h.starts()[0])
        new, preset, post, origin = h.split_state(f)
        screen = h.on_screen(new, post, origin, f)
        info = h.inject("A_rand", 0, 0, screen, f, h.obs.team_ids)
        a, b = list(info["changes"])
        self.assertEqual(info["changes"][a], info["affected"][b])              # a swap
        info = h.inject("B_near", 0, 0, screen, f, h.obs.team_ids)
        if info is not None:
            self.assertLessEqual(info["distance"], inj.NEAR_M)
            self.assertNotIn(info["ids"][1], {s[2] for s in screen})            # an off-screen name


@unittest.skipUnless(HAVE_DATA, "exports not available")
class EquivalenceTests(unittest.TestCase):
    def test_oracle_inputs_equal_stored_true_history_inputs(self) -> None:
        from app.reid import chained_final as F
        from app.reid import compare_models as cm
        from app.reid.errors import build_caches
        from app.reid.kalman import KalmanParams

        caches, rebuild = build_caches([3812], log=lambda *_: None)
        a = cm.final_arrays(caches, rebuild, [3812], KalmanParams(), lambda *_: None)[0]
        pairs = pd.DataFrame({"entry_index": a.entry_index, "candidate": a.candidate})
        b = rebuild(3812)
        r = F.equivalence(F.observe(b), b, a.X[F.FS], pairs, F.final_blocks())
        self.assertEqual(r["unexplained_pairs"], 0, r)
        self.assertEqual(r["unmatched_pairs_before_first_miss"], 0, r)
        self.assertGreater(r["pairs_identical"], 0.8 * r["pairs_compared"])


if __name__ == "__main__":
    unittest.main()
