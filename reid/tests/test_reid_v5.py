import json
import math
import os
import subprocess
import unittest
from pathlib import Path

from reid.tests.test_reid_v3 import running_match
from reid.tests.test_reid_v4 import P3
from reid.tests.test_reid_v44 import CFG, an_event, setup
from reid.v3.model import V3Candidate, v3_log_score
from reid.v44.model import Score44, centred, make_clue_fn, replay44, score_logs44
from reid.v45.model import GkAreas, train_gk_areas
from reid.v5.model import gk_filter, make_clue_fn5, replay5, segment_scores, train_zones, zone_clue

SP = Score44(0.5, 2.0, True, True, math.inf, 0.0)


def rankings(res):
    return [[s for s, _ in r.ranking] for r in res]


def zm_for(view, key, end=60, **kw):
    return train_zones(view, key, 4, end, grid=(3, 2), k=kw.pop("k", 3), min_n=kw.pop("min_n", 1), step=1, **kw)


class SwitchedOffIsV44Tests(unittest.TestCase):
    def test_both_parts_off_is_v44(self):
        m, view, key, teams, models, st, cm = setup()
        fn = make_clue_fn(st, cm, CFG, True)
        v44 = replay44(view, key, teams, {3}, 60, models, P3, fn, SP).results
        v5 = replay5(view, key, teams, {3}, 60, models, P3, make_clue_fn5(st, cm, CFG, None), SP, None).results
        self.assertEqual(rankings(v44), rankings(v5))

    def test_weight_zero_is_v3_like_v44(self):
        m, view, key, teams, models, st, cm = setup()
        zm = zm_for(view, key)
        a = replay44(view, key, teams, {3}, 60, models, P3, None, Score44()).results
        b = replay5(view, key, teams, {3}, 60, models, P3, make_clue_fn5(st, cm, CFG, zm), Score44(), None).results
        self.assertEqual(rankings(a), rankings(b))

    def test_gk_filter_with_huge_margin_is_v44(self):
        m, view, key, teams, models, st, cm = setup()
        fn = make_clue_fn(st, cm, CFG, True)
        gk = train_gk_areas(view, key, teams, {3}, 60, st)
        v44 = replay44(view, key, teams, {3}, 60, models, P3, fn, SP).results
        v5 = replay5(view, key, teams, {3}, 60, models, P3, fn, SP, gk, 1e9).results
        self.assertEqual(rankings(v44), rankings(v5))


class GoalkeeperFilterTests(unittest.TestCase):
    def cands(self):
        return [V3Candidate(0, "home", 1.0, (0, 0)), V3Candidate(1, "home", 1.0, (0, 0)), V3Candidate(2, "home", 1.0, (0, 0))]

    def test_removes_only_far_keepers(self):
        gk = GkAreas({0: (-52.0, -40.0, -10.0, 10.0)}, {0: 100}, 50)
        kept, removed = gk_filter(self.cands(), (0.0, 0.0), gk, 10.0)
        self.assertEqual(removed, [0])
        self.assertEqual([c.slot for c in kept], [1, 2])
        kept, removed = gk_filter(self.cands(), (-35.0, 0.0), gk, 10.0)  # 5 m outside the box: kept
        self.assertEqual(removed, [])
        self.assertEqual(len(kept), 3)

    def test_never_empties_the_list(self):
        gk = GkAreas({0: (-52.0, -40.0, -10.0, 10.0)}, {0: 100}, 50)
        kept, removed = gk_filter([V3Candidate(0, "home", 1.0, (0, 0))], (40.0, 0.0), gk, 5.0)
        self.assertEqual(len(kept), 1)
        self.assertEqual(removed, [])

    def test_no_bonus_for_a_near_keeper(self):
        """The filter only removes; kept candidates' scores are exactly V4.4's."""
        m, view, key, teams, models, st, cm = setup()
        ev = an_event(view, key, teams, models)
        gk = GkAreas({ev.candidates[0].slot: (ev.entry_xy[0] - 1, ev.entry_xy[0] + 1, ev.entry_xy[1] - 1, ev.entry_xy[1] + 1)}, {}, 0)
        kept, _ = gk_filter(ev.candidates, ev.entry_xy, gk, 5.0)
        self.assertEqual(len(kept), len(ev.candidates))


class ZoneClueTests(unittest.TestCase):
    def test_centring_and_one_gate(self):
        m, view, key, teams, models, st, cm = setup()
        zm = zm_for(view, key)
        res = replay44(view, key, teams, {3}, 60, models, P3, None, Score44()).results
        checked = 0
        for r in res:
            ev = r.event
            if len(ev.candidates) < 2:
                continue
            info = zone_clue(ev, st, zm, CFG)
            ls3 = {c.slot: v3_log_score(c, ev, models, P3) for c in ev.candidates}
            fav = max(ev.candidates, key=lambda c: (ls3[c.slot], -c.slot))
            out = score_logs44(ev, models, P3, info, SP)
            if fav.time_away(ev.t) < 5:
                self.assertEqual(out, ls3)  # one gate: nobody gets a push
            cen = centred(info.clue, info.has)
            if cen:
                self.assertAlmostEqual(sum(cen.values()), 0.0)  # only differences count
            # adding the same number to every clue changes nothing
            info.clue = {k: v + 3.0 for k, v in info.clue.items()}
            out2 = score_logs44(ev, models, P3, info, SP)
            for s in out:
                self.assertAlmostEqual(out[s], out2[s])
            checked += 1
        self.assertGreater(checked, 0)

    def test_a_voter_only_points_above_lift_one(self):
        m, view, key, teams, models, st, cm = setup()
        zm = zm_for(view, key)
        res = replay44(view, key, teams, {3}, 60, models, P3, None, Score44()).results
        for r in res:
            info = zone_clue(r.event, st, zm, CFG)
            for p in info.points:
                if p is None:
                    continue
                best = max(v["lift"] for v in info.voters if v["cand"] == p)
                self.assertGreater(best, 1.0)

    def test_only_on_screen_partners_vote(self):
        m, view, key, teams, models, st, cm = setup()
        zm = zm_for(view, key)
        ev = an_event(view, key, teams, models)
        on = {p for p, _, _ in ev.partners}
        info = zone_clue(ev, st, zm, CFG)
        self.assertTrue(all(v["voter"] in on for v in info.voters))
        ev.partners = ()  # nobody on screen: no evidence for or against anyone
        info = zone_clue(ev, st, zm, CFG)
        self.assertEqual(set(info.clue.values()), {0.0})
        self.assertEqual(info.has, set())

    def test_zone_partners_use_only_training_frames(self):
        a, b = running_match(), running_match()
        b.positions[:, 60:, :] = 25.0
        out = []
        for mm in (a, b):
            m, view, key, teams, models, st, cm = setup(mm)
            zm = zm_for(view, key)
            self.assertLess(zm.last_frame, 60)
            out.append(zm.partners)
        self.assertEqual(out[0], out[1])

    def test_falls_back_to_structural_partners(self):
        m, view, key, teams, models, st, cm = setup()
        zm = zm_for(view, key, min_n=1e9)  # nobody has enough data anywhere
        self.assertEqual(zm.partners, {})
        ev = an_event(view, key, teams, models)
        info = zone_clue(ev, st, zm, CFG)
        self.assertTrue(all(v["source"] == "structural" and st.is_partner(v["cand"], v["voter"]) for v in info.voters))


class SegmentTests(unittest.TestCase):
    def test_names_reset_to_truth_at_each_segment(self):
        m, view, key, teams, models, st, cm = setup()
        fn = make_clue_fn(st, cm, CFG, True)
        import reid.v5.model as M5
        old, M5.MIN_SEGMENT_S = M5.MIN_SEGMENT_S, 0.5
        log = replay5(view, key, teams, {3}, 60, models, P3, fn, SP, None, mode="segments", segment_s=1.0, sample_every=1)
        self.assertGreater(len(log.segments), 1)
        first = {}
        for t, sg, n, k in log.identity:
            first.setdefault(sg, (n, k))
        for sg, (n, k) in first.items():  # the first sample of every segment: everyone named right
            self.assertEqual(n, k, sg)
        sc = segment_scores(log)
        self.assertLessEqual(len(sc), len(log.segments))
        self.assertGreater(len(sc), 0)
        M5.MIN_SEGMENT_S = old

    def test_independent_mode_unchanged_by_segments_code(self):
        m, view, key, teams, models, st, cm = setup()
        fn = make_clue_fn(st, cm, CFG, True)
        a = replay5(view, key, teams, {3}, 60, models, P3, fn, SP, None).results
        b = replay44(view, key, teams, {3}, 60, models, P3, fn, SP).results
        self.assertEqual(rankings(a), rankings(b))


EXPORT = Path("D:/ball-in-view/exports/3812") if not Path("exports/3812/arrays.npz").exists() else Path("exports/3812")


@unittest.skipUnless((EXPORT / "arrays.npz").exists() and os.environ.get("REID_SLOW"), "set REID_SLOW=1; needs the fixed-camera export")
class EarlierVersionsUnchangedTests(unittest.TestCase):
    def test_v44_still_89(self):
        s = json.loads(Path("reid/results/v5_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(s["test"]["all"]["v44"]["top1"], 89.0)
        s44 = json.loads(Path("reid/results/v4_4_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(s44["test"]["all"]["v44"]["top1"], 89.0)

    def test_v1_to_v45_files_unchanged(self):
        out = subprocess.run(["git", "diff", "--name-only", "zeyad/reid-v4-5", "--", "reid/results", "reid/plots", "reid/v2", "reid/v3",
                              "reid/v4", "reid/v41", "reid/v42", "reid/v43", "reid/v44", "reid/v45", "reid/model.py", "reid/data.py"],
                             capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual([p for p in out if "v5" not in p], [])


if __name__ == "__main__":
    unittest.main()
