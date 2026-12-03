import json
import math
import os
import subprocess
import unittest
from pathlib import Path

import numpy as np

from reid.tests.test_reid_v3 import running_match
from reid.tests.test_reid_v4 import P3
from reid.tests.test_reid_v44 import CFG, setup
from reid.v44.model import Score44, make_clue_fn, train_slots
from reid.v45.model import train_gk_areas
from reid.v5.model import replay5
from reid.recheck.engine import EVIDENCE, Ctx, Engine, Method, run_segments
from reid.recheck.learn import learn
from reid.recheck.trials import inject, prepare, run_trial

SP = Score44(0.5, 2.0, True, True, math.inf, 0.0)
ALL = Method("t", w=tuple((k, 1.0) for k in EVIDENCE), r1=True, W=1.0, m1=0.0, r2=True, K=1.0, L=2.0, m2=0.0, r3=True, tie=10.0, W3=2.0, m3=0.0, e8_min=0.5)


def tiny(m=None):
    m, view, key, teams, models, st, cm = setup(m)
    sm = train_slots(view, key, teams, {3}, 60, st)
    gka = train_gk_areas(view, key, teams, {3}, 60, st)
    L = learn(view, key, teams, {3}, 60, models, P3, cm, CFG, st, sm, gka)
    ctx = Ctx(view, key, teams, {3}, models, P3, SP, make_clue_fn(st, cm, CFG, True), L, bool(view.team_known), tuple(sorted(set(teams))))
    ctx.start, ctx.end = 60, view.n_frames
    return m, ctx


def names_at_entries(eng):
    return [(e["track"], e["entry"]) for e in eng.entries]


class BaseTests(unittest.TestCase):
    def test_r0_is_base_chained(self):
        """R0 inside one long segment = V4.4 + goalkeeper filter, chained (reid/v5 replay5)."""
        m, ctx = tiny()
        eng, b = run_segments(ctx, Method("R0"), 60, ctx.end, seg_s=1e6, min_seg_s=0.0)
        log = replay5(ctx.view, ctx.key, ctx.slot_teams, {3}, 60, ctx.models, P3, ctx.clue_fn, SP, ctx.L.gk, 10.0, mode="chained")
        want = [(r.event.track, r.ranking[0][0]) for r in log.results if r.event.t >= b[0][0]]
        self.assertEqual(names_at_entries(eng), want)
        self.assertEqual(eng.changes, [])


class PastOnlyTests(unittest.TestCase):
    def test_no_future_frames(self):
        """Changing every position after frame 80 must not change any name or re-check up to frame 80."""
        a, b = running_match(), running_match()
        b.positions[:, 81:, :] = 30.0
        out = []
        for mm in (a, b):
            m, ctx = tiny(mm)
            t80 = float(ctx.view.time_s[80])
            eng, _ = run_segments(ctx, ALL, 60, ctx.end, seg_s=1e6, min_seg_s=0.0)
            out.append(([e for e in eng.changes if e[0] <= t80], [(e["track"], e["entry"]) for e in eng.entries if e["t"] <= t80],
                        [x for x in eng.identity if x[0] <= t80]))
        self.assertEqual(out[0], out[1])

    def test_learned_from_training_only(self):
        a, b = running_match(), running_match()
        b.positions[:, 60:, :] = 25.0
        L = []
        for mm in (a, b):
            m, ctx = tiny(mm)
            self.assertLess(ctx.L.last_frame, 60)
            L.append(ctx.L)
        np.testing.assert_array_equal(L[0].fp_mean, L[1].fp_mean)
        for o in L[0].ZP:
            np.testing.assert_array_equal(L[0].ZP[o], L[1].ZP[o])


class ResetAndTrialTests(unittest.TestCase):
    def test_segment_resets_to_truth(self):
        m, ctx = tiny()
        eng, b = run_segments(ctx, ALL, 60, ctx.end, seg_s=1.0, min_seg_s=0.0)
        self.assertGreater(len(b), 1)
        for t0, _ in b:
            first = [x for x in eng.identity if x[0] >= t0][:1]
            if first and first[0][0] - t0 < 0.6:
                self.assertEqual(first[0][1], first[0][2])  # everyone named right just after a reset

    def test_trials_start_from_truth_and_inject_one_error(self):
        m, ctx = tiny()
        starts = prepare(ctx, 60, ctx.end, every=0.5, warm=0.5, length=0.2)
        self.assertTrue(starts)
        for s in starts:
            for tr, n in s.core.cs.active.items():
                self.assertEqual(n, s.core.info[tr].truth)
        s = starts[0]
        eng = Engine(ctx, Method("R0"))
        import copy
        eng.core = copy.deepcopy(s.core)
        before = dict(eng.cs.active)
        got = inject(eng, "A_rand", 0, m.positions, ctx.view.frame_index, s.f_warm, 0)
        if got is not None:
            changed = [tr for tr in before if before[tr] != eng.cs.active[tr]]
            self.assertEqual(len(changed), 2)  # a swap: two names exchanged
            a, b = changed
            self.assertEqual((before[a], before[b]), (eng.cs.active[b], eng.cs.active[a]))
        r = run_trial(ctx, Method("R0"), s, None, 0, m.positions)
        self.assertEqual(r["cond"], "control")


class MethodAndEvidenceTests(unittest.TestCase):
    def test_each_method_runs(self):
        m, ctx = tiny()
        for meth in (Method("R0"), Method("R1", r1=True, W=1.0), Method("R2", r1=True, W=1.0, r2=True, K=1.0, L=2.0),
                     Method("R3", r1=True, r2=True, r3=True, tie=10.0, W3=2.0, K=1.0, L=2.0), ALL):
            eng, b = run_segments(ctx, meth, 60, ctx.end, seg_s=1e6, min_seg_s=0.0)
            self.assertTrue(eng.identity)
            for c in eng.changes:
                self.assertIn(c[5], {"R1", "R2", "R3"})
            names = [n for n in eng.cs.active.values() if n is not None]
            self.assertEqual(len(names), len(set(names)))  # never two players with one name

    def test_each_evidence_gives_values(self):
        m, ctx = tiny()
        seen = set()
        for end in (70, 75, 80, 85, 90, 95, ctx.end):
            eng, _ = run_segments(ctx, ALL, 60, end, seg_s=1e6, min_seg_s=0.0)
            for tr, inf in eng.core.info.items():
                if not inf.snaps or tr not in eng.cs.active:
                    continue
                t1 = inf.snaps[-1][0]
                names = list(range(ctx.L.n_slots))
                for which, entry in (("entry", True), ("mid", False)):
                    sc = eng.scores(tr, names, inf.t_in, t1, eng.allowed(which), entry=entry)
                    for s_, (tot, parts) in sc.items():
                        seen |= set(parts)
                        self.assertAlmostEqual(tot, sum(dict(ALL.w)[k] * v for k, v in parts.items()))
        self.assertIn("e2", seen)
        # E8 on synthetic samples (the tiny match's stays are too short for a movement window)
        tr = next(iter(eng.core.info))
        inf = eng.core.info[tr]
        inf.samples.clear()
        for i in range(12):
            inf.samples.append((10.0 + 0.5 * i, 2.0 * i, 0.3 * (i % 3)))
        sc = eng.scores(tr, list(range(ctx.L.n_slots)), 10.0, 16.0, {"e8"})
        self.assertTrue(all("e8" in parts for _, parts in sc.values()))

    def test_centred_evidence_sums_to_zero(self):
        m, ctx = tiny()
        eng, _ = run_segments(ctx, ALL, 60, 75, seg_s=1e6, min_seg_s=0.0)
        for tr, inf in eng.core.info.items():
            if inf.snaps and tr in eng.cs.active:
                sc = eng.scores(tr, list(range(ctx.L.n_slots)), inf.t_in, inf.snaps[-1][0], eng.allowed("mid"))
                for k in {k for _, p in sc.values() for k in p}:
                    vals = [p[k] for _, p in sc.values() if k in p]
                    self.assertAlmostEqual(sum(vals), 0.0, places=6)

    def test_ablation_masks(self):
        self.assertEqual({k for k, v in ALL.__class__(w=ALL.w, only=("e2",)).weights.items() if v}, {"e2"})
        self.assertNotIn("e3", {k for k, v in ALL.__class__(w=ALL.w, drop=("e3",)).weights.items() if v})


EXPORT = Path("D:/ball-in-view/exports/3812") if not Path("exports/3812/arrays.npz").exists() else Path("exports/3812")


@unittest.skipUnless((EXPORT / "arrays.npz").exists() and os.environ.get("REID_SLOW"), "set REID_SLOW=1; needs the fixed-camera export")
class EarlierVersionsUnchangedTests(unittest.TestCase):
    def test_base_is_89_4(self):
        s = json.loads(Path("reid/results/recheck_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(s["base_check"]["independent_top1"], 89.4)

    def test_v1_to_v5_files_unchanged(self):
        out = subprocess.run(["git", "diff", "--name-only", "zeyad/reid-v5", "--", "reid/results", "reid/plots", "reid/v2", "reid/v3", "reid/v4",
                              "reid/v41", "reid/v42", "reid/v43", "reid/v44", "reid/v45", "reid/v5", "reid/model.py", "reid/data.py"],
                             capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual([p for p in out if "recheck" not in p], [])


if __name__ == "__main__":
    unittest.main()
