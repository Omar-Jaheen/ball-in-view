import json
import os
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reid.tests.test_reid_recheck import tiny
from reid.tests.test_reid_v3 import running_match
from reid.detector.cache import SCORED
from reid.detector.detect import Config, raw_flags, team_scores
from reid.detector2 import detect2
from reid.detector2.cache2 import build2
from reid.detector2.detect2 import Config2, raw_flags2, team_scores2
from reid.detector2.formation import Formation, learn_formation


def setup(mm=None):
    m, ctx = tiny(mm)
    ctx.part = "tiny"
    F = learn_formation(ctx.view, ctx.key, ctx.slot_teams, {3}, 60)
    detect2.set_formation(F, (0.7, 0.8, 0.9))
    return m, ctx, F, build2(ctx, F, log=lambda *_: None)


class LearningTests(unittest.TestCase):
    def test_order_learned_from_training_only(self):
        a, b = running_match(), running_match()
        b.positions[:, 60:, :] = 25.0
        Fs = []
        for mm in (a, b):
            m, ctx = tiny(mm)
            Fs.append(learn_formation(ctx.view, ctx.key, ctx.slot_teams, {3}, 60))
        for k in ("p_left", "p_ahead", "together", "fwd", "left", "line", "lane"):
            np.testing.assert_array_equal(getattr(Fs[0], k), getattr(Fs[1], k))

    def test_no_future_frames(self):
        a, b = running_match(), running_match()
        b.positions[:, 81:, :] = 30.0
        res = []
        for mm in (a, b):
            m, ctx, F, C = setup(mm)
            t80 = float(ctx.view.time_s[80])
            res.append([(c.t, {t: (tc.trs, tc.E10a[3.0].round(9).tolist(), tc.O_left[3.0].round(9).tolist(), tc.O_cnt[3.0].tolist())
                               for t, tc in c.teams.items()}) for c in C if c.t <= t80])
        self.assertTrue(res[0])
        self.assertEqual(res[0], res[1])

    def test_stable_pair_filter(self):
        S = 3
        tog = np.full((S, S), 100.0)
        tog[0, 2] = tog[2, 0] = 10.0  # too few frames together
        pl = np.array([[0.5, 0.85, 0.95], [0.15, 0.5, 0.75], [0.05, 0.25, 0.5]])
        F = Formation(["a", "a", "a"], {"a": 1}, np.zeros(S), np.zeros(S), np.zeros(S), np.zeros(S), {}, {}, pl, np.full((S, S), 0.5), tog, 60)
        El, Ea = F.expected(0.8)
        self.assertEqual(El[0, 1], 1.0)  # 85 % >= 80 %: stable, left
        self.assertEqual(El[1, 0], -1.0)  # 15 % <= 20 %: stable, right
        self.assertEqual(El[1, 2], 0.0)  # 75 %: not stable at 80 %
        self.assertEqual(El[0, 2], 0.0)  # stable share but too few frames
        self.assertEqual(F.expected(0.7)[0][1, 2], 1.0)  # stable at 70 %
        self.assertTrue((Ea == 0).all())


class E10Tests(unittest.TestCase):
    def test_e10_flags_a_swapped_pair(self):
        """Two teammates: name 0 is always LEFT of name 1 in training. On screen, player 0 (really name 0) stays left of player 1,
        but their names are swapped -> the swap check with E10 flags both and proposes the swap back."""
        El = np.array([[0.0, 1.0], [-1.0, 0.0]])
        detect2.EXP.clear()
        detect2.EXP[0.8] = (El, np.zeros((2, 2)))
        L = 3.0
        tc = SimpleNamespace(names=[0, 1], O_left={L: np.array([[0.5, 1.0], [0.0, 0.5]])}, O_ahead={L: np.full((2, 2), 0.5)},
                             O_cnt={L: np.full((2, 2), 18.0)}, P={L: np.zeros((2, 2, len(SCORED)))}, imp={L: np.zeros((2, 2), bool)},
                             E10a={L: np.zeros((2, 2))}, truth=np.array([0, 1]))
        cur = np.array([1, 0])  # swapped
        for meth in ("D2", "D3"):
            cfg = Config2(meth, L, 0.5, 1, tuple((k, 0.0) for k in ("e2", "e3", "e4", "e6", "e7", "e8", "e9")), 1.0, 0.8)
            S = team_scores2(tc, cfg, cur)
            raw = raw_flags2(S, cur, cfg, tc)
            self.assertEqual(raw.tolist(), [0, 1], meth)  # both flagged, the true names proposed
            # with the true names nobody is flagged
            S0 = team_scores2(tc, cfg, tc.truth)
            self.assertTrue((raw_flags2(S0, tc.truth, cfg, tc) < 0).all(), meth)

    def test_without_e10_it_is_the_old_detector(self):
        m, ctx, F, C = setup()
        for meth in ("D1", "D2", "D3"):
            new = Config2(meth, 3.0, 1.0, 1, (("e2", 1.0), ("e3", 0.0), ("e4", 0.0), ("e6", 2.0), ("e7", 1.0), ("e8", 0.0), ("e9", 0.0)), 0.0)
            old = Config(meth, 3.0, 1.0, 1, (("e2", 1.0), ("e3", 0.0), ("e4", 0.0), ("e6", 2.0), ("e7", 1.0), ("e8", 0.0), ("e9", 0.0)))
            for c in C:
                for tc in c.teams.values():
                    a = raw_flags2(team_scores2(tc, new, tc.truth), tc.truth, new, tc)
                    b = raw_flags(team_scores(tc, old), tc.truth, old)
                    self.assertEqual(a.tolist(), b.tolist())


EXPORT = Path("D:/ball-in-view/exports/3812") if not Path("exports/3812/arrays.npz").exists() else Path("exports/3812")


@unittest.skipUnless((EXPORT / "arrays.npz").exists() and os.environ.get("REID_SLOW"), "set REID_SLOW=1; needs the fixed-camera export")
class EarlierFilesUnchangedTests(unittest.TestCase):
    def test_earlier_files_unchanged(self):
        out = subprocess.run(["git", "diff", "--name-only", "zeyad/reid-detector", "--", "reid/results", "reid/plots", "reid/v2", "reid/v3", "reid/v4",
                              "reid/v41", "reid/v42", "reid/v43", "reid/v44", "reid/v45", "reid/v5", "reid/recheck", "reid/detector", "reid/model.py",
                              "reid/data.py", "reid/REPORT_RECHECK.md", "reid/REPORT_DETECTOR.md"], capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual([p for p in out if "detector2" not in p], [])

    def test_d3_old_reproduces_the_detector(self):
        s1 = json.loads(Path("reid/results/detector_summary.json").read_text(encoding="utf-8"))
        s2 = json.loads(Path("reid/results/detector2_summary.json").read_text(encoding="utf-8"))
        for c in ("A_near", "A_rand", "B_near", "B_rand"):
            self.assertEqual(s1["test"]["D3"][c]["detected_10s"], s2["test"]["D3-old"][c]["detected_10s"])


if __name__ == "__main__":
    unittest.main()
