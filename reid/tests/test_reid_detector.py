import json
import os
import subprocess
import unittest
from pathlib import Path

import numpy as np

from reid.tests.test_reid_recheck import tiny
from reid.tests.test_reid_v3 import running_match
from reid.detector.cache import build
from reid.detector.detect import CONDS, Config, choose, control, raw_flags, run_trial, team_scores


def checks_for(mm=None):
    m, ctx = tiny(mm)
    ctx.part = "tiny"
    return m, ctx, build(ctx, log=lambda *_: None)


def first_error(checks, cond):
    for si in range(len(checks) - 1):
        err = choose(checks[si], cond, 0, si)
        if err is not None:
            return si, err
    return None, None


class CacheTests(unittest.TestCase):
    def test_no_future_frames(self):
        """Changing every position after frame 80 must not change any check at or before frame 80."""
        a, b = running_match(), running_match()
        b.positions[:, 81:, :] = 30.0
        res = []
        for mm in (a, b):
            m, ctx, C = checks_for(mm)
            t80 = float(ctx.view.time_s[80])
            res.append([(c.t, {t: (tc.trs, tc.P[3.0].round(9).tolist()) for t, tc in c.teams.items()}) for c in C if c.t <= t80])
        self.assertTrue(res[0])
        self.assertEqual(res[0], res[1])

    def test_names_are_true_in_the_cache(self):
        m, ctx, C = checks_for()
        for c in C:
            for tc in c.teams.values():
                for tr, ti in zip(tc.trs, tc.truth):
                    self.assertEqual(tc.names[ti], ctx.key.slot_of(tr))


class TrialTests(unittest.TestCase):
    def test_only_the_injected_names_are_wrong(self):
        m, ctx, C = checks_for()
        for cond in ("A_rand", "B_rand"):
            si, err = first_error(C, cond)
            if err is None:
                continue
            _, raw = control(C, Config("D1", 3.0, 1.0))
            r = run_trial(C, raw, Config("D1", 3.0, 1.0), si, err, detail=True)
            for st in r["trace"]:
                wrong = [tr for tr, cu, tt in zip(st["trs"], st["cur"], st["truth"]) if cu != tt]
                self.assertEqual(sorted(wrong), sorted(err["aff"]))  # exactly the affected players
                self.assertEqual(len(wrong), 2 if err["kind"] == "A" else 1)

    def test_trials_are_independent(self):
        m, ctx, C = checks_for()
        cfg = Config("D3", 3.0, 1.0)
        _, raw = control(C, cfg)
        si, err = first_error(C, "A_rand")
        if err is None:
            self.skipTest("no pair in the tiny match")
        alone = run_trial(C, raw, cfg, si, err)
        for s2 in range(len(C) - 1):  # running other trials first changes nothing
            e2 = choose(C[s2], "B_rand", 1, s2)
            if e2 is not None:
                run_trial(C, raw, cfg, s2, e2)
        again = run_trial(C, raw, cfg, si, err)
        self.assertEqual(alone, again)

    def test_false_alarms_only_on_correct_names(self):
        """A flag on the wrong-named player is never counted as a false alarm; with margin -inf everyone is flagged."""
        m, ctx, C = checks_for()
        cfg = Config("D1", 3.0, -1e9)
        _, raw = control(C, cfg)
        si, err = first_error(C, "A_rand")
        if err is None:
            self.skipTest("no pair in the tiny match")
        r = run_trial(C, raw, cfg, si, err, detail=True)
        n_correct = 0
        for k, st in enumerate(r["trace"]):
            if k >= 1:  # flags are confirmed from the 2nd check
                n_correct = max(n_correct, sum(1 for tr, p in st["conf"].items() if tr not in err["aff"] and p >= 0))
        self.assertLessEqual(r["fp"], n_correct * len(r["trace"]))
        onsets, _ = control(C, cfg)
        for ci, tr in onsets:  # control onsets are on players whose names are all true
            self.assertIn(tr, [t for tc in C[ci].teams.values() for t in tc.trs])


class MethodTests(unittest.TestCase):
    def test_each_method(self):
        m, ctx, C = checks_for()
        c = next(c for c in C if any(len(tc.trs) >= 2 for tc in c.teams.values()))
        tc = next(tc for tc in c.teams.values() if len(tc.trs) >= 2)
        cur = tc.truth.copy()
        cur[[0, 1]] = cur[[1, 0]]  # a swap
        for meth in ("D1", "D2", "D3", "D4"):
            cfg = Config(meth, 3.0, -1e9, N=2)
            S = team_scores(tc, cfg)
            raw = raw_flags(S, cur, cfg)
            self.assertEqual(len(raw), len(tc.trs))
            self.assertTrue((raw[:2] >= 0).all(), meth)  # with no margin both swapped players are flagged
        # with an enormous margin nobody is flagged
        for meth in ("D1", "D2", "D3"):
            cfg = Config(meth, 3.0, 1e12)
            self.assertTrue((raw_flags(team_scores(tc, cfg), cur, cfg) < 0).all(), meth)

    def test_d2_proposes_the_swap(self):
        tc_S = np.array([[0.0, 5.0], [5.0, 0.0]])  # each player fits the other's name
        raw = raw_flags(tc_S, np.array([0, 1]), Config("D2", 3.0, 1.0))
        self.assertEqual(raw.tolist(), [1, 0])


EXPORT = Path("D:/ball-in-view/exports/3812") if not Path("exports/3812/arrays.npz").exists() else Path("exports/3812")


@unittest.skipUnless((EXPORT / "arrays.npz").exists() and os.environ.get("REID_SLOW"), "set REID_SLOW=1; needs the fixed-camera export")
class EarlierFilesUnchangedTests(unittest.TestCase):
    def test_v1_to_v5_and_run_b_unchanged(self):
        out = subprocess.run(["git", "diff", "--name-only", "zeyad/reid-recheck", "--", "reid/results", "reid/plots", "reid/v2", "reid/v3", "reid/v4",
                              "reid/v41", "reid/v42", "reid/v43", "reid/v44", "reid/v45", "reid/v5", "reid/recheck", "reid/model.py", "reid/data.py",
                              "reid/REPORT_RECHECK.md"], capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual([p for p in out if "detector" not in p], [])

    def test_results_exist(self):
        s = json.loads(Path("reid/results/detector_summary.json").read_text(encoding="utf-8"))
        self.assertIn(s["best_on_validation"], ("D1", "D2", "D3", "D4"))
        for c in CONDS:
            self.assertIn(c, s["test"][s["best_on_validation"]])


if __name__ == "__main__":
    unittest.main()
