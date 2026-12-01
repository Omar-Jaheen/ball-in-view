import json
import math
import unittest
from pathlib import Path

import numpy as np

from reid.data import build_view
from reid.model import Grid, train_heatmaps
from reid.tests.test_reid_v3 import running_match
from reid.tests.test_reid_v4 import P3
from reid.v3.replay import collect_groups, score_groups
from reid.v41.core import GateParams, agreement, gated_u, replay_clue
from reid.v42.company import Clue42Cfg, clue42, train_company
from reid.v43.clue import Clue43Cfg, clue43
from reid.v43.structure import learn_structure, pair_stats

C42 = Clue42Cfg((3, 2), 20.0, 10.0, 1.0, True)


def setup(m=None):
    m = m or running_match()
    view, key = build_view(m)
    teams = [s.team for s in m.slots]
    models = {("abs", 5.0): train_heatmaps(view, key, 4, 60, Grid(5))}
    st = learn_structure(view, key, teams, {3}, 60)
    cm = train_company(view, key, 4, 60, grids=((3, 2),), radii=(20.0,), step=1)[((3, 2), 20.0)]
    return m, view, key, teams, models, st, cm


class V43BasicsTests(unittest.TestCase):
    def test_u_zero_gives_v3(self):
        m, view, key, teams, models, st, cm = setup()
        v3 = score_groups(collect_groups(view, key, teams, {3}, 60), models, P3)
        res = replay_clue(view, key, teams, {3}, 60, models, P3, lambda ev: clue43(ev, st, cm, Clue43Cfg("structural", 40.0, 1, 1, 0.5, 2, True, C42)), GateParams(0.0)).results
        self.assertEqual([[s for s, _ in a.ranking] for a in v3], [[s for s, _ in b.ranking] for b in res])

    def test_time_gate_and_agreement(self):
        self.assertEqual(gated_u(4.9, 2.0, 5.0), 0.0)
        self.assertAlmostEqual(gated_u(10.0, 2.0, 5.0), 1.0)
        self.assertEqual(agreement([1, 1, 1]), 1.0)
        self.assertEqual(agreement([1, 1, 2]), 0.5)
        self.assertEqual(agreement([1, 2, None]), 0.0)

    def test_crowd_factor_one_is_v42(self):
        m, view, key, teams, models, st, cm = setup()
        res = replay_clue(view, key, teams, {3}, 60, models, P3, None, GateParams(0.0)).results
        n = 0
        for r in res:
            ev = r.event
            if len(ev.candidates) < 2:
                continue
            a = clue42(ev, cm, C42)
            b = clue43(ev, st, cm, Clue43Cfg("nearest", 30.0, 1, 0, 1.0, math.inf, True, C42))
            self.assertEqual(a.points, b.points)
            for k in a.clue:
                self.assertAlmostEqual(a.clue[k], b.clue[k])
            n += 1
        self.assertGreater(n, 0)

    def test_crowd_factor_scales_the_clue(self):
        m, view, key, teams, models, st, cm = setup()
        res = replay_clue(view, key, teams, {3}, 60, models, P3, None, GateParams(0.0)).results
        ev = next(r.event for r in res if len(r.event.candidates) >= 2 and r.event.partners)
        base = clue43(ev, st, cm, Clue43Cfg("nearest", 30.0, 1, 0, 1.0, math.inf, False, C42))
        half = clue43(ev, st, cm, Clue43Cfg("nearest", 30.0, 1, 0, 0.5, 0, False, C42))  # crowd_n = 0: always crowded
        for k in base.clue:
            self.assertAlmostEqual(half.clue[k], 0.5 * base.clue[k])

    def test_only_structural_partners_vote(self):
        m, view, key, teams, models, st, cm = setup()
        res = replay_clue(view, key, teams, {3}, 60, models, P3, None, GateParams(0.0)).results
        n = 0
        for r in res:
            ev = r.event
            if len(ev.candidates) < 2:
                continue
            info = clue43(ev, st, cm, Clue43Cfg("structural", 100.0, 1, 1, 1.0, math.inf, True, C42))
            for row in info.voters:
                self.assertIn(row["voter"], st.all_partners[row["cand"]])
                n += 1
        self.assertGreaterEqual(n, 0)


class StructureDataTests(unittest.TestCase):
    def test_roles_and_pairs_use_only_past_frames(self):
        a, b = running_match(), running_match()
        b.positions[:, 60:, :] = 25.0
        b.in_cam[:, 60:] = 1 - b.in_cam[:, 60:]
        _, va, ka, teams, _, sa, _ = setup(a)
        _, vb, kb, _, _, sb, _ = setup(b)
        self.assertEqual([(r.line, r.lane, r.gk) for r in sa.roles], [(r.line, r.lane, r.gk) for r in sb.roles])
        np.testing.assert_array_equal(sa.pairs.together, sb.pairs.together)
        np.testing.assert_array_equal(sa.pairs.left, sb.pairs.left)
        self.assertEqual(sa.partners, sb.partners)

    def test_pairs_count_only_on_camera_frames(self):
        m = running_match()
        view, key = build_view(m)
        ps = pair_stats(view, key, 4, 60, step=1)
        on = m.in_cam[:, :60] == 1
        for x in range(4):
            self.assertEqual(ps.seen[x], on[x].sum())
            for p in range(4):
                if p != x:
                    self.assertEqual(ps.together[x, p], np.sum(on[x] & on[p]))


V42_SUMMARY = Path("reid/results/v4_1_2_summary.json")


@unittest.skipUnless(Path("exports/3812/arrays.npz").exists() and V42_SUMMARY.exists(), "needs the fixed-camera export")
class V1ToV42UnchangedTests(unittest.TestCase):
    def test_v3_and_v42_numbers(self):
        from reid.data import load_export, split_frame
        from reid.v2.evaluate import acc, pct
        from reid.v41.evaluate import saved_params
        from reid.v3.replay import train_models
        from reid.v43.evaluate import v42_settings

        s = json.loads(V42_SUMMARY.read_text(encoding="utf-8"))["test"]["all"]
        _, p3, _ = saved_params()
        c42, g42 = v42_settings()
        m = load_export("exports/3812")
        view, key = build_view(m)
        teams = [x.team for x in m.slots]
        gk = {x.slot for x in m.slots if x.position == "GK"}
        split = split_frame(m.n_frames)
        models = train_models(view, key, teams, gk, split, {(p3.variant, p3.cell)})
        cm = train_company(view, key, m.n_slots, split, grids=(c42.grid,), radii=(c42.radius,))[(c42.grid, c42.radius)]
        v3 = replay_clue(view, key, teams, gk, split, models, p3, None, GateParams(0.0)).results
        v42 = replay_clue(view, key, teams, gk, split, models, p3, lambda ev: clue42(ev, cm, c42), g42).results
        self.assertEqual(pct(acc(v3, 1)), s["v3"]["top1"])
        self.assertEqual(pct(acc(v42, 1)), s["v42"]["top1"])


if __name__ == "__main__":
    unittest.main()
