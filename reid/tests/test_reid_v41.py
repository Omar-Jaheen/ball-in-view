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
from reid.v4.partner import MIN_TOGETHER, train_partners
from reid.v41.clue import Clue41Cfg, clue41
from reid.v41.core import ClueInfo, GateParams, agreement, gated_u, replay_clue, score_logs
from reid.v42.company import Clue42Cfg, clue42, train_company


def setup(m=None):
    m = m or running_match()
    view, key = build_view(m)
    teams = [s.team for s in m.slots]
    models = {("abs", 5.0): train_heatmaps(view, key, 4, 60, Grid(5))}
    return m, view, key, teams, models


class UZeroIsV3Tests(unittest.TestCase):
    def test_both_versions_with_u_zero_give_v3(self):
        m, view, key, teams, models = setup()
        pm = train_partners(view, key, teams, 60, 5.0, step=1)
        cms = train_company(view, key, 4, 60, grids=((3, 2),), radii=(20.0,), step=1)
        v3 = score_groups(collect_groups(view, key, teams, {3}, 60), models, P3)
        for fn in (lambda ev: clue41(ev, pm, Clue41Cfg()), lambda ev: clue42(ev, cms[((3, 2), 20.0)], Clue42Cfg((3, 2), 20.0, 10.0, 1.0))):
            res = replay_clue(view, key, teams, {3}, 60, models, P3, fn, GateParams(0.0, 15.0)).results
            self.assertGreater(len(res), 0)
            self.assertEqual([r.event.track for r in v3], [r.event.track for r in res])
            for a, b in zip(v3, res):
                self.assertEqual([s for s, _ in a.ranking], [s for s, _ in b.ranking])
                for (_, qa), (_, qb) in zip(a.ranking, b.ranking):
                    self.assertAlmostEqual(qa, qb)


class TimeGateTests(unittest.TestCase):
    def test_gate(self):
        self.assertEqual(gated_u(4.99, 1.0, 5.0), 0.0)
        self.assertEqual(gated_u(5.0, 1.0, 5.0), 0.0)
        self.assertAlmostEqual(gated_u(10.0, 1.0, 5.0), 0.5)  # (10 - 5) / (10 - 5 + 5)
        self.assertEqual(gated_u(math.inf, 2.0, 5.0), 2.0)
        self.assertEqual(gated_u(30.0, 0.0, 5.0), 0.0)

    def test_short_absence_gets_no_partner_effect(self):
        m, view, key, teams, models = setup()
        res = replay_clue(view, key, teams, {3}, 60, models, P3, None, GateParams(0.0)).results
        ev = next(r.event for r in res if len(r.event.candidates) >= 2)
        info = ClueInfo({c.slot: 5.0 for c in ev.candidates}, [ev.candidates[0].slot] * 3)  # a huge clue, full agreement
        base = score_logs(ev, models, P3, None, GateParams(0.0))
        on = score_logs(ev, models, P3, info, GateParams(2.0, 5.0))
        for c in ev.candidates:
            if c.time_away(ev.t) < 5:
                self.assertEqual(on[c.slot], base[c.slot])
            else:
                self.assertGreater(on[c.slot], base[c.slot])


class AgreementTests(unittest.TestCase):
    def test_factors(self):
        self.assertEqual(agreement([4, 4, 4]), 1.0)
        self.assertEqual(agreement([4, 4, 7]), 0.5)
        self.assertEqual(agreement([4, None, 4]), 0.5)
        self.assertEqual(agreement([4, 7, 9]), 0.0)
        self.assertEqual(agreement([4, None, None]), 0.0)
        self.assertEqual(agreement([]), 0.0)
        self.assertEqual(agreement([4, 4, 4, 7, 7]), 1.0)  # only the 3 nearest count


class CompanyTableTests(unittest.TestCase):
    def test_uses_only_past_frames(self):
        a, b = running_match(), running_match()
        b.positions[:, 60:, :] = 25.0
        b.in_cam[:, 60:] = 1 - b.in_cam[:, 60:]
        _, va, ka, _, _ = setup(a)
        _, vb, kb, _, _ = setup(b)
        ca = train_company(va, ka, 4, 60, grids=((3, 2),), radii=(20.0,), step=1)[((3, 2), 20.0)]
        cb = train_company(vb, kb, 4, 60, grids=((3, 2),), radii=(20.0,), step=1)[((3, 2), 20.0)]
        np.testing.assert_array_equal(ca.C, cb.C)
        np.testing.assert_array_equal(ca.N, cb.N)

    def test_counts_only_on_camera_players(self):
        m = running_match()
        _, view, key, _, _ = setup(m)
        cm = train_company(view, key, 4, 60, grids=((1, 1),), radii=(1000.0,), step=1)[((1, 1), 1000.0)]
        on_cam = (m.in_cam[:, :60] == 1)
        np.testing.assert_array_equal(cm.N[0], on_cam.sum(axis=1))  # one zone: N = frames on camera
        for x in range(4):
            for p in range(4):
                if p != x:
                    self.assertEqual(cm.C[0, x, p], int(np.sum(on_cam[x] & on_cam[p])))

    def test_neutral_when_no_voters_or_thin_data(self):
        m, view, key, teams, models = setup()
        cms = train_company(view, key, 4, 60, grids=((3, 2),), radii=(20.0,), step=1)
        cm = cms[((3, 2), 20.0)]
        res = replay_clue(view, key, teams, {3}, 60, models, P3, None, GateParams(0.0)).results
        ev = next(r.event for r in res if len(r.event.candidates) >= 2)
        ev.partners = ()
        info = clue42(ev, cm, Clue42Cfg((3, 2), 20.0, 10.0, 1.0))
        self.assertTrue(all(v == 0.0 for v in info.clue.values()))
        self.assertEqual(info.agree, 0.0)
        ev.partners = ((ev.candidates[0].slot ^ 1, ev.entry_xy[0] + 1, ev.entry_xy[1]),)
        thin = clue42(ev, cm, Clue42Cfg((3, 2), 20.0, 10.0, min_n=1e9))
        self.assertTrue(all(v == 0.0 for v in thin.clue.values()))


class V41ClueTests(unittest.TestCase):
    def test_only_five_nearest_vote(self):
        m, view, key, teams, models = setup()
        pm = train_partners(view, key, teams, 60, 5.0, step=1)
        pm.together[:] = 10 * MIN_TOGETHER
        res = replay_clue(view, key, teams, {3}, 60, models, P3, None, GateParams(0.0)).results
        ev = next(r.event for r in res if len(r.event.candidates) >= 2)
        cand_slots = {c.slot for c in ev.candidates}
        others = [s for s in range(4) if s not in cand_slots] or [0]
        ev.partners = tuple((others[i % len(others)], ev.entry_xy[0] + d, ev.entry_xy[1]) for i, d in enumerate((1, 2, 3, 4, 5, 6, 7)))
        info = clue41(ev, pm, Clue41Cfg())
        self.assertTrue(all(r["d"] <= 5 + 1e-9 for r in info.voters))


V1_V4_SUMMARY = Path("reid/results/v4_summary.json")


@unittest.skipUnless(Path("exports/3812/arrays.npz").exists() and V1_V4_SUMMARY.exists(), "needs the fixed-camera export")
class V1ToV4UnchangedTests(unittest.TestCase):
    def test_v3_and_v4_numbers_on_the_fixed_camera(self):
        from reid.data import load_export, split_frame
        from reid.v2.evaluate import acc, pct
        from reid.v3.replay import train_models
        from reid.v41.evaluate import saved_params
        from reid.v4.replay import replay_v4

        s = json.loads(V1_V4_SUMMARY.read_text(encoding="utf-8"))
        _, p3, p4 = saved_params()
        m = load_export("exports/3812")
        view, key = build_view(m)
        teams = [x.team for x in m.slots]
        gk = {x.slot for x in m.slots if x.position == "GK"}
        split = split_frame(m.n_frames)
        models = train_models(view, key, teams, gk, split, {(p3.variant, p3.cell)})
        pm = train_partners(view, key, teams, split, 5.0)
        v3 = replay_clue(view, key, teams, gk, split, models, p3, None, GateParams(0.0)).results
        v4 = replay_v4(view, key, teams, gk, split, models, pm, p4).results
        self.assertEqual(pct(acc(v3, 1)), s["all"]["v3"]["top1"])
        self.assertEqual(pct(acc(v4, 1)), s["all"]["v4"]["top1"])


if __name__ == "__main__":
    unittest.main()
