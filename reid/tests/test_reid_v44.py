import json
import math
import unittest
from pathlib import Path

import numpy as np

from reid.data import build_view
from reid.model import Grid, train_heatmaps
from reid.tests.test_reid_v3 import running_match
from reid.tests.test_reid_v4 import P3
from reid.v3.model import v3_log_score
from reid.v3.replay import collect_groups, score_groups
from reid.v41.core import ClueInfo, GateParams, replay_clue
from reid.v42.company import Clue42Cfg, train_company
from reid.v43.clue import Clue43Cfg
from reid.v43.structure import learn_structure
from reid.v44.model import Score44, make_clue_fn, order_vote44, replay44, score_logs44, slot_clue, train_slots

C42 = Clue42Cfg((3, 2), 20.0, 10.0, 1.0, True)
CFG = Clue43Cfg("structural", 100.0, 1, 1, 1.0, math.inf, True, C42)


def setup(m=None):
    m = m or running_match()
    view, key = build_view(m)
    teams = [s.team for s in m.slots]
    models = {("abs", 5.0): train_heatmaps(view, key, 4, 60, Grid(5))}
    st = learn_structure(view, key, teams, {3}, 60)
    cm = train_company(view, key, 4, 60, grids=((3, 2),), radii=(20.0,), step=1)[((3, 2), 20.0)]
    return m, view, key, teams, models, st, cm


def an_event(view, key, teams, models, min_cands=2):
    res = replay_clue(view, key, teams, {3}, 60, models, P3, None, GateParams(0.0)).results
    return next(r.event for r in res if len(r.event.candidates) >= min_cands)


class ScoringTests(unittest.TestCase):
    def test_u_zero_gives_v3(self):
        m, view, key, teams, models, st, cm = setup()
        v3 = score_groups(collect_groups(view, key, teams, {3}, 60), models, P3)
        sm = train_slots(view, key, teams, {3}, 60, st)
        res = replay44(view, key, teams, {3}, 60, models, P3, make_clue_fn(st, cm, CFG, True, sm), Score44(0.0, 5.0, True, True, 0.5, 1.0)).results
        self.assertEqual([[s for s, _ in a.ranking] for a in v3], [[s for s, _ in b.ranking] for b in res])

    def test_centring_ignores_a_constant(self):
        m, view, key, teams, models, st, cm = setup()
        ev = an_event(view, key, teams, models)
        slots = [c.slot for c in ev.candidates]
        base = ClueInfo({s: 0.3 * i for i, s in enumerate(slots)}, [slots[0]] * 3)
        base.has = set(slots)
        shifted = ClueInfo({s: 0.3 * i + 7.0 for i, s in enumerate(slots)}, [slots[0]] * 3)
        shifted.has = set(slots)
        sp = Score44(0.5, 5.0, True, False)
        a = score_logs44(ev, models, P3, base, sp)
        b = score_logs44(ev, models, P3, shifted, sp)
        for s in slots:
            self.assertAlmostEqual(a[s], b[s])

    def test_whole_event_gate(self):
        m, view, key, teams, models, st, cm = setup()
        res = replay_clue(view, key, teams, {3}, 60, models, P3, None, GateParams(0.0)).results
        for r in res:
            ev = r.event
            if len(ev.candidates) < 2:
                continue
            ls3 = {c.slot: v3_log_score(c, ev, models, P3) for c in ev.candidates}
            fav = max(ev.candidates, key=lambda c: (ls3[c.slot], -c.slot))
            info = ClueInfo({c.slot: 3.0 * (i + 1) for i, c in enumerate(ev.candidates)}, [ev.candidates[0].slot] * 3)
            info.has = {c.slot for c in ev.candidates}
            out = score_logs44(ev, models, P3, info, Score44(0.5, 2.0, True, True))
            if fav.time_away(ev.t) < 5:
                self.assertEqual(out, ls3)  # V3 decides for everyone


class OrderTests(unittest.TestCase):
    def test_same_line_teammates_give_no_order_vote(self):
        m, view, key, teams, models, st, cm = setup()
        for x in range(4):
            for p in range(4):
                if p == x or st.roles[x].line != st.roles[p].line or p in st.partners[x]["opponents"]:
                    continue
                self.assertIsNone(order_vote44(st, x, p, 0.0, 0.0, (10.0, 10.0), better=True))

    def test_across_lines_only_ahead_behind(self):
        m, view, key, teams, models, st, cm = setup()
        st.pairs.together[:] = 1000
        for x in range(4):
            for p in range(4):
                if p == x or st.roles[x].line == st.roles[p].line or p in st.partners[x]["opponents"]:
                    continue
                # moving the entry only sideways (y) must not change the vote
                v1 = order_vote44(st, x, p, 0.0, 0.0, (10.0, 10.0), better=True)
                v2 = order_vote44(st, x, p, 0.0, 0.0, (10.0, -10.0), better=True)
                self.assertEqual(v1, v2)


class SlotTests(unittest.TestCase):
    def test_slot_uses_learned_roles_and_past_frames(self):
        a, b = running_match(), running_match()
        b.positions[:, 60:, :] = 25.0
        b.in_cam[:, 60:] = 1 - b.in_cam[:, 60:]
        out = []
        for mm in (a, b):
            m, view, key, teams, models, st, cm = setup(mm)
            sm = train_slots(view, key, teams, {3}, 60, st)
            out.append(sm)
        np.testing.assert_array_equal(out[0].fwd, out[1].fwd)
        np.testing.assert_array_equal(out[0].sl, out[1].sl)

    def test_slot_clue_prefers_the_owner(self):
        m, view, key, teams, models, st, cm = setup()
        sm = train_slots(view, key, teams, {3}, 60, st)
        ev = an_event(view, key, teams, models)
        c = ev.candidates[0]
        centre = ev.centres.get(c.team) or (0.0, 0.0)
        d = sm.attack[c.team]
        ev.centres = {c.team: centre}
        ev.entry_xy = (centre[0] + d * sm.fwd[c.slot], centre[1] + d * sm.left[c.slot])  # exactly c's slot
        sc = slot_clue(ev, sm)
        best = max(sc, key=sc.get)
        self.assertGreaterEqual(sc[c.slot] + math.log(sm.sf[c.slot] * sm.sl[c.slot]), sc[best] + math.log(sm.sf[best] * sm.sl[best]) - 1e-9)


V43 = Path("reid/results/v4_3_summary.json")


@unittest.skipUnless(Path("exports/3812/arrays.npz").exists() and V43.exists(), "needs the fixed-camera export")
class V1ToV43UnchangedTests(unittest.TestCase):
    def test_v43_reproduced(self):
        from reid.data import load_export, split_frame
        from reid.v2.evaluate import acc, pct
        from reid.v3.replay import train_models
        from reid.v41.evaluate import saved_params
        from reid.v44.evaluate import v43_settings

        cfg43, u43, h43, s43 = v43_settings()
        _, p3, _ = saved_params()
        m = load_export("exports/3812")
        view, key = build_view(m)
        teams = [x.team for x in m.slots]
        gk = {x.slot for x in m.slots if x.position == "GK"}
        split = split_frame(m.n_frames)
        models = train_models(view, key, teams, gk, split, {(p3.variant, p3.cell)})
        cm = train_company(view, key, m.n_slots, split, grids=(cfg43.company.grid,), radii=(cfg43.company.radius,))[(cfg43.company.grid, cfg43.company.radius)]
        st = learn_structure(view, key, teams, gk, split)
        v43 = replay44(view, key, teams, gk, split, models, p3, make_clue_fn(st, cm, cfg43, False), Score44(u43, h43, False, False)).results
        self.assertEqual(pct(acc(v43, 1)), s43["test"]["all"]["v43"]["top1"])
        self.assertEqual(pct(acc(v43, 1)), 84.2)


if __name__ == "__main__":
    unittest.main()
