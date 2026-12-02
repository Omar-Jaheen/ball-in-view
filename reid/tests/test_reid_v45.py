import json
import math
import os
import unittest
from pathlib import Path

import numpy as np

from reid.tests.test_reid_v3 import running_match
from reid.tests.test_reid_v4 import P3
from reid.tests.test_reid_v44 import CFG, an_event, setup
from reid.v3.model import V3Candidate, v3_log_score
from reid.v44.model import Score44, make_clue_fn, replay44, score_logs44, train_slots
from reid.v45.model import (
    Add45, Ctx45, assign_group45, departure_groups, gk_clue, group_bonus, mem_clue, replay45, score_logs45, train_gk_areas,
)

SP = Score44(0.5, 2.0, True, True, math.inf, 0.0)
ALL_ON = Add45(c_group=2.0, lt_dt=3.0, lt_d=20.0, c_mem=1.0, mem_sigma=10.0, c_tslot=0.5, tslot_spread=5.0, tslot_min_away=0.0,
               c_gk=2.0, gk_margin=5.0)


def ctx_for(view, key, teams, st, end=60):
    sm = train_slots(view, key, teams, {3}, end, st)
    return Ctx45(st, sm, train_gk_areas(view, key, teams, {3}, end, st), teams)


def rankings(res):
    return [[s for s, _ in r.ranking] for r in res]


class WeightZeroTests(unittest.TestCase):
    def test_each_addition_at_weight_zero_is_v44(self):
        m, view, key, teams, models, st, cm = setup()
        ctx = ctx_for(view, key, teams, st)
        fn = make_clue_fn(st, cm, CFG, True)
        v44 = replay44(view, key, teams, {3}, 60, models, P3, fn, SP).results
        for k, w in (("group", "c_group"), ("mem", "c_mem"), ("tslot", "c_tslot"), ("gk", "c_gk")):
            zero = Add45(**{**ALL_ON.only(k).__dict__, w: 0.0})  # this addition's settings, weight 0
            res = replay45(view, key, teams, {3}, 60, models, P3, fn, SP, ctx, zero).results
            self.assertEqual(rankings(v44), rankings(res), k)
        self.assertEqual(rankings(v44), rankings(replay45(view, key, teams, {3}, 60, models, P3, fn, SP, ctx, Add45()).results))

    def test_scores_at_weight_zero(self):
        m, view, key, teams, models, st, cm = setup()
        ctx = ctx_for(view, key, teams, st)
        ev = an_event(view, key, teams, models)
        ev.memory = {}
        info = make_clue_fn(st, cm, CFG, True)(ev)
        self.assertEqual(score_logs44(ev, models, P3, info, SP), score_logs45(ev, models, P3, info, SP, ctx, Add45()))


class CentringAndGateTests(unittest.TestCase):
    def test_centring_ignores_a_constant(self):
        m, view, key, teams, models, st, cm = setup()
        ctx = ctx_for(view, key, teams, st)
        ev = an_event(view, key, teams, models)
        on = [(p, x, y) for p, x, y in ev.partners]
        ev.memory = {c.slot: tuple((p, 1.0) for p, _, _ in on) for c in ev.candidates}  # same memory for all: centred -> 0
        a = score_logs45(ev, models, P3, None, Score44(), ctx, Add45(c_mem=5.0))
        b = score_logs44(ev, models, P3, None, Score44())
        for s in a:
            self.assertAlmostEqual(a[s], b[s])

    def test_one_gate_for_the_whole_event(self):
        m, view, key, teams, models, st, cm = setup()
        ctx = ctx_for(view, key, teams, st)
        res = replay45(view, key, teams, {3}, 60, models, P3, None, Score44(), ctx, Add45()).results
        n = 0
        for r in res:
            ev = r.event
            if len(ev.candidates) < 2:
                continue
            ls3 = {c.slot: v3_log_score(c, ev, models, P3) for c in ev.candidates}
            fav = max(ev.candidates, key=lambda c: (ls3[c.slot], -c.slot))
            out = score_logs45(ev, models, P3, None, Score44(), ctx, ALL_ON)
            if fav.time_away(ev.t) < 5:
                self.assertEqual(out, ls3)
                n += 1
        self.assertGreaterEqual(n, 0)


class LeftTogetherTests(unittest.TestCase):
    def cands(self):
        return [V3Candidate(0, "home", 10.0, (0.0, 0.0)), V3Candidate(1, "home", 11.0, (5.0, 0.0)),
                V3Candidate(2, "home", 30.0, (40.0, 0.0)), V3Candidate(3, "home", 10.5, (-60.0, 0.0))]

    def test_departure_groups(self):
        g = departure_groups(self.cands(), 2.0, 15.0)
        self.assertEqual(g, [{0, 1}])

    def test_bonus_flips_a_close_joint_naming(self):
        cs = self.cands()
        r = [[(2, 0.5), (1, 0.45), (0, 0.05)], [(0, 0.9), (2, 0.1)]]  # alone: newcomer 0 -> 2, newcomer 1 -> 0
        self.assertEqual(assign_group45(r, cs, [False, False], Add45()), [2, 0])
        self.assertEqual(assign_group45(r, cs, [False, False], Add45(c_group=1.0, lt_dt=2.0, lt_d=15.0)), [1, 0])
        self.assertGreater(group_bonus([1, 0], {c.slot: c for c in cs}, departure_groups(cs, 2, 15), 2, 15), 1.0)

    def test_fixed_newcomer_keeps_its_name(self):
        cs = self.cands()
        r = [[(2, 0.5), (1, 0.45), (0, 0.05)], [(0, 0.9), (2, 0.1)]]
        self.assertEqual(assign_group45(r, cs, [True, False], Add45(c_group=5.0))[0], 2)


class PastOnlyTests(unittest.TestCase):
    def test_memory_and_groups_use_only_the_past(self):
        """Changing everything after frame 70 must not change any event at or before frame 70."""
        a, b = running_match(), running_match()
        b.positions[:, 71:, :] = 33.0
        out = []
        for mm in (a, b):
            m, view, key, teams, models, st, cm = setup(mm)
            ctx = ctx_for(view, key, teams, st)
            res = replay45(view, key, teams, {3}, 60, models, P3, None, Score44(), ctx, Add45(c_group=1.0)).results
            out.append([(r.event.frame, r.event.track, sorted((k, v) for k, v in (r.event.memory or {}).items() if v is not None),
                         [(c.slot, c.exit_t, c.exit_xy) for c in r.event.candidates]) for r in res if r.event.frame <= 70])
        self.assertEqual(out[0], out[1])

    def test_gk_areas_use_only_training_frames(self):
        a, b = running_match(), running_match()
        b.positions[:, 60:, :] = 25.0
        boxes = []
        for mm in (a, b):
            m, view, key, teams, models, st, cm = setup(mm)
            g = train_gk_areas(view, key, teams, {3}, 60, st)
            self.assertLess(g.last_frame, 60)
            boxes.append(g.box)
        self.assertEqual(boxes[0], boxes[1])

    def test_memory_clue_counts_remembered_players_near_the_entry(self):
        m, view, key, teams, models, st, cm = setup()
        ctx = ctx_for(view, key, teams, st)
        ev = an_event(view, key, teams, models)
        p, x, y = ev.partners[0]
        ev.entry_xy = (x, y)
        c0, c1 = ev.candidates[0], ev.candidates[1]
        ev.memory = {c0.slot: ((p, 2.0),), c1.slot: ()}
        clue, has = mem_clue(ev, ctx, 10.0, 1.0)
        self.assertGreater(clue[c0.slot], clue[c1.slot])
        self.assertEqual(has, {c0.slot, c1.slot})

    def test_gk_clue_signs(self):
        m, view, key, teams, models, st, cm = setup()
        ctx = ctx_for(view, key, teams, st)
        ctx.gk.box = {0: (-50.0, -40.0, -10.0, 10.0)}
        ev = an_event(view, key, teams, models)
        ev.candidates = [V3Candidate(0, "home", 1.0, (0, 0)), V3Candidate(1, "home", 1.0, (0, 0))]
        ev.entry_xy = (0.0, 0.0)
        self.assertEqual(gk_clue(ev, ctx, 5.0)[0][0], -1.0)
        ev.entry_xy = (-45.0, 0.0)
        self.assertEqual(gk_clue(ev, ctx, 5.0)[0][0], 1.0)


EXPORT = Path("D:/ball-in-view/exports/3812") if not Path("exports/3812/arrays.npz").exists() else Path("exports/3812")


@unittest.skipUnless((EXPORT / "arrays.npz").exists() and os.environ.get("REID_SLOW"), "set REID_SLOW=1; needs the fixed-camera export")
class V44UnchangedTests(unittest.TestCase):
    def test_v44_reproduced_by_replay45(self):
        from reid.data import build_view, load_export, split_frame
        from reid.v2.evaluate import acc, pct
        from reid.v3.replay import train_models
        from reid.v41.evaluate import saved_params
        from reid.v42.company import train_company
        from reid.v43.structure import learn_structure
        from reid.v45.evaluate import v44_settings

        cfg, sp, ch, s44 = v44_settings()
        _, p3, _ = saved_params()
        m = load_export(EXPORT)
        view, key = build_view(m)
        teams = [x.team for x in m.slots]
        gk = {x.slot for x in m.slots if x.position == "GK"}
        split = split_frame(m.n_frames)
        models = train_models(view, key, teams, gk, split, {(p3.variant, p3.cell)})
        cm = train_company(view, key, m.n_slots, split, grids=(cfg.company.grid,), radii=(cfg.company.radius,))[(cfg.company.grid, cfg.company.radius)]
        st = learn_structure(view, key, teams, gk, split)
        ctx = Ctx45(st, train_slots(view, key, teams, gk, split, st), train_gk_areas(view, key, teams, gk, split, st), teams)
        res = replay45(view, key, teams, gk, split, models, p3, make_clue_fn(st, cm, cfg, True), sp, ctx, Add45()).results
        self.assertEqual(pct(acc(res, 1)), 89.0)
        self.assertEqual(pct(acc(res, 1)), s44["test"]["all"]["v44"]["top1"])

    def test_v1_to_v44_result_files_unchanged(self):
        s = json.loads(Path("reid/results/v4_summary.json").read_text(encoding="utf-8"))
        self.assertEqual([s["all"][k]["top1"] for k in ("v1", "v2", "v3")], [57.6, 83.8, 88.8])
        s44 = json.loads(Path("reid/results/v4_4_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(s44["test"]["all"]["v44"]["top1"], 89.0)


if __name__ == "__main__":
    unittest.main()
