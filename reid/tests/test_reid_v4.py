import json
import math
import unittest
from pathlib import Path

import numpy as np

from reid.data import build_view
from reid.model import Grid, train_heatmaps
from reid.tests.test_reid_v3 import running_match
from reid.v3.model import V3Params
from reid.v3.replay import collect_groups, score_groups
from reid.v4.partner import MIN_TOGETHER, PartnerCfg, log_clue, train_partners
from reid.v4.replay import V4Params, replay_v4, v4_log_score

FROZEN_EXPORT = Path("exports") / "3812_frozen"
P3 = V3Params(speed=2.0, a=5.0, w_max=0.5, t_half=15.0, cell=5.0, T=2.0, t_cap=2.0, window=0.5, variant="abs")


def setup(m=None):
    m = m or running_match()
    view, key = build_view(m)
    teams = [s.team for s in m.slots]
    models = {("abs", 5.0): train_heatmaps(view, key, 4, 60, Grid(5))}
    return m, view, key, teams, models


class UZeroIsV3Tests(unittest.TestCase):
    def test_u_zero_gives_v3_answers(self):
        m, view, key, teams, models = setup()
        pm = train_partners(view, key, teams, 60, 5.0, step=1)
        v3 = score_groups(collect_groups(view, key, teams, {3}, 60), models, P3)
        v4 = replay_v4(view, key, teams, {3}, 60, models, pm, V4Params(P3, u_max=0.0)).results
        self.assertGreater(len(v3), 0)
        self.assertEqual([r.event.track for r in v3], [r.event.track for r in v4])
        for a, b in zip(v3, v4):
            self.assertEqual([s for s, _ in a.ranking], [s for s, _ in b.ranking])
            for (_, qa), (_, qb) in zip(a.ranking, b.ranking):
                self.assertAlmostEqual(qa, qb)

    def test_partner_weight_changes_scores_when_on(self):
        m, view, key, teams, models = setup()
        pm = train_partners(view, key, teams, 60, 5.0, step=1)
        pm.together[:] = 10 * MIN_TOGETHER  # the tiny test match is too short to pass the "seen together" bar
        p = V4Params(P3, u_max=1.0, u_half=2.0, partner=PartnerCfg(5.0, math.inf, "both"))
        res = replay_v4(view, key, teams, {3}, 60, models, pm, p).results
        ev = next(r.event for r in res if len(r.event.candidates) >= 2 and r.event.partners)
        c = ev.candidates[0]
        from reid.v3.model import v3_log_score

        self.assertNotEqual(v4_log_score(c, ev, models, pm, p), v3_log_score(c, ev, models, P3))


class PartnerDataTests(unittest.TestCase):
    def test_training_uses_only_frames_before_end(self):
        a, b = running_match(), running_match()
        b.positions[:, 60:, :] = 30.0
        b.in_cam[:, 60:] = 1 - b.in_cam[:, 60:]
        _, va, ka, teams, _ = setup(a)
        _, vb, kb, _, _ = setup(b)
        pa = train_partners(va, ka, teams, 60, 5.0, step=1)
        pb = train_partners(vb, kb, teams, 60, 5.0, step=1)
        np.testing.assert_array_equal(pa.counts, pb.counts)
        np.testing.assert_array_equal(pa.together, pb.together)

    def test_partners_are_the_named_players_on_screen(self):
        m, view, key, teams, models = setup()
        res = replay_v4(view, key, teams, {3}, 1, models, None, V4Params(P3)).results
        n = 0
        for r in res:
            ev = r.event
            on_cam = {s for s in range(4) if m.in_cam[s, ev.frame] == 1}
            newcomers = {x.truth for x in res if x.event.frame == ev.frame}
            got = {p[0] for p in ev.partners}
            self.assertEqual(got, on_cam - newcomers)  # everyone on screen except this frame's newcomers
            for slot, x, y in ev.partners:
                self.assertAlmostEqual(x, float(m.positions[slot, ev.frame, 0]), places=4)
                self.assertAlmostEqual(y, float(m.positions[slot, ev.frame, 1]), places=4)
                n += 1
        self.assertGreater(n, 0)


class NeutralClueTests(unittest.TestCase):
    def test_no_partners_gives_neutral_clue(self):
        m, view, key, teams, _ = setup()
        pm = train_partners(view, key, teams, 60, 5.0, step=1)
        self.assertEqual(log_clue(pm, 0, "home", (0.0, 0.0), (), PartnerCfg()), 0.0)

    def test_weak_pairs_and_self_are_ignored(self):
        m, view, key, teams, _ = setup()
        pm = train_partners(view, key, teams, 60, 5.0, step=1)
        pm.together[:] = MIN_TOGETHER - 1  # no pair seen together long enough
        self.assertEqual(log_clue(pm, 0, "home", (0.0, 0.0), ((1, 5.0, 5.0), (2, -5.0, 0.0)), PartnerCfg()), 0.0)
        self.assertEqual(log_clue(pm, 0, "home", (0.0, 0.0), ((0, 5.0, 5.0),), PartnerCfg()), 0.0)

    def test_team_filter(self):
        m, view, key, teams, _ = setup()
        pm = train_partners(view, key, teams, 60, 5.0, step=1)
        pm.together[:] = 10 * MIN_TOGETHER
        partners = ((1, 5.0, 5.0),)  # a teammate (all players are home here)
        self.assertEqual(log_clue(pm, 0, "home", (0.0, 0.0), partners, PartnerCfg(who="opp")), 0.0)
        self.assertNotEqual(log_clue(pm, 0, "home", (0.0, 0.0), partners, PartnerCfg(who="team", dist=math.inf)), 0.0)


@unittest.skipUnless((FROZEN_EXPORT / "arrays.npz").exists(), "needs the frozen 3812 export")
class FrozenExportReproducesV3Tests(unittest.TestCase):
    def test_v3_headline_on_frozen_export(self):
        from reid.data import load_export, split_frame
        from reid.v3.replay import train_models

        saved = json.loads(Path("reid/results/v3_summary.json").read_text(encoding="utf-8"))
        p3 = V3Params(**saved["tuning"]["chosen"]["v3"])
        m = load_export(FROZEN_EXPORT)
        view, key = build_view(m)
        teams = [s.team for s in m.slots]
        gk = {s.slot for s in m.slots if s.position == "GK"}
        split = split_frame(m.n_frames)
        models = train_models(view, key, teams, gk, split, {(p3.variant, p3.cell)})
        res = score_groups(collect_groups(view, key, teams, gk, split), models, p3)
        self.assertEqual(len(res), saved["settings"]["a"]["events"])
        self.assertEqual(round(100 * float(np.mean([r.correct for r in res])), 1), saved["settings"]["a"]["all"]["v3"]["top1"])


if __name__ == "__main__":
    unittest.main()
