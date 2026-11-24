import unittest

try:
    import numpy as np  # noqa: F401
    import pandas as pd
    import scipy  # noqa: F401
    import xgboost  # noqa: F401
except Exception:  # pragma: no cover - optional re-ID dependencies
    pd = None

if pd is not None:
    from app.reid.chain_plus import ChainPlus
    from app.reid.entries import build_entries
    from app.reid.kalman import KalmanParams
    from app.reid.offline import allowed_links, run_offline

    try:
        from tests.reid_fixtures import make_match
    except ImportError:  # pragma: no cover
        from reid_fixtures import make_match


@unittest.skipIf(pd is None, "numpy, pandas, scipy and xgboost are required for the re-ID module")
class OfflineTests(unittest.TestCase):
    def test_offline_links_separate_players_by_place(self) -> None:
        # Two players, each standing in his own place; they leave and come back at different times.
        n = 120
        states = {0: ([1] * 10 + [0] * 10) * 6, 1: ([1] * 5 + [0] * 12 + [1] * 3) * 6}
        positions = {0: [(-20.0, 0.0)] * n, 1: [(20.0, 5.0)] * n}
        built = build_entries(make_match(states, positions=positions))
        chain = ChainPlus(built)
        links = allowed_links(chain)
        for index, allowed in links.items():                         # only stays that ended before this one began
            stay = chain.entry_stay[index]
            self.assertTrue(all(chain.s_end[s] <= chain.s_start[stay] - 2 for s in allowed))
        result = run_offline(ChainPlus(built), KalmanParams(), "kalman")
        self.assertEqual(result["scores"].top1.mean(), 1.0)
        self.assertEqual(result["id"]["id_switches"], 0)

    def test_a_stay_with_only_forbidden_links_stays_unknown(self) -> None:
        # Finding 9: the Hungarian step must not follow a NOT_ALLOWED link.
        from app.reid.offline import link_costs, solve

        n = 120
        states = {0: ([1] * 10 + [0] * 10) * 6, 1: ([1] * 5 + [0] * 12 + [1] * 3) * 6}
        positions = {0: [(-20.0, 0.0)] * n, 1: [(20.0, 5.0)] * n}
        chain = ChainPlus(build_entries(make_match(states, positions=positions)))
        costs = link_costs(chain, allowed_links(chain), KalmanParams(), "kalman")
        target_entry = int(costs.entry_index.iloc[0])
        target = chain.entry_stay[target_entry]
        labels, predecessor = solve(chain, costs[costs.entry_index != target_entry])   # no allowed link left
        self.assertNotIn(target, predecessor)
        self.assertEqual(int(labels[target]), -1)


if __name__ == "__main__":
    unittest.main()
