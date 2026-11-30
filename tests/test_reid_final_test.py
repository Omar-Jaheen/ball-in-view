"""Stage 11: lock, run-once guard, fixed noise rule, comparison families, frozen-model hashes, statistics."""

import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from app.reid import SEED, splits
from app.reid import compare_models as cm
from app.reid import final_test as ft
from app.reid import noise_check as nc
from app.reid.ranking import SEEDS


def spec(locked: bool) -> ft.Spec:
    test = list(splits.FINAL_TEST_MATCHES) if locked else list(splits.FOLDS[0])
    return ft.Spec("final" if locked else "rehearsal", list(splits.DEV_MATCHES), test, {}, locked)


def synthetic_entries(n=600, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = pd.DataFrame({"match_id": np.repeat([3824, 3825], n // 2), "entry_index": np.arange(n),
                         "kind": ["re_entry"] * (n - 20) + ["sub_first"] * 20,
                         "time_out_s": rng.uniform(0, 60, n), "group_size": rng.choice([1, 2, 3], n),
                         "minute": np.tile(np.linspace(0, 90, n // 2), 2), "rank_truth": 1})
    parts = []

    def add(fs, variant, seeds, p, data=ft.CLEAN):
        for s in seeds:
            c = (rng.uniform(size=n) < p).astype(int)
            parts.append(base.assign(feature_set=fs, variant=variant, seed=s, correct=c, top3=1, test_data=data))

    for fs in ft.FS:
        for m in ft.LEARNERS:
            add(fs, cm.NAMES[m], SEEDS, 0.92)
        add(fs, ft.STAGE7, [SEED], 0.88)
        add(fs, ft.NOISY, SEEDS, 0.7, ft.NOISY_DATA)
        add(fs, ft.NOISE_TRAINED, SEEDS, 0.89, ft.NOISY_DATA)
    add("kalman", ft.KALMAN, [SEED], 0.86)
    return pd.concat(parts, ignore_index=True)


class LockTests(unittest.TestCase):
    def test_locked_matches_need_final_test_flag(self) -> None:
        with self.assertRaises(splits.FinalTestLocked):
            ft.check_test_access(spec(True), final_test=False)
        self.assertEqual(ft.check_test_access(spec(True), final_test=True), list(splits.FINAL_TEST_MATCHES))

    def test_rehearsal_uses_development_matches_only(self) -> None:
        train, test = splits.train_and_test(0)
        self.assertFalse(set(train + test) & set(splits.FINAL_TEST_MATCHES))
        self.assertEqual(ft.check_test_access(spec(False), final_test=False), list(splits.FOLDS[0]))

    def test_refuses_a_second_run(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            marker = Path(d) / "stage11_final_started.json"
            ft.refuse_second_run([marker])                     # nothing yet: allowed
            marker.write_text("{}")
            with self.assertRaises(SystemExit):
                ft.refuse_second_run([marker])

    def test_frozen_model_change_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ft, "PHASE2_DIR", Path(d)):
            entry = ft.save_model({"w": 1}, "final", "xgboost", "ai_only", SEED, {})
            with open(ft.manifest_path("final"), "w") as handle:
                json.dump({"models": [entry]}, handle)
            models, _ = ft.verified_models("final", "trees")
            self.assertEqual(models[("xgboost", "ai_only", SEED)][0], {"w": 1})
            with open(Path(d) / entry["file"], "wb") as handle:
                pickle.dump({"w": 2}, handle)
            with self.assertRaises(SystemExit):
                ft.verified_models("final", "trees")


class FixedRuleTests(unittest.TestCase):
    def test_noise_condition_seed_and_kalman_rule(self) -> None:
        name, noise = nc.CONDITIONS[ft.NOISE_INDEX]
        self.assertEqual(name, "moderate")
        self.assertEqual(noise, {"corners": 2.0, "fov": 2.0, "pos": 1.0, "drop": 0.10})
        self.assertEqual(SEED, ft.NOISE_SEED)                 # the generator keys every component on SEED
        self.assertEqual(ft.NOISE_SEED, 42)
        self.assertAlmostEqual(nc.kalman_for(noise, "train").r, 1 / np.sqrt(2))
        self.assertAlmostEqual(nc.kalman_for(noise, "test").r, 0.01)

    def test_families(self) -> None:
        a, b = ft.family_a(), ft.family_b()
        self.assertEqual(len(a), 14)
        self.assertEqual(len(b), 2)
        self.assertTrue(all(fs == "ai_only" for fs, _, _ in a[:7]))          # AI only first
        self.assertEqual(sum(base == ft.STAGE7 for _, _, base in a), 8)
        self.assertEqual(sum(base == cm.NAMES["xgboost"] for _, _, base in a), 6)
        self.assertEqual(b[0], ("ai_only", ft.NOISE_TRAINED, ft.NOISY))

    @unittest.skipUnless(cm.result_path().is_file(), "Stage 10 results not available")
    def test_final_settings_are_the_stage10_rule(self) -> None:
        s = ft.final_spec()
        self.assertEqual(s.train_ids, list(splits.DEV_MATCHES))
        self.assertEqual(s.test_ids, list(splits.FINAL_TEST_MATCHES))
        self.assertTrue(s.locked)
        self.assertEqual(len(s.settings), 8)
        x = s.settings[("xgboost", "ai_only")]
        self.assertEqual((x["objective"], x["depth"], x["pairs"], x["trees"], x["temperature"]),
                         ("ndcg", 8, 4, 800, 0.5))
        self.assertEqual((s.settings[("neural", "hybrid")]["layers"], s.settings[("neural", "hybrid")]["checkpoint"]),
                         (2, 10))


class StatisticsTests(unittest.TestCase):
    def test_answer_rows(self) -> None:
        entries = pd.DataFrame({"true_real_id": [3, 5], "kind": ["re_entry", "sub_first"], "time_out_s": [4.0, 40.0],
                                "group_size": [1, 2], "play_time_s": [60.0, 120.0]}, index=[10, 11])
        pred = pd.DataFrame({"entry_index": [10, 11], "ranking": [(3, 4), (4, 7, 9, 5)],
                             "predicted_real_id": [3, 4]})
        rows = ft.answer_rows(pred, entries, {"variant": "x"}, 3812)
        self.assertEqual(rows.correct.tolist(), [1, 0])
        self.assertEqual(rows.rank_truth.tolist(), [1, 4])
        self.assertEqual(rows.top3.tolist(), [1, 0])
        self.assertEqual(rows.minute.tolist(), [1.0, 2.0])

    def test_combine(self) -> None:
        trees = {"part": "trees", "entries": synthetic_entries(), "leak": [], "dropped": {}, "test_hash": {"a": 1},
                 "noise_entries_identical": True, "runtime_s": 1.0}
        neural = {"part": "neural", "entries": synthetic_entries(seed=1).iloc[:0], "test_hash": {"a": 1},
                  "runtime_s": 1.0}
        res = ft.combine([trees, neural])
        self.assertEqual(len(res["family_a"]), 14)
        self.assertEqual(len(res["family_b"]), 2)
        for row in res["family_a"] + res["family_b"]:
            self.assertGreaterEqual(row["p_holm"], row["p"] - 1e-12)
            self.assertEqual(set(row["seeds"]), set(SEEDS))            # Stage 7 copied to every seed
            self.assertFalse(np.isnan(row["seeds"][SEEDS[2]]))
        self.assertEqual(res["family_a"][0]["feature_set"], "ai_only")
        self.assertGreater(res["family_a"][0]["diff"], 0)               # 92% vs 88%
        self.assertLess(res["noise_drop"][0]["diff"], 0)                # noisy test hurts the clean model
        self.assertTrue(res["same_test_inputs"])

    def test_same_answers(self) -> None:
        e = synthetic_entries()
        a = e[(e.variant == "XGBoost") & (e.feature_set == "ai_only")]
        self.assertTrue(ft.same_answers(a.sample(frac=1, random_state=0), a))
        b = a.copy()
        b.iloc[0, b.columns.get_loc("correct")] ^= 1
        self.assertFalse(ft.same_answers(a, b))


if __name__ == "__main__":
    unittest.main()
