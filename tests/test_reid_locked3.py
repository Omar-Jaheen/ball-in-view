"""Phase 3 locked set: the manifest equals the seeded pick and the code constant; loading is refused."""

import json
import os
import unittest
from unittest import mock

from app.reid import locked3, splits
from app.reid.data import load_match


class LockedSetTests(unittest.TestCase):
    def test_pool_is_the_48_unused_matches(self) -> None:
        pool = locked3.unused()
        self.assertEqual(len(pool), 48)
        self.assertFalse(set(pool) & (set(splits.DEV_MATCHES) | set(splits.FINAL_TEST_MATCHES)))

    def test_pick_matches_constant_and_manifest(self) -> None:
        self.assertEqual(tuple(locked3.order()[:4]), splits.PHASE3_LOCKED_MATCHES)
        stored = json.loads(locked3.MANIFEST.read_text())
        self.assertEqual(stored["sha256"], locked3.manifest()["sha256"])
        self.assertEqual(tuple(stored["picked"]), splits.PHASE3_LOCKED_MATCHES)

    def test_loading_a_locked_match_is_refused(self) -> None:
        with mock.patch.dict(os.environ, {splits.PHASE3_ALLOW_ENV: "0"}):
            for m in splits.PHASE3_LOCKED_MATCHES:
                with self.assertRaises(splits.FinalTestLocked):
                    load_match(m)
        splits.check_phase3_locked(splits.DEV_MATCHES)          # development matches pass


if __name__ == "__main__":
    unittest.main()
