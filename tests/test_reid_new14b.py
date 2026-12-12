"""Stage 14b match pick: pool, seeded pick and manifest."""

import json
import unittest

from app.reid import locked3, new14b, splits


class NewMatchesTests(unittest.TestCase):
    def test_pool_excludes_used_locked_and_replacements(self) -> None:
        pool = set(new14b.pool())
        self.assertEqual(len(pool), 40)
        lm = json.loads(locked3.MANIFEST.read_text())
        self.assertFalse(pool & set(splits.DEV_MATCHES))
        self.assertFalse(pool & set(splits.FINAL_TEST_MATCHES))
        self.assertFalse(pool & set(lm["picked"]))
        self.assertFalse(pool & set(lm["replacements"]))

    def test_manifest_matches_the_seeded_pick(self) -> None:
        stored = json.loads(new14b.MANIFEST.read_text())
        fresh = new14b.manifest()
        self.assertEqual(stored["sha256"], fresh["sha256"])
        self.assertEqual(stored["picked"], new14b.order()[:8])
        self.assertEqual(stored["old_locked"], list(splits.FINAL_TEST_MATCHES))


if __name__ == "__main__":
    unittest.main()
