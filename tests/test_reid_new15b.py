"""Stage 15b match pick: pool, seeded pick and manifest."""

import json
import unittest

from app.reid import locked3, new14b, new15b, splits


class NewMatchesTests(unittest.TestCase):
    def test_pool_excludes_everything_used(self) -> None:
        pool = set(new15b.pool())
        self.assertEqual(len(pool), 28)
        lm = json.loads(locked3.MANIFEST.read_text())
        m14 = json.loads(new14b.MANIFEST.read_text())
        for used in (splits.DEV_MATCHES, splits.FINAL_TEST_MATCHES, lm["picked"], lm["replacements"],
                     m14["picked"], m14["replacements"], m14["old_locked"]):
            self.assertFalse(pool & set(used))

    def test_manifest_matches_the_seeded_pick(self) -> None:
        stored = json.loads(new15b.MANIFEST.read_text())
        self.assertEqual(stored["sha256"], new15b.manifest()["sha256"])
        self.assertEqual(stored["picked"], new15b.order()[:12])
        self.assertEqual(stored["replacements"], new15b.order()[12:16])
        self.assertEqual(len(set(stored["picked"])), 12)


if __name__ == "__main__":
    unittest.main()
