import tempfile
import unittest
from pathlib import Path

from te_msi.audit.attack_cache import AttackCache


class AttackCacheTests(unittest.TestCase):
    def test_cache_roundtrip_and_readonly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attack_cache.jsonl"
            cache = AttackCache(path)
            cache.put("key", {"candidate_scores": []})
            second = AttackCache(path)
            self.assertEqual(second.get("key")["candidate_scores"], [])
            readonly = AttackCache(path, readonly=True)
            readonly.put("other", {"candidate_scores": []})
            self.assertIsNone(readonly.get("other"))


if __name__ == "__main__":
    unittest.main()
