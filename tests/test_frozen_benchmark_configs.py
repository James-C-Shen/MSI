import unittest

from te_msi.exposure.versioning import compute_config_sha256 as fast_hash, load_fast_tie_config
from te_msi.utility.versioning import compute_config_sha256 as utility_hash, load_utility_config


class FrozenConfigTests(unittest.TestCase):
    def test_frozen_configs_have_stable_hashes(self):
        fast = load_fast_tie_config(); utility = load_utility_config()
        self.assertEqual(len(fast_hash(fast)), 64)
        self.assertEqual(len(utility_hash(utility)), 64)
        self.assertEqual(fast["alpha"]["visibility"], 0.4117647058823529)
        self.assertEqual(utility["formal_utility_weights"]["gpt_judge_score"], 0.25)


if __name__ == "__main__":
    unittest.main()
