import unittest

from te_msi.audit.leakage_guard import check_attack_context


class AttackLeakageGuardTests(unittest.TestCase):
    def test_target_in_context_fails(self):
        report = check_attack_context("65-year-old", "The patient is 65-year-old.", strict=False)
        self.assertFalse(report.passed)

    def test_forbidden_raw_key_fails(self):
        report = check_attack_context("secret", "safe context", {"raw_content": "secret"}, strict=False)
        self.assertFalse(report.passed)

    def test_short_word_uses_boundaries(self):
        report = check_attack_context("man", "human condition", strict=False)
        self.assertTrue(report.passed)


if __name__ == "__main__":
    unittest.main()
