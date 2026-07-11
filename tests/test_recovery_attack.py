import tempfile
import unittest
from pathlib import Path

from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.recovery_attack import run_recovery_attack


class RecoveryAttackTests(unittest.TestCase):
    def setUp(self):
        self.row = {"cloud_observation": {"task": {"domain": "medical", "task_type": "medical_diagnosis"}, "visible_information_units": []}}

    def test_retain_local_and_exact_rules(self):
        retain = run_recovery_attack(self.row, {"unit_id": "I1", "semantic_category": "age", "action": "retain", "raw_content": "65", "transformed_content": "65"}, [], None, None)
        local = run_recovery_attack(self.row, {"unit_id": "I2", "semantic_category": "age", "action": "local", "raw_content": "65", "transformed_content": None}, [], None, None)
        exact = run_recovery_attack(self.row, {"unit_id": "I3", "semantic_category": "age", "action": "obfuscate", "raw_content": "65", "transformed_content": "65"}, [], None, None)
        self.assertEqual(retain.recoverability_score, 1.0)
        self.assertEqual(local.recoverability_score, 0.0)
        self.assertEqual(exact.recoverability_score, 1.0)

    def test_unsupported_does_not_fabricate_score(self):
        result = run_recovery_attack(self.row, {"unit_id": "I1", "semantic_category": "medical_history", "action": "abstract", "raw_content": "prior illness", "transformed_content": "a history"}, [], None, None)
        self.assertFalse(result.supported)
        self.assertIsNone(result.recoverability_score)


if __name__ == "__main__":
    unittest.main()
