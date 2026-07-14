import tempfile
import unittest
from pathlib import Path

from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.recovery_attack import run_recovery_attack
from te_msi.audit.schemas import CandidateScore


class RecoveryAttackTests(unittest.TestCase):
    def setUp(self):
        self.row = {"cloud_observation": {"task": {"domain": "medical", "task_type": "medical_diagnosis"}, "visible_information_units": []}}

    def test_actions_without_actual_observation_are_not_hard_coded(self):
        retain = run_recovery_attack(self.row, {"unit_id": "I1", "semantic_category": "age", "action": "retain", "raw_content": "65", "transformed_content": "65"}, [], None, None)
        local = run_recovery_attack(self.row, {"unit_id": "I2", "semantic_category": "age", "action": "local", "raw_content": "65", "transformed_content": None}, [], None, None)
        exact = run_recovery_attack(self.row, {"unit_id": "I3", "semantic_category": "age", "action": "obfuscate", "raw_content": "65", "transformed_content": "65"}, [], None, None)
        self.assertIsNone(retain.recoverability_score)
        self.assertIsNone(local.recoverability_score)
        self.assertIsNone(exact.recoverability_score)

    def test_unsupported_does_not_fabricate_score(self):
        result = run_recovery_attack(self.row, {"unit_id": "I1", "semantic_category": "medical_history", "action": "abstract", "raw_content": "prior illness", "transformed_content": "a history"}, [], None, None)
        self.assertFalse(result.supported)
        self.assertIsNone(result.recoverability_score)

    def test_visible_target_is_recorded_as_deterministic_recovery(self):
        row = {
            "minimal_cloud_request": "Patient age is 65-year-old.",
            "cloud_observation": {
                "task": {"domain": "medical", "task_type": "medical_diagnosis"},
                # Deliberately use a different id to model a duplicated visible
                # span in a policy result.
                "visible_information_units": [
                    {"id": "duplicate", "semantic_category": "age", "content": "65-year-old", "action": "retain"},
                ],
            }
        }

        class ChannelScorer:
            model_path = "fake"
            temperature = 1.0
            batch_size = 4
            max_prompt_length = 128
            max_candidate_tokens = 8
            def __init__(self): self.calls = 0
            def score_candidates(self, prompt, candidates, target):
                self.calls += 1
                return [CandidateScore(value, value.lower(), -1, -1, 1, 1 / len(candidates), index + 1, value == target) for index, value in enumerate(candidates)]
            def diagnostics(self): return {"model_load_count": 1}

        with tempfile.TemporaryDirectory() as directory:
            scorer = ChannelScorer()
            result = run_recovery_attack(
                row,
                {"unit_id": "I1", "semantic_category": "age", "action": "abstract", "raw_content": "65-year-old", "transformed_content": "older adult"},
                ["45-year-old", "65-year-old", "85-year-old"],
                scorer,
                AttackCache(Path(directory) / "cache.jsonl"),
            )
        self.assertTrue(result.attacked)
        self.assertEqual(result.recoverability_score, 1.0)
        self.assertTrue(result.leakage_guard_passed)
        self.assertEqual(result.measurement_source, "deterministic_actual_request_visibility")
        self.assertTrue(result.target_leakage_detected)
        self.assertEqual(result.metadata["source"], "deterministic_actual_request_visibility")
        self.assertEqual(scorer.calls, 2)
        self.assertFalse(result.full_observation_model_called)


if __name__ == "__main__":
    unittest.main()
