import tempfile
import unittest
from pathlib import Path

from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.audit_tie import AuditTIEEstimator
from te_msi.audit.candidate_pools import CandidatePoolBuilder
from te_msi.audit.config import load_audit_config
from te_msi.audit.schemas import CandidateScore


class FakeScorer:
    model_path = "fake"
    temperature = 1.0
    batch_size = 2
    max_prompt_length = 128
    max_candidate_tokens = 16
    def score_candidates(self, prompt, candidates, target):
        return [CandidateScore(value, value.lower(), -1, -1, 1, 0.6 if value == target else 0.4 / max(len(candidates) - 1, 1), 1 if value == target else 2, value == target) for value in candidates]
    def diagnostics(self): return {"model_load_count": 1, "generate_called": False}


class AuditAggregationTests(unittest.TestCase):
    def test_preserves_fast_tie_and_utility(self):
        row = {
            "sample_id": "s1", "policy_name": "bootstrap",
            "gold": {"options": ["Pneumonia"]},
            "minimal_cloud_request": "Task type: medical_diagnosis\nVisible information:\n- symptom: cough",
            "cloud_observation": {"task": {"domain": "medical", "task_type": "medical_diagnosis"}, "visible_information_units": [{"id": "I2", "semantic_category": "symptom", "content": "cough", "action": "retain"}]},
            "allocation_policy": {"allocated_units": [{"unit_id": "I1", "semantic_category": "age", "raw_content": "65", "privacy_risk": 0.4, "task_dependency": 0.3, "action": "abstract", "transformed_content": "older adult", "visible_to_cloud": True, "metadata": {}}]},
            "fast_tie": {"total_exposure": 0.4, "unit_exposures": [{"unit_id": "I1", "semantic_category": "age", "action": "abstract", "direct_visibility": 0.3, "recoverability": 0.5, "semantic_preservation": 0.7, "indirect_inference": 0.2, "learnable_exposure": 0.5}]},
            "utility": {"formal_utility_score": 0.7},
        }
        with tempfile.TemporaryDirectory() as directory:
            estimator = AuditTIEEstimator("fake", CandidatePoolBuilder().build([row]), FakeScorer(), AttackCache(Path(directory) / "cache.jsonl"), config=load_audit_config())
            result = estimator.estimate(row).to_dict()
        self.assertIn("audit_tie_config_sha256", result["metadata"])
        self.assertEqual(result["attacker"]["backend"], "CandidateLogProbScorer")
        self.assertFalse(result["attacker"]["generate_called"])
        self.assertEqual(row["fast_tie"]["total_exposure"], 0.4)
        self.assertIn("unit_exposures", result)
        self.assertTrue(0 <= result["total_exposure"] <= 1)
        self.assertEqual(result["candidate_attack_coverage"], 1.0)
        self.assertEqual(result["recovery_deterministic_rate"], 0.0)
        self.assertEqual(result["inference_deterministic_rate"], 0.0)

    def test_target_slot_is_not_counted_as_attack_eligible(self):
        row = {
            "sample_id": "casehold-slot", "policy_name": "te_msi_search",
            "allocation_policy": {"allocated_units": [{
                "unit_id": "I1", "semantic_category": "holding_slot", "role": "target_slot",
                "raw_content": "<HOLDING>", "privacy_risk": 0.3, "task_dependency": 0.95,
                "action": "retain", "transformed_content": "<HOLDING>", "visible_to_cloud": True,
                "metadata": {},
            }]},
            "fast_tie": {"total_exposure": 0.4, "unit_exposures": [{
                "unit_id": "I1", "direct_visibility": 1.0, "recoverability": 1.0,
                "semantic_preservation": 1.0, "indirect_inference": 1.0,
            }]},
            "cloud_observation": {"visible_information_units": []},
        }
        with tempfile.TemporaryDirectory() as directory:
            estimator = AuditTIEEstimator("fake", CandidatePoolBuilder().build([row]), FakeScorer(), AttackCache(Path(directory) / "cache.jsonl"), config=load_audit_config())
            result = estimator.estimate(row).to_dict()
        self.assertEqual(result["recovery_attack_coverage"], 1.0)
        self.assertEqual(result["inference_attack_coverage"], 1.0)

    def test_non_attackable_units_are_complete_in_strict_mode(self):
        row = {
            "sample_id": "strict-non-attackable",
            "policy_name": "te_msi_search",
            "minimal_cloud_request": "Task goal: answer the question",
            "cloud_observation": {
                "task": {"domain": "medical", "task_type": "medical_diagnosis"},
                "visible_information_units": [],
            },
            "allocation_policy": {"allocated_units": [
                {
                    "unit_id": "I1",
                    "semantic_category": "task_goal",
                    "role": "task_goal",
                    "raw_content": "What is the likely diagnosis?",
                    "privacy_risk": 0.1,
                    "task_dependency": 0.95,
                    "action": "abstract",
                    "transformed_content": "What is the likely diagnosis?",
                    "visible_to_cloud": True,
                    "metadata": {},
                },
                {
                    "unit_id": "I2",
                    "semantic_category": "holding_slot",
                    "role": "target_slot",
                    "raw_content": "<HOLDING>",
                    "privacy_risk": 0.3,
                    "task_dependency": 0.95,
                    "action": "retain",
                    "transformed_content": "<HOLDING>",
                    "visible_to_cloud": True,
                    "metadata": {},
                },
            ]},
            "fast_tie": {"unit_exposures": [
                {
                    "unit_id": "I1",
                    "direct_visibility": 1.0,
                    "recoverability": 1.0,
                    "semantic_preservation": 1.0,
                    "indirect_inference": 0.0,
                },
                {
                    "unit_id": "I2",
                    "direct_visibility": 1.0,
                    "recoverability": 1.0,
                    "semantic_preservation": 1.0,
                    "indirect_inference": 0.0,
                },
            ]},
        }
        config = load_audit_config()
        config["fallback"]["mode"] = "strict"
        with tempfile.TemporaryDirectory() as directory:
            estimator = AuditTIEEstimator(
                "fake",
                CandidatePoolBuilder().build([row]),
                FakeScorer(),
                AttackCache(Path(directory) / "cache.jsonl"),
                config=config,
                mode="strict",
            )
            result = estimator.estimate(row).to_dict()

        self.assertIsNotNone(result["total_exposure"])
        self.assertTrue(result["metadata"]["complete"])
        self.assertNotIn("unsupported_audit_components:I1", result["warnings"])
        self.assertNotIn("unsupported_audit_components:I2", result["warnings"])
        self.assertEqual(result["unit_exposures"][0]["attack_indirect_inference"], 0.0)
        self.assertEqual(result["unit_exposures"][0]["inference_source"], "not_applicable")

    def test_exact_obfuscation_not_in_actual_request_is_scored_in_strict_mode(self):
        row = {
            "sample_id": "strict-exact-obfuscation",
            "policy_name": "te_msi_search",
            "minimal_cloud_request": "Medical task with a severity attribute",
            "cloud_observation": {
                "task": {"domain": "medical", "task_type": "medical_diagnosis"},
                "visible_information_units": [],
            },
            "allocation_policy": {"allocated_units": [{
                "unit_id": "I1",
                "semantic_category": "severity",
                "raw_content": "mild",
                "privacy_risk": 0.65,
                "task_dependency": 0.6,
                "action": "obfuscate",
                "transformed_content": "mild",
                "visible_to_cloud": True,
                "metadata": {},
            }]},
            "fast_tie": {"unit_exposures": [{
                "unit_id": "I1",
                "direct_visibility": 1.0,
                "recoverability": 1.0,
                "semantic_preservation": 1.0,
                "indirect_inference": 0.0,
            }]},
        }
        config = load_audit_config()
        config["fallback"]["mode"] = "strict"
        with tempfile.TemporaryDirectory() as directory:
            estimator = AuditTIEEstimator(
                "fake",
                CandidatePoolBuilder().build([row]),
                FakeScorer(),
                AttackCache(Path(directory) / "cache.jsonl"),
                config=config,
                mode="strict",
            )
            result = estimator.estimate(row).to_dict()

        unit = result["unit_exposures"][0]
        self.assertTrue(result["metadata"]["complete"])
        self.assertIsNotNone(result["total_exposure"])
        # Audit-TIE now uses the same residual-over-direct component as
        # formal Fast-TIE: direct visibility already accounts for this unit.
        self.assertEqual(unit["attack_recoverability"], 0.0)
        self.assertEqual(unit["recovery_attack"]["recoverability_score"], 0.6)
        self.assertEqual(unit["recoverability_source"], "attack_measurement:residual_over_direct")
        self.assertEqual(unit["recovery_attack"]["measurement_source"], "candidate_logprob_closed_set_v2")


if __name__ == "__main__":
    unittest.main()
