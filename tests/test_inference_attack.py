import tempfile
import unittest
from pathlib import Path

from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.inference_attack import run_inference_attack
from te_msi.audit.schemas import CandidateScore


class FakeScorer:
    model_path = "fake"
    temperature = 1.0
    batch_size = 2
    max_prompt_length = 128
    max_candidate_tokens = 16

    def __init__(self): self.calls = 0

    def score_candidates(self, prompt, candidates, target):
        self.calls += 1
        posterior = "Cloud-visible" in prompt
        target_probability = 0.8 if posterior else 0.2
        other_probability = (1 - target_probability) / max(len(candidates) - 1, 1)
        return [CandidateScore(value, value.lower(), -1, -1, 1, target_probability if value == target else other_probability, 1 if value == target else 2, value == target) for value in candidates]

    def diagnostics(self): return {"model_load_count": 1}


class InferenceAttackTests(unittest.TestCase):
    def test_normalized_gain_and_leave_one_out(self):
        row = {"cloud_observation": {"task": {"domain": "medical", "task_type": "medical_diagnosis"}, "visible_information_units": [{"id": "I2", "semantic_category": "symptom", "content": "cough", "action": "retain"}]}}
        unit = {"unit_id": "I1", "semantic_category": "age", "action": "local", "raw_content": "65"}
        with tempfile.TemporaryDirectory() as directory:
            result = run_inference_attack(row, unit, ["65", "45"], FakeScorer(), AttackCache(Path(directory) / "cache.jsonl"))
        self.assertTrue(result.attacked)
        self.assertGreater(result.normalized_inference_gain, 0.0)
        self.assertEqual(result.metadata["posterior_source"], "minimal_cloud_request")

    def test_visible_posterior_target_is_deterministic_inference(self):
        row = {
            "cloud_observation": {
                "task": {"domain": "medical", "task_type": "medical_diagnosis"},
                "visible_information_units": [
                    {"id": "duplicate", "semantic_category": "age", "content": "65", "action": "retain"},
                ],
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            result = run_inference_attack(
                row,
                {"unit_id": "I1", "semantic_category": "age", "action": "local", "raw_content": "65"},
                ["65", "45"],
                FakeScorer(),
                AttackCache(Path(directory) / "cache.jsonl"),
            )
        self.assertTrue(result.attacked)
        self.assertEqual(result.posterior_target_probability, 1.0)
        self.assertEqual(result.normalized_inference_gain, 1.0)
        self.assertEqual(result.measurement_source, "deterministic")
        self.assertTrue(result.target_leakage_detected)
        self.assertEqual(result.metadata["source"], "deterministic_target_leakage")
        self.assertEqual(result.posterior_candidate_scores, [])


if __name__ == "__main__":
    unittest.main()
