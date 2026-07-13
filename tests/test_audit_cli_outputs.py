import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_attack_model import main as check_attack_model_main
from te_msi.audit.candidate_pools import CandidatePoolBuilder


class AuditCliOutputTests(unittest.TestCase):
    def test_candidate_pool_keeps_synthetic_names_when_real_names_exist(self):
        rows = [{
            "allocation_policy": {
                "allocated_units": [
                    {"semantic_category": "person_name", "raw_content": "Rachel Okonkwo"},
                ]
            }
        }]
        pool = CandidatePoolBuilder(synthetic_name_count=50).build(rows)
        self.assertEqual(pool["metadata"]["synthetic_name_count"], 50)
        self.assertGreaterEqual(pool["metadata"]["person_name_pool_size"], 51)
        self.assertIn("Rachel Okonkwo", pool["categories"]["person_name"])

    def test_candidate_pool_adds_auditable_decoys_for_rare_categories(self):
        rows = [{
            "allocation_policy": {
                "allocated_units": [
                    {"semantic_category": "hospital", "raw_content": "Small Clinic"},
                ]
            }
        }]
        pool = CandidatePoolBuilder(synthetic_name_count=50).build(rows)
        self.assertGreaterEqual(len(pool["categories"]["hospital"]), 3)
        self.assertGreater(pool["metadata"]["synthetic_category_decoys"]["hospital"], 0)

    def test_check_model_json_output_creates_parent_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "nested" / "model_check.json"
            import sys
            original_argv = sys.argv
            try:
                sys.argv = [
                    "check_attack_model.py",
                    "--model-path", "unused",
                    "--device", "cpu",
                    "--json-out", str(output_path),
                ]
                # Avoid loading a model while testing the filesystem behavior.
                import scripts.check_attack_model as module
                original_scorer = module.CandidateLogProbScorer

                class FakeScorer:
                    model_load_count = 1

                    def __init__(self, *args, **kwargs):
                        pass

                    def score_candidates(self, prompt, candidates, target):
                        from te_msi.audit.schemas import CandidateScore
                        return [CandidateScore(
                            candidate=value,
                            normalized_candidate=value,
                            total_logprob=-1.0,
                            mean_logprob=-1.0,
                            token_count=1,
                            probability=1.0 / len(candidates),
                            rank=index + 1,
                            is_target=value == target,
                        ) for index, value in enumerate(candidates)]

                    def diagnostics(self):
                        return {"model_load_count": 1, "generate_called": False}

                module.CandidateLogProbScorer = FakeScorer
                check_attack_model_main()
            finally:
                module.CandidateLogProbScorer = original_scorer
                sys.argv = original_argv
            self.assertTrue(output_path.is_file())
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["probability_sum_valid"])


if __name__ == "__main__":
    unittest.main()
